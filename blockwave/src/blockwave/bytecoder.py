"""A fast alternative to the wavelet coder: uniform quantization + an integer predictor + Blosc (LZ4 or zstd), on the CPU.

    q = rint(T / 2b)            every voxel within b (noise units) of the denoised volume, as with the wavelet coder
    r = predictor(q)            "none", "dx" (difference along x) or "lorenzo" (3-D Lorenzo: the 3-D finite difference,
                                exact on integers and undone by cumulative sums), then zigzag (signed -> unsigned)
    bytes = Blosc(r)            cname "lz4", "lz4hc" or "zstd", clevel 1-9, shuffle "none", "byte" or "bit"

Each 64^3 chunk is coded on its own (random access, as with the wavelet coder). Much faster to encode and decode than
the wavelet coder on the CPU, at a lower ratio (README, Section 4.5 has the measured trade-off). Codes are stored as int16
when they fit (the default), else int32; the integers fit uint8 after the predictor in most of a volume, and bit
shuffle exploits that without a separate byte width."""
import numpy as np

CNAMES = ("lz4", "lz4hc", "zstd")
SHUFFLES = {"none": 0, "byte": 1, "bit": 2}
PREDICTORS = ("none", "dx", "lorenzo")
DEFAULTS = dict(lz4=dict(clevel=1, shuffle="bit", predictor="none"),
                zstd=dict(clevel=1, shuffle="bit", predictor="none"),
                lz4hc=dict(clevel=5, shuffle="bit", predictor="none"))


def config(bound, cname="lz4", clevel=None, shuffle=None, predictor=None):
    """the coder's settings, with the defaults of DEFAULTS for those not given"""
    assert cname in CNAMES, f"cname: one of {CNAMES}"
    d = dict(DEFAULTS[cname]); d.update({k: v for k, v in dict(clevel=clevel, shuffle=shuffle, predictor=predictor).items() if v is not None})
    assert d["shuffle"] in SHUFFLES and d["predictor"] in PREDICTORS and 0 <= int(d["clevel"]) <= 9, d
    return dict(coder="blosc", cname=cname, clevel=int(d["clevel"]), shuffle=d["shuffle"], predictor=d["predictor"],
                e=float(bound), step=2.0 * float(bound))


def _codec(cfg):
    from numcodecs import Blosc
    return Blosc(cname=cfg["cname"], clevel=cfg["clevel"], shuffle=SHUFFLES[cfg["shuffle"]], blocksize=0)


def quantize(t, cfg):
    """T units (numpy or cupy, float) -> integer codes of the same module (int32; |T - code * step| <= b)"""
    xp = _xp(t)
    return xp.rint(xp.asarray(t, xp.float32) / np.float32(cfg["step"])).astype(xp.int32)


AXES = {"none": (), "dx": (-1,), "lorenzo": (-3, -2, -1)}


def predict(q, predictor):
    """integer codes (..., z, y, x): one chunk, or a batch of chunks -> residuals over the last three axes (int32), the
    same shape; undone exactly by unpredict"""
    xp = _xp(q); r = q.astype(xp.int32, copy=True)
    for a in AXES[predictor]:                                        # successive first differences = the Lorenzo predictor
        n = r.ndim; sl1 = [slice(None)] * n; sl0 = [slice(None)] * n; sl1[a] = slice(1, None); sl0[a] = slice(None, -1)
        r[tuple(sl1)] = r[tuple(sl1)] - r[tuple(sl0)]                # right side evaluated first: a copy
    return r


def unpredict(r, predictor):
    xp = _xp(r); q = r.astype(xp.int32, copy=True)
    for a in AXES[predictor][::-1]: q = xp.cumsum(q, axis=a, dtype=xp.int32)
    return q


def zigzag(r):
    xp = _xp(r); r = r.astype(xp.int32); return ((r << 1) ^ (r >> 31)).astype(xp.uint32)


def unzigzag(u):
    xp = _xp(u); u = u.astype(xp.int32); return (u >> 1) ^ -(u & 1)


def narrow(u):
    """the smallest unsigned dtype of uint16 / uint32 that holds u (codes of one chunk)"""
    return u.astype(np.uint16) if int(u.max(initial=0)) < 65536 else u.astype(np.uint32)


def encode_chunk(t, cfg, codec=None):
    """one chunk of T units (numpy or cupy) -> bytes: 1 byte of item size, then the Blosc frame"""
    u = zigzag(predict(quantize(t, cfg), cfg["predictor"]))
    u = u.get() if hasattr(u, "get") else u; u = narrow(np.ascontiguousarray(u))
    return bytes([u.itemsize]) + (codec or _codec(cfg)).encode(u)


def decode_chunk(b, cfg, shape, codec=None):
    """bytes of encode_chunk -> the chunk in T units (numpy float32)"""
    u = np.frombuffer((codec or _codec(cfg)).decode(b[1:]), {2: np.uint16, 4: np.uint32}[b[0]]).reshape(shape)
    return unpredict(unzigzag(u), cfg["predictor"]).astype(np.float32) * np.float32(cfg["step"])


def to_chunks(v, C=64):
    """(C, ny C, nx C) -> (ny nx, C, C, C), chunks in y, x order (a copy)"""
    xp = _xp(v); _, Y, X = v.shape
    return xp.ascontiguousarray(v.reshape(C, Y // C, C, X // C, C).transpose(1, 3, 0, 2, 4)).reshape(-1, C, C, C)


def from_chunks(c, ny, nx):
    xp = _xp(c); C = c.shape[-1]
    return xp.ascontiguousarray(c.reshape(ny, nx, C, C, C).transpose(2, 0, 3, 1, 4)).reshape(C, ny * C, nx * C)


def encode_slab(v, cfg, threads=8):
    """a slab of T units (C, ny C, nx C) -> one bytes per 64^3 chunk, in y, x order. With cupy input the integer steps
    run on the GPU, vectorized over the slab, and only 16-bit codes come to the host; with numpy input each chunk's
    steps run in its worker thread. Blosc runs per chunk on a thread pool (it releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor
    c = _codec(cfg)
    if _xp(v) is not np:
        u = zigzag(predict(quantize(to_chunks(v), cfg), cfg["predictor"]))
        u = (u.astype("uint16") if int(u.max()) < 65536 else u).get()
        hb = bytes([u.itemsize])
        with ThreadPoolExecutor(threads) as ex: return list(ex.map(lambda x: hb + c.encode(x), u))
    ch = to_chunks(np.asarray(v))
    with ThreadPoolExecutor(threads) as ex: return list(ex.map(lambda x: encode_chunk(x, cfg, c), ch))


def decode_slab(blobs, cfg, ny, nx, threads=8, C=64, gpu=None):
    """bytes of encode_slab -> the slab in T units, float32 (C, ny C, nx C): cupy on GPU gpu (Blosc on the CPU, the
    integer steps on the GPU), or numpy with gpu=None (every step per chunk in the worker threads)"""
    from concurrent.futures import ThreadPoolExecutor
    c = _codec(cfg); step = np.float32(cfg["step"]); n = len(blobs)
    if gpu is None:
        out = np.empty((n, C, C, C), np.float32)
        def one(j): out[j] = decode_chunk(blobs[j], cfg, (C, C, C), c)
        with ThreadPoolExecutor(threads) as ex: list(ex.map(one, range(n)))
        return from_chunks(out, ny, nx)
    import cupy as cp
    dt = np.uint16 if all(b[0] == 2 for b in blobs) else np.uint32; u = np.empty((n, C, C, C), dt)
    def one(j): b = blobs[j]; u[j] = np.frombuffer(c.decode(b[1:]), {2: np.uint16, 4: np.uint32}[b[0]]).reshape(C, C, C)
    with ThreadPoolExecutor(threads) as ex: list(ex.map(one, range(n)))
    with cp.cuda.Device(gpu):
        q = unpredict(unzigzag(cp.asarray(u)), cfg["predictor"])
        return from_chunks(q.astype(cp.float32) * step, ny, nx)


def encode_chunks(chunks, cfg, threads=8):
    """a list of chunks (numpy) -> a list of bytes, on a thread pool (Blosc releases the GIL)"""
    from concurrent.futures import ThreadPoolExecutor
    c = _codec(cfg)
    with ThreadPoolExecutor(threads) as ex: return list(ex.map(lambda x: encode_chunk(x, cfg, c), chunks))


def decode_chunks(blobs, cfg, shape, threads=8):
    from concurrent.futures import ThreadPoolExecutor
    c = _codec(cfg)
    with ThreadPoolExecutor(threads) as ex: return list(ex.map(lambda b: decode_chunk(b, cfg, shape, c), blobs))


def _xp(a):
    return np if isinstance(a, np.ndarray) or type(a).__module__ == "numpy" else __import__("cupy")
