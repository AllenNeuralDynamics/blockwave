"""The pipeline as a library: raw frames (DN) -> camera model -> noisy-pixel step -> denoiser -> wavelet coder.

Arrays in, arrays out (in memory; the top-level blockwave.denoise / compress / decompress are these):

    from blockwave import pipeline as P

    cam = P.Camera.from_calibration("camera_cal.npz", origin=(y0, x0))     # or P.Camera(gain=0.72, offset=34.9, read_noise=2.6)
    d = P.denoise(volume, cam, units="DN")            # the denoised volume, float32 numpy
    c = P.compress(volume, cam, bound=1.0)            # denoised and coded: a Compressed (c.to_bytes() for one byte string)
    out = P.decompress(c, units="DN")                 # every voxel within the bound of the denoised volume

To a zarr v3 store with an OME-Zarr pyramid, through one code path (slabs of 64 planes, each with the denoiser's halo of
context planes on both sides):

    # 1. a camera: push frames as they arrive (any number at a time); slabs are processed as soon as their halo is in
    with P.Stream("out.ome.zarr", frame_shape=(2048, 2048), camera=cam, planes=1000) as s:
        for frame in camera:                      # uint16 (Y, X) or (n, Y, X), numpy or cupy; copied on push
            s.push(frame)

    # 2. an array in memory, or anything sliceable as (Z, Y, X): numpy, zarr, h5py, dask, a memory-mapped .npy
    P.write_store(volume, "out.ome.zarr", camera=cam)

    # 3. a file: .tif/.tiff, .zarr, .npy or .h5 (read a slab at a time, never whole)
    P.write_store("stack.tif", "out.ome.zarr", camera=cam)

A camera driver with the BlockSource contract records through blockwave.ingest.BlockRecorder, which uses Stream.

Scaling out: write_store(..., z_range=(z0, z1), create=False) writes one part of a store made by create_store(). Parts whose
boundaries are multiples of part_planes(levels) planes write disjoint shard files and complete pyramid layers, and see
the same slabs, halos included, as one run over the whole stack. The result is that of one run up to the denoiser's own
run-to-run float differences (~1e-5 sigma, from the order of its floating-point sums), which occasionally move a
coefficient across a quantizer step: two runs of the same input can then differ by up to ~0.2 sigma in a few chunks,
always within the bound of their own denoised data. README.md, Usage, has dask
and process-pool examples.

Units: frames are raw DN. The store holds T units (noise ~1) and reads back in T, electrons or DN (store.read_slab).
Everything runs on one GPU (gpu=). Frames and maps must fit on it as a slab of 72 planes
(measured: ~24 bytes per voxel, 7.3 GB for 2048 x 2048 frames); larger frames need tiling in y and x, which this module does not do."""
import os, json, queue, threading
import numpy as np

SLAB = 64                          # planes per slab = one chunk layer of the store


class Camera:
    """the camera model: gain (e-/DN), offset (DN) and read noise (e-), each one value; optional per-pixel offset map (DN)
    and read-noise map (e-) covering the frame. With a read-noise map the noisy-pixel step runs, and the transform's read
    noise is the map's median; with an offset map the transform's offset is the map's median (the store reads back on it)."""

    def __init__(self, gain, offset=None, read_noise=None, offset_map=None, read_noise_map=None):
        self.gain = float(gain)
        self.offset_map = None if offset_map is None else np.ascontiguousarray(offset_map, np.float32)
        self.read_noise_map = None if read_noise_map is None else np.ascontiguousarray(read_noise_map, np.float32)
        self.offset = float(np.median(self.offset_map)) if offset is None and self.offset_map is not None else float(offset)
        self.read_noise = float(np.median(self.read_noise_map)) if read_noise is None and self.read_noise_map is not None else float(read_noise)

    @classmethod
    def from_calibration(cls, path, origin=(0, 0), frame_shape=None, maps=True):
        """from tools/calibrate_camera.py's .npz: one gain (the median of the gain map: blockwave uses one gain), the offset and
        read-noise maps cut at origin (y, x) to frame_shape (default: from origin to the sensor's edge); maps=False keeps
        only the medians."""
        c = np.load(path); off, rn = c["offset"], c["read_noise"]; y0, x0 = origin
        Y, X = frame_shape if frame_shape is not None else (off.shape[0] - y0, off.shape[1] - x0)
        sl = (slice(y0, y0 + Y), slice(x0, x0 + X)); assert off[sl].shape == (Y, X), f"maps {off.shape} don't cover {Y} x {X} at {origin}"
        g = float(np.nanmedian(c["gain"]))
        if not maps: return cls(g, float(np.median(off[sl])), float(np.median(rn[sl])))
        return cls(g, offset_map=off[sl], read_noise_map=rn[sl])

    def check(self, frame_shape):
        for m in (self.offset_map, self.read_noise_map):
            assert m is None or m.shape == tuple(frame_shape), f"camera map {m.shape} != frame {tuple(frame_shape)}"


def part_planes(levels=3):
    """the plane multiple that a part boundary must be on: one slab per level, doubled per pyramid level"""
    return SLAB * 2 ** levels


class _Core:
    """per-slab work on one GPU: raw (n, Y, X) DN with halo -> denoised T of the slab's own planes"""

    def __init__(self, frame_shape, camera, config, level, sigma, gpu, pool_gb):
        import cupy as cp
        from . import denoiser as DN, store as S
        self.cp, self.DN, self.dev = cp, DN, cp.cuda.Device(gpu)
        with self.dev:
            if pool_gb: cp.get_default_memory_pool().set_limit(size=int(pool_gb * 2 ** 30))
            camera.check(frame_shape); self.cam = camera
            self.tr = S.Transform(camera.gain, camera.offset, camera.read_noise)
            self.off = None if camera.offset_map is None else cp.asarray(camera.offset_map)
            self.rn = None if camera.read_noise_map is None else cp.asarray(camera.read_noise_map)
        self.config, self.level, self.sigma = config, level, sigma
        self.halo = DN.halo(config)

    def run(self, raw, a, n):
        """raw: (planes, Y, X) DN including halo; returns the denoised planes a .. a + n of it (cupy, T units)"""
        cp = self.cp
        with self.dev:
            t = self.tr.forward(cp.asarray(raw), offset=self.off)
            if self.rn is not None:
                from . import noisy_pixels as NP
                t = NP.run(t, self.rn, self.cam.read_noise ** 2 + 0.375, self.cam.read_noise)
            d = self.DN.denoise(t, config=self.config, level=self.level, sigma=self.sigma); del t
            return cp.ascontiguousarray(d[a:a + n])


FINE_COARSE = dict(from_level=4, factor=0.25)      # seams="fine-coarse": wavelet levels 4, 5 and the approximation at 1/4 of the step


def seam_settings(seams, lap=2):
    """seams = "none", "fine-coarse" or "overlap" -> (lap, qscale) for the store. fine-coarse: finer quantizer steps on the
    coarse wavelet levels (about a third of the step at chunk faces is left; ~8% lower ratio in tissue, measured on one
    block). overlap: lapped chunks (stride 64 - 2 lap) blended on read (no step left; ~1.2x the chunks), written by
    python tools/survey.py only."""
    if seams in (None, "none"): return 0, None
    if seams == "fine-coarse": return 0, dict(FINE_COARSE)
    if seams == "overlap": return int(lap), None
    raise ValueError(f"seams: none, fine-coarse or overlap, not {seams!r}")


def _writer(path, shape, camera, bound, levels, create, shard, attrs, lap=0, qscale=None):
    from . import store as S
    tr = S.Transform(camera.gain, camera.offset, camera.read_noise)
    return S.Writer(path, shape, bound, shard=shard, create=create, levels=levels, transform=tr.cfg(), pyramid_from="input",
                    attrs=attrs, lap=lap, qscale=qscale)


def create_store(path, shape, camera, bound=1.0, levels=3, shard=(64, 1024, 1024), attrs=None, seams="none"):
    """write a store's metadata only (no chunks), for parts written later by write_store(..., create=False)"""
    lap, qs = seam_settings(seams); assert not lap, "seams='overlap' stores are written by tools/survey.py"
    w = _writer(path, shape, camera, bound, levels, True, shard, attrs, qscale=qs); w.close()


class Stream:
    """push(frames) as they arrive; slab k (planes 64k .. 64k + 63) is processed once frame 64(k + 1) + halo has arrived,
    or at close(). planes: the stack's length if known; with None the store's shape is set at close() from what arrived.
    background=True processes slabs on a thread, so push() returns as soon as the frames are copied (queue of
    max_queued slabs; push blocks when it is full). z_range / create: write part of a store (see write_store)."""

    def __init__(self, path, frame_shape, camera, planes=None, bound=1.0, levels=3, config="balanced", level=None,
                 sigma=None, gpu=0, pool_gb=None, background=False, max_queued=2, shard=(64, 1024, 1024),
                 attrs=None, z_range=None, create=True, _total=None, seams="none"):
        from . import denoiser as DN
        lap, qs = seam_settings(seams); assert not lap, "seams='overlap' stores are written by tools/survey.py (--seams overlap)"
        self.Y, self.X = map(int, frame_shape); self.core = _Core((self.Y, self.X), camera, config, level, sigma or DN.SIGMA, gpu, pool_gb)
        self.H = self.core.halo; self.planes = planes; self.total = _total if _total is not None else planes
        self.z_out0, self.z_out1 = z_range if z_range is not None else (0, planes)      # planes this stream writes
        self.zbase = max(0, self.z_out0 - self.H)                                         # global index of the first pushed frame
        assert self.z_out0 % SLAB == 0, "a part must start on a slab boundary"
        Z = self.total if self.total is not None else SLAB * 2 ** levels                  # unknown length: placeholder, fixed at close()
        with self.core.dev:
            self.w = _writer(path, (Z, self.Y, self.X), camera, bound, levels, create, shard, attrs, qscale=qs)
        self.path, self.levels = path, levels; self.frames = []; self.first = self.zbase   # held host frames, global index of frames[0]
        self.n = self.zbase; self.next = self.z_out0 // SLAB                               # frames received; next slab to process
        self.q = queue.Queue(max_queued) if background else None; self.err = []
        if background: self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    # ---------------------------------------------------------------- input
    def push(self, frames):
        """frames: (Y, X) or (n, Y, X) raw DN, numpy or cupy, copied here (the caller may reuse its buffer)"""
        if self.err: raise RuntimeError(self.err[0])
        f = frames.get() if type(frames).__module__.startswith("cupy") else np.asarray(frames)
        f = f[None] if f.ndim == 2 else f
        assert f.shape[1:] == (self.Y, self.X), f"frame {f.shape[1:]} != {(self.Y, self.X)}"
        for p in f: self.frames.append(np.array(p, copy=True))
        self.n += len(f)
        if self.total is not None: assert self.n <= self.total, f"more than {self.total} planes pushed"
        while self._ready(): self._submit(self.next); self.next += 1

    def _end(self):
        return self.z_out1 if self.z_out1 is not None else None

    def _ready(self):
        k = self.next; z0 = k * SLAB
        if self._end() is not None and z0 >= self._end(): return False
        need = (k + 1) * SLAB + self.H
        if self.total is not None: need = min(need, self.total)
        return self.n >= need

    def _submit(self, k, last=None):
        z0 = k * SLAB; top = self.total if self.total is not None else (last if last is not None else self.n)
        a0, a1 = max(0, z0 - self.H), min(top, (k + 1) * SLAB + self.H)
        raw = np.stack(self.frames[a0 - self.first:a1 - self.first])
        n = min(SLAB, top - z0) if self._end() is None else min(SLAB, self._end() - z0, top - z0)
        drop = max(0, (k + 1) * SLAB - self.H - self.first)                                # frames no later slab needs
        del self.frames[:drop]; self.first += drop
        if self.q is not None: self.q.put((z0, raw, z0 - a0, n))
        else: self._do(z0, raw, z0 - a0, n)

    def _do(self, z0, raw, a, n):
        d = self.core.run(raw, a, n)
        with self.core.dev: self.w.encode(z0, d)

    def _loop(self):
        while True:
            it = self.q.get()
            if it is None: return
            try:
                if not self.err: self._do(*it)
            except Exception as ex: self.err.append(repr(ex))

    # ---------------------------------------------------------------- end
    def close(self):
        """processes the slabs still waiting (the last ones have no halo above), writes the last pyramid layers, and with
        planes=None sets the store's shape to the planes received. Returns stats: bytes written, chunks, constant chunks."""
        end = self._end() if self._end() is not None else self.n
        if self.total is None: self.total = self.n
        need = min(end + self.H, self.total)
        if self.n < need: raise ValueError(f"close() after {self.n} planes; this stream needs {need} (planes={self.planes})")
        while self.next * SLAB < min(end, self.n): self._submit(self.next, last=self.n); self.next += 1
        if self.q is not None: self.q.put(None); self.th.join()
        if self.err: raise RuntimeError(self.err[0])
        with self.core.dev: self.w.close()
        if self.planes is None: _set_planes(self.path, self.n, self.levels)
        return dict(self.w.stats)

    def __enter__(self): return self

    def __exit__(self, et, ev, tb):
        if et is None: self.stats = self.close()
        elif self.q is not None: self.q.put(None)


def _set_planes(path, Z, levels):
    """the store's length, once known: every level's zarr.json gets its z size (level n: ceil(Z / 2^n))"""
    for n in range(levels + 1):
        p = os.path.join(path, str(n), "zarr.json"); m = json.load(open(p)); m["shape"][0] = -(-Z // 2 ** n)
        json.dump(m, open(p, "w"), indent=1)


def _source(src):
    """a path (.tif/.tiff, .zarr, .npy, .h5/.hdf5) or anything sliceable as (Z, Y, X) -> (shape, read(z0, z1) -> numpy)"""
    if isinstance(src, (str, os.PathLike)):
        from .stack_io import open_volume
        v = open_volume(src); return v.shape, lambda z0, z1: v.read(z0, z1)
    shape = tuple(int(s) for s in src.shape); assert len(shape) == 3, f"expected (Z, Y, X), got {shape}"
    return shape, lambda z0, z1: np.asarray(src[z0:z1])


def write_store(source, path, camera, bound=1.0, levels=3, config="balanced", level=None, sigma=None, gpu=0, pool_gb=None,
                z_range=None, create=True, shard=(64, 1024, 1024), attrs=None, seams="none"):
    """denoise and code a whole stack (or planes z_range = (z0, z1) of it) into a store, reading a slab at a time.
    z_range parts: z0 and z1 multiples of part_planes(levels) (z1 may be the stack's end), the store made first by
    create_store() and each part run with create=False. Returns the part's stats."""
    shape, read = _source(source); Z, Y, X = shape; z0, z1 = z_range if z_range is not None else (0, Z)
    if z_range is not None:
        m = part_planes(levels); assert z0 % m == 0 and (z1 % m == 0 or z1 == Z), f"part boundaries must be multiples of {m} planes"
    s = Stream(path, (Y, X), camera, planes=Z, bound=bound, levels=levels, config=config, level=level, sigma=sigma,
               gpu=gpu, pool_gb=pool_gb, shard=shard, attrs=attrs, z_range=(z0, z1), create=create, _total=Z, seams=seams)
    a, b = max(0, z0 - s.H), min(Z, z1 + s.H)
    for p in range(a, b, SLAB): s.push(read(p, min(b, p + SLAB)))
    return s.close()


def denoise(source, camera, units="DN", config="balanced", level=None, sigma=None, gpu=0, pool_gb=None, out=None):
    """the denoised stack itself (no store), slab by slab with the same halo: numpy float32 in units "T", "e" or "DN"
    (DN on the median offset: an offset map's fixed pattern stays removed). out: an array to fill (e.g. np.lib.format.open_memmap)."""
    from . import denoiser as DN
    shape, read = _source(source); Z, Y, X = shape
    core = _Core((Y, X), camera, config, level, sigma or DN.SIGMA, gpu, pool_gb); H = core.halo
    out = np.empty(shape, np.float32) if out is None else out
    for z0 in range(0, Z, SLAB):
        a0, a1 = max(0, z0 - H), min(Z, z0 + SLAB + H); n = min(SLAB, Z - z0)
        d = core.run(read(a0, a1), z0 - a0, n)
        with core.dev: out[z0:z0 + n] = (d if units == "T" else core.tr(d, units)).get()
    return out


# ---------------------------------------------------------------- arrays in, arrays out (no store)
MAGIC = b"BWV1"


class Compressed:
    """a coded volume in memory: the coder's 64^3 chunk blobs (wavelet, or Blosc with codec="lz4" / "zstd"), in z, y, x order, and what decoding needs.
    to_bytes() / from_bytes() give one self-contained byte string; nbytes is its size."""

    def __init__(self, shape, cfg, blobs):
        self.shape, self.cfg, self.blobs = tuple(int(s) for s in shape), cfg, list(blobs)

    @property
    def bound(self): return self.cfg["e"]

    @property
    def nbytes(self): return len(self.to_bytes())

    def ratio(self, itemsize=2):
        """raw bytes (itemsize bytes per voxel; 2 for uint16 frames) over coded bytes"""
        return float(np.prod(self.shape)) * itemsize / self.nbytes

    def to_bytes(self):
        h = json.dumps(dict(shape=self.shape, cfg=self.cfg)).encode()
        off = np.concatenate([[0], np.cumsum([len(b) for b in self.blobs])]).astype("<u8")
        return MAGIC + np.uint32(len(h)).tobytes() + h + np.uint64(len(self.blobs)).tobytes() + off.tobytes() + b"".join(self.blobs)

    @classmethod
    def from_bytes(cls, buf):
        buf = bytes(buf); assert buf[:4] == MAGIC, "not a blockwave byte string"
        nh = int(np.frombuffer(buf, "<u4", 1, 4)[0]); h = json.loads(buf[8:8 + nh]); p = 8 + nh
        n = int(np.frombuffer(buf, "<u8", 1, p)[0]); off = np.frombuffer(buf, "<u8", n + 1, p + 8); p += 8 + 8 * (n + 1)
        return cls(h["shape"], h["cfg"], [buf[p + int(a):p + int(b)] for a, b in zip(off[:-1], off[1:])])


def compress(source, camera, bound=1.0, denoise=True, units="DN", config="balanced", level=None, sigma=None, gpu=0, pool_gb=None,
             codec="wavelet", clevel=None, shuffle=None, predictor=None, threads=8):
    """a (Z, Y, X) volume -> Compressed (in memory), every voxel within `bound` (noise units) of the volume that was coded.

    denoise=True: source is raw DN, denoised as in write_store() (camera model, noisy-pixel step, denoiser, slab by slab
    with the halo), then coded. denoise=False: source is coded as it is, given in units "DN" (raw or already denoised
    DN, converted with the camera's transform and offset map) or "T" (e.g. denoise(..., units="T"): exact).
    Any size of y and x (padded to whole chunks); the volume and its coded form are held in memory.

    codec: "wavelet" (the GPU wavelet coder: the highest ratio) or, faster on the CPU at a lower ratio, "lz4", "lz4hc" or
    "zstd": rint(T / 2 bound) codes, a predictor, Blosc (blockwave.bytecoder; clevel, shuffle "none" / "byte" / "bit",
    predictor "none" / "dx" / "lorenzo", defaults in bytecoder.DEFAULTS; threads: CPU threads). Same bound guarantee."""
    import cupy as cp
    from . import denoiser as DN, store as S, wavelet_rc as WR
    if not denoise: assert units in ("DN", "T"), "units: DN or T"
    shape, read = _source(source); Z, Y, X = shape; C = SLAB; Yp, Xp = -(-Y // C) * C, -(-X // C) * C
    core = _Core((Y, X), camera, config, level, sigma or DN.SIGMA, gpu, pool_gb); H = core.halo
    blobs = [None] * (-(-Z // C) * (Yp // C) * (Xp // C)); k = 0
    if codec != "wavelet":
        from . import bytecoder as BC
        bc = BC.config(bound, codec, clevel, shuffle, predictor)
    for z0 in range(0, Z, C):
        n = min(C, Z - z0)
        if denoise:
            a0, a1 = max(0, z0 - H), min(Z, z0 + C + H); d = core.run(read(a0, a1), z0 - a0, n)
        with core.dev:
            if not denoise:
                x = cp.asarray(read(z0, z0 + n)); d = x.astype(cp.float32) if units == "T" else core.tr.forward(x, offset=core.off)
            if codec != "wavelet":
                bl = BC.encode_slab(S.pad_slab(d, Yp, Xp), bc, threads); blobs[k:k + len(bl)] = bl; k += len(bl); continue
            es = WR.encode_slab(S.pad_slab(d, Yp, Xp), float(bound))
        b, o = es["blobs"], es["boff"]; inv = np.argsort(es["perm"])
        for j in range(es["n"]): blobs[k + j] = bytes(b[o[inv[j]]:o[inv[j] + 1]])
        k += es["n"]
    cfg = S.codec_config(bound, core.tr.cfg()) if codec == "wavelet" else dict(bc, transform=core.tr.cfg())
    return Compressed(shape, cfg, blobs)


def decompress(c, units="DN", gpu=0, threads=8):
    """Compressed (or its bytes) -> (Z, Y, X) float32 numpy in units "T", "e" or "DN" (DN on the median offset, with the
    unbiased inverse). gpu=None decodes on the CPU, bit-identically. lz4 / zstd: Blosc on CPU threads, the rest on the GPU."""
    from . import store as S, wavelet_rc as WR
    c = c if isinstance(c, Compressed) else Compressed.from_bytes(c)
    Z, Y, X = c.shape; C = SLAB; ny, nx = -(-Y // C), -(-X // C); per = ny * nx; tr = S.Transform.from_cfg(c.cfg)
    out = np.empty(c.shape, np.float32)
    for k, z0 in enumerate(range(0, Z, C)):
        bl = c.blobs[k * per:(k + 1) * per]; n = min(C, Z - z0)
        if c.cfg.get("coder") == "blosc":
            from . import bytecoder as BC
            v = BC.decode_slab(bl, c.cfg, ny, nx, threads, gpu=gpu)
            if gpu is None: out[z0:z0 + n] = tr(np.ascontiguousarray(v[:n, :Y, :X]), units)
            else:
                import cupy as cp
                with cp.cuda.Device(gpu): out[z0:z0 + n] = tr(cp.ascontiguousarray(v[:n, :Y, :X]), units).get()
        elif gpu is None:
            v = np.empty((C, ny * C, nx * C), np.float32)
            for j, b in enumerate(bl): y, x = divmod(j, nx); v[:, y * C:(y + 1) * C, x * C:(x + 1) * C] = WR.decode_chunk_cpu(b, c.cfg)
            out[z0:z0 + n] = tr(np.ascontiguousarray(v[:n, :Y, :X]), units)
        else:
            import cupy as cp
            with cp.cuda.Device(gpu):
                v = cp.ascontiguousarray(S.from_chunks(WR.decode_blobs_gpu(bl, c.cfg), ny, nx)[:n, :Y, :X]); out[z0:z0 + n] = tr(v, units).get()
    return out


def save(path, source, camera, **kw):
    """compress(source, camera, **kw) to a file (the byte string of Compressed.to_bytes); returns the Compressed"""
    c = compress(source, camera, **kw)
    with open(path, "wb") as f: f.write(c.to_bytes())
    return c


def load(path, units="DN", gpu=0):
    """a file written by save() -> the decoded (Z, Y, X) float32 volume"""
    with open(path, "rb") as f: return decompress(f.read(), units=units, gpu=gpu)
