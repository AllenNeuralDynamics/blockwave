"""The zarr v3 store: 64^3 chunks inside shards, written as each slab is coded. The layout follows the zarr v3 spec, so
the metadata, shards and index are standard and only the inner chunk codec ("blockwave.wavelet", blockwave.wavelet and
blockwave.wavelet_rc) is ours. Each 64^3 chunk is coded independently, so any chunk can be read alone. Values decode to
float32 in T units (generalized Anscombe of electrons after the offset map; noise sd ~ 1), the denoised data; readers can
return electrons or DN instead (Transform: the unbiased inverse, from the codec's 'transform' settings).

Store: an OME-Zarr 0.5 group; level n (n = 0 .. levels) is the array <store>/<n>, each level a 2 x 2 x 2 mean (T units) of
the level below (of the denoised data itself by default, Writer(pyramid_from="input")), coded the same way.

Shards: shape (64, SY, SX) (default 64 x 1024 x 1024 = 256 chunks), inner chunks in C order, index at the end
(nchunks x (u64 offset, u64 nbytes)) + crc32c, as zarr's sharding_indexed codec with index_codecs [bytes, crc32c].
Keys: c/<z>/<y>/<x>. Edge chunks are padded (replicated) to 64^3; zarr ignores the padding.

Lapped chunks (wavelet coder, cfg["lap"] = m > 0; written by tools/survey.py --seams overlap): the array's chunk grid is
G = 64 - 2m, and chunk (i, j, k) holds a 64^3 block coded from the G^3 region plus m voxels on every side (replicated past the
array's edge). Every voxel of a block is within the bound, so any blend of overlapping blocks with weights summing to 1 is
too. read_slab and tools/neuroglancer_visualization.py blend: across each face, over the 2m voxels the two blocks share, the weights ramp linearly
from one block to the other (lap_weights), which removes the step at chunk faces. One chunk alone (decode_chunk_cpu, or
zarr-python through register_zarr_codec) gives the block's central G^3: within the bound too, but with steps at the faces.

Readers: read_slab (GPU decoder; units T / e / DN) and decode_chunk_cpu (numpy, bit-identical to the GPU) below; register_zarr_codec()
makes zarr-python able to read the store with the CPU decoder."""
import math, os, json, struct, threading, queue
import numpy as np, cupy as cp

C = 64                                              # chunk side
CODEC = WAVELET_CODEC = "blockwave.wavelet"; ATTR = "blockwave"


def lap_of(cfg): return int(cfg.get("lap", 0) or 0)


def grid(cfg):
    """the chunk grid's side: 64, or 64 - 2m for lapped chunks"""
    return C - 2 * lap_of(cfg)


def to_blocks(d, m):
    """lapped chunks: d (64, ny G + 2m, nx G + 2m) on the GPU, G = 64 - 2m -> (ny nx 64, 64, 64) blocks in C order over (y, x),
    block (iy, ix) = d[:, iy G : iy G + 64, ix G : ix G + 64]"""
    if m == 0: return to_chunks(d)
    G = C - 2 * m; Z, Y, X = d.shape; ny, nx = (Y - 2 * m) // G, (X - 2 * m) // G
    assert Z == C and Y == ny * G + 2 * m and X == nx * G + 2 * m, (d.shape, m)
    d = cp.ascontiguousarray(d); sz, sy, sx = d.strides
    v = cp.lib.stride_tricks.as_strided(d, (ny, nx, C, C, C), (G * sy, G * sx, sz, sy, sx))
    return cp.ascontiguousarray(v).reshape(ny * nx * C, C, C)


def pad_edges(d, lo, hi, xp=cp):
    """replicate-pad (z, y, x) by lo / hi voxels per axis (the parts of a lapped block past the array's edge)"""
    if not any(lo) and not any(hi): return d
    return xp.pad(d, tuple(zip(lo, hi)), mode="edge")


_LW = {}


def lap_weights(i, n, m):
    """blend weight of lapped block i of n along one axis, over its 64 local positions (local k = global i G - m + k): 1 in
    its core, a linear ramp over the 2m voxels shared with each neighbour (block i's and block i + 1's sum to 1)"""
    k = (min(i, 1), min(n - 1 - i, 1), m)
    if k not in _LW:
        G = C - 2 * m; w = np.ones(C, np.float32); r = (np.arange(2 * m, dtype=np.float32) + 0.5) / (2 * m)
        if k[0]: w[:2 * m] = r
        if k[1]: w[G:] = 1 - r
        _LW[k] = w
    return _LW[k]


def lap_chunk(get, idx, n, m, xp=np):
    """the blended G^3 chunk idx (cz, cy, cx) of a lapped array with n (nz, ny, nx) chunks: get(j) -> the decoded 64^3 block j"""
    G = C - 2 * m; out = xp.zeros((G, G, G), xp.float32); parts = []
    for a in range(3):
        opt = []
        for dj, (u0, u1) in ((-1, (0, m)), (0, (0, G)), (1, (G - m, G))):
            j = idx[a] + dj
            if 0 <= j < n[a]:
                k0 = (idx[a] - j) * G + u0 + m; opt.append((j, u0, u1, k0, lap_weights(j, n[a], m)[k0:k0 + u1 - u0]))
        parts.append(opt)
    for jz, z0, z1, kz, wz in parts[0]:
        for jy, y0, y1, ky, wy in parts[1]:
            for jx, x0, x1, kx, wx in parts[2]:
                b = get((jz, jy, jx)); w = xp.asarray(wz[:, None, None] * wy[None, :, None] * wx[None, None, :])
                out[z0:z1, y0:y1, x0:x1] += w * b[kz:kz + z1 - z0, ky:ky + y1 - y0, kx:kx + x1 - x0]
    return out


def _ola(b, G, xp):
    """overlap-add along axis 0 of b (n, 64, ...): block i's local k lands at i G + k -> ((n + 1) G, ...)"""
    n = b.shape[0]; out = xp.zeros((n + 1, G) + b.shape[2:], b.dtype)
    out[:n] += b[:, :G]; out[1:, :C - G] += b[:, G:]
    return out.reshape(((n + 1) * G,) + b.shape[2:])


def lap_layer(blocks, j0, nz, m, xp=cp):
    """blocks: decoded block layers j0, j0 + 1, ... (L, ny, nx, 64, 64, 64) of a lapped array with nz layers -> their blended
    sum, (L + 1) G x (ny + 1) G x (nx + 1) G voxels from global (j0 G - m, -m, -m) (complete where every block a voxel needs
    is in blocks)"""
    G = C - 2 * m; L, ny, nx = blocks.shape[:3]
    wz = xp.asarray(np.stack([lap_weights(j0 + j, nz, m) for j in range(L)]))
    wy = xp.asarray(np.stack([lap_weights(j, ny, m) for j in range(ny)])); wx = xp.asarray(np.stack([lap_weights(j, nx, m) for j in range(nx)]))
    b = blocks * wz[:, None, None, :, None, None] * wy[None, :, None, None, :, None] * wx[None, None, :, None, None, :]
    b = _ola(xp.moveaxis(b, (2, 5), (0, 1)), G, xp)                          # x: (X, L, ny, 64, 64)
    b = _ola(xp.moveaxis(b, (2, 4), (0, 1)), G, xp)                          # y: (Y, X, L, 64)
    b = _ola(xp.moveaxis(b, (2, 3), (0, 1)), G, xp)                          # z: (Z, Y, X)
    return b


def store_attrs(m):
    """the blockwave attributes of a zarr.json dict (stores written before the rename keep them under "bm4dlite")"""
    a = m.get("attributes", {}); return a.get(ATTR, a.get("bm4dlite", {}))

# ---------------------------------------------------------------- crc32c (Castagnoli), for the shard index
_T = []
for i in range(256):
    c = i
    for _ in range(8): c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
    _T.append(c)


def crc32c(b):
    c = 0xFFFFFFFF
    for x in b: c = _T[(c ^ x) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


_K = cp.RawModule(code=r'''
extern "C" {
// block j: copy n_j = off[j+1] - off[j] bytes from src + off[j] to dst + j * stride + start[j]   (variable parts into fixed slots)
__global__ void scatter_var(const unsigned char* src, const long long* off, unsigned char* dst, long long stride, const long long* start) {
    int j = blockIdx.x; long long a = off[j], n = off[j + 1] - a; unsigned char* d = dst + (long long)j * stride + start[j];
    for (long long i = threadIdx.x; i < n; i += blockDim.x) d[i] = src[a + i];
}
// output slot i takes chunk perm[i]'s len[perm[i]] bytes from src + perm[i] * stride, at dst + dst_off[i] (blobs in shard order)
__global__ void place(const unsigned char* src, long long stride, const int* perm, const long long* len, const long long* dst_off, unsigned char* dst) {
    int i = blockIdx.x, j = perm[i]; long long n = len[j]; const unsigned char* s = src + (long long)j * stride; unsigned char* d = dst + dst_off[i];
    for (long long k = threadIdx.x; k < n; k += blockDim.x) d[k] = s[k];
}
// output i: len[i] bytes from src + slot[i] * stride to dst + dst_off[i]
__global__ void place2(const unsigned char* src, long long stride, const int* slot, const long long* len, const long long* dst_off, unsigned char* dst) {
    int i = blockIdx.x; long long n = len[i]; const unsigned char* s = src + (long long)slot[i] * stride; unsigned char* d = dst + dst_off[i];
    for (long long k = threadIdx.x; k < n; k += blockDim.x) d[k] = s[k];
}
// the inverse: from fixed slots into one dense array
__global__ void gather_var(const unsigned char* src, long long stride, const long long* start, const long long* off, unsigned char* dst) {
    int j = blockIdx.x; long long a = off[j], n = off[j + 1] - a; const unsigned char* s = src + (long long)j * stride + start[j];
    for (long long i = threadIdx.x; i < n; i += blockDim.x) dst[a + i] = s[i];
}
}''')
_popc = cp.ElementwiseKernel("uint8 b", "int32 c", "c = __popc((unsigned)b);", "popc8")


def _rows_off(cnt):
    return cp.concatenate([cp.zeros(1, cp.int64), cp.cumsum(cnt, dtype=cp.int64)])


def to_chunks(d):
    """(64, Y, X) slab, Y and X multiples of 64 -> (n * 64, 64, 64) chunks stacked in z, C order over (y, x)"""
    Z, Y, X = d.shape; ny, nx = Y // C, X // C
    return cp.ascontiguousarray(d.reshape(C, ny, C, nx, C).transpose(1, 3, 0, 2, 4)).reshape(ny * nx * C, C, C)


def from_chunks(v, ny, nx):
    return cp.ascontiguousarray(v.reshape(ny, nx, C, C, C).transpose(2, 0, 3, 1, 4)).reshape(C, ny * C, nx * C)


def pad_slab(d, Yp, Xp):
    """replicate-pad a (z, Y, X) slab to (64, Yp, Xp)"""
    z, Y, X = d.shape
    if (z, Y, X) == (C, Yp, Xp): return cp.ascontiguousarray(d)
    return cp.pad(d, ((0, C - z), (0, Yp - Y), (0, Xp - X)), mode="edge")


def shard_order(Yp, Xp, shard):
    """chunk ids (y * nx + x) in shard-major order (shard row, shard column, then C order inside), and per shard
    (by, bx, first slot, end slot, local index of each of its chunks)"""
    ny, nx = Yp // C, Xp // C; sy, sx = shard[1] // C, shard[2] // C; perm, sh = [], []
    for by in range(-(-ny // sy)):
        for bx in range(-(-nx // sx)):
            p0 = len(perm); loc = []
            for iy in range(sy):
                for ix in range(sx):
                    y, x = by * sy + iy, bx * sx + ix
                    if y < ny and x < nx: perm.append(y * nx + x); loc.append(iy * sx + ix)
            sh.append((by, bx, p0, len(perm), np.array(loc, np.int64)))
    return np.array(perm, np.int32), sh


def chunk_blobs(es):
    """encode_slab result -> list of chunk blobs (bytes), chunk order (for checks; the writer uses the array directly)"""
    inv = np.empty(es["n"], np.int64); inv[es["perm"]] = np.arange(es["n"]); b, o = es["blobs"], es["boff"]
    return [b[o[i]:o[i + 1]].tobytes() for i in inv]


# ---------------------------------------------------------------- decoders
def decode_blobs_gpu(blobs, cfg):
    """chunk blobs -> (n * 64, 64, 64) float32 on the GPU (stacked chunks), bit-identical to the encoder's reconstruction"""
    _wv(cfg); from . import wavelet_rc as WR
    return WR.decode_blobs_gpu(blobs, cfg)


def decode_chunk_cpu(blob, cfg):
    """one chunk blob -> (64, 64, 64) float32 numpy, the same arithmetic as the GPU (bit-identical)"""
    _wv(cfg); from . import wavelet_rc as WR
    return WR.decode_chunk_cpu(blob, cfg)


# ---------------------------------------------------------------- units: T (stored) -> electrons or DN
_VST = "float e = ((float)x - OFF) * gain; t = e >= 0.f ? 2.f * sqrtf(e + c) : 2.f * root + e / root;"
_vst = cp.ElementwiseKernel("T x, float32 off, float32 gain, float32 c, float32 root", "float32 t", _VST.replace("OFF", "off"), "bw_vst") if cp else None
_vstmap = cp.ElementwiseKernel("T x, raw float32 off, int64 yx, float32 gain, float32 c, float32 root", "float32 t",
                               _VST.replace("OFF", "off[i % yx]"), "bw_vstmap") if cp else None


class Transform:
    """the stream's transform T = 2 sqrt(e + rn^2 + 3/8) (straight below e = 0), e = (DN - offset map) * gain, and the
    unbiased inverse for denoised data (a table of E[T] against e, Gauss-Hermite; as compare_pipelines.Model).
    DN out = level + e / gain, on the sensor's median offset (the offset map's pattern stays removed)."""

    def __init__(self, gain, offset, read_noise):
        self.gain, self.level, self.rn = float(gain), float(offset), float(read_noise); c = self.rn ** 2 + 0.375
        g, w = np.polynomial.hermite_e.hermegauss(33); w = w / w.sum()
        self.grid = np.concatenate((np.linspace(-1e6, -200.5, 200), np.linspace(-200, 200, 801), np.geomspace(200.5, 1e7, 4000)))
        sd = np.sqrt(np.maximum(self.grid, 0) + self.rn ** 2); ee = self.grid[:, None] + sd[:, None] * g
        t = np.where(ee >= 0, 2 * np.sqrt(np.maximum(ee, 0) + c), 2 * np.sqrt(c) + ee / np.sqrt(c))
        self.mean_t = (t * w).sum(1)

    @classmethod
    def from_cfg(cls, cfg): t = cfg["transform"]; return cls(t["gain"], t["offset"], t["read_noise"])

    def cfg(self): return dict(gain=self.gain, offset=self.level, read_noise=self.rn)      # Writer(transform=...)

    def forward(self, x, offset=None):
        """raw counts (DN; numpy or cupy, any shape) -> float32 T units. offset: a per-pixel map (DN) broadcast over the
        last two axes, in place of the single offset (its fixed pattern is then removed)."""
        xp = cp.get_array_module(x); c = self.rn ** 2 + 0.375; r = math.sqrt(c)
        if xp is not np:                                         # one fused kernel (the unfused form took ~10x as long)
            x = cp.asarray(x); f32 = np.float32
            if offset is None: return _vst(x, f32(self.level), f32(self.gain), f32(c), f32(r))
            off = cp.ascontiguousarray(cp.asarray(offset, cp.float32)); assert off.shape == x.shape[-2:], "offset map != frame"
            return _vstmap(x, off, np.int64(off.size), f32(self.gain), f32(c), f32(r))
        e = (xp.asarray(x, xp.float32) - (self.level if offset is None else xp.asarray(offset, xp.float32))) * self.gain
        return xp.where(e >= 0, 2 * xp.sqrt(xp.maximum(e, 0) + c), 2 * r + e / r).astype(xp.float32)

    def __call__(self, x, units="T"):
        if units == "T": return x
        xp = cp.get_array_module(x); e = xp.interp(x, xp.asarray(self.mean_t, xp.float64), xp.asarray(self.grid, xp.float64))
        if units == "e": return e.astype(xp.float32)
        if units == "DN": return (self.level + e / self.gain).astype(xp.float32)
        raise ValueError(units)


# ---------------------------------------------------------------- the store: an OME-Zarr 0.5 group, level n at <path>/<n>
class _Level:
    """one array of the pyramid: encode(cz, d) codes chunk layer cz; files are written on host threads"""

    def __init__(self, path, shape, cfg, shard, attrs, create, threads, q, err, lock, stats):
        self.path, self.shape, self.cfg = path, tuple(shape), cfg; self.G = G = grid(cfg); self.m = lap_of(cfg)
        Z, Y, X = shape; self.Yp, self.Xp = -(-Y // G) * G, -(-X // G) * G
        self.shard = (G, min(shard[1], self.Yp), min(shard[2], self.Xp)); assert self.shard[1] % G == 0 and self.shard[2] % G == 0
        self.nin = (self.shard[1] // G) * (self.shard[2] // G)
        if not self.m: self.perm, self.shards = shard_order(self.Yp, self.Xp, self.shard)
        self.q, self.lock, self.stats = q, lock, stats
        if create: write_array_metadata(path, shape, cfg, self.shard, attrs)

    def encode(self, cz, d):
        from . import wavelet_rc as WR
        es = WR.encode_slab(pad_slab(d, self.Yp, self.Xp), self.cfg["e"], order=self.perm, qscale=self.cfg.get("qscale"))
        self.q.put((self, cz, es)); return es

    def write(self, cz, es):
        hb, bo = es["blobs"], es["boff"]
        for by, bx, p0, p1, loc in self.shards:
            idx = np.full((self.nin, 2), 2 ** 64 - 1, np.uint64)
            idx[loc, 0] = (bo[p0:p1] - bo[p0]).astype(np.uint64); idx[loc, 1] = (bo[p0 + 1:p1 + 1] - bo[p0:p1]).astype(np.uint64)
            ib = idx.tobytes(); p = os.path.join(self.path, "c", str(cz), str(by), str(bx)); os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f: f.write(memoryview(hb)[bo[p0]:bo[p1]]); f.write(ib); f.write(struct.pack("<I", crc32c(ib)))
            with self.lock: self.stats["bytes"] += int(bo[p1] - bo[p0]) + len(ib) + 4; self.stats["const"] += es["n_const"]; self.stats["chunks"] += es["n"]


def _down2(x):
    """2 x 2 x 2 mean of a (2m, 2a, 2b) array (in T units, of the stored reconstruction)"""
    z, y, w = x.shape; return x.reshape(z // 2, 2, y // 2, 2, w // 2, 2).mean((1, 3, 5))


def _fit(x, Y, X):
    """crop or replicate-pad the last two axes to (Y, X)"""
    x = x[:, :Y, :X]; py, px = Y - x.shape[1], X - x.shape[2]
    return x if py == 0 and px == 0 else cp.pad(x, ((0, 0), (0, py), (0, px)), mode="edge")


class Writer:
    """encode(z0, d): d = the denoised (z <= 64, Y, X) planes from plane z0 (a multiple of 64), float32 T units, on the GPU.
    Level 0 is coded on the caller's stream; levels 1..levels are 2 x 2 x 2 means of the level below's reconstruction,
    coded once both halves of a chunk layer have arrived (so one process must get each run of 2^levels slabs).
    level_bound: level n is coded at bound e * level_bound^n (1 = the same bound at every level).
    pyramid_from: "input" (default) = level n + 1 is the 2 x 2 x 2 mean of the data given to encode (the exact means of the
    denoised data), so each stored level is within its own bound of the exact 2^n mean and does not re-code the level
    below's coding error; "recon" = of level n's stored (coded) data.
    virtual: levels 1 .. virtual are not stored: read_slab computes them on read as the exact 2 x 2 x 2 mean of the level
    below's decoded data (no seams; within the full-resolution bound of the denoised data's mean); the levels above are
    coded from those exact means. Their zarr.json carries attributes.blockwave.virtual (other zarr readers see no chunks).
    close() codes partial layers at the end of the stack and waits for the files.
    batch: a pyramid layer that fills is coded in the same call as the next full-resolution slab (the range
    coder's time is set by its longest stream, so a small layer alone costs nearly as much as a full slab)."""

    def __init__(self, path, shape, e, shard=(64, 1024, 1024), attrs=None, create=True, threads=2, levels=0, transform=None,
                 level_bound=1.0, batch=True, virtual=0, pyramid_from="input", lap=0, qscale=None):
        self.path, self.levels = path, levels; self.q = queue.Queue(maxsize=8 * (levels + 1)); self.err = []
        self.lock = threading.Lock(); self.plock = threading.Lock(); self.stats = dict(bytes=0, const=0, chunks=0)
        cfg = codec_config(e, transform)                                                  # CDF 9/7 wavelet + range coder (codec blockwave.wavelet)
        if qscale: cfg["qscale"] = dict(from_level=int(qscale["from_level"]), factor=float(qscale["factor"]))
        if lap: cfg["lap"] = int(lap)                                                     # lapped chunks: written by tools/survey.py (TiledStore) only
        self.cfg = cfg; shapes = [tuple(-(-s // 2 ** n) for s in shape) for n in range(levels + 1)]
        if create:
            os.makedirs(path, exist_ok=True)
            ome = {"version": "0.5", "multiscales": [{"name": os.path.basename(path), "axes": [{"name": a, "type": "space"} for a in "zyx"],
                   "datasets": [{"path": str(n), "coordinateTransformations": [{"type": "scale", "scale": [2.0 ** n] * 3}]} for n in range(levels + 1)],
                   "type": "mean (2 x 2 x 2, in T units)"}]}
            json.dump({"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome, ATTR: attrs or {}}}, open(os.path.join(path, "zarr.json"), "w"), indent=1)
        assert 0 <= virtual <= levels and pyramid_from in ("recon", "input"); self.virtual = virtual; self.pin = pyramid_from == "input"
        self.L = [_Level(os.path.join(path, str(n)), shapes[n], dict(cfg, e=float(e) * level_bound ** n), shard,
                         dict(attrs or {}, level=n, pyramid_from=pyramid_from if n else None, level_bound=float(e) * level_bound ** n, **({"virtual": {"kind": "mean2", "source": str(n - 1)}} if 1 <= n <= virtual else {})),
                         create, threads, self.q, self.err, self.lock, self.stats)
                  for n in range(levels + 1)]
        self.Yp, self.Xp = self.L[0].Yp, self.L[0].Xp; self.pend = {}                      # (level, layer) -> [buffer, filled halves]
        self.batch = batch; self.ready = []                                                # full pyramid layers wait for the next call
        self.th = [threading.Thread(target=self._loop, daemon=True) for _ in range(threads)]
        for t in self.th: t.start()

    @property
    def bytes(self): return self.stats["bytes"]

    def encode(self, z0, d):
        assert not lap_of(self.cfg), "lapped chunks are written by tools/survey.py (TiledStore), not Writer"
        assert z0 % C == 0
        if self.batch: return self._batch([(0, z0 // C, pad_slab(d, self.Yp, self.Xp))])[0]
        es = self.L[0].encode(z0 // C, d)
        if self.levels: self._up(1, z0 // C, pad_slab(d, self.Yp, self.Xp) if self.pin else from_chunks(es["recon"], self.L[0].Yp // C, self.L[0].Xp // C))
        return es

    def _batch(self, items):
        """items: [(level, layer, padded slab)]; codes them with every pyramid layer that is ready, in one call"""
        from . import wavelet_rc as WR
        with self.plock: items = items + self.ready; self.ready = []
        res = WR.encode_groups([(to_chunks(x), self.L[n].cfg["e"], self.L[n].perm) for n, cz, x in items], self.cfg.get("qscale"))
        for (n, cz, x), es in zip(items, res):
            self.q.put((self.L[n], cz, es))
            if n < self.levels: self._up(n + 1, cz, x if self.pin else from_chunks(es["recon"], self.L[n].Yp // C, self.L[n].Xp // C))
        return res

    write = encode

    def _up(self, n, cz_below, rec):
        """rec: the reconstruction of layer cz_below of level n - 1 (64, Yp, Xp): its 2 x mean is half of layer cz_below // 2 of level n"""
        Ln = self.L[n]; h = _fit(_down2(rec), Ln.Yp, Ln.Xp); k = (n, cz_below // 2); full = None
        with self.plock:
            if k not in self.pend: self.pend[k] = [cp.empty((C, Ln.Yp, Ln.Xp), cp.float32), set()]
            buf, got = self.pend[k]; s = cz_below % 2; buf[s * 32:(s + 1) * 32] = h; got.add(s)
            cp.cuda.get_current_stream().synchronize()
            if len(got) == 2: full = self.pend.pop(k)[0]
        if full is not None: self._code(n, k[1], full)

    def _code(self, n, cz, buf):
        if n <= self.virtual:                                                             # computed on read: not stored
            if n < self.levels: self._up(n + 1, cz, buf)
            return
        if self.batch:
            with self.plock: self.ready.append((n, cz, buf))
            return
        es = self.L[n].encode(cz, buf)
        if n < self.levels: self._up(n + 1, cz, buf if self.pin else from_chunks(es["recon"], self.L[n].Yp // C, self.L[n].Xp // C))

    def close(self):
        for n in range(1, self.levels + 1):                                               # partial layers at the end of the stack
            for k in sorted(k for k in list(self.pend) if k[0] == n):
                buf, got = self.pend.pop(k)
                if got == {0}: buf[32:] = buf[31:32]
                elif got == {1}: buf[:32] = buf[32:33]
                self._code(n, k[1], buf)
            while self.batch and self.ready: self._batch([])                               # (may fill layers of the next level)
        for _ in self.th: self.q.put(None)
        for t in self.th: t.join()
        if self.err: raise RuntimeError(self.err)

    def _loop(self):
        while True:
            it = self.q.get()
            if it is None: return
            try: it[0].write(it[1], it[2])
            except Exception as ex: self.err.append(repr(ex))


def _wv(cfg):
    """wavelet, checked against a store's settings (its levels and quantizer are set by WAVELET_LEVELS / WAVELET_Q)"""
    from . import wavelet as W
    assert cfg["levels"] == W.LEV and abs(cfg["q"] - W.QF) < 1e-12 and cfg["order"] == W.ORDER, \
        f"store needs WAVELET_LEVELS={cfg['levels']} WAVELET_Q={cfg['q']} WAVELET_ORDER={cfg['order']}"
    return W


def _codec_name(cfg): return CODEC


def codec_config(e, transform=None):
    """the chunk codec's configuration for bound e (noise units), as a store records it and the decoders read it back"""
    from . import wavelet as W, wavelet_rc as WR
    return dict(e=float(e), coder="wavelet", levels=W.LEV, q=W.QF, order=W.ORDER, entropy="rc", version=1, transform=transform, **WR.cfg_rc())


def write_array_metadata(path, shape, cfg, shard, attrs=None):
    os.makedirs(path, exist_ok=True)
    meta = {"zarr_format": 3, "node_type": "array", "shape": list(shape), "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(shard)}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}, "fill_value": 0.0,
            "codecs": [{"name": "sharding_indexed", "configuration": {"chunk_shape": [grid(cfg)] * 3,
                        "codecs": [{"name": _codec_name(cfg), "configuration": cfg}],
                        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}], "index_location": "end"}}],
            "dimension_names": ["z", "y", "x"], "attributes": {ATTR: attrs or {}}}
    json.dump(meta, open(os.path.join(path, "zarr.json"), "w"), indent=1)


def open_meta(path):
    """path: an array (<store>/<level>)"""
    m = json.load(open(os.path.join(path, "zarr.json"))); sc = m["codecs"][0]["configuration"]
    return m, tuple(m["chunk_grid"]["configuration"]["chunk_shape"]), sc["codecs"][0]["configuration"]


def read_shard_blobs(path, key, nin):
    b = open(os.path.join(path, "c", *map(str, key)), "rb").read()
    ib = b[-(16 * nin + 4):-4]; assert struct.unpack("<I", b[-4:])[0] == crc32c(ib), "shard index crc32c"
    idx = np.frombuffer(ib, np.uint64).reshape(nin, 2)
    return [None if o == 2 ** 64 - 1 else b[int(o):int(o) + int(n)] for o, n in idx]


def read_slab(path, cz, gpu=True, units="T"):
    """path: an array (<store>/<level>). Decodes chunk layer cz -> (64, Yp, Xp) float32 (cupy if gpu else numpy), padded,
    in T units (stored), electrons ("e") or DN ("DN"). A virtual level (Writer(virtual=...)) is computed from the level below."""
    m, shard, cfg = open_meta(path); Z, Y, X = m["shape"]; Yp, Xp = -(-Y // C) * C, -(-X // C) * C
    if lap_of(cfg): return _read_lapped(path, m, shard, cfg, cz, gpu, units)
    vi = store_attrs(m).get("virtual")
    if vi:                                                                                # 2 x 2 x 2 mean of layers 2 cz, 2 cz + 1 below
        src = os.path.join(os.path.dirname(path), vi["source"]); Zs = open_meta(src)[0]["shape"][0]; xp = cp if gpu else np
        h = [_down2(read_slab(src, 2 * cz + s, gpu)) if (2 * cz + s) * C < Zs else None for s in (0, 1)]
        if h[1] is None: h[1] = xp.repeat(h[0][-1:], C // 2, 0)                          # as Writer.close() pads a half layer
        out = xp.concatenate(h, 0)[:, :Yp, :Xp]; py, px = Yp - out.shape[1], Xp - out.shape[2]
        if py or px: out = xp.pad(out, ((0, 0), (0, py), (0, px)), mode="edge")
        return out if units == "T" else Transform.from_cfg(cfg)(out, units)
    ny, nx = Yp // C, Xp // C; sy, sx = shard[1] // C, shard[2] // C; blobs = [None] * (ny * nx)
    for by in range(-(-ny // sy)):
        for bx in range(-(-nx // sx)):
            bl = read_shard_blobs(path, (cz, by, bx), sy * sx)
            for iy in range(sy):
                for ix in range(sx):
                    y, x = by * sy + iy, bx * sx + ix
                    if y < ny and x < nx: blobs[y * nx + x] = bl[iy * sx + ix]
    if gpu: out = from_chunks(decode_blobs_gpu(blobs, cfg), ny, nx)
    else:
        out = np.empty((C, Yp, Xp), np.float32)
        for j, b in enumerate(blobs): y, x = divmod(j, nx); out[:, y * C:(y + 1) * C, x * C:(x + 1) * C] = decode_chunk_cpu(b, cfg)
    return out if units == "T" else Transform.from_cfg(cfg)(out, units)


def _layer_blobs(path, shard, cz, ny, nx, G):
    sy, sx = shard[1] // G, shard[2] // G; blobs = [None] * (ny * nx)
    for by in range(-(-ny // sy)):
        for bx in range(-(-nx // sx)):
            bl = read_shard_blobs(path, (cz, by, bx), sy * sx)
            for iy in range(sy):
                for ix in range(sx):
                    y, x = by * sy + iy, bx * sx + ix
                    if y < ny and x < nx: blobs[y * nx + x] = bl[iy * sx + ix]
    return blobs


def _read_lapped(path, m, shard, cfg, cz, gpu, units):
    """chunk layer cz of a lapped array, blended -> (G, ny G, nx G), padded (decodes layers cz - 1 .. cz + 1 whole: for tests
    and small stores; tools/neuroglancer_visualization.py reads chunk by chunk)"""
    Z, Y, X = m["shape"]; mm = lap_of(cfg); G = C - 2 * mm; nz, ny, nx = -(-Z // G), -(-Y // G), -(-X // G)
    j0, j1 = max(0, cz - 1), min(nz, cz + 2); xp = cp if gpu else np; lay = []
    for j in range(j0, j1):
        bl = _layer_blobs(path, shard, j, ny, nx, G)
        if gpu: lay.append(decode_blobs_gpu(bl, cfg).reshape(ny, nx, C, C, C))
        else: lay.append(np.stack([decode_chunk_cpu(b, cfg) for b in bl]).reshape(ny, nx, C, C, C))
    out = lap_layer(xp.stack(lay), j0, nz, mm, xp)
    z0 = cz * G - (j0 * G - mm); out = xp.ascontiguousarray(out[z0:z0 + G, mm:mm + ny * G, mm:mm + nx * G])
    return out if units == "T" else Transform.from_cfg(cfg)(out, units)


# ---------------------------------------------------------------- zarr-python (v3) codec: read-only, CPU decoder
UNITS = ["T"]


def register_zarr_codec(units="T"):
    """lets zarr-python >= 3 read the store: blockwave.store.register_zarr_codec("e"); zarr.open_group(path)["0"][...].
    units: "T" (stored), "e" (electrons) or "DN". Writing through zarr-python is not supported (the stream writes the store)."""
    from dataclasses import dataclass
    from zarr.abc.codec import ArrayBytesCodec
    from zarr.registry import register_codec
    UNITS[0] = units

    @dataclass(frozen=True)
    class BlockwaveCodec(ArrayBytesCodec):
        is_fixed_size = False
        configuration: dict

        def __init__(self, **cfg): object.__setattr__(self, "configuration", dict(cfg))

        @classmethod
        def from_dict(cls, data): return cls(**(data.get("configuration") or {}))

        def to_dict(self): return {"name": _codec_name(self.configuration), "configuration": dict(self.configuration)}

        async def _decode_single(self, chunk_bytes, chunk_spec):
            x = decode_chunk_cpu(chunk_bytes.to_bytes(), self.configuration); mm = lap_of(self.configuration)
            if mm: x = x[mm:C - mm, mm:C - mm, mm:C - mm]                             # a lapped block's own chunk (not blended)
            if UNITS[0] != "T": x = _tr(self.configuration)(x, UNITS[0])
            return chunk_spec.prototype.nd_buffer.from_ndarray_like(x.reshape(chunk_spec.shape))

        async def _encode_single(self, chunk_array, chunk_spec):
            raise NotImplementedError("blockwave stores are written by blockwave.pipeline / blockwave-compress, not through zarr-python")

        def compute_encoded_size(self, input_byte_length, _chunk_spec): raise NotImplementedError

    register_codec(CODEC, BlockwaveCodec)
    return BlockwaveCodec


_TR = {}
def _tr(cfg):
    k = json.dumps(cfg["transform"], sort_keys=True)
    if k not in _TR: _TR[k] = Transform.from_cfg(cfg)
    return _TR[k]
