"""The compression ratio of a whole stack at an error bound, measured without writing anything.

The stack is read a layer of chunks at a time (from a local file, or from a public s3:// or https:// OME-Zarr by anonymous
HTTP range reads), and each 64-plane slab is put through the same steps as blockwave.pipeline (camera model, noisy-pixel
step, denoiser, wavelet coder) in tiles of y and x, each with a margin of context pixels and planes for the denoiser. Only
the coded sizes are kept: a record of every slab goes to a JSON-lines file, and the run resumes from it if stopped.

    python tools/survey.py s3://bucket/path/image.ome.zarr --calibration camera_cal.npz --bound 1 --gpu 1 --record survey.jsonl
    python tools/survey.py stack.ome.zarr --gain 0.73 --offset 34 --read-noise 2.6 --z-range 0 512        # part of a local stack

The ratio is that of the full-resolution level as the store would hold it (raw bytes over coded chunks plus the shard
indexes; pyramid levels not included). The chunks come out as in one run over the whole frame, because the coder codes each
64^3 chunk on its own and the tiles are multiples of 64; only the denoiser sees the tile borders, through the margin.

Calibration maps are cut at --origin (the stack's (y, x) on the sensor, default 0, 0). --check-maps compares the offset map's
fixed pattern with the first planes' dim pixels, as a check that the maps belong to this camera and orientation. Planes
with no tissue still hold some stray light, so expect a weaker match than against a dark frame.

--chunk-map (default: next to the record, <record>_chunks.npy) keeps the coded bytes of every 64^3 chunk, a uint32 array of
(slab, chunk row, chunk column), filled as slabs finish; at the end <record>_ratio.npy holds each chunk's ratio (its raw bytes,
edge chunks counting only the voxels inside the stack, over its coded bytes) as float32, NaN where not surveyed, for viewing
as a 3D map, e.g. napari.view_image(np.load("survey_ratio.npy"), colormap="magma", scale=(64, 64, 64)). Shard indexes are in
neither map.

--store PATH also writes the coded data: a blockwave store in the format of blockwave.pipeline.write_store (read it with
blockwave.store.read_slab or zarr-python + register_zarr_codec), with shards of 64 x tile x tile, written a tile at a time
as each is coded, and --levels pyramid levels made from 2 x 2 x 2 means of the denoised data (as pipeline.write_store), each
coded at the same bound. A stopped run resumes from the last multiple of 2^levels slabs.

--seams: the coder codes each chunk on its own, so in tissue each chunk's error has its own smooth part, which can show as a
small step at chunk faces (always within the bound). fine-coarse quantizes the coarse wavelet levels with a finer step
(about two thirds of the step goes, ~8% lower ratio in tissue, on one tile 5 block); overlap writes lapped chunks: a 60-voxel
grid, each chunk coded as a 64^3 block with 2 voxels of margin, blended across faces on read (blockwave.store.read_slab,
tools/neuroglancer_visualization.py). The step goes and every voxel stays within the bound; ~1.2x the chunks (~24% lower ratio on a tissue block).
Slabs and tiles are then 60 planes and a multiple of 60 (default 960). Pyramid levels code a layer once the next is complete
and save their state in <store>/state at every multiple of 2^levels slabs, so a stopped run resumes from there.
"""
import argparse, json, os, struct, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

SLAB = 64


# ---------------------------------------------------------------------------------------------------------- remote zarr
def _https(url):
    url = url.rstrip("/")
    if url.startswith("s3://"):
        b, _, k = url[5:].partition("/"); return f"https://{b}.s3.amazonaws.com/{k}"
    return url


def _get(url, rng=None, tries=8):
    """bytes of url (a byte range "a-b" or "-n"), None if it doesn't exist; retries with backoff"""
    rq = urllib.request.Request(url, headers={"Range": f"bytes={rng}"} if rng else {})
    for k in range(tries):
        try:
            with urllib.request.urlopen(rq, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
            if k == tries - 1: raise
        except Exception:
            if k == tries - 1: raise
        time.sleep(min(60, 2 ** k))


class _Codecs:
    """decoder for a zarr v3 codec chain of transpose (identity), bytes, then zstd / gzip / blosc"""

    def __init__(self, codecs, dtype, shape):
        self.dtype, self.shape, self.steps = np.dtype(dtype), tuple(shape), []
        for c in codecs:
            n, cfg = c["name"], c.get("configuration", {})
            if n == "transpose":
                assert list(cfg["order"]) == list(range(len(shape))), f"transpose {cfg['order']} not supported"
            elif n == "bytes":
                self.dtype = self.dtype.newbyteorder("<" if cfg.get("endian", "little") == "little" else ">")
            elif n in ("zstd", "gzip", "blosc"):
                self.steps.append(n)
            elif n != "crc32c":
                raise NotImplementedError(f"zarr codec {n}")

    def __call__(self, b):
        for n in reversed(self.steps):
            if n == "zstd":
                import zstandard; b = zstandard.ZstdDecompressor().decompress(b, max_output_size=int(np.prod(self.shape)) * self.dtype.itemsize)
            elif n == "gzip":
                import gzip; b = gzip.decompress(b)
            else:
                from numcodecs import blosc; b = blosc.decompress(b)
        return np.frombuffer(b, self.dtype).reshape(self.shape)


class RemoteZarr:
    """a zarr v3 array (sharded or not), or an OME-Zarr image's full-resolution level, read over HTTP a layer of chunks
    at a time: read(z0, z1, y0, y1, x0, x1) of (z, y, x) at one timepoint and channel. Layers are fetched on a thread
    pool and kept until release(); prefetch() starts a layer early."""

    def __init__(self, url, channel=0, timepoint=0, threads=32):
        base = _https(url); m = json.loads(_get(base + "/zarr.json")); axes = []; self.scale = None
        if m.get("node_type") == "group":
            at = m.get("attributes", {}); ms = at.get("ome", at).get("multiscales")
            assert ms, f"{url}: a group without OME multiscales"
            axes = [a["name"] if isinstance(a, dict) else a for a in ms[0].get("axes", [])]
            for t in ms[0]["datasets"][0].get("coordinateTransformations", []):
                if t.get("type") == "scale": self.scale = tuple(float(v) for v in t["scale"][-3:])   # voxel size (z, y, x)
            base = f"{base}/{ms[0]['datasets'][0]['path']}"; m = json.loads(_get(base + "/zarr.json"))
        assert m.get("zarr_format") == 3, f"{url}: only zarr v3 arrays are read remotely"
        self.base, self.url = base, url; full = m["shape"]; nd = len(full)
        if len(axes) != nd: axes = ["t", "c", "z", "y", "x"][5 - nd:]
        pick = {"t": timepoint, "c": channel}; self.lead = [pick.get(a, 0) for a in axes[:nd - 3]]
        self.shape = tuple(full[nd - 3:]); self.dtype = np.dtype(m["data_type"]); self.fill = m.get("fill_value") or 0
        ck = m.get("chunk_key_encoding", {"name": "default"}); sep = ck.get("configuration", {}).get("separator", "/" if ck["name"] == "default" else ".")
        self.key = (lambda idx: "c/" + "/".join(map(str, idx)) if ck["name"] == "default" else ".".join(map(str, idx)))
        if ck["name"] == "default" and sep != "/": self.key = lambda idx: "c" + sep + sep.join(map(str, idx))
        outer = m["chunk_grid"]["configuration"]["chunk_shape"]; c0 = m["codecs"][0]
        if c0["name"] == "sharding_indexed":
            cfg = c0["configuration"]; self.inner = cfg["chunk_shape"]; self.outer = outer
            self.dec = _Codecs(cfg["codecs"], self.dtype, self.inner)
            self.nin = [o // i for o, i in zip(outer, self.inner)]
            self.isize = int(np.prod(self.nin)) * 16 + (4 if any(c["name"] == "crc32c" for c in cfg.get("index_codecs", [])) else 0)
            self.ilast = cfg.get("index_location", "end") == "end"
        else:
            self.inner = self.outer = outer; self.nin = None; self.dec = _Codecs(m["codecs"], self.dtype, outer)
        self.depth = self.inner[nd - 3]; self.nd = nd
        self.ex = ThreadPoolExecutor(threads); self.iex = ThreadPoolExecutor(8); self.rowex = ThreadPoolExecutor(2); self.lock = threading.Lock()
        self.idx = {}; self.rows = {}; self.got = 0; self.missing = 0

    def _index(self, skey):
        with self.lock:
            f = self.idx.get(skey)
            if f is None: f = self.idx[skey] = self.iex.submit(self._fetch_index, skey)      # own pool: chunk jobs wait on it
        return f.result()

    def _fetch_index(self, skey):
        b = _get(f"{self.base}/{self.key(skey)}", f"-{self.isize}" if self.ilast else f"0-{self.isize - 1}")
        if b is None: return None
        with self.lock: self.got += len(b)
        return np.frombuffer(b[:int(np.prod(self.nin)) * 16], "<u8").reshape(-1, 2)

    def _chunk(self, cidx):
        """the decoded inner chunk at inner-chunk index cidx (all axes), or None where it was never written"""
        if self.nin is None:
            b = _get(f"{self.base}/{self.key(cidx)}")
        else:
            skey = tuple(c // n for c, n in zip(cidx, self.nin)); ix = self._index(skey)
            if ix is None: return None
            off, n = ix[np.ravel_multi_index(tuple(c % k for c, k in zip(cidx, self.nin)), self.nin)]
            if off == 2 ** 64 - 1: return None
            b = _get(f"{self.base}/{self.key(skey)}", f"{off}-{off + n - 1}")
        if b is None: return None
        with self.lock: self.got += len(b)
        return self.dec(b)

    def _row(self, r):
        Z, Y, X = self.shape; dz, dy, dx = self.inner[-3:]; z0 = r * dz; nz = min(dz, Z - z0)
        out = np.empty((nz, Y, X), self.dtype); lead = [l // c for l, c in zip(self.lead, self.inner)]
        within = tuple(l % c for l, c in zip(self.lead, self.inner))

        def put(iy, ix):
            c = self._chunk(tuple(lead) + (r, iy, ix)); y0, x0 = iy * dy, ix * dx; y1, x1 = min(Y, y0 + dy), min(X, x0 + dx)
            if c is None:
                out[:, y0:y1, x0:x1] = self.fill
                with self.lock: self.missing += 1
            else:
                out[:, y0:y1, x0:x1] = c[within][:nz, :y1 - y0, :x1 - x0]
        jobs = [self.ex.submit(put, iy, ix) for iy in range(-(-Y // dy)) for ix in range(-(-X // dx))]
        for j in jobs: j.result()
        return out

    def prefetch(self, z0, z1):
        for r in range(z0 // self.depth, -(-min(z1, self.shape[0]) // self.depth)):
            with self.lock:
                if r not in self.rows: self.rows[r] = self.rowex.submit(self._row, r)

    def release(self, z):
        """drop the layers that end at or before plane z"""
        with self.lock:
            for r in [r for r in self.rows if (r + 1) * self.depth <= z]: del self.rows[r]

    def read(self, z0, z1, y0=0, y1=None, x0=0, x1=None):
        y1 = self.shape[1] if y1 is None else y1; x1 = self.shape[2] if x1 is None else x1; self.prefetch(z0, z1)
        parts = []
        for r in range(z0 // self.depth, -(-z1 // self.depth)):
            a = self.rows[r].result(); lo = max(z0, r * self.depth) - r * self.depth; hi = min(z1, (r + 1) * self.depth) - r * self.depth
            parts.append(a[lo:hi, y0:y1, x0:x1])
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


class LocalStack:
    """a local stack through blockwave.stack_io, with the same interface"""

    def __init__(self, path, channel=0, timepoint=0):
        from blockwave.stack_io import open_volume
        self.v = open_volume(path, channel=channel, timepoint=timepoint); self.shape, self.dtype = self.v.shape, self.v.dtype
        self.url = str(path); self.got = 0; self.missing = 0

    def prefetch(self, z0, z1): pass

    def release(self, z): pass

    def read(self, z0, z1, y0=0, y1=None, x0=0, x1=None): return self.v.read(z0, z1, y0, y1, x0, x1)


def open_source(src, channel=0, timepoint=0, threads=32):
    s = str(src)
    if s.startswith(("s3://", "http://", "https://")): return RemoteZarr(s, channel, timepoint, threads)
    return LocalStack(s, channel, timepoint)


# ---------------------------------------------------------------------------------------------------------- the survey
def check_maps(raw, offset_map):
    """correlation of the offset map's pixel pattern with the dim pixels of raw planes (a high-pass of each), for the map
    as given and flipped: the map belongs to this camera and orientation if 'as given' is clearly the highest"""
    from scipy.ndimage import uniform_filter
    m = raw.astype(np.float32).mean(0); hp = lambda a: a - uniform_filter(a, 15)
    dim = m < np.percentile(m, 50); out = {}
    for name, o in (("as given", offset_map), ("flipped in y", offset_map[::-1]), ("flipped in x", offset_map[:, ::-1]), ("flipped in both", offset_map[::-1, ::-1])):
        a, b = hp(m)[dim], hp(o.astype(np.float32))[dim]; a = a - a.mean(); b = b - b.mean()
        out[name] = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    return out


def code_tile(d, lo, ty, tx, G, m, e, qscale=None):
    """code a tile of chunks (cupy, T units): d = its data from lo (z, y, x) voxels inside the G x ty x tx region with an
    m-voxel margin (the rest, past the stack's edge, is replicated) -> (encoder result, the padded G + 2m x ty + 2m x tx + 2m
    tile). m = 0: plain 64^3 chunks (G = 64)."""
    from blockwave import store as S, wavelet_rc as WR
    tgt = (G + 2 * m, ty + 2 * m, tx + 2 * m); hi = [t - l - s for t, l, s in zip(tgt, lo, d.shape)]
    assert min(lo) >= 0 and min(hi) >= 0, (d.shape, lo, tgt)
    p = S.pad_edges(d, lo, hi)
    return WR.encode_groups([(S.to_blocks(p, m), float(e), None)], qscale)[0], p


class TiledStore:
    """a blockwave store written one shard at a time: put(0, cz, y0, x0, d, lo) codes a denoised tile of level 0 (T units, on
    the GPU, the shard at (y0, x0); with lapped chunks d carries the m-voxel margin, lo = how much of it is missing before)
    and writes its shard file; slab_done(cz, last) closes chunk layer cz of level 0. Levels 1 .. levels are the 2 x 2 x 2
    means of the denoised data (pyramid_from = input), gathered on the host a chunk layer at a time and coded tile by tile when
    the layer is complete. Lapped chunks (lap = m > 0) need the next layer's first m planes, so each level codes a layer when
    the next one is complete, keeps the last m planes of the layer it coded, and saves that state (state/ in the store) at
    every multiple of 2^levels slabs so a stopped run resumes from there (resume=k0)."""

    def __init__(self, path, shape, camera, bound, levels, tile, attrs=None, create=True, threads=4, lap=0, qscale=None, resume=0):
        from blockwave.pipeline import _writer
        G = 64 - 2 * lap
        w = _writer(path, shape, camera, bound, levels, create, (G, tile, tile), attrs, lap=lap, qscale=qscale); w.close()
        self.L, self.levels, self.path, self.m, self.G, self.qs = w.L, levels, path, lap, G, qscale
        self.buf = {}; self.mem = {}                                      # level n >= 1 -> [host layer, layer index, halves got]
        self.wait = {}; self.tail = {}                                    # lapped: level n -> (k, complete layer k) / last m planes of layer k - 1
        self.ex = ThreadPoolExecutor(threads); self.fut = []; self.bytes = [0] * (levels + 1); self.lock = threading.Lock()
        self.sdir = os.path.join(path, "state")
        if lap and levels and resume: self._load(resume)

    def _write(self, n, cz, by, bx, blob, idx):
        from blockwave.store import crc32c
        ib = idx.tobytes(); q = os.path.join(self.path, str(n), "c", str(cz), str(by), str(bx)); os.makedirs(os.path.dirname(q), exist_ok=True)
        with open(q, "wb") as f: f.write(blob); f.write(ib); f.write(struct.pack("<I", crc32c(ib)))
        with self.lock: self.bytes[n] += len(blob) + len(ib) + 4

    def put(self, n, cz, y0, x0, d, lo=(0, 0, 0)):
        """code tile d of level n at (y0, x0), a shard corner; returns the encoder's result"""
        Ln = self.L[n]; G, m = self.G, self.m; sy, sx = Ln.shard[1], Ln.shard[2]; assert y0 % sy == 0 and x0 % sx == 0
        ty, tx = min(sy, Ln.Yp - y0), min(sx, Ln.Xp - x0)
        es, p = code_tile(d, lo, ty, tx, G, m, Ln.cfg["e"], self.qs)                   # chunk (C) order within the tile
        bo = es["boff"]; ny, nx = ty // G, tx // G; loc = (np.arange(ny)[:, None] * (sx // G) + np.arange(nx)[None, :]).ravel()
        idx = np.full(((sy // G) * (sx // G), 2), 2 ** 64 - 1, np.uint64)
        idx[loc, 0] = bo[:-1].astype(np.uint64); idx[loc, 1] = np.diff(bo).astype(np.uint64)
        self.fut.append(self.ex.submit(self._write, n, cz, y0 // sy, x0 // sx, bytes(memoryview(es["blobs"])[:int(bo[-1])]), idx))
        if n < self.levels: self._feed(n + 1, cz, y0, x0, p[m:m + G, m:m + ty, m:m + tx])
        return es

    def _feed(self, n, cz_below, y0, x0, p):
        """the 2 x 2 x 2 mean of tile p (level n - 1, layer cz_below, at y0, x0; no margin) into level n's host layer"""
        from blockwave.store import _down2
        Ln = self.L[n]; k = cz_below // 2; G = self.G
        if n not in self.buf or self.buf[n][1] != k:
            assert n not in self.buf or not self.buf[n][2], f"level {n}: layer {self.buf[n][1]} left unfinished"
            key = (n, k % 2 if self.m else 0)                                              # lapped: a layer waits while the next fills
            if key not in self.mem: self.mem[key] = np.zeros((G, Ln.Yp, Ln.Xp), np.float32)   # reused: a fresh 10 GB array is
            self.buf[n] = [self.mem[key], k, set()]                                        # page-faulted in again (Windows: ~1 min)
        h = _down2(p).get(); hz = cz_below % 2 * (G // 2)
        dst = self.buf[n][0][hz:hz + G // 2, y0 // 2:y0 // 2 + h.shape[1], x0 // 2:x0 // 2 + h.shape[2]]
        dst[...] = h[:, :dst.shape[1], :dst.shape[2]]

    def slab_done(self, cz, last=False):
        """chunk layer cz of level 0 is complete (last: and it is the stack's last)"""
        self._done(1, cz, last)
        self.fut = [f for f in self.fut if not f.done() or f.result()]
        if self.m and self.levels and not last and (cz + 1) % 2 ** self.levels == 0: self._save(cz + 1)

    def _done(self, n, cz_below, last):
        if n > self.levels: return
        b = self.buf[n]; b[2].add(cz_below % 2)
        if len(b[2]) < 2 and not last: return
        layer, k = b[0], b[1]; Lb = self.L[n - 1]; fy, fx = Lb.Yp // 2, Lb.Xp // 2; G = self.G   # filled extent
        if b[2] == {0}: layer[G // 2:] = layer[G // 2 - 1:G // 2]                         # a half layer at the end: as Writer.close()
        if fy < layer.shape[1]: layer[:, fy:] = layer[:, fy - 1:fy]
        if fx < layer.shape[2]: layer[:, :, fx:] = layer[:, :, fx - 1:fx]
        del self.buf[n]
        if not self.m:
            self._code_layer(n, k, layer, None, None); self._done(n + 1, k, last); return
        if n in self.wait:                                                                 # the layer before can be coded now
            kw, lw = self.wait.pop(n)
            self._code_layer(n, kw, lw, self.tail.get(n), layer[:self.m]); self.tail[n] = lw[-self.m:].copy()
            self._done(n + 1, kw, False)
        if last: self._code_layer(n, k, layer, self.tail.get(n), None); self._done(n + 1, k, True)
        else: self.wait[n] = (k, layer)

    def _code_layer(self, n, k, layer, tail, head):
        """code host layer k of level n tile by tile; lapped: with tail (the layer before's last m planes) and head (the
        next layer's first m planes) as its z margins, replicated where there is none"""
        import cupy as cp
        Ln = self.L[n]; m = self.m; sy, sx = Ln.shard[1], Ln.shard[2]
        if m:
            zs = [tail if tail is not None else np.repeat(layer[:1], m, 0), layer, head if head is not None else np.repeat(layer[-1:], m, 0)]
        for y0 in range(0, Ln.Yp, sy):
            for x0 in range(0, Ln.Xp, sx):
                if not m:
                    self.put(n, k, y0, x0, cp.asarray(layer[:, y0:y0 + sy, x0:x0 + sx])); continue
                ya, yb, xa, xb = max(0, y0 - m), min(Ln.Yp, y0 + sy + m), max(0, x0 - m), min(Ln.Xp, x0 + sx + m)
                t = cp.asarray(np.concatenate([z[:, ya:yb, xa:xb] for z in zs]))
                self.put(n, k, y0, x0, t, (0, m - (y0 - ya), m - (x0 - xa)))

    def _save(self, k0):
        """the lapped pyramid's state after level-0 slab k0 - 1 (a multiple of 2^levels): every level has a complete layer
        waiting and the last m planes of the layer before"""
        for f in self.fut: f.result()
        os.makedirs(self.sdir, exist_ok=True); meta = dict(k0=k0, wait={}, tail=[])
        for n in range(1, self.levels + 1):
            if n in self.wait: meta["wait"][str(n)] = self.wait[n][0]; np.save(os.path.join(self.sdir, f"wait{n}.npy"), self.wait[n][1])
            if n in self.tail: meta["tail"].append(n); np.save(os.path.join(self.sdir, f"tail{n}.npy"), self.tail[n])
        tmp = os.path.join(self.sdir, "state.json.tmp"); json.dump(meta, open(tmp, "w")); os.replace(tmp, os.path.join(self.sdir, "state.json"))

    @staticmethod
    def saved(path):
        """the slab a lapped store's saved state resumes from (0: none)"""
        p = os.path.join(path, "state", "state.json")
        return json.load(open(p))["k0"] if os.path.exists(p) else 0

    def _load(self, k0):
        meta = json.load(open(os.path.join(self.sdir, "state.json"))); assert meta["k0"] == k0, (meta["k0"], k0)
        for n, kw in meta["wait"].items():
            n = int(n); key = (n, kw % 2); self.mem[key] = np.load(os.path.join(self.sdir, f"wait{n}.npy")); self.wait[n] = (kw, self.mem[key])
        for n in meta["tail"]: self.tail[n] = np.load(os.path.join(self.sdir, f"tail{n}.npy"))

    def close(self):
        for f in self.fut: f.result()
        self.ex.shutdown()
        if os.path.isdir(self.sdir):
            import shutil; shutil.rmtree(self.sdir)                                         # finished: the resume state is not needed
        return dict(bytes_per_level=list(self.bytes), bytes=sum(self.bytes))


def _settings(a, src, cam, cal_meta):
    return dict(source=src.url, shape=list(src.shape), dtype=str(src.dtype), channel=a.channel, timepoint=a.timepoint,
                bound=a.bound, config=a.config, level=a.level, tile=a.tile, margin=a.margin, origin=list(a.origin), grid=_grid(a),
                camera=dict(gain=cam.gain, offset=cam.offset, read_noise=cam.read_noise, offset_map=cam.offset_map is not None,
                            read_noise_map=cam.read_noise_map is not None, **cal_meta),
                **(dict(store=os.path.abspath(a.store), levels=a.levels) if getattr(a, "store", None) else {}),
                **(dict(seams=a.seams) if getattr(a, "seams", "none") != "none" else {}))


def _grid(a):
    from blockwave.pipeline import seam_settings
    return 64 - 2 * seam_settings(getattr(a, "seams", "none"))[0]                  # planes per slab, chunk grid


def survey(a, log=print):
    import cupy as cp
    from blockwave import denoiser as DN, noisy_pixels as NP, store as S
    from blockwave.pipeline import Camera, seam_settings
    src = open_source(a.source, a.channel, a.timepoint, a.threads); Z, Y, X = src.shape
    if a.calibration:
        cam = Camera.from_calibration(a.calibration, origin=tuple(a.origin), frame_shape=(Y, X), maps=not a.no_maps)
        cal_meta = dict(calibration=os.path.abspath(a.calibration))
    else:
        cam = Camera(a.gain, a.offset, a.read_noise); cal_meta = {}
    if a.gain is not None and a.calibration: cam.gain = float(a.gain)
    lap, qs = seam_settings(a.seams); G = S.C - 2 * lap
    if a.tile is None: a.tile = 960 if lap else 1024
    T = a.tile; assert T % G == 0, f"--tile must be a multiple of {G}" + (" (--seams overlap: e.g. 960)" if lap else "")
    z_lo, z_hi = a.z_range if a.z_range else (0, Z); assert z_lo % G == 0, f"--z-range must start on a multiple of {G}"
    slabs = list(range(z_lo // G, -(-min(z_hi, Z) // G)))
    st = _settings(a, src, cam, cal_meta); done = {}
    if os.path.exists(a.record):
        lines = [json.loads(l) for l in open(a.record) if l.strip()]
        if lines and lines[0].get("kind") == "settings":
            if lines[0]["settings"] != st:
                raise SystemExit(f"{a.record} was made with other settings; use another --record or delete it")
            done = {r["slab"]: r for r in lines if r.get("kind") == "slab"}
            if a.store and done:                                                    # pyramid layers are rebuilt from a 2^levels boundary
                k0 = 0
                while k0 in done: k0 += 1
                k0 = k0 // 2 ** a.levels * 2 ** a.levels
                if lap and a.levels: k0 = min(k0, TiledStore.saved(a.store))       # lapped: from the saved pyramid state
                done = {k: r for k, r in done.items() if k < k0}
    rec = open(a.record, "a")
    if not done and os.path.getsize(a.record) == 0:
        rec.write(json.dumps(dict(kind="settings", settings=st)) + "\n"); rec.flush()
    todo = [k for k in slabs if k not in done]
    log(f"{src.url}: {Z} x {Y} x {X} {src.dtype}, slabs of {G} planes {slabs[0]}..{slabs[-1]} ({len(todo)} to do, {len(done)} in {a.record})")
    log(f"camera: gain {cam.gain:.5f} e-/DN, offset {cam.offset:.3f} DN, read noise {cam.read_noise:.3f} e-, maps: "
        f"offset {'yes' if cam.offset_map is not None else 'no'}, read noise {'yes' if cam.read_noise_map is not None else 'no'}")
    if a.seams != "none": log(f"seams: {a.seams}" + (f" (lapped chunks: grid {G}, {lap} voxels of margin, blended on read)" if lap else f" (step x{qs['factor']} from wavelet level {qs['from_level']})"))

    dev = cp.cuda.Device(a.gpu); dev.use()
    if a.pool_gb: cp.get_default_memory_pool().set_limit(size=int(a.pool_gb * 2 ** 30))
    tr = S.Transform(cam.gain, cam.offset, cam.read_noise); H = DN.halo(a.config); M = a.margin
    assert H >= lap and M >= lap, "the denoiser's halo and --margin must cover the lapped chunks' margin"
    if cam.offset_map is not None and a.check_maps and todo:
        z = todo[0] * G; c = check_maps(src.read(z, min(Z, z + 32)), cam.offset_map)
        log("offset map vs the data's fixed pattern (correlation): " + ", ".join(f"{k} {v:+.3f}" for k, v in c.items()))
        rec.write(json.dumps(dict(kind="map_check", planes=[z, min(Z, z + 32)], corr=c)) + "\n"); rec.flush()
    Yp, Xp = -(-Y // G) * G, -(-X // G) * G; sy, sx = min(T, Yp), min(T, Xp)
    index_bytes = (-(-Yp // sy)) * (-(-Xp // sx)) * ((sy // G) * (sx // G) * 16 + 4)       # one shard index per G x tile x tile
    tiles = [(y0, min(Y, y0 + T), x0, min(X, x0 + T)) for y0 in range(0, Y, T) for x0 in range(0, X, T)]
    stem = os.path.splitext(a.record)[0]
    cm_path = a.chunk_map or stem + "_chunks.npy"; cshape = (-(-Z // G), Yp // G, Xp // G)
    if os.path.exists(cm_path):
        cmap = np.load(cm_path, mmap_mode="r+")
        if cmap.shape != cshape: raise SystemExit(f"{cm_path} has shape {cmap.shape}, not {cshape}; use another --chunk-map")
    else:
        cmap = np.lib.format.open_memmap(cm_path, mode="w+", dtype=np.uint32, shape=cshape)
    st_w = None
    if a.store:
        assert z_lo == 0 and z_hi >= Z, "--store writes the whole stack (no --z-range)"
        attrs = dict(source=src.url, channel=a.channel, timepoint=a.timepoint, config=a.config, margin=a.margin, tile=T,
                     camera=st["camera"], made_by="blockwave survey", seams=a.seams)
        st_w = TiledStore(a.store, (Z, Y, X), cam, a.bound, a.levels, T, attrs=attrs, create=not done, lap=lap, qscale=qs,
                          resume=(max(done) + 1) if done else 0)
        assert T % 2 == 0
    gap = [k for k in done if not cmap[k].any()]
    if gap: log(f"note: {len(gap)} slabs in the record are not in {cm_path} (made before it); their chunks stay 0")
    tot = dict(raw=sum(r["raw_bytes"] for r in done.values()), coded=sum(r["coded_bytes"] for r in done.values()))
    t_start = time.time(); n_run = 0
    for k in todo:
        t0 = time.time(); z0 = k * G; n = min(G, Z - z0); a0, a1 = max(0, z0 - H), min(Z, z0 + G + H)
        nxt = [j for j in todo if j > k][:2]
        for j in nxt: src.prefetch(max(0, j * G - H), min(Z, (j + 1) * G + H))
        src.release(a0); got0, miss0 = src.got, src.missing
        coded = const = chunks = 0
        for y0, y1, x0, x1 in tiles:
            ya, yb, xa, xb = max(0, y0 - M), min(Y, y1 + M), max(0, x0 - M), min(X, x1 + M)
            raw = cp.asarray(src.read(a0, a1, ya, yb, xa, xb))
            t = tr.forward(raw, offset=None if cam.offset_map is None else cp.asarray(cam.offset_map[ya:yb, xa:xb])); del raw
            if cam.read_noise_map is not None:
                t = NP.run(t, cp.asarray(cam.read_noise_map[ya:yb, xa:xb]), cam.read_noise ** 2 + 0.375, cam.read_noise)
            d = DN.denoise(t, config=a.config, level=a.level)
            za_, zb_, ya_, yb_, xa_, xb_ = max(a0, z0 - lap), min(a1, z0 + n + lap), max(ya, y0 - lap), min(yb, y1 + lap), max(xa, x0 - lap), min(xb, x1 + lap)
            dm = d[za_ - a0:zb_ - a0, ya_ - ya:yb_ - ya, xa_ - xa:xb_ - xa]; lo = (lap - (z0 - za_), lap - (y0 - ya_), lap - (x0 - xa_))
            ty, tx = -(-(y1 - y0) // G) * G, -(-(x1 - x0) // G) * G
            if st_w is not None: es = st_w.put(0, k, y0, x0, dm, lo)
            else: es = code_tile(dm, lo, ty, tx, G, lap, a.bound, qs)[0]
            coded += int(es["boff"][-1]); const += int(es["n_const"]); chunks += int(es["n"])
            cmap[k, y0 // G:(y0 + ty) // G, x0 // G:(x0 + tx) // G] = np.diff(es["boff"]).reshape(ty // G, tx // G)  # chunk order (perm = identity)
            del d, dm, es, t
        if st_w is not None: st_w.slab_done(k, last=k == slabs[-1])
        cp.get_default_memory_pool().free_all_blocks(); cmap.flush()
        r = dict(kind="slab", slab=k, z=[z0, z0 + n], raw_bytes=n * Y * X * src.dtype.itemsize, coded_bytes=coded + index_bytes,
                 chunks=chunks, const_chunks=const, downloaded_bytes=src.got - got0, missing_chunks=src.missing - miss0,
                 seconds=round(time.time() - t0, 2))
        rec.write(json.dumps(r) + "\n"); rec.flush(); done[k] = r; n_run += 1
        tot["raw"] += r["raw_bytes"]; tot["coded"] += r["coded_bytes"]
        left = len(todo) - n_run; per = (time.time() - t_start) / n_run
        log(f"slab {k} (z {z0}-{z0 + n}): ratio {r['raw_bytes'] / r['coded_bytes']:.1f}, {100 * const / max(chunks, 1):.0f}% constant chunks, "
            f"{r['seconds']:.0f} s; overall {tot['raw'] / tot['coded']:.2f} over {len(done)} slabs; ~{left * per / 3600:.1f} h left")
    summary = dict(kind="total", slabs=len(done), of=len(slabs), raw_bytes=tot["raw"], coded_bytes=tot["coded"],
                   ratio=tot["raw"] / max(tot["coded"], 1), const_chunks=sum(r["const_chunks"] for r in done.values()),
                   chunks=sum(r["chunks"] for r in done.values()), missing_chunks=sum(r["missing_chunks"] for r in done.values()))
    if st_w is not None:
        ws = st_w.close(); summary.update(store=os.path.abspath(a.store), store_bytes=ws["bytes"], store_bytes_per_level=ws["bytes_per_level"])
        log(f"store: {a.store}, {ws['bytes'] / 1e9:.2f} GB on disk (levels: " + ", ".join(f"{b / 1e9:.3f}" for b in ws["bytes_per_level"]) + " GB)")
    rec.write(json.dumps(summary) + "\n"); rec.close()
    rp = write_ratio_map(cmap, (Z, Y, X), src.dtype.itemsize, os.path.splitext(cm_path)[0].removesuffix("_chunks") + "_ratio.npy", G)
    log(f"chunk maps: {cm_path} (coded bytes per {G}^3 chunk), {rp} (ratio per chunk), shape {cshape} (slab, row, column)")
    log(f"overall: {summary['raw_bytes'] / 1e12:.3f} TB raw -> {summary['coded_bytes'] / 1e9:.2f} GB coded, ratio {summary['ratio']:.2f} "
        f"({summary['slabs']} of {summary['of']} slabs; {summary['missing_chunks']} source chunks missing)")
    return summary


def write_ratio_map(cmap, shape, itemsize, path, G=SLAB):
    """per-chunk ratio (raw bytes inside the stack over coded bytes; NaN where the chunk map is 0) as a float32 .npy"""
    Z, Y, X = shape; n = cmap.shape
    vz = np.minimum(G, Z - G * np.arange(n[0])); vy = np.minimum(G, Y - G * np.arange(n[1])); vx = np.minimum(G, X - G * np.arange(n[2]))
    plane = (vy[:, None] * vx[None, :] * itemsize).astype(np.float32)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=n)
    for k in range(n[0]):
        c = np.asarray(cmap[k], np.float32)
        with np.errstate(divide="ignore", invalid="ignore"): out[k] = np.where(c > 0, vz[k] * plane / c, np.nan)
    out.flush(); del out
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="s3:// or https:// OME-Zarr (zarr v3), or a local stack (.zarr, .tif, .ims, .npy, .h5)")
    ap.add_argument("--calibration", help="tools/calibrate_camera.py output (.npz): gain = median of its gain map, offset and read-noise maps")
    ap.add_argument("--no-maps", action="store_true", help="with --calibration: only the maps' medians")
    ap.add_argument("--origin", type=int, nargs=2, default=(0, 0), metavar=("Y0", "X0"), help="the stack's (y, x) on the sensor maps")
    ap.add_argument("--check-maps", action=argparse.BooleanOptionalAction, default=True, help="compare the offset map with the data first (default on)")
    ap.add_argument("--gain", type=float, help="e-/DN (without --calibration; with it, overrides the map's median)")
    ap.add_argument("--offset", type=float, help="DN (without --calibration)")
    ap.add_argument("--read-noise", type=float, help="e- (without --calibration)")
    ap.add_argument("--bound", type=float, default=1.0, help="error bound in noise units (default 1)")
    ap.add_argument("--config", default="balanced"); ap.add_argument("--level", type=int)
    ap.add_argument("--tile", type=int, help="tile side in y and x, a multiple of the chunk grid (default 1024; 960 with --seams overlap)")
    ap.add_argument("--margin", type=int, default=16, help="context pixels around each tile for the denoiser (default 16)")
    ap.add_argument("--z-range", type=int, nargs=2, metavar=("Z0", "Z1"), help="planes to survey (Z0 a multiple of 64)")
    ap.add_argument("--channel", type=int, default=0); ap.add_argument("--timepoint", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--pool-gb", type=float, default=6.0, help="GPU memory pool limit (default 6)")
    ap.add_argument("--threads", type=int, default=32, help="download and decode threads (default 32)")
    ap.add_argument("--store", help="also write the coded data as a blockwave store here (shards of 64 x tile x tile)")
    ap.add_argument("--levels", type=int, default=3, help="with --store: pyramid levels above full resolution (default 3)")
    ap.add_argument("--seams", default="none", choices=["none", "fine-coarse", "overlap"],
                    help="steps at chunk faces: fine-coarse = finer steps on the coarse wavelet levels (most of the step goes, "
                         "~8%% lower ratio in tissue); overlap = lapped chunks blended on read (no step; chunk grid 60, ~1.2x the chunks)")
    ap.add_argument("--chunk-map", help="coded bytes per 64^3 chunk, .npy (default <record>_chunks.npy; the end also writes <record>_ratio.npy)")
    ap.add_argument("--record", default="survey.jsonl", help="JSON lines: settings, then one line per slab, then the total (default survey.jsonl)")
    a = ap.parse_args(argv)
    if not a.calibration and None in (a.gain, a.offset, a.read_noise):
        ap.error("give --calibration, or --gain, --offset and --read-noise")
    survey(a, log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:                                  # exit at once: worker threads would keep a
        import traceback; traceback.print_exc()        # failed run alive (resume by running it again)
        sys.stderr.flush(); sys.stdout.flush(); os._exit(1)
