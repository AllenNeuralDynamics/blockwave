"""Serve blockwave zarr stores to Neuroglancer, decoding chunks on the GPU.

    python tools/neuroglancer_visualization.py ROOT [PORT] [--gpu 1] [--pool-gb 4] [--units DN|e|T] [--dtype float32|uint16]
                            [--scale 1.0 0.748 0.748] [--translation Z Y X] [--cache-gb 2] [--cpu N]

Neuroglancer can't read our chunk codecs, so this presents each store under ROOT as a plain zarr v3 array.
- The chunks are 64^3, the codecs are just "bytes", and there's no sharding.
- Each chunk request reads only that chunk's blob from its shard, using the shard index, which is cached.
- Requests that arrive together are decoded in one batch by `store.decode_blobs_gpu`.
- Files that aren't ours (plain OME-Zarr stores, json) are served as they are, so the demo stores still work.
In Neuroglancer: zarr3://http://127.0.0.1:PORT/<store>/ (the group, for all pyramid levels) or .../<store>/0/.

Machine use (shared PC, used over RDP):
- GPU 0 by default (--gpu N), numbered by PCI bus as nvidia-smi does.
- The CuPy memory pool is capped at --pool-gb.
- The server binds to localhost only.
- With --cpu N, it decodes on N CPU threads instead (decode_chunk_cpu, bit-identical), and uses no GPU.

Units: the stores hold T units, where noise is ~1. --units DN/e converts with the store's unbiased inverse.
--dtype uint16 rounds and clips DN (only with --units DN).
--scale/--translation rewrite the OME group's level-0 transform (the levels above take 2^n x the scale).
The writer records scale 1, 1, 1 and no translation.
--source-transform: a store written by tools/survey.py from an OME-Zarr gets that source's level-0 scale and translation
(its last three axes, z y x), so each store lands where its raw tile does and both can be shown together.

Lapped levels (tools/survey.py --seams overlap): the array's chunks are G = 64 - 2m; each served chunk is the blend of the
decoded 64^3 blocks around it (store.lap_chunk), so there's no step at chunk faces. Decoded blocks are cached (T units, in
the same --cache-gb), as each one is shared by up to 27 served chunks. Where a neighbouring block isn't written yet, the
chunk's own block is served unblended.

Virtual levels (written with --zarr-virtual 1) aren't served: their metadata returns 501.
"""
import argparse, collections, json, os, struct, threading, time, queue, http.server, functools

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("port", nargs="?", type=int, default=8765)
ap.add_argument("--gpu", type=int, default=0, help="nvidia-smi index (PCI bus order)"); ap.add_argument("--pool-gb", type=float, default=4.0)
ap.add_argument("--units", default="DN", choices=["DN", "e", "T"]); ap.add_argument("--dtype", default="float32", choices=["float32", "uint16"])
ap.add_argument("--scale", type=float, nargs=3); ap.add_argument("--translation", type=float, nargs=3)
ap.add_argument("--cache-gb", type=float, default=2.0); ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--wait-ms", type=float, default=3.0); ap.add_argument("--cpu", type=int, default=0)
ap.add_argument("--source-transform", action="store_true", help="each store takes the scale and translation of the OME-Zarr it was made from")
A = ap.parse_args([os.environ.get("BLOCKWAVE_SERVE_ROOT", os.environ.get("NG_SERVE_ROOT", "."))])   # replaced by main(); tests set the root by env
import numpy as np
from blockwave import store as ZH                                     # imports cupy (no GPU memory is taken by the import)

C = ZH.C
CODECS = (ZH.CODEC,)
STATS = collections.Counter(); T0 = time.time()


# ---------------------------------------------------------------- store metadata
class Arr:
    """one level of a blockwave store: shape, shard shape, chunk codec settings, and its shard index cache"""
    def __init__(self, path):
        m = json.load(open(os.path.join(path, "zarr.json")))
        self.path, self.meta = path, m; sc = m["codecs"][0]["configuration"]
        self.shape = m["shape"]; self.shard = m["chunk_grid"]["configuration"]["chunk_shape"]
        self.cfg = sc["codecs"][0]["configuration"]; self.cfgkey = json.dumps(self.cfg, sort_keys=True)
        self.G, self.m = ZH.grid(self.cfg), ZH.lap_of(self.cfg); self.n = tuple(-(-s // self.G) for s in self.shape)
        self.nin = (self.shard[1] // self.G) * (self.shard[2] // self.G)
        self.virtual = ZH.store_attrs(m).get("virtual")
        self.idx, self.lock = {}, threading.Lock()
        self.tr = ZH.Transform.from_cfg(self.cfg) if A.units != "T" else None

    def plain_meta(self):
        m = {k: v for k, v in self.meta.items() if k not in ("codecs", "chunk_grid", "data_type", "fill_value")}
        m["chunk_grid"] = {"name": "regular", "configuration": {"chunk_shape": [self.G] * 3}}
        m["data_type"] = A.dtype; m["fill_value"] = 0
        m["codecs"] = [{"name": "bytes", "configuration": {"endian": "little"}}]
        m.setdefault("attributes", {})["blockwave.serve"] = {"units": A.units, "decoded_from": self.meta["codecs"][0]["configuration"]["codecs"][0]["name"]}
        return m

    def blob(self, cz, cy, cx):
        """bytes of chunk (cz, cy, cx), or None if it isn't stored"""
        sy, sx = self.shard[1] // self.G, self.shard[2] // self.G
        f = os.path.join(self.path, "c", str(cz), str(cy // sy), str(cx // sx))
        try: st = os.stat(f)
        except FileNotFoundError: return None
        with self.lock: ent = self.idx.get(f)
        if ent is None or ent[0] != (st.st_mtime_ns, st.st_size):
            with open(f, "rb") as fh:
                fh.seek(st.st_size - (16 * self.nin + 4)); ib = fh.read(16 * self.nin + 4)
            assert struct.unpack("<I", ib[-4:])[0] == ZH.crc32c(ib[:-4]), f"shard index crc32c: {f}"
            ent = ((st.st_mtime_ns, st.st_size), np.frombuffer(ib[:-4], np.uint64).reshape(self.nin, 2).copy())
            with self.lock: self.idx[f] = ent
        o, n = ent[1][(cy % sy) * sx + (cx % sx)]
        if o == 2 ** 64 - 1: return None
        with open(f, "rb") as fh: fh.seek(int(o)); return fh.read(int(n))


ARRS, ALOCK = {}, threading.Lock()
def arr_for(d):
    """the Arr for directory d if it's a blockwave level, else None"""
    with ALOCK:
        if d in ARRS: return ARRS[d]
    a = None; zj = os.path.join(d, "zarr.json")
    if os.path.isfile(zj):
        m = json.load(open(zj))
        if m.get("node_type") == "array" and m.get("codecs") and m["codecs"][0]["name"] == "sharding_indexed" \
                and m["codecs"][0]["configuration"]["codecs"][0]["name"] in CODECS:
            a = Arr(d)
    with ALOCK: ARRS[d] = a
    return a


SRC_TF = {}


def source_transform(m):
    """(scale, translation) of level 0 of the OME-Zarr a store was made from (attributes.blockwave.source), z y x; or None"""
    src = ZH.store_attrs(m).get("source")
    if not src or not (src.startswith("s3://") or src.startswith("http")): return None
    if src not in SRC_TF:
        import urllib.request
        url = src if src.startswith("http") else "https://%s.s3.amazonaws.com/%s" % tuple(src[5:].split("/", 1))
        try:
            g = json.load(urllib.request.urlopen(url.rstrip("/") + "/zarr.json", timeout=20))
            ms = (g.get("attributes", {}).get("ome") or g.get("attributes", {}))["multiscales"][0]
            sc, tr = [1.0] * 3, [0.0] * 3
            for t in ms["datasets"][0]["coordinateTransformations"]:
                if t["type"] == "scale": sc = [float(v) for v in t["scale"][-3:]]
                if t["type"] == "translation": tr = [float(v) for v in t["translation"][-3:]]
            SRC_TF[src] = (sc, tr)
        except Exception as ex:
            print(f"source transform of {src}: {ex!r}", flush=True); SRC_TF[src] = None
    return SRC_TF[src]


def group_meta(d):
    """group zarr.json, with --scale/--translation (or --source-transform) applied if the group's levels are ours"""
    m = json.load(open(os.path.join(d, "zarr.json")))
    ms = m.get("attributes", {}).get("ome", {}).get("multiscales")
    scale, trans = A.scale, A.translation
    if ms and A.source_transform and not (scale or trans):
        st = source_transform(m)
        if st: scale, trans = st
    if ms and (scale or trans) and arr_for(os.path.join(d, ms[0]["datasets"][0]["path"])):
        for ds in ms[0]["datasets"]:
            n = int(ds["path"]); s = scale or [1.0, 1.0, 1.0]
            ct = [{"type": "scale", "scale": [v * 2 ** n for v in s]}]
            if trans:                                    # a level-n voxel centre sits (2^n - 1)/2 level-0 voxels in
                ct.append({"type": "translation", "translation": [t + (2 ** n - 1) / 2 * v for t, v in zip(trans, s)]})
            ds["coordinateTransformations"] = ct
        for ax in ms[0].get("axes", []): ax.setdefault("unit", "micrometer")
    return m


# ---------------------------------------------------------------- decoding: batched on the GPU, or CPU threads
class Cache:
    def __init__(self, cap): self.cap, self.n, self.d, self.lock = cap, 0, collections.OrderedDict(), threading.Lock()
    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is not None: self.d.move_to_end(k)
            return v
    def put(self, k, v):
        with self.lock:
            if k in self.d: return
            self.d[k] = v; self.n += _size(v)
            while self.n > self.cap and self.d: self.n -= _size(self.d.popitem(last=False)[1])

def _size(v): return v.nbytes if hasattr(v, "nbytes") else len(v)


CACHE = Cache(int(A.cache_gb * 2 ** 30))


def finish(a, x):
    """decoded T-unit chunks (any xp) -> output units and dtype"""
    if a.tr is not None: x = a.tr(x, A.units)
    if A.dtype == "uint16":
        xp = ZH.cp.get_array_module(x); x = xp.clip(xp.rint(x), 0, 65535).astype(xp.uint16)
    return x


class Job:
    __slots__ = ("a", "key", "blob", "ev", "out", "err", "fin")
    def __init__(self, a, key, blob, fin=True): self.a, self.key, self.blob, self.ev, self.out, self.err, self.fin = a, key, blob, threading.Event(), None, None, fin


Q = queue.Queue()
def gpu_loop():
    cp = ZH.cp
    cp.cuda.Device(0 if os.environ.get("CUDA_VISIBLE_DEVICES") else A.gpu).use()
    cp.get_default_memory_pool().set_limit(size=int(A.pool_gb * 2 ** 30))
    while True:
        jobs = [Q.get()]; t_end = time.perf_counter() + A.wait_ms / 1e3
        while len(jobs) < A.batch:
            try: jobs.append(Q.get(timeout=max(0.0, t_end - time.perf_counter())))
            except queue.Empty: break
        groups = collections.defaultdict(list)                          # one decode per (store settings, chunk kind)
        for j in jobs: groups[(j.a.cfgkey, j.blob[0], j.fin)].append(j)
        for js in groups.values():
            t = time.perf_counter()
            try:
                x = ZH.decode_blobs_gpu([j.blob for j in js], js[0].a.cfg)
                if js[0].fin: x = finish(js[0].a, x)
                h = cp.asnumpy(x).reshape(len(js), C * C * C)
                for j, r in zip(js, h): j.out = r.tobytes()
            except Exception as e:                                       # a bad chunk mustn't kill the server
                for j in js: j.err = repr(e)
            STATS["batches"] += 1; STATS["chunks_decoded"] += len(js); STATS["decode_ms"] += (time.perf_counter() - t) * 1e3
            for j in js: j.ev.set()


CPU_SEM = threading.Semaphore(max(1, A.cpu))
def decode(a, key, blob):
    if A.cpu:
        with CPU_SEM: x = finish(a, ZH.decode_chunk_cpu(blob, a.cfg))
        STATS["chunks_decoded"] += 1
        return np.ascontiguousarray(x).tobytes()
    j = Job(a, key, blob); Q.put(j); j.ev.wait()
    if j.err: raise RuntimeError(j.err)
    return j.out


def lapped(a, key):
    """served chunk key = (dir, cz, cy, cx) of a lapped level: the blend of the decoded blocks around it, or None"""
    idx = key[1:]; need = [(z, y, x) for z in range(idx[0] - 1, idx[0] + 2) for y in range(idx[1] - 1, idx[1] + 2)
                           for x in range(idx[2] - 1, idx[2] + 2) if 0 <= z < a.n[0] and 0 <= y < a.n[1] and 0 <= x < a.n[2]]
    blocks, jobs = {}, []
    for j in need:
        bk = (key[0], "block") + j; v = CACHE.get(bk)
        if v is not None: blocks[j] = v; continue
        b = a.blob(*j)
        if b is None: blocks[j] = None; continue
        if A.cpu:
            with CPU_SEM: v = ZH.decode_chunk_cpu(b, a.cfg)
            STATS["chunks_decoded"] += 1; blocks[j] = v; CACHE.put(bk, v); continue
        jb = Job(a, bk, b, fin=False); Q.put(jb); jobs.append((j, bk, jb))
    for j, bk, jb in jobs:
        jb.ev.wait()
        if jb.err: raise RuntimeError(jb.err)
        v = np.frombuffer(jb.out, np.float32).reshape(C, C, C); blocks[j] = v; CACHE.put(bk, v)
    own = blocks.get(idx)
    if own is None: return None
    if any(v is None for v in blocks.values()):                         # a neighbour isn't written (yet): the block alone
        STATS["unblended"] += 1; x = own[a.m:C - a.m, a.m:C - a.m, a.m:C - a.m]
    else: x = ZH.lap_chunk(lambda j: blocks[j], idx, a.n, a.m)
    return np.ascontiguousarray(finish(a, x)).tobytes()


# ---------------------------------------------------------------- HTTP
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Expose-Headers", "*"); super().end_headers()

    def do_OPTIONS(self): self.send_response(204); self.end_headers()
    def log_message(self, *a): pass

    def _send(self, code, body, ctype="application/octet-stream"):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD": self.wfile.write(body)

    def do_HEAD(self): self.do_GET()

    def do_GET(self):
        p = self.path.split("?")[0].split("#")[0]
        if p == "/_stats":
            s = dict(STATS); s["uptime_s"] = round(time.time() - T0, 1); s["cache_mb"] = round(CACHE.n / 2 ** 20, 1)
            return self._send(200, json.dumps(s, indent=1).encode(), "application/json")
        rel = [x for x in p.split("/") if x]
        if any(x in ("..", "") for x in rel): return self._send(400, b"bad path")
        full = os.path.join(A.root, *rel)
        try:
            if rel and rel[-1] == "zarr.json":                        # array or group metadata
                d = os.path.dirname(full); a = arr_for(d)
                if a is not None:
                    if a.virtual: return self._send(501, b"virtual level: not served", "text/plain")
                    return self._send(200, json.dumps(a.plain_meta()).encode(), "application/json")
                if os.path.isfile(full): return self._send(200, json.dumps(group_meta(d)).encode(), "application/json")
                return self._send(404, b"")
            if len(rel) >= 4 and rel[-4] == "c" and all(x.isdigit() for x in rel[-3:]):   # a chunk of one of our levels?
                d = os.path.join(A.root, *rel[:-4]); a = arr_for(d)
                if a is not None:
                    STATS["chunk_requests"] += 1; key = (d, *map(int, rel[-3:]))
                    v = CACHE.get(key)
                    if v is None and a.m:
                        v = lapped(a, key)
                        if v is None: STATS["missing"] += 1; return self._send(404, b"")
                        CACHE.put(key, v)
                    elif v is None:
                        b = a.blob(*key[1:])
                        if b is None: STATS["missing"] += 1; return self._send(404, b"")
                        v = decode(a, key, b); CACHE.put(key, v)
                    else: STATS["cache_hits"] += 1
                    return self._send(200, v)
        except (BrokenPipeError, ConnectionResetError): return
        except Exception as e:
            STATS["errors"] += 1; return self._send(500, repr(e).encode(), "text/plain")
        return super().do_GET()                                        # anything else: a plain file


def serve():
    if not A.cpu: threading.Thread(target=gpu_loop, daemon=True).start()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", A.port), functools.partial(H, directory=A.root))
    srv.daemon_threads = True
    dev = f"{A.cpu} CPU threads" if A.cpu else f"GPU {A.gpu} (pool cap {A.pool_gb} GB)"
    print(f"serving {A.root} on http://127.0.0.1:{A.port}/ ({dev}, units {A.units}, {A.dtype})", flush=True)
    srv.serve_forever()


def main(argv=None):
    """python tools/neuroglancer_visualization.py ROOT [PORT] [options]"""
    global A
    A = ap.parse_args(argv)
    assert A.dtype == "float32" or A.units == "DN", "--dtype uint16 needs --units DN"
    if A.cpu: os.environ.setdefault("NUMBA_NUM_THREADS", "1")      # each request thread decodes one chunk
    serve()


if __name__ == "__main__":
    main()
