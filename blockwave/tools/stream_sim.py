"""Simulates a camera streaming into blockwave at full rate, and times every stage: frames (uint16) -> page-locked host ring
-> GPU (transform, noisy-pixel step, denoiser, wavelet coder) -> zarr v3 store with its pyramid (--out), or coded bytes
only (no --out: the GPU pipeline's capacity without the drive). Slabs are overlapped across worker threads and GPUs.

Frames come from a synthetic camera that cycles through a real ROI (--source, a (planes, rows, cols) uint16 .npy in DN)
tiled to the frame size, or through a phantom when no --source is given; the copy into the page-locked ring is real work,
as a camera's DMA would be. Each GPU runs --workers-per-gpu threads, each with its own CUDA stream, so one slab's transfers
overlap another's compute. The first --verify slabs are decoded and compared with the coder's reconstruction (bit exact),
and with --out read back from disk.

Camera: --gain (e-/DN), --offset (DN), --read-noise (e-), or per-pixel maps (--maps-dir with offset.npy and read_noise.npy
in DN, or the r_mean.npy / r_var_nodrift.npy of tools/capture_stats.py; --map-origin places the ROI on them).

    python tools/stream_sim.py --source roi.npy --planes 512 --frame 2048 2048 --gpus 1 --out D:/sim.ome.zarr --bound 1
    python tools/stream_sim.py --planes 512 --frame 2048 2048 --gpus 0 1                # phantom, coded in memory

Each run appends a JSON record to --results and prints it. tools/stream_sim_mp.py runs one process per GPU."""
import argparse, json, os, queue, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cupy as cp
from blockwave import denoiser as DN, noisy_pixels as NP, store as ZH, wavelet_rc as WR

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--source", help="(planes, rows, cols) uint16 .npy ROI in DN that the camera tiles (default: a phantom)")
ap.add_argument("--planes", type=int, default=512); ap.add_argument("--frame", type=int, nargs=2, default=(2048, 2048))
ap.add_argument("--gpus", type=int, nargs="+", default=[0]); ap.add_argument("--workers-per-gpu", type=int, default=2)
ap.add_argument("--copy-threads", type=int, default=4, help="threads the synthetic camera uses to copy frames into the ring")
ap.add_argument("--gpudirect", action="store_true", help="frames arrive in GPU memory (camera -> GPU DMA): no host ring, no H2D copy")
ap.add_argument("--no-camera-copy", action="store_true", help="the camera fills each page-locked buffer once and then hands it over unchanged (isolates the pipeline from the CPU copy)")
ap.add_argument("--no-prefetch", action="store_true", help="copy each slab to the GPU on the compute stream (no overlap)")
ap.add_argument("--config", default="balanced", choices=sorted(DN.CONFIGS)); ap.add_argument("--level", type=int, choices=range(1, 7), help="the speed / ratio dial")
ap.add_argument("--skip", type=float, default=None, help="flat-tile skip threshold c (overrides the preset's; 0 = no skipping)")
ap.add_argument("--filter", default="tcs", choices=["tcs", "tc", "fp32"], help="filter kernels: tcs (tensor cores, shared-memory sums; default), tc, fp32")
ap.add_argument("--denoiser", default="blockwave", choices=["blockwave", "bm4d"], help="bm4d: the reference BM4D library on the CPU (pip install bm4d; non-commercial licence)")
ap.add_argument("--bm4d-procs", type=int, default=16)
ap.add_argument("--gain", type=float, default=0.72, help="e- per DN"); ap.add_argument("--offset", type=float, default=34.0, help="DN")
ap.add_argument("--read-noise", type=float, default=2.6, help="e- (the median of the read-noise map replaces it with --maps-dir)")
ap.add_argument("--maps-dir", help="per-pixel camera maps: offset.npy + read_noise.npy (DN), or r_mean.npy + r_var_nodrift.npy")
ap.add_argument("--map-origin", type=int, nargs=2, default=(0, 0), metavar=("Y", "X"), help="sensor position of the ROI's first pixel on the maps")
ap.add_argument("--maps", choices=["none", "offset", "offset+flatten"], help="default: offset+flatten with --maps-dir, else none")
ap.add_argument("--tiling", default="varied", choices=["varied", "repeat"], help="how the ROI fills a frame")
ap.add_argument("--bound", type=float, default=1.0, help="error bound in noise units")
ap.add_argument("--out", help="write the store here (zarr v3, OME-Zarr pyramid); without it the slabs are coded and not written")
ap.add_argument("--shards", type=int, nargs=2, default=[1024, 1024], help="shard size in y, x (multiples of 64)")
ap.add_argument("--levels", type=int, default=3, help="pyramid levels above full resolution (with --out)")
ap.add_argument("--level-bound", type=float, default=1.0, help="pyramid level n coded at bound x this^n")
ap.add_argument("--virtual", type=int, default=0, help="pyramid levels 1..this not stored: computed on read")
ap.add_argument("--verify", type=int, default=2, help="slabs to decode and check"); ap.add_argument("--results", default="stream_sim_results.json")
ap.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"), help="this process codes slab layers k with k %% N == I (tools/stream_sim_mp.py)")
ap.add_argument("--barrier", help="after warm-up write BARRIER.ready<I>, then wait for BARRIER.go before the clock starts")
ap.add_argument("--pool-gb", type=float, default=36, help="CuPy memory pool cap per GPU in GiB (0 = none)")
A = ap.parse_args()

S = 64; GAIN, OFFSET, RN = A.gain, A.offset, A.read_noise
if A.maps is None: A.maps = "offset+flatten" if A.maps_dir else "none"
assert A.maps == "none" or A.maps_dir, "--maps offset / offset+flatten needs --maps-dir"
SH_I, SH_N = A.shard; Y, X = A.frame; H = DN.halo(A.config); NP_ = A.planes - A.planes % S; NSLAB = NP_ // S
assert Y % 64 == 0 and X % 64 == 0, "--frame must be multiples of 64"


# ---------------------------------------------------------------- the synthetic camera's frames
def load_source():
    if A.source is None:
        from blockwave.ingest.simulated import synthetic_frames
        return synthetic_frames((min(Y, 512), min(X, 512)), 128, 1 / GAIN, OFFSET, RN, peak_e=256.0)
    return np.load(A.source)


def tile_frames(v):
    n, ty, tx = v.shape
    if A.tiling == "repeat":                              # exact copies: periodic output
        return np.ascontiguousarray(np.tile(v, (1, -(-Y // ty), -(-X // tx)))[:, :Y, :X]).astype(np.uint16)
    out = np.empty((n, -(-Y // ty) * ty, -(-X // tx) * tx), np.uint16)     # each tile from other planes, every other one mirrored
    for i in range(-(-Y // ty)):
        for j in range(-(-X // tx)):
            w = np.roll(v, -8 * (i * (-(-X // tx)) + j), axis=0)
            out[:, i * ty:(i + 1) * ty, j * tx:(j + 1) * tx] = w[:, :, ::-1] if (i + j) % 2 else w
    return np.ascontiguousarray(out[:, :Y, :X])


ROI = load_source(); SRC = tile_frames(ROI); NSRC = SRC.shape[0]


def load_maps():
    """offset (DN) and read-noise (e-) maps at the ROI's sensor position, tiled like the frames"""
    Y0, X0 = A.map_origin; sl = (slice(Y0, Y0 + ROI.shape[1]), slice(X0, X0 + ROI.shape[2])); d = A.maps_dir
    if os.path.exists(os.path.join(d, "offset.npy")):
        off = np.load(os.path.join(d, "offset.npy"), mmap_mode="r")[sl].astype(np.float32)
        rn = (np.load(os.path.join(d, "read_noise.npy"), mmap_mode="r")[sl].astype(np.float32) * GAIN).astype(np.float32)
    else:                                                  # tools/capture_stats.py: temporal mean and drift-free variance of darks
        off = np.load(os.path.join(d, "r_mean.npy"), mmap_mode="r")[sl].astype(np.float32)
        rn = (np.sqrt(np.load(os.path.join(d, "r_var_nodrift.npy"), mmap_mode="r")[sl].astype(np.float32)) * GAIN).astype(np.float32)
    assert off.shape == ROI.shape[1:], f"maps {off.shape} don't cover the {ROI.shape[1]} x {ROI.shape[2]} ROI at --map-origin {A.map_origin}"
    ty, tx = off.shape; ny, nx = -(-Y // ty), -(-X // tx); O = np.empty((ny * ty, nx * tx), np.float32); Rn = np.empty_like(O)
    for i in range(ny):
        for j in range(nx):
            fl = A.tiling == "varied" and (i + j) % 2
            O[i * ty:(i + 1) * ty, j * tx:(j + 1) * tx] = off[:, ::-1] if fl else off; Rn[i * ty:(i + 1) * ty, j * tx:(j + 1) * tx] = rn[:, ::-1] if fl else rn
    return np.ascontiguousarray(O[:Y, :X]), np.ascontiguousarray(Rn[:Y, :X])


if A.maps != "none":
    OFFMAP, RNMAP = load_maps(); RN = float(np.median(RNMAP))
DMAPS = {}
TR = ZH.Transform(GAIN, float(np.median(OFFMAP)) if A.maps != "none" else OFFSET, RN)

_vst = cp.ElementwiseKernel("uint16 x, float32 off, float32 gain, float32 c, float32 root", "float32 t",
    "float e = ((float)x - off) * gain; t = e >= 0.f ? 2.f * sqrtf(e + c) : 2.f * root + e / root;", "vst")
_vstmap = cp.ElementwiseKernel("uint16 x, raw float32 off, int64 yx, float32 gain, float32 c, float32 root", "float32 t",
    "float e = ((float)x - off[i % yx]) * gain; t = e >= 0.f ? 2.f * sqrtf(e + c) : 2.f * root + e / root;", "vstmap")


def front(raw, dev):
    """raw DN (uint16, on the GPU) -> T units, with the offset map and the noisy-pixel step as configured"""
    c = np.float32(RN ** 2 + 0.375)
    if A.maps == "none": return _vst(raw, np.float32(OFFSET), np.float32(GAIN), c, np.float32(np.sqrt(c)))
    om, rm = DMAPS[dev]; t = _vstmap(raw, om, np.int64(Y * X), np.float32(GAIN), c, np.float32(np.sqrt(c)))
    return NP.run(t, rm, float(c), RN) if A.maps == "offset+flatten" else t


def denoise(t):
    return DN.denoise(t, config=A.config, level=A.level, skip=A.skip, filter=A.filter, denoiser=A.denoiser, bm4d_procs=A.bm4d_procs)


# ---------------------------------------------------------------- page-locked buffers, the store
NW = len(A.gpus) * A.workers_per_gpu
for dev in A.gpus:                                        # every GPU's context before any page-locked registration: on some drivers,
    with cp.cuda.Device(dev): cp.empty(1, cp.uint8)    # opening a 2nd context after registering a > 2 GB portable buffer fails
free_in = queue.Queue()


def empty_pinned(shape, dtype):
    """page-locked host array via numpy + cudaHostRegister, not cudaHostAlloc: on the test workstation, copies from
    cudaHostAlloc buffers failed once ~1.5-3 GB was held, while registered memory copied fine. A single registration of
    >= ~2 GB also failed there, hence the limit. Never unregistered: the buffers live for the whole run."""
    a = np.empty(shape, dtype); a.reshape(-1).view(np.uint8)[::4096] = 0                # touch every page before locking
    assert a.nbytes <= 1900 << 20, f"page-locked buffer {a.nbytes >> 20} MB: registrations near 2 GB can fail; use a smaller frame"
    cp.cuda.runtime.hostRegister(a.ctypes.data, a.nbytes, 1); return a   # 1 = portable: pinned for every GPU in the process


if not A.gpudirect:
    for _ in range(NW + 2): free_in.put(empty_pinned((S + 2 * H, Y, X), np.uint16))
DSRC = {}                                               # gpudirect: the frames resident on each GPU, as if DMA-ed there
if A.gpudirect:
    for dev in A.gpus:
        with cp.cuda.Device(dev): DSRC[dev] = cp.asarray(SRC if NP_ <= NSRC else np.concatenate([SRC] * -(-NP_ // NSRC))[:NP_])
COPY = ThreadPoolExecutor(A.copy_threads)
lock = threading.Lock(); stats = []; errors = []; verify_ok = []; VREC = {}
LV = A.levels if A.out else 0
MYSLABS = [k for k in range(NSLAB) if (k >> LV) % SH_N == SH_I]   # a pyramid layer's slabs stay in one process
ZW = None; CFG = ZH.codec_config(A.bound, TR.cfg())
if A.out:                                              # each process writes its own slabs' shards; process 0 writes zarr.json
    ZW = ZH.Writer(A.out, (NP_, Y, X), A.bound, shard=(64, *A.shards), create=SH_I == 0, levels=A.levels, level_bound=A.level_bound,
                   virtual=A.virtual, transform=TR.cfg(),
                   attrs=dict(config=A.config, level=A.level, denoiser=A.denoiser, maps=A.maps, bound_noise_units=A.bound,
                              source=os.path.basename(A.source) if A.source else "phantom", made_by="tools/stream_sim.py"))
    CFG = ZW.cfg


def producer(slabq):
    """the camera: writes each slab's frames into a page-locked buffer (a copy, like DMA), then hands the slab to the GPUs"""
    filled = set()
    for k in MYSLABS:
        z0, z1 = max(0, k * S - H), min(NP_, (k + 1) * S + H)
        if A.gpudirect: slabq.put((k, z0, z1, None)); continue
        buf = free_in.get()
        if A.no_camera_copy and id(buf) in filled: slabq.put((k, z0, z1, buf)); continue
        filled.add(id(buf))

        def cp_planes(i0, i1):
            for i in range(i0, i1): buf[i] = SRC[(z0 + i) % NSRC]
        n = z1 - z0; step = -(-n // A.copy_threads)
        list(COPY.map(lambda i0: cp_planes(i0, min(n, i0 + step)), range(0, n, step)))
        slabq.put((k, z0, z1, buf))
    for _ in range(NW): slabq.put(None)


def gpu_worker(dev, slabq, st):
    try:
        with cp.cuda.Device(dev), st:
            cs = cp.cuda.Stream(non_blocking=True) if not (A.gpudirect or A.no_prefetch) else None
            # two fixed device buffers, used in turn: a buffer from the memory pool could still be in use by queued work on
            # st (the pool orders reuse on st only), and the copy on cs would overwrite it
            DB = [cp.empty((S + 2 * H, Y, X), cp.uint16) for _ in range(2)] if cs is not None else None; slot = [0]

            def fetch():                                                      # with cs: start the slab's host -> GPU copy now
                it = slabq.get()
                if it is None or cs is None: return it
                k, z0, z1, buf = it; raw = DB[slot[0] % 2][:z1 - z0]; slot[0] += 1; raw.set(buf[:z1 - z0], stream=cs)
                e = cp.cuda.Event(); e.record(cs); return (k, z0, z1, buf, raw, e)
            nxt = fetch() if cs is not None else None
            while True:
                it = nxt if cs is not None else slabq.get()
                if it is None: break
                if cs is not None: k, z0, z1, buf, raw_pf, e_pf = it
                else: k, z0, z1, buf = it
                t0 = time.perf_counter(); n = z1 - z0
                ev = [cp.cuda.Event() for _ in range(4)]; ev[0].record(st)
                if A.gpudirect: raw = DSRC[dev][z0:z1]
                elif cs is not None: raw = raw_pf; st.wait_event(e_pf)
                else: raw = cp.empty((n, Y, X), cp.uint16); raw.set(buf[:n], stream=st)
                ev[1].record(st); t = front(raw, dev)
                if not A.gpudirect: (e_pf if cs is not None else ev[1]).synchronize(); free_in.put(buf)   # buffer back to the camera
                d = denoise(t); ev[2].record(st); del t
                if cs is not None: nxt = fetch()                              # the next slab's copy starts once the denoiser's reads are done
                a = k * S - z0; d = cp.ascontiguousarray(d[a:a + S])
                if ZW is not None: es = ZW.encode(k * S, d)                    # 64^3 chunks -> shards (written on host threads)
                else: es = WR.encode_slab(d, A.bound)
                ev[3].record(st); st.synchronize(); ok = None
                if k in MYSLABS[:A.verify]:
                    ok = bool((ZH.decode_blobs_gpu(ZH.chunk_blobs(es), CFG) == es["recon"]).all())
                    if ZW is not None: VREC[k] = cp.asnumpy(ZH.from_chunks(es["recon"], ZW.Yp // 64, ZW.Xp // 64))
                t1 = time.perf_counter(); ms = [cp.cuda.get_elapsed_time(ev[i], ev[i + 1]) / 1e3 for i in range(3)]
                with lock:
                    stats.append(dict(slab=k, gpu=dev, gpu_sec=t1 - t0, stage_sec=ms, bytes=int(es["boff"][-1])))
                    if ok is not None: verify_ok.append(ok)
    except Exception as e:
        errors.append(repr(e)); import traceback; traceback.print_exc()


# ---------------------------------------------------------------- warm-up (kernels compiled on each GPU and stream), outside the clock
WSTREAMS = {}
for dev in A.gpus:
    # cap CuPy's pool: under WDDM, allocating past the card's memory does not fail, it pages to host memory, and the display
    # card then ran its coder stage 10-30x slower. At the cap the pool frees its cached blocks and retries before raising.
    if A.pool_gb > 0:
        with cp.cuda.Device(dev): cp.get_default_memory_pool().set_limit(size=int(A.pool_gb * 2 ** 30))
    with cp.cuda.Device(dev): WSTREAMS[dev] = [cp.cuda.Stream(non_blocking=True) for _ in range(A.workers_per_gpu)]
    if A.maps != "none":
        with cp.cuda.Device(dev): DMAPS[dev] = (cp.asarray(OFFMAP), cp.asarray(RNMAP))
    for wst in WSTREAMS[dev]:
        with cp.cuda.Device(dev), wst:
            w = cp.asarray(SRC[:S + 2 * H]); dd = cp.ascontiguousarray(denoise(front(w, dev))[:S])
            ZH.decode_blobs_gpu(ZH.chunk_blobs(WR.encode_slab(dd, A.bound)), CFG); cp.cuda.Device().synchronize(); del w, dd
# one full copy of every page-locked buffer to each GPU before the clock: the first GPU use of a freshly registered buffer
# can run at ~8 GB/s instead of ~27, which would otherwise land inside the timed window
for dev in A.gpus:
    with cp.cuda.Device(dev):
        bufs = list(free_in.queue)
        if bufs:
            tmp = cp.empty(bufs[0].shape, bufs[0].dtype)
            for b in bufs: tmp.set(b)
            cp.cuda.Device().synchronize(); del tmp

if A.barrier:                                           # line up the clocks of the per-GPU processes
    open(f"{A.barrier}.ready{SH_I}", "w").close()
    while not os.path.exists(A.barrier + ".go"): time.sleep(0.001)
slabq = queue.Queue(maxsize=NW + 1)
W0 = time.time(); T0 = time.perf_counter()
th = [threading.Thread(target=producer, args=(slabq,))]
th += [threading.Thread(target=gpu_worker, args=(d, slabq, WSTREAMS[d][w])) for d in A.gpus for w in range(A.workers_per_gpu)]
for t in th: t.start()
for t in th: t.join()
if ZW is not None:                                      # the last shards reach the disk inside the clock
    with cp.cuda.Device(A.gpus[0]): ZW.close()
T = time.perf_counter() - T0; W1 = time.time()
disk_ok = []
if ZW is not None:                                     # outside the clock: the checked slabs read back from disk
    with cp.cuda.Device(A.gpus[0]):
        for k, r in VREC.items(): disk_ok.append(bool(np.array_equal(cp.asnumpy(ZH.read_slab(os.path.join(A.out, "0"), k, gpu=True)), r)))
NPD = len(MYSLABS) * S; raw = NPD * Y * X * 2; coded = ZW.bytes if ZW is not None else sum(s["bytes"] for s in stats)
res = dict(source=A.source or "phantom", frame=[Y, X], planes=NPD, gpus=A.gpus, workers_per_gpu=A.workers_per_gpu, gpudirect=A.gpudirect,
           config=A.config, level=A.level, filter=A.filter, denoiser=A.denoiser, maps=A.maps, bound=A.bound, out=A.out,
           levels=LV, seconds=T, Gpix_s=NPD * Y * X / T / 1e9, GB_s=raw / T / 1e9, ratio=raw / coded,
           gpu_sec_mean=float(np.mean([s["gpu_sec"] for s in stats])) if stats else None,
           stage_sec_mean=dict(zip(("h2d", "transform+denoise", "code"), np.mean([s["stage_sec"] for s in stats], 0).round(4).tolist())) if stats else None,
           verified=verify_ok, disk_verified=disk_ok, errors=errors, shard=[SH_I, SH_N], raw_bytes=raw, coded_bytes=coded, wall=[W0, W1])
print(json.dumps(res), flush=True)
allr = json.load(open(A.results)) if os.path.exists(A.results) else []
allr.append(res); json.dump(allr, open(A.results, "w"), indent=1)
