"""Numbers and images behind the README's compression figures: the three test crops (fetch_crops.py), with and without the
blockwave denoiser, through the wavelet coder and the comparison codecs, scored on a held-out split.

    python docs/how_it_works/run_crops.py --crops <cache dir> --maps <dark maps dir> --gain <e-/DN> [--gpu 1]

--maps holds the dark capture's temporal mean (r_mean.npy, DN) and drift-free temporal variance (r_var_nodrift.npy, DN^2),
whole sensor, or offset.npy + read_noise.npy (DN, e-) as tools/calibrate_camera.py's maps. Writes data/results_<crop>.json and
data/montage_<crop>.npz next to this script.

Each pipeline runs twice: on the crop itself, for the compression ratio (raw bytes / compressed bytes), and on the held-out
half y1, for the error against the other half (compare_pipelines.HeldOut in tools/; README, Overview). Without denoising, y1 carries 1.25x the data's
noise variance, so 0.25x the noise is taken off those errors: lossless storage of the raw data then scores its own noise.

Encode speed: the coder alone on the crop, best of up to 3 runs (later runs only when one takes under 5 s), input
already in memory, output written to --tmp. The CPU coders run on one thread (OMP_NUM_THREADS=1, Zstd without workers);
the wavelet coder runs on one GPU. The denoiser's own time (noisy-pixel step + denoiser, best of 3) is recorded apart.

--bm4d also runs the reference BM4D library (CPU, `pip install bm4d`, non-commercial licence; about 6 min per crop on 16
processes) for the montages' BM4D column. Without it, a BM4D column already in data/montage_<crop>.npz is kept."""
import argparse, json, os, tempfile, time, shutil
os.environ["OMP_NUM_THREADS"] = "1"                    # one CPU thread for every CPU coder (before hdf5plugin loads)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--maps", required=True); ap.add_argument("--gain", type=float, required=True)
ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--pool-gb", type=float, default=4.0)
ap.add_argument("--only", nargs="*", default=["structured", "diffuse", "empty"]); ap.add_argument("--tmp", default=None)
ap.add_argument("--bm4d", action="store_true", help="also run the reference BM4D library for the montages (CPU, minutes)")
ap.add_argument("--montage-only", action="store_true", help="remake data/montage_<crop>.npz only, no scoring or timing "
                "(data/results_<crop>.json must exist; only its views field changes)")
A = ap.parse_args()

import cupy as cp
cp.cuda.Device(A.gpu).use(); cp.get_default_memory_pool().set_limit(size=int(A.pool_gb * 2 ** 30))
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))  # noqa: E401, E702
import compare_pipelines as C  # noqa: E402
from blockwave import denoiser as DN, noisy_pixels as NP, store as S
import imagecodecs, zstandard, lz4.frame

BOUNDS = dict(wavelet=[1, 2, 4], sperr=[1, 2, 4], sz3=[1, 2, 4], zfp=[1, 2, 4, 8], jpegls=[1, 2, 4])
LOSSLESS = dict(zstd=[1, 3, 19], lz4hc=[1, 5, 9])
JLS_STEPS = 16                         # JPEG-LS codes integers: T x 16, near-lossless limit 16 x bound
INFO = json.load(open(os.path.join(A.crops, "crops.json")))
OUT = os.path.join(HERE, "data"); os.makedirs(OUT, exist_ok=True)
TMP = A.tmp or tempfile.mkdtemp(prefix="bw_docs_")


def load_maps(y0, x0, Y, X):
    sl = (slice(y0, y0 + Y), slice(x0, x0 + X)); d = A.maps
    if os.path.exists(os.path.join(d, "offset.npy")):
        off = np.load(os.path.join(d, "offset.npy"), mmap_mode="r")[sl]; rn = np.load(os.path.join(d, "read_noise.npy"), mmap_mode="r")[sl]
    else:
        off = np.load(os.path.join(d, "r_mean.npy"), mmap_mode="r")[sl]
        rn = np.sqrt(np.load(os.path.join(d, "r_var_nodrift.npy"), mmap_mode="r")[sl]) * A.gain
    return np.ascontiguousarray(off, np.float32), np.ascontiguousarray(rn, np.float32)


def best(f, reps=3):
    """f() -> (result, seconds); the first result and the shortest time of up to reps runs (more only while runs are short)"""
    r, s = f(); ts = [s]
    while len(ts) < reps and s < 5:
        _, s = f(); ts.append(s)
    return r, min(ts)


def wavelet(t, b):
    """the blockwave store (wavelet coder, one level) -> decoded T, bytes of the level's shard files, encode seconds"""
    p = os.path.join(TMP, f"wv_{b}.ome.zarr"); Z, Y, X = t.shape; d = cp.asarray(t)

    def enc():
        shutil.rmtree(p, ignore_errors=True); cp.cuda.Device().synchronize(); t0 = time.perf_counter()
        w = S.Writer(p, t.shape, float(b), levels=0)
        for z0 in range(0, Z, 64): w.encode(z0, d[z0:z0 + 64])
        w.close(); cp.cuda.Device().synchronize(); return w.stats["bytes"], time.perf_counter() - t0
    enc()                                              # warm-up, not timed: the first encode of a volume runs slow
    n, sec = best(enc)
    out = np.concatenate([cp.asnumpy(S.read_slab(os.path.join(p, "0"), cz, gpu=True, units="T")) for cz in range(-(-Z // 64))])[:Z, :Y, :X]
    shutil.rmtree(p, ignore_errors=True); del d; cp.get_default_memory_pool().free_all_blocks()
    assert np.abs(out - t).max() <= b * (1 + 1e-4), "wavelet bound"
    return out, n, sec


def jpegls(t, b):
    lo = float(np.floor(t.min())); q = np.rint((t - lo) * JLS_STEPS); assert q.max() < 65536
    q = q.astype(np.uint16)

    def enc():
        t0 = time.perf_counter(); e = [imagecodecs.jpegls_encode(pl, level=JLS_STEPS * b) for pl in q]
        return e, time.perf_counter() - t0
    es, sec = best(enc)
    out = np.stack([imagecodecs.jpegls_decode(e).astype(np.float32) / JLS_STEPS + lo for e in es])
    return out, sum(len(e) for e in es), sec


def code(t, comp, b):
    if comp == "wavelet": return wavelet(t, b)
    if comp == "jpegls": return jpegls(t, b)
    def enc():
        r = C.compress(t, comp, b, 128, TMP); return (r[0], r[1]), r[3]
    (dec, stored), sec = best(enc)
    return dec, stored, sec


def lossless(u16, comp, lvl):
    """-> compressed bytes, encode seconds (one thread)"""
    b = u16.tobytes()

    def enc():
        t0 = time.perf_counter()
        if comp == "zstd": n = len(zstandard.ZstdCompressor(level=lvl).compress(b))
        else: n = len(lz4.frame.compress(b, compression_level=lvl, block_size=lz4.frame.BLOCKSIZE_MAX4MB))
        return n, time.perf_counter() - t0
    return best(enc)


VIEWS = dict(structured="mip", diffuse="mip", empty="plane")   # montage views per crop (empty: no structure to project)
KEEP = ["raw", "raw_wavelet1", "bm4d", "denoised", "denoised_wavelet1", "denoised_sperr1", "denoised_sz31", "denoised_zfp4",
        "denoised_jpegls1", "denoised_dn"]                     # the montage columns (make_figs.py)


def views(v, info, kind):
    """mip: xy maximum over all planes, the zoom box of it, xz maximum over the box's rows.
    plane: the middle xy plane, the zoom box of it, the xz plane through the box's centre row."""
    y0, x0, n = info["zoom"]
    if kind == "mip":
        xy = np.asarray(v, np.float32).max(0); xz = np.asarray(v[:, y0:y0 + n, :], np.float32).max(1)
    else:
        xy = np.asarray(v[v.shape[0] // 2], np.float32); xz = np.asarray(v[:, y0 + n // 2, :], np.float32)
    return dict(xy=xy, zoom=xy[y0:y0 + n, x0:x0 + n], xz=xz)


def write_montage(name, M_img, info):
    kind = VIEWS[name]; mp = os.path.join(OUT, f"montage_{name}.npz"); old = dict(np.load(mp)) if os.path.exists(mp) else {}
    same = str(old.get("views_kind", "")) == kind         # a kept BM4D column must be the same kind of view
    arrs = {k: v for k, v in old.items() if k.startswith("bm4d__")} if "bm4d" not in M_img and same else {}
    for k in KEEP:
        if k in M_img:
            for vk, vv in views(M_img[k], info, kind).items(): arrs[f"{k}__{vk}"] = vv
    np.savez_compressed(mp, views_kind=np.array(kind), **{k: v.astype(np.float16) for k, v in arrs.items()})


ZOOM = dict(structured=dict(zoom=[264, 312, 128]), diffuse=dict(zoom=[192, 192, 128]), empty=dict(zoom=[192, 192, 128]))

for name in A.only:
    t_start = time.time()
    stack = np.load(os.path.join(A.crops, f"crop_{name}.npy")); Z, Y, X = stack.shape; y0, x0 = INFO["crops"][name]["origin_yx"]
    off, rn_e = load_maps(y0, x0, Y, X); rn0 = float(np.median(rn_e)); M = C.Model(A.gain, off, rn0); c = M.c
    Tm = M.forward(stack); meas = C.measured_noise(Tm, cap=False); h = C.HeldOut(Tm, rn_e, M, meas); vbar = h.noise / 5
    print(f"[{name}] {stack.shape} at {y0},{x0}: offset {M.level:.2f} DN, read noise {rn0:.3f} e-, noise in T {meas:.3f}", flush=True)
    if A.montage_only:
        rp = os.path.join(OUT, f"results_{name}.json"); R = json.load(open(rp)); R["info"]["views"] = VIEWS[name]
        g = cp.asarray(Tm); den = cp.asnumpy(DN.denoise(NP.run(g, cp.asarray(rn_e), c, rn0), config="balanced", sigma=DN.SIGMA))
        del g; cp.get_default_memory_pool().free_all_blocks()
        M_img = {"raw": stack.astype(np.float32), "denoised": M.inverse(den).astype(np.float32)}
        M_img["denoised_dn"] = np.rint(M_img["denoised"])
        M_img["raw_wavelet1"] = (M.plain_inverse(code(Tm, "wavelet", 1)[0]) + (off - M.level)).astype(np.float32)
        for comp, b in (("wavelet", 1), ("sperr", 1), ("sz3", 1), ("zfp", 4), ("jpegls", 1)):
            M_img[f"denoised_{comp}{b}"] = M.inverse(code(den, comp, b)[0]).astype(np.float32)
        write_montage(name, M_img, R["info"]); json.dump(R, open(rp, "w"), indent=1)
        print(f"[{name}] montage remade ({VIEWS[name]} views)", flush=True); continue
    rows = []

    def row(**kw):
        rows.append(kw); print("  " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}), flush=True)

    def prep_denoise(t, sigma):
        g0 = cp.asarray(t); rg = cp.asarray(rn_e)

        def run():
            cp.cuda.Device().synchronize(); t0 = time.perf_counter()
            d = DN.denoise(NP.run(g0, rg, c, rn0), config="balanced", sigma=sigma); cp.cuda.Device().synchronize()
            return d, time.perf_counter() - t0
        run()                                              # compile and warm up
        d, dt = best(run); out = cp.asnumpy(d); del g0, rg, d; cp.get_default_memory_pool().free_all_blocks()
        return out, dt

    full = {"raw": Tm}; half = {"raw": h.y1}
    full["denoised"], dt_full = prep_denoise(Tm, DN.SIGMA)
    half["denoised"], dt_half = prep_denoise(h.y1, DN.SIGMA * np.sqrt(C.HALF))
    print(f"  blockwave: {dt_full:.3f} s on the crop (noisy-pixel step + denoiser, GPU {A.gpu}, warm)", flush=True)
    adj = dict(raw=0.25 * vbar, denoised=0.0)             # the half's extra noise, taken off when nothing removes it
    M_img = {"raw": stack.astype(np.float32)}
    M_img["denoised"] = M.inverse(full["denoised"]).astype(np.float32)
    M_img["denoised_dn"] = np.rint(M_img["denoised"])
    if A.bm4d:                                         # same input as blockwave's (after the noisy-pixel step), same strength
        g = NP.run(cp.asarray(Tm), cp.asarray(rn_e), c, rn0); x = cp.asnumpy(g); del g
        M_img["bm4d"] = M.inverse(DN.denoise(x, sigma=DN.SIGMA, denoiser="bm4d")).astype(np.float32)
    row(data="raw", compressor="none", bound=None, ratio_data=1.0, **{k: (v - adj["raw"] if k.startswith("mse") and v is not None else v)
                                                                          for k, v in h.score(h.y1).items()})
    row(data="denoised", compressor="none", bound=None, ratio_data=None, **h.score(half["denoised"]))
    for data in ("denoised", "raw"):
        for comp, bl in BOUNDS.items():
            for b in bl:
                dec, n, enc = code(full[data], comp, b)
                if b == 1 or (comp == "zfp" and b == 4):
                    M_img[f"{data}_{comp}{b}"] = (M.inverse(dec) if data == "denoised" else M.plain_inverse(dec) + (off - M.level)).astype(np.float32)
                err = float(np.abs(dec - full[data]).max()); del dec
                sc = h.score(code(half[data], comp, b)[0])
                sc = {k: (v - adj[data] if k.startswith("mse") and v is not None else v) for k, v in sc.items()}
                row(data=data, compressor=comp, bound=b, ratio_data=stack.nbytes / n, max_err=err, encode_s=enc,
                    mvox_s=stack.size / enc / 1e6, **sc)
    # lossless codecs: on the raw data, and on the denoised data in whole DN (the store's DN, fixed pattern removed)
    dn_full = np.clip(np.rint(M_img["denoised"]), 0, 65535).astype(np.uint16)
    dn_half = np.clip(np.rint(M.inverse(half["denoised"])), 0, 65535).astype(np.uint16)
    sc_dn = h.score(np.stack([M.from_mean(p) for p in dn_half]))
    for comp, lv in LOSSLESS.items():
        for l in lv:
            n, sec = lossless(stack, comp, l)
            row(data="raw", compressor=comp, level=l, ratio_data=stack.nbytes / n, encode_s=sec, mvox_s=stack.size / sec / 1e6, mse=vbar)
            n, sec = lossless(dn_full, comp, l)
            row(data="denoised_dn", compressor=comp, level=l, ratio_data=stack.nbytes / n, encode_s=sec,
                mvox_s=stack.size / sec / 1e6, **sc_dn)
    info = dict(ZOOM[name], shape=[Z, Y, X], origin_yx=[y0, x0], offset_dn=M.level, read_noise_e=rn0, gain_e_per_dn=A.gain,
                noise_T=meas, noise_var_T=vbar, blockwave_s=dt_full, blockwave_mvox_s=stack.size / dt_full / 1e6,
                dark_sd_dn=float(rn0 / A.gain), views=VIEWS[name])
    json.dump(dict(info=info, rows=rows), open(os.path.join(OUT, f"results_{name}.json"), "w"), indent=1)
    write_montage(name, M_img, info)
    print(f"[{name}] done in {time.time() - t_start:.0f} s", flush=True)
shutil.rmtree(TMP, ignore_errors=True)
