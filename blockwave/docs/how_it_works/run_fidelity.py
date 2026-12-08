"""PSNR and SSIM of each coder's output against the uncompressed denoised volume, for the README (Section 8.5).

    python docs/how_it_works/run_fidelity.py --crops <cache dir> --maps <dark maps dir> --gain <e-/DN> [--gpu 1]

Same ROIs, maps, denoiser and coders as run_crops.py. Each ROI is denoised once (blockwave, `balanced`); the denoised
volume is the reference, and every coder at every bound is compared with it. Both are converted to DN with the unbiased
inverse transform, the units a reader of the store sees.

PSNR = 10 log10(R^2 / MSE), R the reference's range (max - min, DN). SSIM is Wang et al. (2004) with the usual constants
(Gaussian window, sigma 1.5 px, K1 = 0.01, K2 = 0.03, the same R), computed in each xy plane and averaged over planes.
Writes data/fidelity_<crop>.json next to this script. No timing: the encode speeds are in run_crops.py."""
import argparse, json, os, shutil, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--maps", required=True); ap.add_argument("--gain", type=float, required=True)
ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--pool-gb", type=float, default=4.0)
ap.add_argument("--only", nargs="*", default=["structured", "diffuse", "empty"]); ap.add_argument("--tmp", default=None)
A = ap.parse_args()

import cupy as cp
from cupyx.scipy import ndimage as cnd
cp.cuda.Device(A.gpu).use(); cp.get_default_memory_pool().set_limit(size=int(A.pool_gb * 2 ** 30))
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))  # noqa: E401, E702
import compare_pipelines as C  # noqa: E402
from blockwave import denoiser as DN, noisy_pixels as NP, store as S
import imagecodecs

BOUNDS = dict(wavelet=[0.5, 1, 2, 4], sperr=[0.5, 1, 2, 4], sz3=[0.5, 1, 2, 4], zfp=[1, 2, 4, 8], jpegls=[1, 2, 4])
JLS_STEPS = 16
INFO = json.load(open(os.path.join(A.crops, "crops.json")))
OUT = os.path.join(HERE, "data")
TMP = A.tmp or tempfile.mkdtemp(prefix="bw_fid_")


def load_maps(y0, x0, Y, X):
    sl = (slice(y0, y0 + Y), slice(x0, x0 + X)); d = A.maps
    if os.path.exists(os.path.join(d, "offset.npy")):
        off = np.load(os.path.join(d, "offset.npy"), mmap_mode="r")[sl]; rn = np.load(os.path.join(d, "read_noise.npy"), mmap_mode="r")[sl]
    else:
        off = np.load(os.path.join(d, "r_mean.npy"), mmap_mode="r")[sl]
        rn = np.sqrt(np.load(os.path.join(d, "r_var_nodrift.npy"), mmap_mode="r")[sl]) * A.gain
    return np.ascontiguousarray(off, np.float32), np.ascontiguousarray(rn, np.float32)


def wavelet(t, b):
    p = os.path.join(TMP, f"wv_{b}.ome.zarr"); Z, Y, X = t.shape; d = cp.asarray(t)
    shutil.rmtree(p, ignore_errors=True)
    w = S.Writer(p, t.shape, float(b), levels=0)
    for z0 in range(0, Z, 64): w.encode(z0, d[z0:z0 + 64])
    w.close(); n = w.stats["bytes"]
    out = np.concatenate([cp.asnumpy(S.read_slab(os.path.join(p, "0"), cz, gpu=True, units="T")) for cz in range(-(-Z // 64))])[:Z, :Y, :X]
    shutil.rmtree(p, ignore_errors=True); del d; cp.get_default_memory_pool().free_all_blocks()
    return out, n


def jpegls(t, b):
    lo = float(np.floor(t.min())); q = np.rint((t - lo) * JLS_STEPS).astype(np.uint16)
    es = [imagecodecs.jpegls_encode(pl, level=JLS_STEPS * b) for pl in q]
    return np.stack([imagecodecs.jpegls_decode(e).astype(np.float32) / JLS_STEPS + lo for e in es]), sum(len(e) for e in es)


def code(t, comp, b):
    if comp == "wavelet": return wavelet(t, b)
    if comp == "jpegls": return jpegls(t, b)
    r = C.compress(t, comp, b, 128, TMP); return r[0], r[1]


def ssim(x, y, R):
    """mean SSIM over xy planes (Gaussian window sigma 1.5, truncated at 3.5 sigma = 11 px), on the GPU"""
    s = (0, 1.5, 1.5); c1, c2 = (0.01 * R) ** 2, (0.03 * R) ** 2; per_plane = []
    f = lambda a: cnd.gaussian_filter(a, s, mode="reflect", truncate=3.5)
    for z0 in range(0, x.shape[0], 16):                # 16 planes at a time, in double precision (the window is 2-D)
        a = cp.asarray(x[z0:z0 + 16], cp.float64); b = cp.asarray(y[z0:z0 + 16], cp.float64)
        ma, mb = f(a), f(b); va = f(a * a) - ma * ma; vb = f(b * b) - mb * mb; cab = f(a * b) - ma * mb
        m = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
        per_plane.append(cp.asnumpy(m.mean(axis=(1, 2))))
    cp.get_default_memory_pool().free_all_blocks()
    return float(np.concatenate(per_plane).mean())


def scores(ref, out, R):
    e = out.astype(np.float64) - ref; mse = float((e * e).mean())
    return dict(psnr_db=float(10 * np.log10(R * R / mse)) if mse > 0 else float("inf"), ssim=ssim(ref, out, R),
                rmse_dn=float(np.sqrt(mse)), max_err_dn=float(np.abs(e).max()))


for name in A.only:
    stack = np.load(os.path.join(A.crops, f"crop_{name}.npy")); Z, Y, X = stack.shape; y0, x0 = INFO["crops"][name]["origin_yx"]
    off, rn_e = load_maps(y0, x0, Y, X); rn0 = float(np.median(rn_e)); M = C.Model(A.gain, off, rn0)
    Tm = M.forward(stack)
    den = cp.asnumpy(DN.denoise(NP.run(cp.asarray(Tm), cp.asarray(rn_e), M.c, rn0), config="balanced", sigma=DN.SIGMA))
    cp.get_default_memory_pool().free_all_blocks()
    ref = M.inverse(den).astype(np.float64); R = float(ref.max() - ref.min())
    raw_dn = (M.plain_inverse(Tm) + (off - M.level)).astype(np.float64)       # the raw data, on the median offset
    rows = [dict(compressor="none (raw data)", bound=None, ratio=1.0, **scores(ref, raw_dn, R))]
    print(f"[{name}] range {R:.1f} DN; raw vs denoised: PSNR {rows[0]['psnr_db']:.2f} dB, SSIM {rows[0]['ssim']:.4f}", flush=True)
    for comp, bl in BOUNDS.items():
        for b in bl:
            dec, n = code(den, comp, b)
            sc = scores(ref, M.inverse(dec), R); sc["max_err_T"] = float(np.abs(dec - den).max())
            rows.append(dict(compressor=comp, bound=b, ratio=stack.nbytes / n, **sc))
            print(f"  {comp} {b}: ratio {rows[-1]['ratio']:.1f}, PSNR {sc['psnr_db']:.2f} dB, SSIM {sc['ssim']:.5f}, "
                  f"RMS {sc['rmse_dn']:.3f} DN", flush=True)
    json.dump(dict(range_dn=R, shape=[Z, Y, X], rows=rows), open(os.path.join(OUT, f"fidelity_{name}.json"), "w"), indent=1)
shutil.rmtree(TMP, ignore_errors=True)
