"""Which camera maps matter: the blockwave denoiser on the test crops with the sensor-wide values only ("none"), the offset
map (O), the read-noise map (R, the noisy-pixel step) or both (OR), then the wavelet coder at bound 1.

    python docs/how_it_works/run_maps.py --crops <cache dir> --maps <dark maps dir> --gain <e-/DN> [--gpu 1]

The gain is one value in every version: blockwave takes no gain map. "none" uses the sensor-wide medians of the offset and
read-noise maps. Every version is scored on one held-out split, made with the per-pixel model (offset and read-noise maps),
in that model's T units, so the scores compare: each output is taken back to DN and then to those units. Ratios are raw
crop bytes over the wavelet store's bytes, from the real crop. Writes data/maps_<crop>.json."""
import argparse, json, os, shutil, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--maps", required=True); ap.add_argument("--gain", type=float, required=True)
ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--pool-gb", type=float, default=4.0)
ap.add_argument("--only", nargs="*", default=["structured", "diffuse", "empty"]); ap.add_argument("--tmp", default=None)
A = ap.parse_args()

import cupy as cp
cp.cuda.Device(A.gpu).use(); cp.get_default_memory_pool().set_limit(size=int(A.pool_gb * 2 ** 30))
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))  # noqa: E401, E702
import compare_pipelines as C  # noqa: E402
from blockwave import denoiser as DN, noisy_pixels as NP, store as S

INFO = json.load(open(os.path.join(A.crops, "crops.json"))); OUT = os.path.join(HERE, "data")
TMP = A.tmp or tempfile.mkdtemp(prefix="bw_maps_"); os.makedirs(TMP, exist_ok=True)


def sensor_maps():
    d = A.maps
    if os.path.exists(os.path.join(d, "offset.npy")):
        return np.load(os.path.join(d, "offset.npy"), mmap_mode="r"), np.load(os.path.join(d, "read_noise.npy"), mmap_mode="r"), 1.0
    return np.load(os.path.join(d, "r_mean.npy"), mmap_mode="r"), np.load(os.path.join(d, "r_var_nodrift.npy"), mmap_mode="r"), None


OFF, RNV, unit = sensor_maps()
to_e = (lambda a: np.sqrt(a) * A.gain) if unit is None else (lambda a: a)
OFF_S = float(np.median(OFF[::7, ::7])); RN_S = float(np.median(to_e(RNV[::7, ::7].astype(np.float32))))
print(f"sensor-wide: offset {OFF_S:.3f} DN, read noise {RN_S:.3f} e-, gain {A.gain:.4f} e-/DN", flush=True)


def wavelet_bytes(t, b=1.0):
    p = os.path.join(TMP, "wv.ome.zarr"); shutil.rmtree(p, ignore_errors=True)
    w = S.Writer(p, t.shape, b, levels=0); d = cp.asarray(t)
    for z0 in range(0, t.shape[0], 64): w.encode(z0, d[z0:z0 + 64])
    w.close(); n = w.stats["bytes"]; shutil.rmtree(p, ignore_errors=True); return n


def denoise(t, sigma, rn_map=None, rn0=None, c=None):
    g = cp.asarray(t)
    if rn_map is not None: g = NP.run(g, cp.asarray(rn_map), c, rn0)
    d = cp.asnumpy(DN.denoise(g, config="balanced", sigma=sigma)); del g; cp.get_default_memory_pool().free_all_blocks(); return d


for name in A.only:
    stack = np.load(os.path.join(A.crops, f"crop_{name}.npy")); Z, Y, X = stack.shape; y0, x0 = INFO["crops"][name]["origin_yx"]
    sl = (slice(y0, y0 + Y), slice(x0, x0 + X))
    off = np.ascontiguousarray(OFF[sl], np.float32); rn_e = np.ascontiguousarray(to_e(np.asarray(RNV[sl], np.float32)), np.float32)
    Mmap = C.Model(A.gain, off, float(np.median(rn_e))); pattern = (off - Mmap.level).astype(np.float32)
    Tm = Mmap.forward(stack); h = C.HeldOut(Tm, rn_e, Mmap, C.measured_noise(Tm, cap=False)); vbar = h.noise / 5
    dn1 = (Mmap.plain_inverse(h.y1) + pattern).astype(np.float32)            # the half in DN, fixed pattern restored
    common = lambda dn_mean: np.stack([Mmap.from_mean(p) for p in dn_mean])  # a DN estimate of the mean (pattern removed) -> common T
    Ms, Mo = C.Model(A.gain, OFF_S, RN_S), C.Model(A.gain, off, RN_S)
    V = {   # model, read-noise map for the noisy-pixel step (or None), output DN -> pattern-free DN
        "none": (Ms, None, lambda dn: dn - pattern),
        "O": (Mo, None, lambda dn: dn),
        "R": (Ms, rn_e, lambda dn: dn - pattern),
        "OR": (Mo, rn_e, lambda dn: dn),
    }
    rows = [dict(version="raw", ratio_wavelet1=None, mse=vbar, mse_foreground=None, fine_detail=1.0)]
    for v, (M, rmap, back) in V.items():
        c = M.c; rn0 = M.read_noise
        full = denoise(M.forward(stack), DN.SIGMA, rmap, rn0, c)
        ratio = stack.nbytes / wavelet_bytes(full); del full
        half = denoise(M.forward(dn1), DN.SIGMA * np.sqrt(C.HALF), rmap, rn0, c)
        sc = h.score(common(back(np.stack([M.inverse(p) for p in half]))))
        rows.append(dict(version=v, ratio_wavelet1=ratio, **sc))
        print(f"[{name}] {v}: ratio {ratio:,.0f}, error {sc['mse']:.4f}, foreground {sc['mse_foreground']}, fine detail {sc['fine_detail']}", flush=True)
    json.dump(dict(origin_yx=[y0, x0], sensor_offset_dn=OFF_S, sensor_read_noise_e=RN_S, gain=A.gain, noise_var_T=vbar, rows=rows),
              open(os.path.join(OUT, f"maps_{name}.json"), "w"), indent=1)
shutil.rmtree(TMP, ignore_errors=True)
