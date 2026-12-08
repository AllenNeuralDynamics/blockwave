"""The montages' BM4D column: the reference BM4D library (CPU; `pip install bm4d`, free for non-commercial use only) on each
test crop, with the same input as blockwave's (offset map, transform, noisy-pixel step) and the same strength. Adds the
bm4d__* views to data/montage_<crop>.npz (run after run_crops.py, which writes those files).

    python docs/how_it_works/run_bm4d.py --crops <cache dir> --maps <dark maps dir> --gain <e-/DN> [--procs 16]

About 1 min per 128 x 512 x 512 crop on 16 processes."""
import argparse, json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "data")
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--maps", required=True); ap.add_argument("--gain", type=float, required=True)
ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--procs", type=int, default=16)
ap.add_argument("--only", nargs="*", default=["structured", "diffuse", "empty"])
A = ap.parse_args()

import cupy as cp
cp.cuda.Device(A.gpu).use(); cp.get_default_memory_pool().set_limit(size=4 * 2 ** 30)
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))  # noqa: E401, E702
import compare_pipelines as C  # noqa: E402
from blockwave import denoiser as DN, noisy_pixels as NP

INFO = json.load(open(os.path.join(A.crops, "crops.json")))
for name in A.only:
    t0 = time.time()
    stack = np.load(os.path.join(A.crops, f"crop_{name}.npy")); Z, Y, X = stack.shape; y0, x0 = INFO["crops"][name]["origin_yx"]
    sl = (slice(y0, y0 + Y), slice(x0, x0 + X)); d = A.maps
    off = np.ascontiguousarray(np.load(os.path.join(d, "r_mean.npy"), mmap_mode="r")[sl], np.float32)
    rn_e = np.ascontiguousarray(np.sqrt(np.load(os.path.join(d, "r_var_nodrift.npy"), mmap_mode="r")[sl]) * A.gain, np.float32)
    M = C.Model(A.gain, off, float(np.median(rn_e)))
    t = cp.asnumpy(NP.run(cp.asarray(M.forward(stack)), cp.asarray(rn_e), M.c, M.read_noise)); cp.get_default_memory_pool().free_all_blocks()
    v = M.inverse(DN.denoise(t, sigma=DN.SIGMA, denoiser="bm4d", bm4d_procs=A.procs)).astype(np.float32)
    mp = os.path.join(OUT, f"montage_{name}.npz"); m = dict(np.load(mp)); kind = str(m["views_kind"])   # run run_crops.py first
    res = json.load(open(os.path.join(OUT, f"results_{name}.json"))); ry0, rx0, n = res["info"]["zoom"]
    if kind == "mip":                                  # the same views as run_crops.py's
        xy = v.max(0); xz = v[:, ry0:ry0 + n, :].max(1)
    else:
        xy = v[v.shape[0] // 2]; xz = v[:, ry0 + n // 2, :]
    m.update({"bm4d__xy": xy.astype(np.float16), "bm4d__zoom": xy[ry0:ry0 + n, rx0:rx0 + n].astype(np.float16),
              "bm4d__xz": xz.astype(np.float16)})
    np.savez_compressed(mp, **m); print(f"[{name}] BM4D done in {time.time() - t0:.0f} s", flush=True)
