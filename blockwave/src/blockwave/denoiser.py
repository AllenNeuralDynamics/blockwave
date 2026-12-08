"""The blockwave denoiser: block-matching collaborative filtering on the GPU, in T units (noise ~1; README Section 1).

Groups of similar 4 x 4 x 4 blocks are found around reference blocks on a regular grid, each group is transformed (DCT in
the block, Haar/DCT across the group), filtered (a hard threshold in pass 1, a Wiener filter against pass 1's estimate in
pass 2), transformed back, and the overlapping blocks are averaged. Tiles whose box means are flat to within c x the noise
are skipped and filled from a smooth low-resolution estimate. Kernels: a tensor-core filter with shared-memory sums
(_bm_tcs, the default where it applies: 8 matches, 4-plane blocks), a tensor-core filter with global sums (_bm_tc), and an
FP32 filter (_bm_fp32) for everything else.

    from blockwave import denoiser
    d = denoiser.denoise(t, config="balanced")          # t: (Z, Y, X) float32 cupy array in T units

Presets (CONFIGS) and the speed / quality dial (LEVELS) are the ones measured in README.md (Section 8) and docs/COMPARISON.md. "full" uses the reference
settings of standard block-matching 4D filtering (search +-3 in x, y and z, 16 matches, re-matching for the Wiener pass,
threshold 2.7, no flat-tile skipping) within what these kernels do: about 6x slower than "balanced", and closer to the
reference implementation. denoiser="bm4d" instead runs the reference BM4D library on the CPU (blockwave.bm4d_reference)."""
from . import _bm_fp32 as L, _bm_tc as LP, _bm_tcs as LPS, flat as FS

SIGMA = 1.25      # filter strength in noise units: the noise after the transform is ~1; 1.25 x as in every measurement
CONFIGS = {       # kw: filter settings; skip: flat-tile threshold c (None = no skipping)
    "reference": dict(kw=dict(R=3, Rz=1, K=8, step=3, rematch=False), skip=None),
    "fast":      dict(kw=dict(R=2, Rz=1, K=8, step=4, rematch=False, lam=3.2), skip=5.0),
    "balanced":  dict(kw=dict(R=3, Rz=1, K=8, step=3, rematch=False, lam=3.2), skip=5.0),
    "s3r2":      dict(kw=dict(R=2, Rz=1, K=8, step=3, rematch=False, lam=3.2), skip=5.0),
    "step4":     dict(kw=dict(R=3, Rz=1, K=8, step=4, rematch=False, lam=3.2), skip=5.0),
    "zs4":       dict(kw=dict(R=3, Rz=1, K=8, step=3, zstep=4, rematch=False, lam=3.2), skip=5.0),
    "quality":   dict(kw=dict(R=3, Rz=1, K=8, step=3, rematch=False, BZ=8, zstep=6, lam=3.2), skip=5.0),
    # standard block-matching 4D settings: 4^3 blocks, step 3, search window 7 (+-3 in x, y, z), 16 matches, Wiener pass
    # re-matched on the basic estimate, threshold 2.7, no skipping. Not reproduced: 32 Wiener matches (capped at 16 here),
    # 5^3 Wiener blocks, the bior1.5 block transform. FP32 filter (the tensor-core filters take 8 matches only).
    "full":      dict(kw=dict(R=3, Rz=3, K=16, step=3, rematch=True, lam=2.7), skip=None),
}
LEVELS = {1: (4, 4), 2: (3, 4), 3: (3, None), 4: (3, 2), 5: (2, 3), 6: (2, None)}   # dial: (step, zstep) in x/y and z; 3 = balanced


def settings(config="balanced", level=None, passes=2, lam=None, skip=None):
    """-> (filter kwargs, skip threshold or None) for a preset, with the dial / overrides applied"""
    c = CONFIGS[config]; kw = dict(c["kw"], passes=passes)
    if level is not None: kw["step"], kw["zstep"] = LEVELS[level]
    if lam is not None: kw["lam"] = lam
    return kw, (c["skip"] if skip is None else (skip or None))


def halo(config="balanced"):
    """planes of context a slab needs on each side: 8 for 8-plane blocks or a +-3 z search, else 4"""
    kw = CONFIGS[config]["kw"]; return 8 if kw.get("BZ", 4) == 8 or kw.get("Rz", 1) >= 3 else 4


def run_filter(t, sigma, filter="tcs", **kw):
    """the filter alone: the tensor-core kernels where they apply (8 matches, 4-plane blocks), else FP32"""
    if filter == "tcs" and kw.get("K", 8) == 8 and kw.get("BZ", 4) == 4: return LPS.denoise(t, sigma, **kw)
    if filter == "tc" and kw.get("K", 8) == 8 and kw.get("BZ", 4) == 4: return LP.denoise(t, sigma, **kw)
    return L.denoise(t, sigma, **kw)


def denoise(t, config="balanced", level=None, passes=2, lam=None, skip=None, sigma=SIGMA, filter="tcs", denoiser="blockwave", bm4d_procs=16):
    """t: (Z, Y, X) float32 cupy array in T units -> denoised, same shape. denoiser="bm4d": the reference CPU library instead
    (same strength; config, level and skipping don't apply)."""
    if denoiser == "bm4d":
        from . import bm4d_reference; return bm4d_reference.denoise(t, sigma, procs=bm4d_procs)
    assert denoiser == "blockwave", denoiser
    kw, c = settings(config, level, passes, lam, skip)
    if c:
        fl = FS.flat_tiles(t, sigma / SIGMA, c)
        kw.update(active=L.active_refs(fl, t.shape, kw["step"], BZ=kw.get("BZ", 4), zstep=kw.get("zstep")), fill=L._Once(FS.fill_lowres))
    return run_filter(t, sigma, filter, **kw)
