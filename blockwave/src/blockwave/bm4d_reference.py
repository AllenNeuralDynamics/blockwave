"""The reference BM4D (the compiled `bm4d` package, CPU; non-commercial licence) as a drop-in denoiser (`--denoiser bm4d`).
A slab (z, Y, X) in T units is cut into blocks of the whole slab depth x BY x BX, with OVERLAP voxels shared in y and x
(linear cross-fade, compare_pipelines.spans). The blocks run in a pool of spawned processes, and the
result is the weighted sum. Profile: default BM4DProfile with split_block_extraction
[False, False, True]. sigma is the same strength the blockwave denoiser uses (1.25 x noise sd).
Speed: ~0.44 Mvox/s with 16 processes on the test workstation (256 x 1024 x 1024 block), about 5,000x slower than the blockwave
denoiser on 2 GPUs. A 72 x 2048 x 2048 slab takes ~11 min (estimate). Meant for an offline, quality-first pass, not live streaming.

    from blockwave import bm4d_reference; d = bm4d_reference.denoise(t_numpy_or_cupy, sigma, procs=16)    # same type back as given"""
import os, sys, multiprocessing as mp
import numpy as np
BY = BX = int(os.environ.get("BM4D_BLOCK", 256)); OVERLAP = 16
_POOL = {}


def _work(job):
    blk, sigma = job
    import bm4d
    pro = bm4d.BM4DProfile(); pro.split_block_extraction = [False, False, True]
    d = np.asarray(bm4d.bm4d(blk, sigma, pro), np.float32)
    if not np.isfinite(d).all(): raise RuntimeError("BM4D returned non-finite values")
    return d


def _pool(procs):
    """one pool per process, started with __main__'s file hidden, so the spawned workers don't rerun the main script
    (tools/stream_sim.py's top level is not under a __main__ guard)"""
    if procs not in _POOL:
        m = sys.modules["__main__"]; f = m.__dict__.pop("__file__", None)
        try: _POOL[procs] = mp.get_context("spawn").Pool(procs)
        finally:
            if f is not None: m.__file__ = f
    return _POOL[procs]


def denoise(t, sigma, procs=16):
    from . import compare as cdc
    gpu = type(t).__module__.startswith("cupy")
    if gpu:
        import cupy as cp; x = cp.asnumpy(t).astype(np.float32, copy=False)
    else: x = np.asarray(t, np.float32)
    Z, Y, X = x.shape; gy, gx = cdc.spans(Y, min(BY, Y), OVERLAP), cdc.spans(X, min(BX, X), OVERLAP)
    jobs = [(np.ascontiguousarray(x[:, y0:y1, x0:x1]), float(sigma)) for y0, y1, _ in gy for x0, x1, _ in gx]
    out = np.zeros_like(x); i = 0
    for d in _pool(procs).imap(_work, jobs):
        (y0, y1, wy), (x0, x1, wx) = gy[i // len(gx)], gx[i % len(gx)]
        out[:, y0:y1, x0:x1] += d * wy[None, :, None] * wx[None, None, :]; i += 1
    return cp.asarray(out) if gpu else out
