"""blockwave with numpy arrays in and out: denoise only, compress (denoise + code), decompress, and a file of the coded
bytes. No store, no zarr. Runs on a synthetic volume (raw camera counts, uint16 DN).

    python examples/arrays.py
    python examples/arrays.py --gpu 1

The bound is in noise units: every voxel of the decompressed volume is within it of the denoised volume (in T units,
where the camera noise is about 1 at every brightness). Results come back in DN, electrons ("e") or T units.
"""
import argparse
import os
import tempfile

import numpy as np

import blockwave


def synthetic(shape=(128, 256, 256), gain=0.72, offset=34.0, read_noise=2.6, seed=0):
    """raw DN: blobs and a faint background, with Poisson (shot) noise and Gaussian read noise"""
    rs = np.random.default_rng(seed); z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]].astype(np.float32)
    e = 3 + 2 * np.sin(x / 31) * np.cos(y / 41)                                       # background, electrons
    for _ in range(40):
        c = rs.uniform(0, 1, 3) * shape; s = rs.uniform(2, 5)
        e += rs.uniform(20, 120) * np.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * s * s))
    dn = offset + (rs.poisson(e) + rs.normal(0, read_noise, shape)) / gain
    return np.clip(np.rint(dn), 0, 65535).astype(np.uint16)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--gpu", type=int, default=0); a = p.parse_args()
    cam = blockwave.Camera(gain=0.72, offset=34.0, read_noise=2.6)     # e-/DN, DN, e- (or Camera.from_calibration(...))
    raw = synthetic()
    print(f"raw: {raw.shape} {raw.dtype}, {raw.nbytes / 1e6:.1f} MB")

    # 1. denoise only: array in, array out
    den = blockwave.denoise(raw, cam, units="DN", gpu=a.gpu)                          # float32, same shape
    print(f"denoised: {den.dtype}, mean {den.mean():.2f} DN (raw {raw.mean():.2f})")

    # 2. compress: denoise + code in one call; decompress gives the denoised volume back to within the bound
    for bound in (0.25, 0.5, 1.0):
        c = blockwave.compress(raw, cam, bound=bound, gpu=a.gpu)
        out = blockwave.decompress(c, units="DN", gpu=a.gpu)
        print(f"bound {bound}: {c.nbytes / 1e3:8.1f} kB, ratio {c.ratio():6.1f}, max |out - denoised| "
              f"{np.abs(out - den).max():.3f} DN")

    # 3. code an array that is already denoised (or code raw data without denoising): denoise=False
    dT = blockwave.denoise(raw, cam, units="T", gpu=a.gpu)
    c = blockwave.compress(dT, cam, bound=1.0, denoise=False, units="T", gpu=a.gpu)
    back = blockwave.decompress(c, units="T", gpu=None)                               # gpu=None: the CPU decoder
    print(f"pre-denoised input: ratio {c.ratio():.1f}, max error {np.abs(back - dT).max():.3f} noise units (bound 1)")

    # 4. bytes and files: Compressed.to_bytes() / from_bytes(), or save / load
    path = os.path.join(tempfile.gettempdir(), "blockwave_example.bw")
    blockwave.save(path, raw, cam, bound=1.0, gpu=a.gpu)
    v = blockwave.load(path, units="e", gpu=a.gpu)
    print(f"{path}: {os.path.getsize(path) / 1e3:.1f} kB on disk, loaded {v.shape} in electrons")
    os.remove(path)
