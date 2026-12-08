"""The frozen-bitstream inputs: fixed volumes in T units (numpy only, the same on every machine) and how they are coded."""
import hashlib

import numpy as np

CASES = {                                     # name: (seed, kind, bound)
    "smooth_b1": (1, "smooth", 1.0),
    "smooth_b025": (1, "smooth", 0.25),
    "spots_b1": (2, "spots", 1.0),
    "flat_b1": (3, "flat", 1.0),             # mostly constant chunks
    "noise_b05": (4, "noise", 0.5),          # incompressible: many outliers
}


def volume(seed, kind, shape=(64, 128, 192)):
    """float32 (64, Y, X) in T units, built with integer-seeded numpy only"""
    rs = np.random.default_rng(seed); z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]].astype(np.float64)
    if kind == "smooth": v = 6 + 4 * np.sin(x / 9) * np.cos(y / 13) + 2 * np.sin(z / 7)
    elif kind == "spots":
        v = np.full(shape, 4.0)
        for _ in range(60):
            c = rs.uniform(0, 1, 3) * shape; s = rs.uniform(1.5, 4); a = rs.uniform(5, 40)
            v += a * np.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * s * s))
    elif kind == "flat": v = np.full(shape, 3.3); v[20:30, 40:60, 50:90] += 12
    else: v = 8 + rs.normal(0, 3, shape)
    return np.ascontiguousarray(v, np.float32)


def sha(b): return hashlib.sha256(bytes(b)).hexdigest()
