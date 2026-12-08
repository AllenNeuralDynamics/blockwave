"""Shared fixtures. GPU tests use one GPU: BLOCKWAVE_TEST_GPU (nvidia-smi index), else the last GPU (on a 2-GPU workstation
that's usually not the display card), with CuPy's memory pool capped at 3 GiB. They are skipped without CuPy or a GPU."""
import os

import numpy as np
import pytest

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _gpu_index():
    try:
        import cupy as cp
        n = cp.cuda.runtime.getDeviceCount()
    except Exception:
        return None
    if n == 0: return None
    return int(os.environ.get("BLOCKWAVE_TEST_GPU", n - 1))


GPU = _gpu_index()
needs_gpu = pytest.mark.skipif(GPU is None, reason="needs CuPy and a CUDA GPU")


@pytest.fixture(scope="session")
def gpu():
    if GPU is None: pytest.skip("needs CuPy and a CUDA GPU")
    import cupy as cp
    cp.cuda.Device(GPU).use(); cp.get_default_memory_pool().set_limit(size=3 * 2 ** 30)
    return GPU


def smooth_volume(shape, seed=0, noise=0.0):
    """denoised-looking data in T units: smooth structure (amplitude ~30) on a level of 12, a flat corner, optional noise"""
    from scipy.ndimage import gaussian_filter
    rs = np.random.RandomState(seed)
    x = gaussian_filter(rs.randn(*shape), 2) * 30 + rs.randn(*shape) * 0.3 + 12
    x[:, :64, :64] = 5.0
    if noise: x = x + rs.randn(*shape) * noise
    return x.astype(np.float32)


@pytest.fixture(scope="session")
def volume():
    """(128, 200, 260) float32: two chunk layers in z, partial chunks in y and x"""
    return smooth_volume((128, 200, 260))


TRANSFORM = dict(gain=0.73, offset=33.9, read_noise=2.64)


# the scripts in tools/ (calibration, comparison, survey, simulator, viewer) are imported by their tests from there
TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
import sys  # noqa: E402
if TOOLS not in sys.path: sys.path.insert(0, TOOLS)
