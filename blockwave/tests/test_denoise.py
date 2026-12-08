"""The blockwave denoiser on a synthetic noisy volume (noise 1 in T units): every preset and filter reduces the error
against the truth, keeps the shape and gives finite values; the tensor-core and FP32 filters agree."""
import numpy as np
import pytest

from conftest import smooth_volume

pytest.importorskip("cupy")


@pytest.fixture(scope="module")
def data(gpu):
    import cupy as cp
    truth = smooth_volume((48, 128, 128), seed=3); rs = np.random.RandomState(4)
    return cp.asarray(truth), cp.asarray(truth + rs.randn(*truth.shape).astype(np.float32))


def _rmse(a, b):
    import cupy as cp
    return float(cp.sqrt(cp.mean((a - b) ** 2)))


@pytest.mark.parametrize("config", ["balanced", "fast", "full"])
def test_presets(data, config):
    import cupy as cp
    from blockwave import denoiser as denoise
    truth, noisy = data; d = denoise.denoise(noisy, config=config)
    assert d.shape == noisy.shape and bool(cp.isfinite(d).all())
    assert _rmse(d, truth) < 0.75 * _rmse(noisy, truth), config        # balanced: 0.65 on this scene


def test_filters_agree(data):
    from blockwave import denoiser as denoise
    truth, noisy = data
    kw, _ = denoise.settings("balanced")
    a = denoise.run_filter(noisy, denoise.SIGMA, "tcs", **kw); b = denoise.run_filter(noisy, denoise.SIGMA, "fp32", **kw)
    assert _rmse(a, b) < 0.05                    # FP16 tensor-core inputs against FP32: small differences only
    assert abs(_rmse(a, truth) - _rmse(b, truth)) < 0.02


def test_halo():
    from blockwave import denoiser as denoise
    assert denoise.halo("balanced") == 4 and denoise.halo("full") == 8 and denoise.halo("quality") == 8


@pytest.mark.parametrize("level", sorted(__import__("blockwave.denoiser", fromlist=["LEVELS"]).LEVELS))
def test_levels_cover_every_voxel(data, level):
    """every dial level, without flat-skipping (whose fill would hide gaps): no voxel is left uncovered (NaN)"""
    import cupy as cp
    from blockwave import denoiser as DN
    assert bool(cp.isfinite(DN.denoise(data[1], config="balanced", level=level, skip=0)).all())


@pytest.mark.parametrize("step, zstep", [(3, 5), (3, 6), (5, None)])
def test_uncovered_spacing_refused(data, step, zstep):
    """reference spacing larger than the 4-voxel block left NaN planes (the old zstep 6 bug); it's now refused"""
    from blockwave import denoiser as DN
    kw, _ = DN.settings("balanced", skip=0); kw.update(step=step, zstep=zstep)
    with pytest.raises(ValueError, match="uncovered"):
        DN.run_filter(data[1], DN.SIGMA, **kw)


def test_quality_preset_zstep6(data):
    """zstep 6 is fine with 8-plane blocks (the quality preset)"""
    import cupy as cp
    from blockwave import denoiser as DN
    assert bool(cp.isfinite(DN.denoise(data[1], config="quality", skip=0)).all())
