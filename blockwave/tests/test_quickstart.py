"""The README's quick start, end to end on synthetic raw frames: DN -> T units -> denoise -> wavelet store with a pyramid ->
read back in DN (GPU decoder) and through zarr-python (CPU decoder)."""
import numpy as np
import pytest

pytest.importorskip("cupy")


def test_quickstart(gpu, tmp_path):
    import cupy as cp
    from blockwave import denoiser as denoise, store
    rs = np.random.RandomState(0); gain, offset, rn = 0.73, 34.0, 2.6               # e-/DN, DN, e-
    yy, xx = np.mgrid[:200, :260]; scene = 20 + 200 * np.exp(-((yy - 100) ** 2 + (xx - 130) ** 2) / 800.0)   # electrons
    e = rs.poisson(np.broadcast_to(scene, (128, 200, 260))) + rs.randn(128, 200, 260) * rn
    raw = np.clip(np.rint(offset + e / gain), 0, 65535).astype(np.uint16)

    tr = store.Transform(gain, offset, rn)
    t = tr.forward(cp.asarray(raw))                                                   # T units, noise ~1
    d = denoise.denoise(t, config="balanced")
    w = store.Writer(str(tmp_path / "out.ome.zarr"), d.shape, 1.0, levels=2, transform=tr.cfg())
    for z0 in range(0, d.shape[0], 64): w.encode(z0, d[z0:z0 + 64])
    w.close()

    x = store.read_slab(str(tmp_path / "out.ome.zarr" / "0"), 0, gpu=True, units="T")[:, :200, :260]
    assert float(cp.abs(x - d[:64]).max()) <= 1.0 + 1e-4                              # the bound, in noise units
    dn = store.read_slab(str(tmp_path / "out.ome.zarr" / "0"), 0, gpu=True, units="DN")[:, :200, :260]
    truth = offset + scene / gain
    assert float(cp.abs(cp.mean(dn, 0) - cp.asarray(truth)).mean()) < 2.0             # close to the noise-free scene, in DN

    zarr = pytest.importorskip("zarr"); store.register_zarr_codec("DN")
    z = zarr.open_group(str(tmp_path / "out.ome.zarr"), mode="r")
    assert np.allclose(z["0"][:64], cp.asnumpy(dn), atol=1e-3) and z["2"].shape == (32, 50, 65)
