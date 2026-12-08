"""The zarr v3 store (blockwave.store): GPU and CPU reads, pyramid levels, virtual levels, zarr-python through the
registered codec."""
import json, os

import numpy as np
import pytest

from conftest import TRANSFORM, smooth_volume

pytest.importorskip("cupy")


@pytest.fixture(scope="module")
def ZH(gpu):
    from blockwave import store
    return store


def _write(ZH, path, a, bound, **kw):
    import cupy as cp
    w = ZH.Writer(str(path), a.shape, bound, shard=(64, 128, 128), transform=TRANSFORM, **kw); recs = []
    for z0 in range(0, a.shape[0], 64):
        es = w.encode(z0, cp.ascontiguousarray(a[z0:z0 + 64]))
        recs.append(ZH.from_chunks(es["recon"], w.Yp // 64, w.Xp // 64)[:, :a.shape[1], :a.shape[2]].copy())
    w.close(); return w, recs


def test_store_round_trip(ZH, volume, tmp_path):
    import cupy as cp
    a = cp.asarray(volume); b = 1.0; Y, X = a.shape[1:]
    w, recs = _write(ZH, tmp_path / "s", a, b, levels=1)
    assert w.bytes < a.size * 2 / 4                                       # at least 4x on smooth data
    meta = json.load(open(tmp_path / "s" / "0" / "zarr.json"))
    assert meta["codecs"][0]["configuration"]["codecs"][0]["name"] == "blockwave.wavelet"
    assert "blockwave" in meta["attributes"]
    for cz in (0, 1):
        g = ZH.read_slab(str(tmp_path / "s" / "0"), cz, gpu=True)[:, :Y, :X]
        assert bool((g == recs[cz]).all()), "GPU read != encoder reconstruction"
        assert float(cp.abs(g - a[cz * 64:(cz + 1) * 64]).max()) <= b
        c = ZH.read_slab(str(tmp_path / "s" / "0"), cz, gpu=False)[:, :Y, :X]
        assert np.array_equal(c, cp.asnumpy(g)), "CPU read != GPU read"
    l1 = ZH.read_slab(str(tmp_path / "s" / "1"), 0, gpu=True); m = ZH._down2(cp.asarray(volume)[:, :Y // 2 * 2, :X // 2 * 2])
    ny, nx = m.shape[1:]
    assert float(cp.abs(l1[:, :ny, :nx] - m).max()) <= b + 1e-5             # level 1 within its bound of the exact 2x mean


def test_zarr_python_and_units(ZH, volume, tmp_path):
    zarr = pytest.importorskip("zarr")
    import cupy as cp
    a = cp.asarray(volume); w, recs = _write(ZH, tmp_path / "s", a, 1.0)
    ZH.register_zarr_codec("T"); z = zarr.open_group(str(tmp_path / "s"), mode="r")["0"][:]
    assert np.array_equal(z, cp.asnumpy(cp.concatenate(recs, 0)))
    ZH.register_zarr_codec("e"); ze = zarr.open_group(str(tmp_path / "s"), mode="r")["0"][:64]
    assert np.allclose(ze, cp.asnumpy(ZH.Transform(**TRANSFORM)(recs[0], "e")), atol=1e-3)
    ZH.register_zarr_codec("T")


@pytest.mark.parametrize("shape", [(8 * 64, 256, 256), (7 * 64, 200, 184)])
def test_virtual_level(ZH, tmp_path, shape):
    """level 1 not stored: read as the exact 2x2x2 mean of level 0; level 2 within its bound of level 1's mean"""
    import cupy as cp
    a = cp.asarray(smooth_volume(shape, seed=1)); b = 1.0; p = tmp_path / "v"
    w = ZH.Writer(str(p), a.shape, b, levels=2, virtual=1, shard=(64, 128, 128), pyramid_from="recon")
    for z0 in range(0, shape[0], 64): w.encode(z0, cp.ascontiguousarray(a[z0:z0 + 64]))
    w.close()
    assert not os.path.exists(p / "1" / "c")                              # level 1 stores no chunks
    ns = shape[0] // 64; l1 = ZH.read_slab(str(p / "1"), 0, gpu=True)
    h = [ZH._down2(ZH.read_slab(str(p / "0"), s, gpu=True)) for s in (0, 1)]
    assert bool((l1 == ZH._fit(cp.concatenate(h, 0), l1.shape[1], l1.shape[2])).all())
    assert np.allclose(ZH.read_slab(str(p / "1"), 0, gpu=False), cp.asnumpy(l1), atol=1e-5)
    l1b = ZH.read_slab(str(p / "1"), 1, gpu=True) if ns > 2 else None
    if l1b is not None:
        m2 = ZH._down2(cp.concatenate([l1, l1b], 0)); l2 = ZH.read_slab(str(p / "2"), 0, gpu=True)
        Y2, X2 = -(-shape[1] // 4), -(-shape[2] // 4); ny, nx = min(m2.shape[1], Y2), min(m2.shape[2], X2)
        assert float(cp.abs(l2[:, :ny, :nx] - m2[:, :ny, :nx]).max()) <= b + 1e-5
