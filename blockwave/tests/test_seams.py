"""Seam options: finer steps on the coarse wavelet levels (qscale; decoders bit-identical, bound kept) and lapped chunks
(blend weights sum to 1; read_slab and the per-chunk blend of tools/neuroglancer_visualization.py agree; a lapped store written by
python tools/survey.py stays within the bound of the denoised data at every level; a stopped lapped run resumes from its saved
state)."""
import json
import numpy as np
import pytest

from conftest import smooth_volume

pytest.importorskip("cupy")
QS = dict(from_level=4, factor=0.25)


def test_qscale_codec(gpu):
    import cupy as cp
    from blockwave import wavelet as W, wavelet_rc as WR, store as S
    x = cp.asarray(smooth_volume((64, 128, 192), noise=0.5)); cfg = dict(e=1.0, qscale=QS, **WR.cfg_rc())
    es = WR.encode_slab(x, 1.0, qscale=QS); plain = WR.encode_slab(x, 1.0)
    blobs = [es["blobs"][es["boff"][i]:es["boff"][i + 1]].tobytes() for i in range(es["n"])]
    assert bool((W.decode_blobs_gpu(blobs, cfg) == es["recon"]).all()), "GPU decode != encoder reconstruction"
    for k in (0, 2, es["n"] - 1):
        assert np.array_equal(W.decode_chunk_cpu(blobs[k], cfg), cp.asnumpy(es["recon"][k * 64:(k + 1) * 64])), k
    err = S.from_chunks(es["recon"], 2, 3) - x
    assert float(cp.abs(err).max()) <= 1.0
    assert not bool((es["recon"] == plain["recon"]).all())                         # the setting changes the coding
    assert not bool((W.decode_blobs_gpu(blobs, dict(e=1.0, **WR.cfg_rc())) == es["recon"]).all())   # and need the setting to decode


def test_lap_blend_helpers():
    from blockwave import store as S
    m = 2; G = 64 - 2 * m; n = 4
    pos = np.zeros(n * G + 2 * m)
    for i in range(n): pos[i * G:i * G + 64] += S.lap_weights(i, n, m)
    assert np.allclose(pos[m:m + n * G], 1)                                        # a partition of unity inside the array
    rs = np.random.default_rng(0); nb = (3, 2, 4); blocks = rs.normal(size=nb + (64, 64, 64)).astype(np.float32)
    lay = S.lap_layer(blocks, 0, nb[0], m, np)
    for idx in [(0, 0, 0), (1, 1, 2), (2, 1, 3), (1, 0, 1)]:
        c = S.lap_chunk(lambda j: blocks[j], idx, nb, m)
        ref = lay[idx[0] * G + m:idx[0] * G + m + G, idx[1] * G + m:idx[1] * G + m + G, idx[2] * G + m:idx[2] * G + m + G]
        assert np.allclose(c, ref, atol=1e-5), idx


Z, Y, X = 136, 200, 264


def _stack(path):
    rs = np.random.default_rng(1); zz, yy, xx = np.mgrid[:Z, :Y, :X]
    e = 2 + 60 * np.exp(-((yy - 90) ** 2 + (xx - 150) ** 2) / 400) * (1 + 0.5 * np.sin(zz / 7))
    raw = np.clip(np.rint(34 + (rs.poisson(e) + rs.normal(0, 2.6, e.shape)) / 0.72), 0, 65535).astype(np.uint16)
    np.save(path, raw); return raw


def _survey(src, rec, gpu, *extra):
    import survey
    survey.main([str(src), "--gain", "0.72", "--offset", "34", "--read-noise", "2.6", "--gpu", str(gpu), "--record", str(rec), *extra])
    return [json.loads(l) for l in open(rec)]


def _means(d, n):
    for _ in range(n):
        z, y, x = d.shape; d = np.pad(d, ((0, z % 2), (0, y % 2), (0, x % 2)), mode="edge")
        d = d.reshape(d.shape[0] // 2, 2, d.shape[1] // 2, 2, d.shape[2] // 2, 2).mean((1, 3, 5))
    return d


def _read_all(path, G):
    from blockwave import store as S
    m = S.open_meta(path)[0]; Zl, Yl, Xl = m["shape"]
    return np.concatenate([S.read_slab(path, cz).get() for cz in range(-(-Zl // G))])[:Zl, :Yl, :Xl]


def test_survey_lapped_store(gpu, tmp_path):
    from blockwave import pipeline as P, store as S
    import neuroglancer_visualization as serve
    raw = _stack(tmp_path / "s.npy"); ref = P.denoise(raw, P.Camera(0.72, 34.0, 2.6), units="T", gpu=gpu)
    lines = _survey(tmp_path / "s.npy", tmp_path / "w.jsonl", gpu, "--tile", "120", "--store", str(tmp_path / "w.zarr"), "--levels", "2", "--seams", "overlap")
    tot = lines[-1]; assert tot["slabs"] == tot["of"] == 3
    assert not (tmp_path / "w.zarr" / "state").exists()                           # removed when finished
    for n in range(3):
        p = str(tmp_path / "w.zarr" / str(n)); m, shard, cfg = S.open_meta(p)
        assert cfg["lap"] == 2 and m["codecs"][0]["configuration"]["chunk_shape"] == [60, 60, 60]
        got = _read_all(p, 60); want = _means(ref, n)[:got.shape[0], :got.shape[1], :got.shape[2]]
        assert got.shape == tuple(m["shape"])
        assert np.abs(got - want).max() <= 1.0 + 0.25, (n, np.abs(got - want).max())   # + tile margins / run-to-run denoiser noise
        assert np.abs(got - want).mean() < 0.15
    # the server's per-chunk blend = read_slab's
    a = serve.Arr(str(tmp_path / "w.zarr" / "0")); full = _read_all(str(tmp_path / "w.zarr" / "0"), 60)
    blk = lambda j: S.decode_chunk_cpu(a.blob(*j), a.cfg)
    for idx in [(0, 0, 0), (1, 2, 3), (2, 3, 4)]:
        c = S.lap_chunk(blk, idx, a.n, a.m); s = tuple(slice(i * 60, i * 60 + 60) for i in idx)
        ref_c = full[s]; assert np.allclose(c[:ref_c.shape[0], :ref_c.shape[1], :ref_c.shape[2]], ref_c, atol=1e-4), idx


def test_survey_lapped_resume(gpu, tmp_path, monkeypatch):
    import survey
    _stack(tmp_path / "s.npy"); args = ("--tile", "120", "--store", str(tmp_path / "w.zarr"), "--levels", "1", "--seams", "overlap")
    real = survey.TiledStore.slab_done

    def stop_at_2(self, cz, last=False):
        if cz == 2: raise KeyboardInterrupt
        return real(self, cz, last)
    monkeypatch.setattr(survey.TiledStore, "slab_done", stop_at_2)
    with pytest.raises(KeyboardInterrupt): _survey(tmp_path / "s.npy", tmp_path / "w.jsonl", gpu, *args)
    assert survey.TiledStore.saved(str(tmp_path / "w.zarr")) == 2                 # saved after slabs 0-1 (2^levels)
    monkeypatch.setattr(survey.TiledStore, "slab_done", real)
    lines = _survey(tmp_path / "s.npy", tmp_path / "w.jsonl", gpu, *args)
    assert [l["slab"] for l in lines if l["kind"] == "slab"] == [0, 1, 2] and lines[-1]["slabs"] == 3
    _survey(tmp_path / "s.npy", tmp_path / "f.jsonl", gpu, "--tile", "120", "--store", str(tmp_path / "f.zarr"), "--levels", "1", "--seams", "overlap")
    for n in range(2):
        a, b = _read_all(str(tmp_path / "w.zarr" / str(n)), 60), _read_all(str(tmp_path / "f.zarr" / str(n)), 60)
        assert np.abs(a - b).max() <= 2.0 + 0.2 and np.abs(a - b).mean() < 0.05, (n, np.abs(a - b).max(), np.abs(a - b).mean())


def test_compress_fine_coarse(gpu, tmp_path):
    from blockwave import pipeline as P, store as S
    raw = _stack(tmp_path / "s.npy"); cam = P.Camera(0.72, 34.0, 2.6)
    ref = P.denoise(raw, cam, units="T", gpu=gpu)
    P.write_store(raw, str(tmp_path / "q.zarr"), cam, levels=1, gpu=gpu, seams="fine-coarse")
    assert S.open_meta(str(tmp_path / "q.zarr" / "0"))[2]["qscale"] == QS
    got = _read_all(str(tmp_path / "q.zarr" / "0"), 64)
    assert np.abs(got - ref).max() <= 1.0 + 0.05
    with pytest.raises(AssertionError): P.write_store(raw, str(tmp_path / "o.zarr"), cam, gpu=gpu, seams="overlap")
