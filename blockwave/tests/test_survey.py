"""tools/survey.py: the coded size it measures, without writing, matches the full-resolution level that
pipeline.compress writes (one tile = the whole frame), and tiling with a margin changes it only slightly; a stopped run
resumes from its record."""
import json
import numpy as np
import pytest

pytest.importorskip("cupy")
Z, Y, X = 136, 200, 264


def _stack(path):
    rs = np.random.default_rng(1); zz, yy, xx = np.mgrid[:Z, :Y, :X]
    e = 2 + 60 * np.exp(-((yy - 90) ** 2 + (xx - 150) ** 2) / 400) * (1 + 0.5 * np.sin(zz / 7))
    raw = np.clip(np.rint(34 + (rs.poisson(e) + rs.normal(0, 2.6, e.shape)) / 0.72), 0, 65535).astype(np.uint16)
    np.save(path, raw); return raw


def _run(src, rec, gpu, *extra):
    import survey
    survey.main([str(src), "--gain", "0.72", "--offset", "34", "--read-noise", "2.6", "--gpu", str(gpu), "--record", str(rec), *extra])
    lines = [json.loads(l) for l in open(rec)]
    return lines, lines[-1]


def test_survey_matches_store(gpu, tmp_path):
    from blockwave import pipeline as P
    raw = _stack(tmp_path / "s.npy")
    st = P.write_store(raw, str(tmp_path / "s.zarr"), P.Camera(0.72, 34.0, 2.6), levels=0, gpu=gpu)
    _, one = _run(tmp_path / "s.npy", tmp_path / "one.jsonl", gpu, "--tile", "320")
    assert one["raw_bytes"] == raw.nbytes and one["slabs"] == one["of"] == 3
    assert abs(one["coded_bytes"] / st["bytes"] - 1) < 0.01, (one["coded_bytes"], st["bytes"])     # the store's level 0, to run-to-run noise
    _, tiled = _run(tmp_path / "s.npy", tmp_path / "tiled.jsonl", gpu, "--tile", "128", "--margin", "16")
    assert abs(tiled["coded_bytes"] / one["coded_bytes"] - 1) < 0.03
    cm = np.load(tmp_path / "tiled_chunks.npy"); r = np.load(tmp_path / "tiled_ratio.npy")
    assert cm.shape == r.shape == (3, 4, 5) and cm.min() > 0 and np.isfinite(r).all()        # (slabs, chunk rows, chunk columns)
    slabs = [json.loads(l) for l in open(tmp_path / "tiled.jsonl") if '"kind": "slab"' in l]
    idx = {l["coded_bytes"] - int(cm[l["slab"]].sum()) for l in slabs}; assert len(idx) == 1        # the rest is the shard index
    assert r[0, 0, 0] == np.float32(64 ** 3 * 2 / cm[0, 0, 0])                                 # an inside chunk
    assert r[2, 3, 4] == np.float32((Z - 128) * (Y - 192) * (X - 256) * 2 / cm[2, 3, 4])      # an edge chunk: its voxels only


def test_survey_resumes(gpu, tmp_path):
    _stack(tmp_path / "s.npy"); rec = tmp_path / "r.jsonl"
    _run(tmp_path / "s.npy", rec, gpu, "--z-range", "0", "64")
    lines = [json.loads(l) for l in open(rec)]
    lines = [l for l in lines if l["kind"] != "total"]; open(rec, "w").write("".join(json.dumps(l) + "\n" for l in lines))
    out, tot = _run(tmp_path / "s.npy", rec, gpu)
    assert [l["slab"] for l in out if l["kind"] == "slab"] == [0, 1, 2] and tot["slabs"] == 3
    with pytest.raises(SystemExit):
        _run(tmp_path / "s.npy", rec, gpu, "--bound", "2")                                  # other settings: refused


def test_survey_store_matches_compress(gpu, tmp_path):
    """--store writes the same store as pipeline.compress (same shards and levels): every level decodes to within twice
    the bound of compress's (each is within the bound of the same means) and the sizes agree"""
    from blockwave import pipeline as P, store as S
    raw = _stack(tmp_path / "s.npy")
    ref = P.write_store(raw, str(tmp_path / "ref.zarr"), P.Camera(0.72, 34.0, 2.6), levels=2, gpu=gpu, shard=(64, 128, 128))
    _, tot = _run(tmp_path / "s.npy", tmp_path / "w.jsonl", gpu, "--tile", "128", "--margin", "16", "--store", str(tmp_path / "w.zarr"), "--levels", "2")
    assert abs(tot["store_bytes"] / ref["bytes"] - 1) < 0.05, (tot["store_bytes"], ref["bytes"])
    for n in range(3):
        m = S.open_meta(str(tmp_path / "ref.zarr" / str(n)))[0]; mw = S.open_meta(str(tmp_path / "w.zarr" / str(n)))[0]
        assert m["shape"] == mw["shape"] and m["chunk_grid"] == mw["chunk_grid"] and m["codecs"] == mw["codecs"]
        Z, Y, X = m["shape"]
        for cz in range(-(-Z // 64)):
            a = S.read_slab(str(tmp_path / "ref.zarr" / str(n)), cz).get()[:, :Y, :X]; b = S.read_slab(str(tmp_path / "w.zarr" / str(n)), cz).get()[:, :Y, :X]
            nz = min(64, Z - 64 * cz); a, b = a[:nz], b[:nz]
            assert np.abs(a - b).max() <= 2.0 + 0.2, (n, cz, np.abs(a - b).max())      # + run-to-run denoiser noise and margin effects
            assert np.abs(a - b).mean() < 0.2, (n, cz, np.abs(a - b).mean())
