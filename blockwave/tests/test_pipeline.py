"""blockwave.pipeline: a camera stream, an array, TIFF and zarr files, and a store written in parts all give the same store
(to the denoiser's run-to-run float differences, which can move a coefficient across a quantizer step), within the bound
of the denoised data; a stream of unknown length gets its shape at close()."""
import json
import numpy as np
import pytest

pytest.importorskip("cupy")
Z, Y, X = 200, 136, 200                                         # not multiples of 64


def _data():
    rs = np.random.default_rng(0); zz, yy, xx = np.mgrid[:Z, :Y, :X]
    e = 3 + 40 * np.exp(-((yy - 68) ** 2 + (xx - 100) ** 2) / 300) * (1 + 0.5 * np.sin(zz / 9))
    off = (34 + rs.normal(0, 0.5, (Y, X))).astype(np.float32); rn = np.full((Y, X), 2.6, np.float32); rn[rs.random((Y, X)) < .03] = 9
    raw = np.clip(np.rint(off + (rs.poisson(e) + rs.normal(0, 1, e.shape) * rn) / 0.72), 0, 65535).astype(np.uint16)
    return raw, off, rn


def _read(path, level=0):
    from blockwave import store as S
    z = -(-Z // 2 ** level)
    return np.concatenate([S.read_slab(f"{path}/{level}", k, gpu=False) for k in range(-(-z // 64))])[:z, :-(-Y // 2 ** level), :-(-X // 2 ** level)]


def test_inputs_agree(gpu, tmp_path):
    import cupy as cp
    from blockwave import pipeline as P
    raw, off, rn = _data(); cam = P.Camera(0.72, offset_map=off, read_noise_map=rn); kw = dict(gpu=gpu, levels=1)
    P.write_store(raw, str(tmp_path / "array.zarr"), cam, **kw)
    with P.Stream(str(tmp_path / "stream.zarr"), (Y, X), cam, planes=Z, **kw) as s:
        for f in raw: s.push(f)
    with P.Stream(str(tmp_path / "unknown.zarr"), (Y, X), cam, background=True, **kw) as s:
        for i in range(0, Z, 7): s.push(cp.asarray(raw[i:i + 7]))
    names = ["stream", "unknown"]
    tifffile = pytest.importorskip("tifffile"); tifffile.imwrite(tmp_path / "in.tif", raw)
    P.write_store(str(tmp_path / "in.tif"), str(tmp_path / "tif.zarr"), cam, **kw); names.append("tif")
    P.create_store(str(tmp_path / "parts.zarr"), raw.shape, cam, levels=1); m = P.part_planes(1)
    for z0 in range(0, Z, m): P.write_store(raw, str(tmp_path / "parts.zarr"), cam, z_range=(z0, min(Z, z0 + m)), create=False, **kw)
    names.append("parts")

    d = P.denoise(raw, cam, units="T", gpu=gpu)
    ref = _read(tmp_path / "array.zarr")
    assert float(np.abs(ref - d).max()) <= 1.0 + 1e-4                                  # the bound
    for n in names:
        x = _read(tmp_path / f"{n}.zarr")
        assert float(np.abs(x - d).max()) <= 1.0 + 1e-3, n                              # each within the bound
        assert float(np.abs(x - ref).max()) < 0.5 and float((np.abs(x - ref) > 1e-3).mean()) < 0.2, n   # the same store, to run-to-run noise
        assert json.load(open(tmp_path / f"{n}.zarr" / "1" / "zarr.json"))["shape"] == [-(-Z // 2), -(-Y // 2), -(-X // 2)], n


def test_stream_checks(gpu, tmp_path):
    from blockwave import pipeline as P
    raw, off, rn = _data(); cam = P.Camera(0.72, 34.0, 2.6)
    s = P.Stream(str(tmp_path / "s.zarr"), (Y, X), cam, planes=Z, gpu=gpu, levels=0)
    with pytest.raises(AssertionError): s.push(raw[:2, :10])                            # wrong frame size
    s.push(raw[:100])
    with pytest.raises(ValueError): s.close()                                          # fewer planes than announced
    with pytest.raises(AssertionError): P.write_store(raw, str(tmp_path / "p.zarr"), cam, gpu=gpu, levels=1, z_range=(64, 200), create=False)


def test_arrays_in_out(gpu, tmp_path):
    """blockwave.denoise / compress / decompress: arrays in, arrays out; the bound holds against the denoised volume, the
    GPU and CPU decoders agree bit for bit, and the byte string (and save / load) round-trips"""
    import blockwave
    raw, off, rn = _data(); cam = blockwave.Camera(0.72, offset_map=off, read_noise_map=rn)
    dT = blockwave.denoise(raw, cam, units="T", gpu=gpu)
    for b in (0.25, 1.0):
        c = blockwave.compress(dT, cam, bound=b, denoise=False, units="T", gpu=gpu)
        g = blockwave.decompress(c, units="T", gpu=gpu)
        assert g.shape == raw.shape and float(np.abs(g - dT).max()) <= b
        assert np.array_equal(g, blockwave.decompress(c.to_bytes(), units="T", gpu=None)), "CPU decode != GPU decode"
    c = blockwave.compress(raw, cam, bound=1.0, gpu=gpu)                                # denoised and coded in one call
    assert float(np.abs(blockwave.decompress(c, units="T", gpu=gpu) - dT).max()) <= 1.0 + 1e-3
    assert c.ratio() > 20 and blockwave.decompress(c, gpu=gpu).dtype == np.float32
    blockwave.save(str(tmp_path / "v.bw"), dT, cam, bound=1.0, denoise=False, units="T", gpu=gpu)
    assert float(np.abs(blockwave.load(str(tmp_path / "v.bw"), units="T", gpu=gpu) - dT).max()) <= 1.0


def test_record_simulated(gpu, tmp_path):
    """blockwave.ingest: the simulated camera through BlockRecorder into a store with a pyramid; sustained, verified"""
    from blockwave.ingest import BlockRecorder, RecorderConfig, SimulatedCameraSource
    src = SimulatedCameraSource(shape=(256, 256), fps=200, frames_per_block=32, nblocks=4, mode="copy")
    cfg = RecorderConfig(path=str(tmp_path / "rec.ome.zarr"), bound=1.0, levels=1, gpu=gpu)
    with BlockRecorder(src, cfg) as rec:
        rec.start(frames=160); res = rec.run(status_cb=None)
    assert res["frames"] == 160 and res["sustained"] and res["verify"]["ok"], rec.report(res)
    assert json.load(open(tmp_path / "rec.ome.zarr" / "0" / "zarr.json"))["shape"] == [160, 256, 256]
    assert json.load(open(tmp_path / "rec.ome.zarr" / "1" / "zarr.json"))["shape"] == [80, 128, 128]


def test_blosc_codecs(gpu, tmp_path):
    """codec="lz4" / "lz4hc" / "zstd": every predictor and shuffle holds the bound, and the byte string round-trips"""
    import blockwave
    import blockwave.bytecoder as BC
    raw, off, rn = _data(); cam = blockwave.Camera(0.72, offset_map=off, read_noise_map=rn)
    dT = blockwave.denoise(raw, cam, units="T", gpu=gpu)
    for cn in BC.CNAMES:
        for pr in BC.PREDICTORS:
            for sh in BC.SHUFFLES:
                c = blockwave.compress(dT, cam, bound=0.5, denoise=False, units="T", gpu=gpu, codec=cn, predictor=pr, shuffle=sh)
                g = blockwave.decompress(c.to_bytes(), units="T", gpu=None)
                assert g.shape == raw.shape and float(np.abs(g - dT).max()) <= 0.5 + 1e-5, (cn, pr, sh)
                assert np.array_equal(g, blockwave.decompress(c, units="T", gpu=gpu)), "CPU decode != GPU decode"
    c = blockwave.compress(raw, cam, bound=1.0, gpu=gpu, codec="lz4")
    assert c.cfg["coder"] == "blosc" and c.ratio() > 2
    blockwave.save(str(tmp_path / "v.bw"), dT, cam, bound=1.0, denoise=False, units="T", gpu=gpu, codec="zstd")
    assert float(np.abs(blockwave.load(str(tmp_path / "v.bw"), units="T") - dT).max()) <= 1.0 + 1e-5
