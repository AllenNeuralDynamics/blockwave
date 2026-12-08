"""TIFF in, decoded TIFFs, scores and ratios out, on a small simulated stack; the camera inputs as numbers and as maps.
PureDenoise runs only if PUREDENOISE_JAR and IMAGEJ_JAR name its jars, as they cannot be redistributed."""
import csv, os
import numpy as np
import pytest

for m in ("bm4d", "hdf5plugin", "h5py", "tifffile", "scipy"):
    pytest.importorskip(m)
import tifffile

from compare_pipelines import HeldOut, Model, chunk_shape, compress, flatten_noisy, main, measured_noise, output_names, spans

GAIN, OFFSET, RN = 0.77, 34.0, 3.0
SHAPE = (32, 48, 48)
PURE = os.environ.get("PUREDENOISE_JAR"), os.environ.get("IMAGEJ_JAR")
CAMERA = ["--gain", str(GAIN), "--offset", str(OFFSET), "--read-noise", str(RN)]
FAST = ["--no-score", "--block", "32", "48", "48"]


def _scene(shape=SHAPE):
    z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]]; e = np.full(shape, 4.0)
    for c, a in (((.3, .25, .3), 300), ((.7, .7, .6), 150), ((.5, .5, .8), 500)):
        e += a * np.exp(-((z - c[0] * shape[0]) ** 2 + (y - c[1] * shape[1]) ** 2 + (x - c[2] * shape[2]) ** 2) / (2 * 2.5 ** 2))
    return e


def _take(seed=0, rn=RN, shape=SHAPE):
    r = np.random.default_rng(seed)
    return np.rint(OFFSET + (r.poisson(_scene(shape)) + r.normal(0, 1, shape) * rn) / GAIN).clip(0, 65535).astype(np.uint16)


def _write(tmp_path, stack, name="in.tif"):
    p = str(tmp_path / name); tifffile.imwrite(p, stack); return p


@pytest.mark.parametrize("n,block,overlap", [(32, 128, 16), (129, 128, 16), (300, 128, 16), (1000, 256, 32), (64, 32, 8)])
def test_blocks_cover_the_axis_with_weights_summing_to_1(n, block, overlap):
    total = np.zeros(n)
    for s, e, w in spans(n, block, overlap):
        assert e - s <= block and len(w) == e - s
        total[s:e] += w
    assert np.allclose(total, 1, atol=1e-5)


@pytest.mark.parametrize("e", [0, 2, 10, 100, 1000, 10000])
def test_transform_stabilises_poisson_noise_and_its_inverse_is_unbiased(e):
    """the VST: noise about 1 at every brightness once shot noise and read noise combine, and the mean comes back"""
    m = Model(GAIN, OFFSET, RN); r = np.random.default_rng(1)
    x = OFFSET + (r.poisson(e, 400000) + r.normal(0, RN, 400000)) / GAIN
    t = m.forward(x)
    assert abs(t.std() - 1) < .09
    assert abs(m.inverse(t.mean()) - x.mean()) < .02 * x.std()
    assert abs(float(m.from_mean(m.inverse(t.mean()))) - t.mean()) < 1e-2
    assert np.allclose(m.plain_inverse(t), x, atol=.01 * max(x.std(), 1) + .01)


def test_noise_is_measured():
    m = Model(GAIN, OFFSET, RN); r = np.random.default_rng(2); shape = (64, 128, 128)
    x = OFFSET + (r.poisson(40, shape) + r.normal(0, RN, shape)) / GAIN
    assert abs(measured_noise(m.forward(x)) - 1) < .03


def test_sperr_chunks_stay_cubic_and_the_others_do_not_need_to():
    assert chunk_shape("sperr", (128, 256, 256)) == (128, 128, 128)
    assert chunk_shape("sperr", (64, 256, 256)) == (64, 64, 64)
    assert chunk_shape("sz3", (64, 512, 512)) == (64, 256, 256)
    assert chunk_shape("zfp", (512, 100, 512)) == (128, 100, 256)


@pytest.mark.parametrize("name", ["sperr", "sz3", "zfp"])
def test_compress_keeps_the_shape_and_the_bound(name, tmp_path):
    t = (7 + np.random.default_rng(3).normal(0, .2, (40, 70, 90))).astype(np.float32)   # not whole cubes or tiles
    out, stored, size, _, _ = compress(t, name, 1.0, cube=32, tmp_dir=str(tmp_path))
    assert out.shape == t.shape and np.abs(out - t).max() <= 1.0 + 1e-3
    assert 0 < stored <= size and not os.listdir(tmp_path)                              # the temporary file is gone


def test_output_names():
    assert output_names("a/o.tif", ["bm4d"], ["sperr"], [1.0]) == {("bm4d", "sperr", 1.0): "a/o.tif"}
    n = output_names("o.tif", ["bm4d", "n2v"], ["sperr", "zfp"], [1.0, 2.0])
    assert len(n) == 8 and n["n2v", "zfp", 2.0] == "o_n2v_zfp_e2.tif"


def test_the_score_needs_no_ground_truth():
    """the error of a clean estimate is about 0, of the noisy half about its noise, and an oversmoothed image scores badly"""
    from scipy.ndimage import gaussian_filter
    shape = (64, 96, 96); m = Model(GAIN, OFFSET, RN); truth = m.from_mean(OFFSET + _scene(shape) / GAIN); z = m.forward(_take(shape=shape))
    h = HeldOut(z, RN, m, measured_noise(z))
    assert abs(h.score(truth)["mse"]) < .05
    assert abs(h.score(h.y1)["mse"] - 1.25) < .1
    assert h.score(gaussian_filter(truth, 3))["mse_foreground"] > 5 * max(h.score(truth)["mse_foreground"], .1)


def test_bm4d_end_to_end_all_compressors(tmp_path, capsys):
    stack = _take(); src = _write(tmp_path, stack); dst = str(tmp_path / "out.tif")
    assert main([src, dst, *CAMERA, "--denoiser", "bm4d", "--block", "32", "32", "32", "--overlap", "8"]) == 0
    text = capsys.readouterr().out
    truth = OFFSET + _scene() / GAIN
    for name in ("sperr", "sz3", "zfp"):
        out = tifffile.imread(str(tmp_path / f"out_{name}.tif"))
        assert out.shape == SHAPE and out.dtype == np.uint16
        assert ((out.astype(float) - truth) ** 2).mean() < .5 * ((stack.astype(float) - truth) ** 2).mean()
        assert abs(float(out.mean()) - float(stack.mean())) < 1
    assert "ratio as a file" in text
    rows = list(csv.DictReader(open(tmp_path / "out_results.csv")))
    assert len(rows) == 3 and all(float(r["ratio_file"]) > 1 and r["mse"] != "" for r in rows)


def test_noise2void_runs_on_the_stack(tmp_path):
    pytest.importorskip("careamics")
    stack = _take(shape=(32, 64, 72)); src = _write(tmp_path, stack)
    assert main([src, str(tmp_path / "o.tif"), *CAMERA, "--denoiser", "n2v", "--compressor", "sperr", "--no-score", "--n2v-epochs", "1", "--n2v-steps", "4", "--n2v-patch", "16", "32"]) == 0
    assert tifffile.imread(str(tmp_path / "o.tif")).shape == stack.shape


@pytest.mark.skipif(not all(PURE), reason="PUREDENOISE_JAR and IMAGEJ_JAR not set")
def test_puredenoise_keeps_the_orientation_and_removes_noise(tmp_path):
    stack = _take(shape=(32, 48, 64)); src = _write(tmp_path, stack)
    assert main([src, str(tmp_path / "o.tif"), *CAMERA, "--denoiser", "puredenoise", "--compressor", "zfp", "--error-bound", ".1", "--no-score",
                 "--puredenoise-jar", PURE[0], "--imagej-jar", PURE[1]]) == 0
    out = tifffile.imread(str(tmp_path / "o.tif")).astype(float); truth = OFFSET + _scene((32, 48, 64)) / GAIN
    assert out.shape == stack.shape and ((out - truth) ** 2).mean() < .5 * ((stack.astype(float) - truth) ** 2).mean()
    assert abs(out.mean() - stack.mean()) < 1


def test_offset_map_removes_the_fixed_pattern(tmp_path):
    pattern = np.random.default_rng(4).normal(0, 6, SHAPE[1:]).astype(np.float32)
    stack = np.rint(_take().astype(np.float32) + pattern).astype(np.uint16)
    src = _write(tmp_path, stack); np.save(tmp_path / "off.npy", OFFSET + pattern)
    common = ["--gain", str(GAIN), "--read-noise", str(RN), "--denoiser", "bm4d", "--compressor", "sperr", *FAST]
    assert main([src, str(tmp_path / "a.tif"), *common, "--offset", str(OFFSET)]) == 0
    assert main([src, str(tmp_path / "b.tif"), *common, "--offset", str(tmp_path / "off.npy")]) == 0
    bg = _scene() < 8; truth = OFFSET + _scene() / GAIN
    err = lambda p: float(((tifffile.imread(str(tmp_path / p)).astype(float) - truth)[bg] ** 2).mean())
    assert err("b.tif") < .3 * err("a.tif")


def test_read_noise_map_quiets_the_noisy_pixels(tmp_path):
    r = np.random.default_rng(5); rn = np.full(SHAPE[1:], RN, np.float32); bad = r.random(SHAPE[1:]) < .02; rn[bad] = 30
    src = _write(tmp_path, _take(rn=rn)); np.save(tmp_path / "rn.npy", rn)
    common = ["--gain", str(GAIN), "--offset", str(OFFSET), "--denoiser", "bm4d", "--compressor", "sperr", *FAST]
    assert main([src, str(tmp_path / "a.tif"), *common, "--read-noise", str(RN)]) == 0
    assert main([src, str(tmp_path / "b.tif"), *common, "--read-noise", str(tmp_path / "rn.npy")]) == 0
    truth = OFFSET + _scene() / GAIN
    err = lambda p: float(((tifffile.imread(str(tmp_path / p)).astype(float) - truth)[:, bad] ** 2).mean())
    assert err("b.tif") < .5 * err("a.tif")


def test_flatten_leaves_ordinary_pixels_alone():
    m = Model(GAIN, OFFSET, RN); t = m.forward(_take()); rn = np.full(SHAPE[1:], RN, np.float32)
    assert np.allclose(flatten_noisy(t, rn, m), t, atol=1e-3)


def test_calibration_file_and_origin(tmp_path, capsys):
    src = _write(tmp_path, _take()); cal = tmp_path / "cal.npz"
    np.savez(cal, gain=np.full((64, 64), GAIN, np.float32), offset=np.full((64, 64), OFFSET, np.float32), read_noise=np.full((64, 64), RN, np.float32))
    args = [src, str(tmp_path / "o.tif"), "--calibration", str(cal), "--denoiser", "bm4d", "--compressor", "sperr", *FAST]
    assert main([*args, "--origin", "4", "8"]) == 0
    assert "map, median 3" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="does not cover"):
        main([*args, "--origin", "40", "40"])


def test_refusals_come_before_any_slow_step(tmp_path):
    src = _write(tmp_path, _take()); dst = str(tmp_path / "o.tif")
    with pytest.raises(SystemExit, match="missing --offset, --read-noise"):
        main([src, dst, "--gain", "1", "--denoiser", "bm4d"])
    with pytest.raises(SystemExit, match="--puredenoise-jar"):
        main([src, dst, *CAMERA, "--denoiser", "puredenoise"])
    small = _write(tmp_path, np.zeros((4, 32, 32), np.uint16), "small.tif")
    with pytest.raises(SystemExit, match="at least 16"):
        main([small, dst, *CAMERA, "--denoiser", "bm4d"])
