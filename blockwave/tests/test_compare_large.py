"""A stack in .ims read by crops, the survey's region types, the whole-stack estimate, and carrying on after a stop."""
import csv, json, os
import numpy as np
import pytest

for m in ("bm4d", "hdf5plugin", "h5py", "tifffile", "scipy"):
    pytest.importorskip(m)
import h5py, tifffile

from compare_pipelines import Model, main as compare_main
from compare_large import choose_crops, classify_tile, estimate, main, survey
from blockwave.stack_io import open_volume
from calibrate_camera import calibrate

GAIN, OFFSET, RN = 0.77, 34.0, 3.48
CAMERA = ["--gain", str(GAIN), "--offset", str(OFFSET), "--read-noise", str(RN)]
FAST = ["--denoiser", "bm4d", "--compressor", "sperr", "--block", "32", "48", "48", "--overlap", "8", "--score-crop", "32", "48", "48"]


def write_ims(path, stack, channels=1, pad=4):
    """the layout of an Imaris file: chunked data, padded in the array, with the true size in DataSetInfo/Image"""
    z, y, x = stack.shape
    with h5py.File(path, "w") as f:
        for c in range(channels):
            d = f.create_dataset(f"DataSet/ResolutionLevel 0/TimePoint 0/Channel {c}/Data", shape=(z + pad, y + pad, x + pad), chunks=(16, 32, 32), dtype=stack.dtype, compression="gzip", shuffle=True)
            d[:z, :y, :x] = stack + c
        img = f.create_group("DataSetInfo/Image")
        for k, v in dict(X=x, Y=y, Z=z, ExtMin0=0, ExtMax0=x, ExtMin1=0, ExtMax1=y, ExtMin2=0, ExtMax2=z).items():
            img.attrs[k] = np.array(list(str(v)), dtype="S1")
    return str(path)


def scene(shape=(64, 192, 192), seed=0):
    """left third empty, middle third a smooth haze with broad texture, right third sharp sparse objects, with gaps so that no tile holds two kinds"""
    from scipy.ndimage import gaussian_filter
    r = np.random.default_rng(seed); e = np.full(shape, 3.0)
    third = shape[2] // 3
    tex = gaussian_filter(r.normal(0, 1, shape), (0, 12, 12)); tex = tex / tex.std()
    e[:, :, third + 8:2 * third - 8] += (30 + 8 * tex)[:, :, third + 8:2 * third - 8].clip(1)
    dots = np.zeros(shape); dots[r.integers(0, shape[0], 120), r.integers(0, shape[1], 120), r.integers(2 * third + 8, shape[2], 120)] = 1
    e += gaussian_filter(dots, 1.5) * 4000
    return np.rint(OFFSET + (r.poisson(e) + r.normal(0, RN, shape)) / GAIN).clip(0, 65535).astype(np.uint16), third


def test_ims_is_read_by_region_at_its_true_size(tmp_path):
    pytest.importorskip("imaris_io")
    x = np.random.default_rng(0).integers(0, 60000, (40, 50, 60), np.uint16)
    p = write_ims(tmp_path / "a.ims", x, channels=2)
    v = open_volume(p)
    assert v.shape == x.shape and v.dtype == x.dtype and v.chunk == 16
    assert np.array_equal(v.read(3, 20, 10, 40, 5, 55), x[3:20, 10:40, 5:55]) and np.array_equal(v.read(39, 40)[0], x[39])
    assert np.array_equal(open_volume(p, channel=1).read(0, 2), x[:2] + 1)


def test_tiff_crop_matches_whole_read(tmp_path):
    x = np.random.default_rng(1).integers(0, 60000, (20, 30, 40), np.uint16)
    plain = tmp_path / "p.tif"; tifffile.imwrite(plain, x); packed = tmp_path / "z.tif"; tifffile.imwrite(packed, x, compression="zlib")
    for p in (plain, packed):
        v = open_volume(str(p))
        assert v.shape == x.shape and np.array_equal(v.read(4, 9, 3, 13, 20, 40), x[4:9, 3:13, 20:40])


def test_calibration_reads_ims_with_a_channel(tmp_path):
    pytest.importorskip("imaris_io")
    r = np.random.default_rng(2); x = np.rint(100 + r.normal(0, 3, (64, 48, 64))).astype(np.uint16)
    p = write_ims(tmp_path / "d.ims", x, channels=2); n = tmp_path / "d.npy"; np.save(n, x + 1)
    a = calibrate(p, log=lambda *_: None, channel=1); b = calibrate(str(n), log=lambda *_: None)
    assert np.array_equal(a["offset"], b["offset"]) and np.array_equal(a["read_noise_dn"], b["read_noise_dn"])


def test_region_types_follow_the_scene():
    x, third = scene(); m = Model(GAIN, OFFSET, RN)
    from scipy.ndimage import gaussian_filter
    g = gaussian_filter(m.forward(x[32]), 1.5)
    assert classify_tile(g[:, :third])[0] == "empty"
    assert classify_tile(g[:, third:2 * third])[0] == "diffuse"
    assert classify_tile(g[:, 2 * third:])[0] == "structured"


def test_survey_weights_and_crops(tmp_path):
    x, third = scene(); p = str(tmp_path / "s.npy"); np.save(p, x)
    tiles, floor = survey(open_volume(p), Model(GAIN, OFFSET, RN), (64, 64), 6, .001, .003, log=lambda *_: None)
    assert abs(floor - 1) < .15
    share = {k: np.mean([t["type"] == k for t in tiles]) for k in ("empty", "diffuse", "structured")}
    assert share["empty"] == pytest.approx(1 / 3, abs=.05) and share["diffuse"] == pytest.approx(1 / 3, abs=.05) and share["structured"] == pytest.approx(1 / 3, abs=.05)
    crops = choose_crops(tiles, 32, x.shape[0], 2)
    assert {c["type"] for c in crops} == {"empty", "diffuse", "structured"} and len(crops) == 6
    assert all(0 <= c["z"] <= x.shape[0] - 32 for c in crops)


def test_estimate_weights_compressed_bytes_not_ratios():
    crops = [dict(type="structured"), dict(type="structured"), dict(type="empty")]
    row = lambda ratio, mse: [dict(denoiser="bm4d", compressor="sperr", bound=1.0, ratio_data=ratio, mse=mse, mse_foreground=None, fine_detail=None)]
    r = estimate([row(100, .1), row(300, .3), row(2000, .01)], crops, dict(structured=.2, diffuse=0.0, empty=.8))[0]
    structured = 1 / np.mean([1 / 100, 1 / 300])                        # 150x
    assert r["ratio"] == pytest.approx(1 / (.2 / structured + .8 / 2000))
    assert r["ratio_low"] == pytest.approx(1 / (.2 / 100 + .8 / 2000)) and r["ratio_high"] == pytest.approx(1 / (.2 / 300 + .8 / 2000))
    assert r["mse"] == pytest.approx(.2 * .2 + .8 * .01) and r["mse_foreground"] is None
    assert r["ratio_diffuse"] is None and r["share_tested"] == pytest.approx(1)


def test_whole_run_on_ims_then_carries_on(tmp_path, capsys):
    pytest.importorskip("imaris_io")
    x, _ = scene(); src = write_ims(tmp_path / "s.ims", x); out = str(tmp_path / "o" / "run")
    args = [src, out, *CAMERA, *FAST, "--crop-size", "32", "48", "48", "--crops-per-type", "1", "--survey-planes", "4", "--no-images"]
    assert main([*args, "--survey-only"]) == 0
    plan = json.load(open(out + "_survey.json"))
    assert abs(sum(plan["weights"].values()) - 1) < 1e-9 and len(plan["crops"]) == 3 and not os.path.exists(out + "_crop00_results.csv")
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "reusing the survey" in text and "estimates" in text
    rows = list(csv.DictReader(open(out + "_estimate.csv")))
    assert len(rows) == 1 and float(rows[0]["ratio_low"]) <= float(rows[0]["ratio"]) <= float(rows[0]["ratio_high"]) and rows[0]["mse"] != ""
    assert main(args) == 0
    assert capsys.readouterr().out.count("already done") == 3
    with pytest.raises(SystemExit, match="different settings"):
        main([*args, "--crops-per-type", "2"])


def test_comparison_reads_a_crop_and_places_it_on_the_maps(tmp_path, capsys):
    x, _ = scene(); src = str(tmp_path / "s.tif"); tifffile.imwrite(src, x); cal = tmp_path / "cal.npz"
    off = np.full((300, 300), OFFSET, np.float32); off[110:158, 120:168] = OFFSET + 1     # the crop's place, inside origin + crop start
    np.savez(cal, gain=np.full((300, 300), GAIN, np.float32), offset=off, read_noise=np.full((300, 300), RN, np.float32))
    args = [src, str(tmp_path / "o.tif"), "--calibration", str(cal), *FAST, "--no-score", "--crop-start", "4", "10", "20", "--crop-size", "32", "48", "48"]
    assert compare_main([*args, "--origin", "100", "100"]) == 0
    assert "offset map, median 35" in capsys.readouterr().out
    assert tifffile.imread(str(tmp_path / "o.tif")).shape == (32, 48, 48)


def test_a_stack_too_large_for_the_limit_is_refused(tmp_path):
    x, _ = scene(); src = str(tmp_path / "s.npy"); np.save(src, x)
    with pytest.raises(SystemExit, match="above --max-ram"):
        compare_main([src, str(tmp_path / "o.tif"), *CAMERA, *FAST, "--max-ram", "0.01"])
    with pytest.raises(SystemExit, match="above --max-ram"):
        main([src, str(tmp_path / "r"), *CAMERA, *FAST, "--crop-size", "32", "48", "48", "--max-ram", "0.0001"])
