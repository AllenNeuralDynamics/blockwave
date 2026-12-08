"""Recovers known per-pixel maps from a simulated sCMOS camera."""
import json, os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from calibrate_camera import calibrate, can_spill, check_indices, frames_at_once, main, moments, read_frames, remove_hits
from capture_stats import FrameStats
from blockwave.stack_io import open_volume

H, W = 48, 64


def camera(seed=0, gain_sd=.02):
    r = np.random.default_rng(seed)
    offset = 100 + r.normal(0, .6, (H, W))
    rn = 1.8 * np.exp(r.normal(0, .15, (H, W)))                     # electrons, plus a noisy tail
    tail = r.random((H, W)) < .02
    rn[tail] *= r.uniform(2, 6, tail.sum())
    col = 1 + r.normal(0, .01, W)
    gain = .5 * col[None] * (1 + r.normal(0, gain_sd, (H, W)))      # electrons per DN
    return offset, rn, gain, tail


def stack(r, cam, frames, electrons=0.0, lamp_sd=0.0, sat=None, falloff=None):
    offset, rn, gain, _ = cam
    if falloff is not None and electrons:
        electrons = electrons * falloff
    lit = np.any(electrons)
    lamp = 1 + r.normal(0, lamp_sd, (frames, 1, 1)) if lit else np.ones((frames, 1, 1))
    shot = r.poisson(electrons * lamp, (frames, H, W)) if lit else 0
    x = offset + (shot + r.normal(0, 1, (frames, H, W)) * rn) / gain
    x = np.rint(x)
    if sat is not None:
        x = np.minimum(x, sat)
    return np.clip(x, 0, 65535).astype(np.uint16)


def run(tmp_path, cam, dark_frames=4000, levels=(20, 60, 200, 600, 2000, 6000), per_level=1500, lamp_sd=0.0, seed=1, sat=None, falloff=None, **kw):
    r = np.random.default_rng(seed); flats = []
    d = tmp_path / "dark.npy"; np.save(d, stack(r, cam, dark_frames))
    for i, e in enumerate(levels):
        p = tmp_path / f"flat{i}.npy"; np.save(p, stack(r, cam, per_level, e, lamp_sd, sat, falloff)); flats.append(str(p))
    return calibrate(str(d), flats, log=lambda *_: None, **kw)


def test_recovers_offset_read_noise_gain(tmp_path):
    cam = camera(); offset, rn, gain, tail = cam
    o = run(tmp_path, cam)
    assert np.sqrt(((o["offset"] - offset) ** 2).mean()) < 1.5 * np.sqrt((1 / gain ** 2 * rn ** 2).mean() / 4000) + .02
    dn = rn / gain
    assert np.abs(o["read_noise_dn"] / np.sqrt(dn * dn + 1 / 12) - 1).mean() < .03
    assert abs(np.median(o["gain"] / gain) - 1) < .01
    assert np.corrcoef(o["read_noise"].ravel(), rn.ravel())[0, 1] > .98
    # the noisy pixels are found
    top = o["read_noise"] >= np.percentile(o["read_noise"], 99)
    assert (top & tail).sum() > .95 * top.sum()
    m = json.loads(str(o["meta"]))
    assert abs(m["gain_global"] / np.mean(gain) - 1) < .01
    assert not any("correlated" in w for w in m["warnings"])
    assert not any("rebuilding" in w for w in m["warnings"])


def test_gain_spread_is_estimated(tmp_path):
    cam = camera(gain_sd=.03); gain = cam[2]
    o = run(tmp_path, cam, per_level=3000)
    m = json.loads(str(o["meta"]))
    assert .015 < m["gain_spread"] < .05
    # shrinking towards the column must not make the map worse than the raw fit
    raw = np.nanmean((o["gain_raw"] / gain - 1) ** 2); shr = np.nanmean((o["gain"] / gain - 1) ** 2)
    assert shr <= raw * 1.01


def test_lamp_drift_does_not_look_like_noise(tmp_path):
    cam = camera()
    a = run(tmp_path, cam); b = run(tmp_path, cam, lamp_sd=.02)
    ga, gb = np.nanmedian(a["gain_raw"] / cam[2]), np.nanmedian(b["gain_raw"] / cam[2])
    assert abs(ga - 1) < .015 and abs(gb - 1) < .03


def test_saturated_levels_are_excluded(tmp_path):
    cam = camera()
    o = run(tmp_path, cam, sat=8000, levels=(20, 60, 200, 600, 2000, 6000, 12000))
    m = json.loads(str(o["meta"]))
    assert any("stops following" in w for w in m["warnings"])
    assert abs(np.median(o["gain"] / cam[2]) - 1) < .02


def radial(a):
    y, x = np.mgrid[:H, :W]; d2 = ((y - H / 2) / (H / 2)) ** 2 + ((x - W / 2) / (W / 2)) ** 2
    return 1 / (1 + (a - 1) * d2 / 2)                               # 1 at the centre, 1/a at the corners


def test_dim_edges_match_uniform_light(tmp_path):
    cam = camera(); gain = cam[2]
    a = run(tmp_path, cam); b = run(tmp_path, cam, falloff=radial(5.))
    edge = radial(5.) < .35
    ea = np.nanmean((a["gain_raw"] / gain - 1)[edge] ** 2) ** .5; eb = np.nanmean((b["gain_raw"] / gain - 1)[edge] ** 2) ** .5
    assert abs(np.nanmedian(b["gain_raw"][edge] / gain[edge]) - 1) < .015
    assert eb < 1.5 * ea                                            # 5:1 dimmer corners lose little precision


def test_saturated_centre_keeps_its_edges(tmp_path):
    cam = camera(); gain = cam[2]
    f = radial(10.)
    o = run(tmp_path, cam, sat=8000, falloff=f, levels=(60, 200, 600, 2000, 6000, 20000, 60000))
    m = json.loads(str(o["meta"]))
    assert any("stops following" in w for w in m["warnings"])
    assert abs(np.nanmedian(o["gain_raw"] / gain) - 1) < .02         # the clipped centre must not pull the fit
    centre = f > .9; edge = f < .2
    assert o["levels_used"][centre].mean() < o["levels_used"][edge].mean()


def test_dual_gain_knee_is_flagged(tmp_path):
    cam = camera(); r = np.random.default_rng(9); offset, rn, gain, _ = cam; flats = []
    def dual(e, n):
        hi = (r.poisson(e, (n, H, W)) + r.normal(0, 1, (n, H, W)) * rn)
        g = np.where(e > 1500, gain * 3, gain); o = np.where(e > 1500, offset + 1500 / gain - 1500 / (gain * 3), offset)
        return np.clip(np.rint(o + hi / g), 0, 65535).astype(np.uint16)
    d = tmp_path / "d.npy"; np.save(d, stack(r, cam, 2000))
    for i, e in enumerate((100, 200, 400, 800, 1200, 2000, 3000, 5000, 8000, 12000)):
        p = tmp_path / f"f{i}.npy"; np.save(p, dual(float(e), 800)); flats.append(str(p))
    m = json.loads(str(calibrate(str(d), flats, log=lambda *_: None)["meta"]))
    assert any("dual-gain" in w or "stops following" in w for w in m["warnings"])


def test_on_camera_filter_is_flagged(tmp_path):
    from scipy.ndimage import uniform_filter
    cam = camera(); r = np.random.default_rng(3)
    x = stack(r, cam, 400).astype(np.float64)
    x = np.rint(uniform_filter(x, (1, 1, 3))).astype(np.uint16)
    p = tmp_path / "d.npy"; np.save(p, x)
    o = calibrate(str(p), log=lambda *_: None)
    assert any("correlated" in w for w in json.loads(str(o["meta"]))["warnings"])


def test_rebuilt_pixels_are_found(tmp_path):
    cam = camera(); r = np.random.default_rng(6)
    x = stack(r, cam, 2000).astype(np.float64)
    ys = r.integers(2, H - 2, 12); xs = r.integers(2, W - 2, 12)
    bad = np.zeros((H, W), bool); bad[ys, xs] = True
    bad &= ~(np.roll(bad, 1, 0) | np.roll(bad, -1, 0) | np.roll(bad, 1, 1) | np.roll(bad, -1, 1))
    for y, c in zip(*np.nonzero(bad)):
        x[:, y, c] = np.rint((x[:, y - 1, c] + x[:, y + 1, c] + x[:, y, c - 1] + x[:, y, c + 1]) / 4)
    p = tmp_path / "d.npy"; np.save(p, x.astype(np.uint16))
    o = calibrate(str(p), log=lambda *_: None)
    assert bad.sum() >= 6 and o["replaced"][bad].mean() > .9
    assert o["replaced"].sum() <= bad.sum() + 4
    assert any("rebuilding" in w for w in json.loads(str(o["meta"]))["warnings"])


def test_dark_only_gives_offset_and_read_noise_in_dn(tmp_path):
    cam = camera(); r = np.random.default_rng(4)
    p = tmp_path / "d.npy"; np.save(p, stack(r, cam, 500))
    o = calibrate(str(p), log=lambda *_: None)
    assert "gain" not in o and "offset" in o and "read_noise_dn" in o


def test_tiff_h5_stacks_match_npy(tmp_path):
    tifffile = pytest.importorskip("tifffile"); h5py = pytest.importorskip("h5py")
    cam = camera(); r = np.random.default_rng(5); x = stack(r, cam, 200)
    n = tmp_path / "d.npy"; np.save(n, x); t = tmp_path / "d.tif"; tifffile.imwrite(t, x); h = tmp_path / "d.h5"
    with h5py.File(h, "w") as f: f["data"] = x
    a = calibrate(str(n), log=lambda *_: None)
    for p in (t, h):
        b = calibrate(str(p), log=lambda *_: None)
        assert np.array_equal(a["offset"], b["offset"]) and np.array_equal(a["read_noise_dn"], b["read_noise_dn"])


def _ome_zarr(path, a, version, axes):
    """a minimal OME-Zarr image: NGFF 0.4 (zarr v2, attrs["multiscales"]) or 0.5 (zarr v3, attrs["ome"]["multiscales"])"""
    zarr = pytest.importorskip("zarr")
    g = zarr.open_group(str(path), mode="w", zarr_format=2 if version == "0.4" else 3)
    g.create_array("0", shape=a.shape, dtype=a.dtype, chunks=(1,) * (a.ndim - 3) + (32,) + a.shape[-2:])[:] = a
    ms = [{"version": version, "axes": [{"name": n} for n in axes], "datasets": [{"path": "0"}]}]
    if version == "0.4": g.attrs["multiscales"] = ms
    else: g.attrs["ome"] = {"version": "0.5", "multiscales": ms}


def test_ome_zarr_stacks_match_npy(tmp_path):
    cam = camera(); r = np.random.default_rng(6); x = stack(r, cam, 200)
    n = tmp_path / "d.npy"; np.save(n, x); a = calibrate(str(n), log=lambda *_: None)
    five = np.stack([np.zeros_like(x), x])[None]                                  # (t, c, z, y, x): the stack is channel 1
    _ome_zarr(tmp_path / "d5.ome.zarr", five, "0.4", "tczyx")
    _ome_zarr(tmp_path / "d3.ome.zarr", x, "0.5", "zyx")
    v = open_volume(str(tmp_path / "d5.ome.zarr"), channel=1)
    assert v.shape == x.shape and v.chunk == 32 and np.array_equal(v.read(10, 20, 3, 9, 5, 7), x[10:20, 3:9, 5:7])
    with pytest.raises(ValueError): open_volume(str(tmp_path / "d5.ome.zarr"), channel=2)
    for p, ch in ((tmp_path / "d5.ome.zarr", 1), (tmp_path / "d3.ome.zarr", 0)):
        b = calibrate(str(p), log=lambda *_: None, channel=ch)
        assert np.array_equal(a["offset"], b["offset"]) and np.array_equal(a["read_noise_dn"], b["read_noise_dn"]), p


def images(tmp_path, name, x, **kw):
    """x as capture_stats.py would save it"""
    s = FrameStats(x.shape[1:], **kw)
    for f in x:
        s.add(f)
    p = tmp_path / name; s.save(p); return p


def brute(x, about=None):
    """what stack_moments should equal, the slow way"""
    x = x.astype(np.float64); lv = x.mean((1, 2)); lm = lv.mean()
    y = x - (lv - lm)[:, None, None] if about is None else about + (x - about) * ((lm - about) / (lv - about))[:, None, None]
    return y.mean(0), y.var(0, ddof=1)


@pytest.mark.parametrize("about,e", [(None, 0.0), (100.0, 800.0)])
def test_one_pass_matches_the_mean_level_route(tmp_path, about, e):
    r = np.random.default_rng(10); cam = camera()
    x = stack(r, cam, 60, e, lamp_sd=.01); x = (x.astype(int) + r.integers(-3, 4, (60, 1, 1))).clip(0).astype(np.uint16)
    p = tmp_path / "s.npy"; np.save(p, x)
    m = moments(str(p), normalise_about=about); mean, var = brute(x, about)
    assert np.abs(m["mean"] - mean).max() < 1e-3 and np.abs(m["var"] / var - 1).max() < 1e-4


def test_gain_is_unbiased_at_low_frame_counts(tmp_path):
    """the bias this fit used to have: +1.4% sensor-wide and +8% per pixel at 50 frames per level"""
    cam = camera(seed=2)
    o = run(tmp_path, cam, dark_frames=2000, levels=(30, 60, 120, 240, 480, 1000, 2000, 4000, 8000, 16000), per_level=50, seed=7)
    m = json.loads(str(o["meta"]))
    assert abs(m["gain_global"] / np.median(cam[2]) - 1) < .006
    assert abs(np.nanmedian(o["gain_raw"] / cam[2]) - 1) < .01


def test_images_match_stacks(tmp_path):
    r = np.random.default_rng(11); cam = camera()
    d = stack(r, cam, 1500); dp = tmp_path / "d.npy"; np.save(dp, d); di = images(tmp_path, "d.npz", d); np.save(tmp_path / "d_raw.npy", d[:128])
    sp = []; ip = []
    for k, e in enumerate((100, 400, 1600, 6400)):
        x = stack(r, cam, 400, e, lamp_sd=.005); p = tmp_path / f"s{k}.npy"; np.save(p, x); sp.append(str(p)); ip.append(str(images(tmp_path, f"i{k}.npz", x)))
    a = calibrate(str(dp), sp, log=lambda *_: None); b = calibrate(str(di), ip, log=lambda *_: None)
    assert np.array_equal(a["offset"] > 0, b["offset"] > 0) and np.abs(a["offset"] - b["offset"]).max() < 1e-3
    assert np.nanmedian(np.abs(b["read_noise_dn"] / a["read_noise_dn"] - 1)) < 1e-3
    assert np.nanmedian(np.abs(b["gain_raw"] / a["gain_raw"] - 1)) < .02
    assert abs(json.loads(str(a["meta"]))["gain_global"] / json.loads(str(b["meta"]))["gain_global"] - 1) < .005


def test_missing_raw_frames_are_warned_about_and_found_when_present(tmp_path):
    cam = camera(); r = np.random.default_rng(12); x = stack(r, cam, 300)
    p = images(tmp_path, "d.npz", x)
    m = json.loads(str(calibrate(str(p), log=lambda *_: None)["meta"]))
    assert any("no raw dark frames" in w for w in m["warnings"]) and m["replaced_pixels"] is None
    np.save(tmp_path / "d_raw.npy", x[:64])
    m = json.loads(str(calibrate(str(p), log=lambda *_: None)["meta"]))
    assert not any("no raw dark frames" in w for w in m["warnings"]) and m["check_frames"] == 64


def test_a_cosmic_ray_hit_comes_out_exactly():
    r = np.random.default_rng(13); n = 1000; x = np.rint(100 + r.normal(0, 2.7, (n, 40, 40))).astype(np.float64)
    clean_mean, clean_var = x[1:].mean(0), x[1:].var(0, ddof=1)
    x[0, 7, 9] = 1100
    x_rest = x.copy(); x_rest[0, 7, 9] = 100; quiet = (x_rest.max(0) - x_rest.mean(0)) ** 2 < 64 * x_rest.var(0, ddof=1)
    mean, var, hits = remove_hits(x.mean(0).astype(np.float32), x.var(0, ddof=1).astype(np.float32), x.max(0).astype(np.uint16), n)
    assert hits == 1
    assert abs(mean[7, 9] - clean_mean[7, 9]) < 1e-2 and abs(var[7, 9] / clean_var[7, 9] - 1) < .01
    keep = np.ones((40, 40), bool); keep[7, 9] = False
    assert np.array_equal(var[keep], x.var(0, ddof=1).astype(np.float32)[keep]) and quiet.all()


def test_a_hit_comes_out_of_a_stack_even_with_drift(tmp_path):
    r = np.random.default_rng(16); cam = camera()
    x = stack(r, cam, 300, 400.0, lamp_sd=.01); clean = tmp_path / "c.npy"; np.save(clean, x)
    y = x.copy(); y[40, 7, 9] = 60000; y[200, 20, 30] = 60000; hit = tmp_path / "h.npy"; np.save(hit, y)
    a = moments(str(clean), normalise_about=100.0); b = moments(str(hit), normalise_about=100.0)
    assert b["hits"] >= 2 and a["hits"] == 0
    for yy, xx in ((7, 9), (20, 30)):
        assert abs(b["mean"][yy, xx] - a["mean"][yy, xx]) < .5 and abs(b["var"][yy, xx] / a["var"][yy, xx] - 1) < .05
    assert np.nanmedian(np.abs(b["var"] / a["var"] - 1)) < .01 and json.loads(str(calibrate(str(hit), log=lambda *_: None)["meta"]))["cosmic_hits_removed"] >= 2


def test_ordinary_noise_loses_almost_nothing_to_hit_removal():
    r = np.random.default_rng(17); x = r.normal(100, 3, (200, 200, 200))
    assert remove_hits(x.mean(0), x.var(0, ddof=1), x.max(0), 200)[2] == 0
    few = r.normal(100, 3, (8, 50, 50))
    assert remove_hits(few.mean(0), few.var(0, ddof=1), few.max(0), 8)[2] == 0


def test_low_limit_decodes_each_chunk_once_and_gives_the_same_result(tmp_path, monkeypatch):
    pytest.importorskip("imaris_io"); h5py = pytest.importorskip("h5py")
    x = stack(np.random.default_rng(18), camera(), 100); p = tmp_path / "s.ims"
    with h5py.File(p, "w") as f:
        f.create_dataset("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data", data=x, chunks=(32, 24, 32), compression="gzip", shuffle=True)
    whole = open_volume(str(p)); calls = []
    real = whole.read_into; whole.read_into = lambda out, a, b: (calls.append((a, b)), real(out, a, b))
    work = tmp_path / "work"; work.mkdir()
    frames = list(read_frames(whole, 2, tmp_dir=str(work)))
    assert [i for i, _ in frames] == list(range(100)) and all(np.array_equal(f, x[i]) for i, f in frames)
    assert calls == [(0, 32), (32, 64), (64, 96), (96, 100)] and not os.listdir(work)
    assert [i for i, _ in read_frames(whole, 2, [1, 2, 40, 90], str(work))] == [1, 2, 40, 90] and not os.listdir(work)
    monkeypatch.setattr("calibrate_camera.shutil.disk_usage", lambda _: type("U", (), dict(free=0)))
    assert not can_spill(whole, str(work)) and all(np.array_equal(f, x[i]) for i, f in read_frames(whole, 2, tmp_dir=str(work)))


def test_frames_are_read_in_whole_chunks_under_the_limit(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "c.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("data", data=np.arange(40 * 8 * 8, dtype=np.uint16).reshape(40, 8, 8), chunks=(16, 8, 8))
    v = open_volume(str(p)); assert v.chunk == 16
    k = frames_at_once(v, 1.0); assert k % 16 == 0
    seen = [i for i, _ in read_frames(v, k)]; assert seen == list(range(40))
    assert all(int(f[0, 0]) == i * 64 for i, f in read_frames(v, k))
    assert check_indices(40, 16) == list(range(40))
    picked = check_indices(4000, 64); assert len(picked) == 256 and picked[0] == 0 and picked[64] % 64 == 0 and picked[-1] > 3000


def test_too_little_ram_is_refused_before_reading(tmp_path, capsys):
    cam = camera(); p = tmp_path / "d.npy"; np.save(p, stack(np.random.default_rng(14), cam, 8))
    with pytest.raises(SystemExit, match="too low"):
        main(["--dark", str(p), "--max-ram", "0.00001", "-o", str(tmp_path / "o.npz")])


def test_capture_helper_counts_like_the_snippet(tmp_path):
    x = stack(np.random.default_rng(15), camera(), 50, 500.0)
    z = np.load(images(tmp_path, "a.npz", x, threads=4))
    assert int(z["n"]) == 50 and np.array_equal(z["max"], x.max(0))
    assert np.allclose(z["mean"], x.mean(0), atol=1e-3) and np.allclose(z["var"], x.astype(np.float64).var(0, ddof=1), rtol=1e-4)
    assert np.allclose(z["level"], x.mean((1, 2)))
    with pytest.raises(ValueError):
        FrameStats((H, W)).add(x[0].astype(np.float32))


def test_workers_match_one_at_a_time(tmp_path):
    """captures in separate processes give the same maps; the flats then scale about the dark's first frames' offset"""
    cam = camera(); kw = dict(dark_frames=400, levels=(60, 600, 6000), per_level=300)
    a = run(tmp_path / "a", cam, **kw) if (tmp_path / "a").mkdir() is None else None
    b = run(tmp_path / "b", cam, workers=2, **kw) if (tmp_path / "b").mkdir() is None else None
    assert np.array_equal(a["offset"], b["offset"]) and np.array_equal(a["read_noise_dn"], b["read_noise_dn"])
    assert np.abs(b["gain"] / a["gain"] - 1).max() < 1e-3
