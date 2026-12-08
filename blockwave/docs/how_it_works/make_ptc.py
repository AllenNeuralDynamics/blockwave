"""Photon transfer data for Fig. 1 from per-capture moment maps: <maps>/dark_pre and <maps>/flat_<LED %>, each holding the
temporal mean (r_mean.npy, DN) and drift-free temporal variance (r_var_nodrift.npy, DN^2) of every pixel.

    python docs/how_it_works/make_ptc.py --maps <maps dir>          # data/ptc.json, data/ptc_pixels.npz

Per level: the sensor medians of each pixel's signal above its own dark mean and of its raw temporal variance (dark not
taken out). K (DN per electron) is the slope of variance minus dark variance against signal, fitted through the origin
with each level up to --fit-up-to % LED weighted by 1 / variance^2 (equal relative error); every level is shown. Pixels whose signal reaches 95 % of the 16-bit range
in a level are left out of that level."""
import argparse, glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "data")
ap = argparse.ArgumentParser(); ap.add_argument("--maps", required=True); ap.add_argument("--step", type=int, default=4)
ap.add_argument("--pixels", type=int, default=5000)
ap.add_argument("--fit-up-to", type=float, default=100, help="LED %% of the brightest level in the fit of K")
A = ap.parse_args()
s_ = (slice(None, None, A.step), slice(None, None, A.step))
ld = lambda d, f: np.load(os.path.join(d, f), mmap_mode="r")
dark = os.path.join(A.maps, "dark_pre"); dm = np.asarray(ld(dark, "r_mean.npy")[s_], np.float32)
dv = np.asarray(ld(dark, "r_var_nodrift.npy")[s_], np.float32); vd = float(np.median(dv))
levels = sorted((float(os.path.basename(p)[5:]), p) for p in glob.glob(os.path.join(A.maps, "flat_*")))
rng = np.random.default_rng(0); pick = rng.choice(dm.size, A.pixels, replace=False)
sig, var, rec, px_s, px_v, px_l = [], [], {"dark_pre": dict(signal_DN=0.0, raw_var_DN2=vd)}, [], [], []
for led, d in levels:
    m = np.asarray(ld(d, "r_mean.npy")[s_], np.float32); v = np.asarray(ld(d, "r_var_nodrift.npy")[s_], np.float32)
    ok = m < 0.95 * 65535; s = m - dm
    sig.append(float(np.median(s[ok]))); var.append(float(np.median(v[ok])))
    rec[f"flat_{led:g}"] = dict(signal_DN=sig[-1], raw_var_DN2=var[-1])
    px_s.append(s.ravel()[pick]); px_v.append(v.ravel()[pick]); px_l.append(np.full(A.pixels, led, np.float32))
    print(f"LED {led:g} %: signal {sig[-1]:.1f} DN, variance {var[-1]:.1f} DN^2", flush=True)
s, v = np.array(sig), np.array(var); w = (np.array([l for l, _ in levels]) <= A.fit_up_to) / v ** 2
K = float((w * s * (v - vd)).sum() / (w * s * s).sum())
res = 100 * (v - (K * s + vd)) / v
json.dump(dict(source="dark and LED flat-field stacks of one sCMOS sensor: per LED level, the sensor medians of each pixel's signal "
                      "above its dark mean and its raw temporal variance (drift removed, dark not taken out)",
               led_percent=[l for l, _ in levels], signal_DN=sig, variance_DN2=var, dark_variance_DN2=vd, offset_DN=float(np.median(dm)), K_DN_per_e=K, K_fit_up_to_led_percent=A.fit_up_to,
               residual_percent=res.tolist(), recordings=rec,
               pixels=f"ptc_pixels.npz: {A.pixels:,} random pixels (seed 0), signal above their own dark mean and raw temporal variance"),
          open(os.path.join(OUT, "ptc.json"), "w"), indent=1)
np.savez_compressed(os.path.join(OUT, "ptc_pixels.npz"), signal_DN=np.concatenate(px_s), variance_DN2=np.concatenate(px_v),
                    levels_percent=np.concatenate(px_l))
print(f"K {K:.4f} DN/e- (gain {1 / K:.4f} e-/DN), dark variance {vd:.3f} DN^2 (read noise {np.sqrt(vd):.3f} DN = {np.sqrt(vd) / K:.3f} e-), "
      f"largest departure {np.abs(res).max():.2f} %")
