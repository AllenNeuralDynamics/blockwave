#!/usr/bin/env python3
"""Estimate how a whole z-stack would compress, by testing crops of it: a stack can be far larger than memory, and BM4D takes weeks on one.

    python tools/compare_large.py scan.ims out/run --calibration camera_cal.npz --origin 0 0 --denoiser bm4d puredenoise --error-bound 1 2 4 \\
        --puredenoise-jar PureDenoise_.jar --imagej-jar ij.jar

    survey     reads a few planes, one at a time, splits each into tiles the size of a crop, and gives every tile a region type
    crops      runs the combinations of compare_pipelines.py on --crops-per-type crops of each type, read without the rest of the stack
    estimate   weights each type's result by the share of the surveyed tiles it covers

The overall ratio and error are estimates from those crops, not measurements of the whole stack. ratio_low and ratio_high are what the estimate
would be if every type behaved like its worst or best crop, a rough idea of the spread rather than a confidence interval.

Region types, on each tile in noise units, with g the tile smoothed by a Gaussian of sigma 1.5:

    empty        under --empty-share of its pixels stand 6 noise sds above the tile's median
    structured   at least --structured-share of its pixels stand 6 MADs of g above its median: sparse bright objects stand out from what is around them
    diffuse      the rest: signal, but no sparse objects

This writes run_survey.json, then run_cropNN_results.csv with TIFFs for each crop (raw, and one per combination unless --no-images), then
run_estimate.csv. Rerunning reuses the survey and any crop already finished, so a stopped run can carry on. Look at the survey before
committing to the crops with --survey-only, which also says how long they should take.
"""
import argparse, csv, json, os, sys
import numpy as np
from compare_pipelines import _fmt, _region, add_arguments, camera_maps, check_requirements, compare, COPIES, Model, MIN_SIDE
from blockwave.stack_io import GB, open_volume

TYPES = ("structured", "diffuse", "empty")
SMOOTHED_NOISE = 1 / (2 * np.sqrt(np.pi) * 1.5)     # sd of unit white noise after a 2-D Gaussian of sigma 1.5
PLANE_BYTES = 40                                    # working memory per pixel of one plane in the survey, with the maps
SECONDS_PER_CROP = dict(bm4d=135, puredenoise=14)   # for 128 x 256 x 256 on an M4 Mac, once per crop and once more if scored


def classify_tile(g, empty_share=.001, structured_share=.003):
    """The region type of one smoothed tile in noise units, then its share of bright pixels and of tail pixels"""
    med = np.median(g); mad = 1.4826 * float(np.median(np.abs(g - med)))
    bright = float((g > med + 6 * SMOOTHED_NOISE).mean()); tail = float((g > med + 6 * mad).mean())
    if bright < empty_share:
        return "empty", bright, tail
    return ("structured" if tail >= structured_share else "diffuse"), bright, tail


def survey(vol, model, tile, planes, empty_share, structured_share, log=print):
    """Region type and signal of every tile of a few evenly spaced planes, read one at a time"""
    from scipy.ndimage import gaussian_filter
    h, w = tile; rows = vol.shape[1] // h; cols = vol.shape[2] // w
    zs = np.unique(np.linspace(0, vol.shape[0] - 1, min(planes, vol.shape[0])).astype(int)).tolist(); out = []; floors = []
    for n, z in enumerate(zs):
        t = model.forward(vol.read(z, z + 1)[0]); g = gaussian_filter(t, 1.5); del t
        for r in range(rows):
            for c in range(cols):
                part = g[r * h:(r + 1) * h, c * w:(c + 1) * w]
                kind, bright, tail = classify_tile(part, empty_share, structured_share)
                out.append(dict(z=z, row=r * h, col=c * w, type=kind, signal=float(part.mean()), bright=bright, tail=tail))
                if kind == "empty":
                    floors.append(1.4826 * float(np.median(np.abs(part - np.median(part)))) / SMOOTHED_NOISE)
        log(f"  surveyed plane {z} ({n + 1} of {len(zs)})")
    return out, (float(np.median(floors)) if floors else None)


def choose_crops(tiles, depth, nz, per_type):
    """Up to per_type crops of each type, spread across its range of signal, without repeating a place. A crop is centred on the surveyed plane."""
    crops = []
    for kind in TYPES:
        pool = sorted((t for t in tiles if t["type"] == kind), key=lambda t: t["signal"]); taken = []
        for q in (np.arange(min(per_type, len(pool))) + .5) / max(per_type, 1):
            order = sorted(range(len(pool)), key=lambda i: abs(i - q * len(pool)))    # the nearest tile that doesn't overlap one already taken
            for i in order:
                t = pool[i]; z0 = int(np.clip(t["z"] - depth // 2, 0, nz - depth))
                if not any(c["row"] == t["row"] and c["col"] == t["col"] and abs(c["z"] - z0) < depth for c in taken):
                    taken.append(dict(type=kind, z=z0, row=t["row"], col=t["col"], signal=t["signal"], bright=t["bright"], tail=t["tail"]))
                    break
        crops += taken
    return crops


def planned_seconds(a, count):
    """Measured rates where we have them; None if a denoiser has none yet"""
    passes = 1 if a.no_score else 2
    per = {d: SECONDS_PER_CROP.get(d) for d in a.denoiser}
    if "n2v" in per:
        per["n2v"] = .14 * a.n2v_epochs * a.n2v_steps + 30          # 0.14 s per training step on an M4 Mac
    return {d: count * passes * s for d, s in per.items()}


def estimate(rows_by_crop, crops, weights):
    """One row per combination. A type's ratio is its crops' raw bytes over their compressed bytes; types then combine as compressed bytes per raw byte."""
    combos = {}
    for crop, rows in zip(crops, rows_by_crop):
        for r in rows:
            combos.setdefault((r["denoiser"], r["compressor"], float(r["bound"])), {}).setdefault(crop["type"], []).append(r)
    out = []
    for (den, comp, bound), by_type in combos.items():
        row = dict(denoiser=den, compressor=comp, bound=bound)
        covered = {k: weights.get(k, 0) for k in by_type}; total = sum(covered.values())
        if total <= 0:
            continue
        pool = lambda f: sum(covered[k] / total / f(by_type[k]) for k in by_type)
        mean = lambda rs: 1 / np.mean([1 / float(r["ratio_data"]) for r in rs])
        row["ratio"] = 1 / pool(mean)
        row["ratio_low"] = 1 / pool(lambda rs: min(float(r["ratio_data"]) for r in rs))
        row["ratio_high"] = 1 / pool(lambda rs: max(float(r["ratio_data"]) for r in rs))
        for key in ("mse", "mse_foreground", "fine_detail"):
            parts = [(covered[k], [float(r[key]) for r in by_type[k] if r.get(key) not in (None, "")]) for k in by_type]
            parts = [(w, v) for w, v in parts if v and w > 0]
            row[key] = sum(w * np.mean(v) for w, v in parts) / sum(w for w, _ in parts) if parts else None
        for k in TYPES:
            row[f"ratio_{k}"] = mean(by_type[k]) if k in by_type else None
        row["share_tested"] = total
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="stack, (planes, rows, cols): .ims, .tif, .npy, .h5 or .zarr")
    ap.add_argument("output", help="start of the outputs' names, e.g. out/run")
    ap.add_argument("--crop-size", type=int, nargs=3, default=(128, 256, 256), metavar=("Z", "Y", "X"), help="size of the crops and tiles (default 128 256 256)")
    ap.add_argument("--crops-per-type", type=int, default=4, help="crops of each region type (default 4)")
    ap.add_argument("--survey-planes", type=int, default=32, help="evenly spaced planes to survey (default 32)")
    ap.add_argument("--empty-share", type=float, default=.001, help="below this share of bright pixels a tile is empty (default .001)")
    ap.add_argument("--structured-share", type=float, default=.003, help="at this share of tail pixels a tile is structured (default .003)")
    ap.add_argument("--survey-only", action="store_true", help="stop after the survey and say what the crops would take")
    add_arguments(ap)
    a = ap.parse_args(argv)
    check_requirements(a)
    if min(a.crop_size) < MIN_SIDE or a.crops_per_type < 1 or a.survey_planes < 1:
        raise SystemExit(f"--crop-size must be at least {MIN_SIDE}; --crops-per-type and --survey-planes at least 1")
    vol = open_volume(a.input, h5_dataset=a.h5_dataset, channel=a.channel, timepoint=a.timepoint, max_ram=a.max_ram)
    nz, ny, nx = vol.shape; depth, h, w = a.crop_size
    if depth > nz or h > ny or w > nx:
        raise SystemExit(f"{a.input}: crops of {tuple(a.crop_size)} do not fit a stack of {vol.shape}")
    need = (PLANE_BYTES * ny * nx + vol.decode_bytes) / GB
    if need > a.max_ram:
        raise SystemExit(f"{a.input}: surveying planes of {ny} x {nx} needs about {need:.1f} GB, above --max-ram {a.max_ram:g}")
    need = depth * h * w * (vol.dtype.itemsize + COPIES * 4) / GB
    if need > a.max_ram:
        raise SystemExit(f"{a.input}: crops of {depth} x {h} x {w} need about {need:.1f} GB, above --max-ram {a.max_ram:g}")
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    gain, offset, rn = camera_maps(a)
    full_size = int(np.prod(vol.shape)) * vol.dtype.itemsize
    print(f"{a.input}: {nz} x {ny} x {nx}, {vol.dtype}, {full_size / GB:.1f} GB")

    path = a.output + "_survey.json"
    settings = dict(input=os.path.abspath(a.input), shape=list(vol.shape), channel=a.channel, timepoint=a.timepoint, crop_size=list(a.crop_size), crops_per_type=a.crops_per_type,
                    survey_planes=a.survey_planes, empty_share=a.empty_share, structured_share=a.structured_share, origin=list(a.origin))
    plan = None
    if os.path.exists(path):
        with open(path) as f:
            plan = json.load(f)
        if plan["settings"] != settings:
            raise SystemExit(f"{path} comes from different settings: move it away, or use another output name")
        print(f"reusing the survey in {path}")
    if plan is None:
        model = Model(gain, _region(offset, a.origin, (ny, nx), "--offset"), np.median(_region(rn, a.origin, (ny, nx), "--read-noise")))
        tiles, floor = survey(vol, model, (h, w), a.survey_planes, a.empty_share, a.structured_share)
        counts = {k: sum(t["type"] == k for t in tiles) for k in TYPES}
        plan = dict(settings=settings, weights={k: counts[k] / len(tiles) for k in TYPES}, tiles_surveyed=len(tiles), planes=sorted({t["z"] for t in tiles}),
                    noise_in_empty_tiles=floor, crops=choose_crops(tiles, depth, nz, a.crops_per_type))
        with open(path, "w") as f:
            json.dump(plan, f, indent=1)
    floor = plan["noise_in_empty_tiles"]
    if floor is not None and not .7 <= floor <= 1.4:
        print(f"WARNING: noise measured at {floor:.2f} in the empty tiles where the camera values predict about 1, which also skews the region types: check --gain, --offset, --read-noise and --origin")
    print("region types, as a share of the surveyed tiles: " + ", ".join(f"{k} {100 * plan['weights'][k]:.1f}%" for k in TYPES))
    crops = plan["crops"]
    print(f"{len(crops)} crops of {depth} x {h} x {w}: " + ", ".join(f"{sum(c['type'] == k for c in crops)} {k}" for k in TYPES))
    took = planned_seconds(a, len(crops))
    print("expected denoising time, from rates measured on an M4 Mac: " + ", ".join(f"{d} about {s / 3600:.1f} h" for d, s in took.items()))
    if a.survey_only:
        print(f"wrote {path}; rerun without --survey-only to test the crops")
        return 0

    want = {(d, c, float(b)) for d in a.denoiser for c in a.compressor for b in a.error_bound}; found = []
    import tifffile
    for i, crop in enumerate(crops):
        z, r, c = crop["z"], crop["row"], crop["col"]
        name = f"{a.output}_crop{i:02d}"; done = name + "_results.csv"
        if os.path.exists(done):
            with open(done, newline="") as f:
                rows = list(csv.DictReader(f))
            if {(x["denoiser"], x["compressor"], float(x["bound"])) for x in rows} == want and (a.no_score or all(x.get("mse") not in (None, "") for x in rows)):
                print(f"crop {i + 1} of {len(crops)}: already done"); found.append(rows); continue
        print(f"\ncrop {i + 1} of {len(crops)}: {crop['type']}, plane {z}, row {r}, col {c}")
        stack = vol.read(z, z + depth, r, r + h, c, c + w)
        if not a.no_images:
            tifffile.imwrite(name + "_raw.tif", stack, photometric="minisblack")
        place = (a.origin[0] + r, a.origin[1] + c)
        rows = compare(stack, a, name + ".tif", _region(offset, place, (h, w), "--offset"), _region(rn, place, (h, w), "--read-noise"), gain)[0]
        found.append(rows)

    results = estimate(found, crops, plan["weights"])
    keys = ["denoiser", "compressor", "bound", "ratio", "ratio_low", "ratio_high", "mse", "mse_foreground", "fine_detail", *(f"ratio_{k}" for k in TYPES), "share_tested"]
    with open(a.output + "_estimate.csv", "w", newline="") as f:
        out = csv.DictWriter(f, keys); out.writeheader(); out.writerows(results)
    head = ("denoiser", "compressor", "bound", "ratio (estimate)", "worst to best crop", "compressed GB", "error", "foreground error", "fine detail", *TYPES)
    table = [(r["denoiser"], r["compressor"], f"{r['bound']:g}", f"{r['ratio']:.0f}x", f"{r['ratio_low']:.0f}x to {r['ratio_high']:.0f}x", f"{full_size / r['ratio'] / GB:.2f}", _fmt(r["mse"]), _fmt(r["mse_foreground"]), _fmt(r["fine_detail"]),
              *(f"{r[f'ratio_{k}']:.0f}x" if r[f"ratio_{k}"] else "-" for k in TYPES)) for r in results]
    wid = [max(len(x[i]) for x in table + [head]) for i in range(len(head))]
    print()
    for r in [head] + table:
        print("  ".join(v.ljust(k) for v, k in zip(r, wid)).rstrip())
    print("\nThese are estimates for the whole stack from the crops, weighted by region type, not measurements of it. Ratios count compressed data only, as a\n"
          f"small crop's file overhead would not scale up. Compare ratios at similar error. Wrote {a.output}_estimate.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
