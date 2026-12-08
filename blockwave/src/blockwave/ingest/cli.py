"""blockwave-record: record any BlockSource into a blockwave store (zarr v3, OME-Zarr pyramid), denoised and coded on the GPU.

    blockwave-record --source simulated --source-arg shape=2048,2048 --source-arg fps=100 --seconds 10 --out run.ome.zarr
    blockwave-record --source dcam_camera.source:DcamSource --seconds 60 --calibration camera_cal.npz --out D:\\data\\run1.ome.zarr
    blockwave-record --source egrabber_camera.source:EGrabberSource --source-arg serial=<serial> --frames 4096 --bound 1 --gpu 1

--source is "simulated" or an import path "module:Class" (any driver with b4d's BlockSource contract); --source-arg
key=value pairs are passed to its constructor (ints, floats, booleans and comma tuples are converted); --block / --blocks
become frames_per_block / nblocks. The run ends with a machine-readable RESULT {...} line.
"""
from __future__ import annotations

import argparse
import sys

from .recorder import BlockRecorder, RecorderConfig, load_source


def coerce(v: str):
    """key=value strings -> python values"""
    low = v.lower()
    if low in ("true", "false"): return low == "true"
    if low in ("none", "null"): return None
    for conv in (int, float):
        try: return conv(v)
        except ValueError: pass
    if "," in v: return tuple(coerce(p) for p in v.split(","))
    return v


def build_parser():
    d = RecorderConfig()
    p = argparse.ArgumentParser(prog="blockwave-record", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--source", default="simulated", help="'simulated' or 'module:Class' implementing the BlockSource contract")
    p.add_argument("--source-arg", action="append", default=[], metavar="KEY=VALUE", help="constructor argument for the source (repeatable)")
    p.add_argument("--block", type=int, default=64, help="frames per block (source frames_per_block)")
    p.add_argument("--blocks", type=int, default=3, help="blocks in the source's pool")
    p.add_argument("--seconds", type=float, default=10.0); p.add_argument("--frames", type=int, default=0, help="overrides --seconds")
    p.add_argument("--out", default=d.path, help="the store (default %(default)s)")
    p.add_argument("--bound", type=float, default=d.bound, help="error bound in noise units (default 1)")
    p.add_argument("--levels", type=int, default=d.levels, help="pyramid levels above full resolution (default 3)")
    p.add_argument("--config", default=d.config, help="denoiser preset (default balanced)")
    p.add_argument("--level", type=int, help="the denoiser's speed / ratio dial, 1-6")
    p.add_argument("--calibration", help="tools/calibrate_camera.py output (.npz)")
    p.add_argument("--origin", type=int, nargs=2, default=(0, 0), metavar=("Y0", "X0"), help="the frame's (y, x) on the calibration maps")
    p.add_argument("--camera", type=float, nargs=3, metavar=("GAIN", "OFFSET", "READ_NOISE"), help="e-/DN, DN, e- (without --calibration)")
    p.add_argument("--gpu", type=int, default=0); p.add_argument("--pool-gb", type=float)
    p.add_argument("--no-verify", action="store_true")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    kw = dict(frames_per_block=a.block, nblocks=a.blocks)
    for s in a.source_arg:
        k, _, v = s.partition("=")
        if not _: raise SystemExit(f"--source-arg {s!r}: expected KEY=VALUE")
        kw[k.replace("-", "_")] = coerce(v)
    cfg = RecorderConfig(path=a.out, bound=a.bound, levels=a.levels, config=a.config, level=a.level, calibration=a.calibration,
                         origin=tuple(a.origin), camera=tuple(a.camera) if a.camera else None, gpu=a.gpu, pool_gb=a.pool_gb,
                         verify=not a.no_verify)
    src = load_source(a.source, **kw)
    with BlockRecorder(src, cfg) as rec:
        print(f"{src.info.name}: {src.info.shape[1]} x {src.info.shape[0]} @ {src.info.fps:g} fps -> {a.out}; camera gain "
              f"{rec.camera.gain:.4f} e-/DN, offset {rec.camera.offset:.2f} DN, read noise {rec.camera.read_noise:.2f} e-", flush=True)
        rec.start(seconds=None if a.frames else a.seconds, frames=a.frames or None)
        res = rec.run(status_cb=lambda s: print(s, flush=True))
        print(rec.report(res), flush=True)
    return 0 if res["sustained"] and (res.get("verify") or {}).get("ok", True) is not False else 1


if __name__ == "__main__":
    sys.exit(main())
