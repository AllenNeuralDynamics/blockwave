"""Record from the built-in simulated camera: the recorder side of the interface without any hardware. Frames are
denoised and coded on the GPU into a zarr v3 store with an OME-Zarr pyramid, as they arrive.

    python examples/record_simulated.py                          # 2048 x 2048 @ 100 fps for 10 s, bound 1
    python examples/record_simulated.py --fps 200 --bound 0.5 --gpu 1 --out D:/blockwave_out

Equivalent command line: blockwave-record --source simulated --source-arg shape=2048,2048 --source-arg fps=100 --seconds 10
The recording is sustained when no frame was lost: the GPU kept up with the camera.
"""
import argparse
import os
import shutil

from blockwave.ingest import BlockRecorder, RecorderConfig, SimulatedCameraSource

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="2048,2048")
    p.add_argument("--fps", type=float, default=100.0)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--peak-e", type=float, default=256.0)
    p.add_argument("--bound", type=float, default=1.0)
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--pool-gb", type=float, help="cap on the GPU memory pool (GiB); on a shared card, keep it below the free memory")
    p.add_argument("--out", default="blockwave_recordings")
    p.add_argument("--keep", action="store_true", help="keep the store (default: removed after the run)")
    a = p.parse_args()

    ny, nx = (int(v) for v in a.shape.split(","))
    src = SimulatedCameraSource(shape=(ny, nx), fps=a.fps, frames_per_block=a.block, nblocks=a.blocks, peak_e=a.peak_e, mode="copy")
    path = os.path.join(a.out, "simulated.ome.zarr")
    cfg = RecorderConfig(path=path, bound=a.bound, levels=a.levels, gpu=a.gpu, pool_gb=a.pool_gb)
    with BlockRecorder(src, cfg) as rec:
        c = rec.camera
        print(f"{src.info.name}: {nx} x {ny} @ {a.fps:g} fps -> {path}; camera gain {c.gain:.4f} e-/DN, "
              f"offset {c.offset} DN, read noise {c.read_noise} e-")
        rec.start(seconds=a.seconds)
        res = rec.run(status_every=2.0)
        print(rec.report(res))
    if not a.keep:
        shutil.rmtree(path, ignore_errors=True)
