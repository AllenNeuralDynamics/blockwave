"""Frames pushed one at a time (or in batches) into a store as they arrive, as from a camera callback, with no driver
or BlockSource needed: blockwave.pipeline.Stream. Each 64-plane slab is denoised and coded as soon as its frames (and the
denoiser's halo of context planes) have arrived; background=True does that on a thread, so push() returns at once.

    python examples/stream_frames.py
    python examples/stream_frames.py --gpu 1 --frames 512

The stack length need not be known: with planes=None the store's shape is set when the stream is closed.
"""
import argparse
import shutil
import time


import blockwave
from blockwave import pipeline

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=320); p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default="stream_example.ome.zarr"); p.add_argument("--keep", action="store_true")
    a = p.parse_args()

    from arrays import synthetic
    frames = synthetic((a.frames, 512, 512))                                         # stand-in for a camera
    cam = blockwave.Camera(gain=0.72, offset=34.0, read_noise=2.6)
    t0 = time.perf_counter()
    with pipeline.Stream(a.out, (512, 512), cam, planes=None, bound=1.0, levels=2, gpu=a.gpu, background=True) as s:
        for f in frames:                                                             # e.g. in the camera's frame callback
            s.push(f)                                                                # copied: the caller may reuse its buffer
    st = s.stats
    print(f"{a.frames} frames in {time.perf_counter() - t0:.1f} s -> {a.out}: ratio {frames.nbytes / st['bytes']:.1f} "
          f"(with the pyramid)")
    if not a.keep:
        shutil.rmtree(a.out, ignore_errors=True)
