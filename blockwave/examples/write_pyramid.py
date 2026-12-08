"""A stack into a zarr v3 store with an OME-Zarr multiscale pyramid, then read back three ways: blockwave's GPU reader
(a 64-plane layer at a time), zarr-python through the registered codec (any region, CPU), and blockwave.load-style
decoding in DN or electrons.

    python examples/write_pyramid.py                          # a synthetic stack
    python examples/write_pyramid.py --input stack.tif --gain 0.72 --offset 34 --read-noise 2.6 --gpu 1

The input may be a numpy array, a .npy, a TIFF stack or a zarr array; it is read 64 planes at a time, so a stack larger
than RAM is fine. Every pyramid level is written: level n is the 2 x 2 x 2 mean of level n - 1 computed from the denoised
data, coded at bound x level_bound^n. pipeline.Stream writes the same store from frames as they arrive (see
stream_frames.py); blockwave-record does it from a camera.
"""
import argparse
import json
import os
import shutil


import blockwave
from blockwave import pipeline, store

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", help=".npy, .tif or zarr array (default: a synthetic 256 x 512 x 512 stack)")
    p.add_argument("--gain", type=float, default=0.72); p.add_argument("--offset", type=float, default=34.0)
    p.add_argument("--read-noise", type=float, default=2.6)
    p.add_argument("--out", default="pyramid_example.ome.zarr"); p.add_argument("--levels", type=int, default=3)
    p.add_argument("--bound", type=float, default=1.0); p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--keep", action="store_true")
    a = p.parse_args()

    cam = blockwave.Camera(a.gain, a.offset, a.read_noise)
    if a.input: src = a.input
    else:
        from arrays import synthetic
        src = synthetic((256, 512, 512))
    st = pipeline.write_store(src, a.out, cam, bound=a.bound, levels=a.levels, gpu=a.gpu, shard=(64, 512, 512))
    print(f"wrote {a.out}: {st['bytes'] / 1e6:.2f} MB with the pyramid, {st['chunks']} chunks")

    # the pyramid, as OME-Zarr metadata describes it
    meta = json.load(open(os.path.join(a.out, "zarr.json")))
    for ds in meta["attributes"]["ome"]["multiscales"][0]["datasets"]:
        shp = json.load(open(os.path.join(a.out, ds["path"], "zarr.json")))["shape"]
        print(f"  level {ds['path']}: shape {shp}, scale {ds['coordinateTransformations'][0]['scale']}")

    # 1. blockwave's reader: one 64-plane layer of a level, decoded on the GPU (gpu=False: CPU threads)
    lay = store.read_slab(os.path.join(a.out, "1"), 0, gpu=a.gpu is not None, units="DN")
    print(f"level 1, layer 0 via read_slab: {lay.shape} (padded to 64)")

    # 2. zarr-python reads any region of any level once the codec is registered (units: "T", "e" or "DN")
    try:
        import zarr
        store.register_zarr_codec("DN")
        g = zarr.open_group(a.out, mode="r")
        for lv in sorted((k for k in g.array_keys()), key=int):
            print(f"level {lv} via zarr-python: {g[lv].shape}, centre value {float(g[lv][tuple(s // 2 for s in g[lv].shape)]):.2f} DN")
    except ImportError:
        print("zarr-python not installed: pip install 'zarr>=3'")
    if not a.keep:
        shutil.rmtree(a.out, ignore_errors=True)
