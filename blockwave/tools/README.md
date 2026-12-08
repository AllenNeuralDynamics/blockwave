# blockwave/tools — simulate a camera, calibrate it, measure a whole stack, compare pipelines, look at the result

Eight programs (not library code, not tests). They run from a checkout and import `blockwave` (installed, or `src/` on
`PYTHONPATH`); the comparison and calibration tools need the `tools` extra (`pip install ".[tools]"`).

| program | what it does |
|---|---|
| `stream_sim.py` | Simulates a camera streaming into blockwave at full rate: frames (a real ROI tiled to the frame, `--source`, or a phantom) are copied into page-locked buffers as a camera's DMA would, then on each GPU (`--gpus`, `--workers-per-gpu`) transformed, cleaned of noisy pixels (`--maps-dir`), denoised (`--config`, `--level`) and coded (`--bound`), into a store with its pyramid (`--out`, `--levels`) or in memory only. Times each stage, decodes `--verify` slabs and checks them bit-exact (and read back from disk), and appends a JSON record to `--results`. |
| `stream_sim_mp.py` | Runs `stream_sim.py` as one process per GPU, each pinned to its own CPU and seeing only its own card, started together through a file barrier; one combined record. The two-GPU throughput of the README's Table 3 was measured this way. |
| `calibrate_camera.py` | Measures a camera's per-pixel offset (DN), read noise (electrons) and gain (electrons per DN) from dark captures and flat fields at several light levels, as the `.npz` that `blockwave.Camera.from_calibration`, `blockwave-record --calibration` and b4d read. Captures are stacks (TIFF, OME-Zarr, `.ims`, `.npy`, HDF5, zarr; read a few frames at a time, so larger than memory) or mean/variance images saved by `capture_stats.py`. Method and checks: [docs/CALIBRATION.md](../docs/CALIBRATION.md). |
| `capture_stats.py` | `FrameStats`: running mean, variance and maximum images of frames as they are captured (numpy only, for the capture PC), saved in the form `calibrate_camera.py` reads. |
| `survey.py` | The compression ratio a whole stack would get, without writing a store: reads it a layer of chunks at a time (local, or a public `s3://` / `https://` OME-Zarr by HTTP range reads), runs every slab through the pipeline in tiles of y and x, and records each slab's sizes in a resumable JSON-lines file. Checks the offset map against the data's fixed pattern first. |
| `compare_pipelines.py` | Three denoisers (transform + BM4D + unbiased inverse, Noise2Void, PureDenoise) by three error-bounded compressors (SPERR, SZ3, ZFP through HDF5) on a stack or ROI that fits in memory, scored on held-out noise without ground truth: ratio, held-out and foreground error, fine detail kept, and each decoded image. Results and method: [docs/COMPARISON.md](../docs/COMPARISON.md). |
| `compare_large.py` | Surveys a whole stack plane by plane, types each ROI-sized tile as empty, structured or diffuse, runs `compare_pipelines.py` on a few ROIs of each type and estimates the whole stack's ratio. |
| `neuroglancer_visualization.py` | Serves every blockwave store under a folder to Neuroglancer (or any zarr v3 reader), decoding chunks on request on the GPU or on CPU threads (`--cpu N`), in DN, electrons or T units. |

```
cd blockwave
python tools/stream_sim.py --source roi.npy --maps-dir maps/ --planes 1024 --frame 2048 2048 --gpus 0 --out D:/sim.ome.zarr
python tools/stream_sim.py --planes 512 --frame 2048 2048 --gpus 0 --bound 1          # phantom, coded in memory
python tools/stream_sim_mp.py --gpus 0 1 --cpus 63 61 --tag two_gpus -- --source roi.npy --planes 2048 --frame 2048 2048
python tools/calibrate_camera.py --dark dark.tif --flat f1.tif f2.tif ... f11.tif --dark-end dark_end.tif -o camera_cal.npz --max-ram 64
python tools/survey.py s3://bucket/path/image.ome.zarr --calibration camera_cal.npz --bound 1 --gpu 0 --record survey.jsonl
python tools/compare_pipelines.py roi.tif out/roi.tif --calibration camera_cal.npz --error-bound 1 2 4
python tools/compare_large.py scan.ims out/run --calibration camera_cal.npz --denoiser bm4d --error-bound 1 2 --survey-only
python tools/neuroglancer_visualization.py D:/stores 8765 --gpu 0 --units DN --scale 1.0 0.748 0.748
```

A real camera replaces the simulator through `blockwave-record` (installed with the package) and the camera's
`BlockSource` driver: `blockwave-record --source <module>:<Class> --calibration camera_cal.npz --out run.ome.zarr`.
On a shared or display GPU, cap the memory pool (`--pool-gb`): under the Windows WDDM driver an over-full card pages to
host memory instead of failing, and runs 10–30 times slower.

Correctness checks live in `validation/` and `tests/`.

## Citing

If you use blockwave, please cite it as given in [CITATION.cff](../../CITATION.cff), together with BM4D and SPERR (see
the references in [../README.md](../README.md)).
