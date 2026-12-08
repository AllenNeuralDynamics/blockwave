# blockwave

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24982797.svg)](https://doi.org/10.5281/zenodo.24982797) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](blockwave/pyproject.toml) [![CUDA 12](https://img.shields.io/badge/CUDA-12-76b900)](blockwave/README.md#install) [![OME-Zarr v3](https://img.shields.io/badge/OME--Zarr-v3-orange)](blockwave/README.md#zarr-store) [![Cite](https://img.shields.io/badge/cite-CITATION.cff-informational)](CITATION.cff)

blockwave denoises and compresses low-signal microscopy volumes on the GPU, at the frame rate of the camera. Each pixel
is put into units of its own noise, the volume is denoised by block-matching collaborative filtering (the method of
BM4D, reimplemented for throughput), and the result is coded in 64³ chunks by a wavelet coder (the approach of SPERR)
with a guaranteed maximum error: every voxel of the stored volume is within the bound b, in units of the camera's
noise, of the denoised volume. On real light-sheet data with 2048 × 2048 frames, the whole chain sustains
2.2 Gpixel/s on two RTX A6000 GPUs, and stores are 50–110 times smaller than the raw 16-bit data in structured regions
and thousands of times smaller in dim or empty ones.

blockwave is a companion to [b4d](https://github.com/AllenNeuralDynamics/b4d), which compresses camera data within the
noise at acquisition without denoising. blockwave records from the same camera drivers, through the same BlockSource
contract, and makes a far smaller denoised copy, either during acquisition or afterwards from a stored stack.

## Package

```
blockwave/    the library (denoiser, coder, zarr v3 store with an OME-Zarr pyramid, array API, camera ingest),
              tests/, validation/ (frozen bitstreams), tools/ (streaming benchmark, camera calibration,
              whole-stack survey, denoiser x compressor comparison, Neuroglancer server), examples/, docs/
   ▲  ── BlockSource contract (blockwave/src/blockwave/ingest/protocol.py, the same as b4d's) ──
camera drivers written for b4d (Euresys eGrabber, Hamamatsu DCAM, Teledyne PVCAM, Tucsen TUCam): unchanged
```

| directory | package | needs | command-line tools |
|---|---|---|---|
| [`blockwave/`](blockwave/README.md) | `blockwave` | Python ≥ 3.10, an NVIDIA GPU with CUDA 12 (decoding also on the CPU) | `blockwave-record` |

## Install

```bash
pip install "./blockwave[gpu,zarr]"
```

Other extras: `tools` (TIFF, HDF5 and `.ims` input, and the comparison programs), `docs` (redraw the README's figures),
`dev` (tests and formatting). [`blockwave/README.md`](blockwave/README.md#install) covers the rest.

## Quick start

Arrays in, arrays out:

```python
import blockwave

cam = blockwave.Camera(gain=0.72,        # electrons per DN
                       offset=34.0,      # baseline in DN
                       read_noise=2.6)   # electrons RMS

d = blockwave.denoise(raw, cam)                     # (Z, Y, X) uint16 DN -> denoised float32 DN
c = blockwave.compress(raw, cam, bound=1.0)         # denoised and coded
out = blockwave.decompress(c)                       # within the bound of d
```

A stack into a zarr v3 store with an OME-Zarr multiscale pyramid:

```python
from blockwave import pipeline
pipeline.write_store("stack.tif", "out.ome.zarr", cam, bound=1.0, levels=3)
```

Record from a simulated camera, with no camera hardware:

```bash
blockwave-record --source simulated --source-arg shape=2048,2048 --source-arg fps=100 --seconds 10 --out run.ome.zarr
```

Every recording ends with a machine-readable `RESULT {...}` line (frames, frames lost, compression ratio, timings,
and a check of the bound on the first slab read back from the store).

## The interface between a camera and the recorder

A *source* owns a pool of block buffers (`nblocks × frames_per_block` frames) that the camera's DMA engine fills. The
recorder copies each completed block into the GPU pipeline and releases it at once. The contract is b4d's and is
structural: a vendor package implements `info`, `frames_per_block`, `nblocks`, `start`, `wait_block`, `release`,
`stop`, `stats` and `close` (optionally `block_array`) and imports neither blockwave nor b4d, so one driver serves both.
To support another camera, start from `blockwave/examples/minimal_block_source.py`.

```python
from blockwave.ingest import BlockRecorder, RecorderConfig, SimulatedCameraSource

src = SimulatedCameraSource(shape=(2048, 2048), fps=100, frames_per_block=64, nblocks=3)
with BlockRecorder(src, RecorderConfig(path="run.ome.zarr", bound=1.0, levels=3)) as rec:
    rec.start(seconds=30)
    print(rec.report(rec.run()))
```

## Tests

```bash
cd blockwave
python -m pytest -q                      # unit and end-to-end tests on synthetic data, and the frozen-bitstream checks
python validation/verify.py              # the frozen-bitstream checks alone
```

The coded bitstream is a format: `validation/` compares the coder's output with recorded hashes, so any change that
alters a single byte fails there. The GPU tests skip when no GPU is present.

## Documentation

- [`blockwave/README.md`](blockwave/README.md): how blockwave works (noise model, denoising, coding, store, measured
  speed, ratio and fidelity, with a worked example on one chunk of real data), install, the Python API, the store and
  pyramid, camera ingest, tools and viewers.
- [`blockwave/docs/CHANGES_FROM_BM4D.md`](blockwave/docs/CHANGES_FROM_BM4D.md) and
  [`CHANGES_FROM_SPERR.md`](blockwave/docs/CHANGES_FROM_SPERR.md): how the denoiser and the coder differ from the
  reference programs, and what each difference costs or gains.
- [`blockwave/docs/DESIGN.md`](blockwave/docs/DESIGN.md): the pipeline stage by stage, with measurements.
- [`blockwave/docs/COMPARISON.md`](blockwave/docs/COMPARISON.md): established denoisers and compressors compared on
  held-out noise.
- [`blockwave/docs/CALIBRATION.md`](blockwave/docs/CALIBRATION.md): per-pixel camera calibration.
- [`blockwave/tools/README.md`](blockwave/tools/README.md): the tools.

## Citing

If you use blockwave, please cite it as given in [CITATION.cff](CITATION.cff), together with BM4D (Maggioni M,
Katkovnik V, Egiazarian K, Foi A. Nonlocal transform-domain filter for volumetric data denoising and reconstruction.
IEEE Trans Image Process 22(1):119–133, 2013) and SPERR (Li S, Lindstrom P, Clyne J. Lossy scientific data compression
with SPERR. IEEE IPDPS 2023).

## Authors

Adam Glaser and Claude (Anthropic's AI model), who wrote the code together.

## License and attribution

MIT; see `LICENSE`.

blockwave reimplements ideas from BM4D and SPERR. It contains none of their code, and it is not either program.
