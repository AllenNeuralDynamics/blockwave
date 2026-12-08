# Changelog

## 0.1.0 (unreleased)

First release.

- **Layout** (mirrors the b4d repository): the package and its tests, tools, examples, validation and docs live in
  `blockwave/`; the camera-side scripts are in `blockwave/tools/` and run from a checkout.
- **Array API:** `blockwave.denoise`, `blockwave.compress` (→ `Compressed`, a self-describing byte string),
  `blockwave.decompress` (GPU, or CPU with `gpu=None`), `blockwave.save` / `load`, and `blockwave.Camera`.
- **Faster library front end:** `store.Transform.forward` (raw DN to noise units, used by `write_store`, `Stream`,
  `compress` and the recorder) is one fused GPU kernel: 2.7 ms instead of 42 ms per 72-plane 2048² slab, bit-identical.
  With the frame size compiled into the filter (about 2 % of the filter's time) the denoising front end of a structured
  slab takes 158 ms instead of 200 (1.70 Gvoxel/s on one RTX A6000). `tools/stream_sim.py` already had the fused kernel.
- **Blosc codecs** for `blockwave.compress` (`codec="lz4"`, `"lz4hc"`, `"zstd"`; `blockwave.bytecoder`): quantization to
  the bound + Blosc per 64³ chunk; faster to decode on the CPU, lower ratio than the wavelet coder (README, Table 12).
- **Camera ingest** (`blockwave.ingest`, `blockwave-record`): b4d's BlockSource contract, so b4d's camera drivers record
  into blockwave unchanged; `SimulatedCameraSource`, `BlockRecorder` (sustained / lost-frame accounting, verification
  of the first slab against the bound). `examples/minimal_block_source.py` is a driver template.
- **Examples** (`examples/`): arrays in and out, a store with its pyramid read back through zarr-python, frames pushed
  into a stream, a simulated recording, and a minimal camera driver.
- **Frozen bitstreams** (`validation/`): the coder's bytes and reconstruction on five fixed volumes, checked by
  `validation/verify.py` and the test suite.

- **Denoiser** (`blockwave.denoiser`): block-matching collaborative filtering on the GPU.
  - Two passes, a hard threshold and then a Wiener filter.
  - Tensor-core kernels with fixed-point aggregation, and flat-tile skipping.
  - Presets from `fast` to `full`, the last of which uses BM4D's reference settings, and a six-step speed dial.
  - `denoiser="bm4d"` runs the reference BM4D library on the CPU instead.
- **Coder** (`blockwave.wavelet`, `blockwave.wavelet_rc`): error-bounded coding of 64³ chunks, with a guaranteed
  per-voxel maximum error.
  - A CDF 9/7 wavelet and a uniform quantizer, with an exact outlier correction.
  - A context-adaptive binary range coder in 22 streams per chunk.
  - Encoding and decoding on the GPU, and a bit-identical CPU decoder.
- **Store** (`blockwave.store`): OME-Zarr 0.5 / zarr v3 with standard sharding and an OME-Zarr multiscale pyramid.
  - Levels can be built from the exact means of the denoised data, or computed on read.
  - `Writer`, `read_slab` (GPU) and a zarr-python codec (CPU).
  - `Transform` converts between DN, electrons and noise units, with the exact unbiased inverse.
- **Streaming benchmark** (`tools/stream_sim.py`, `tools/stream_sim_mp.py`): raw frames to a verified store at camera speed, on one or
  more GPUs. Optional per-pixel offset and read-noise maps, and the noisy-pixel step.
- **Library pipeline** (`blockwave.pipeline`): the same chain from frames pushed by a camera (`Stream`, optionally on a
  background thread, with or without a known length), from a numpy, zarr, h5py or dask array, or from a TIFF, zarr,
  `.npy` or HDF5 file (`write_store`, read a slab at a time), and to a denoised array without a store (`denoise`).
  `create_store` and `write_store(..., z_range=...)` write a store in parts, for process pools, dask and Ray.
- **Calibration input:** OME-Zarr images (NGFF 0.4 and 0.5, with `--channel` and `--timepoint` for 4-D and 5-D images)
  alongside TIFF and `.ims`; the documented example is now TIFF.
- **Ratio survey** (`tools/survey.py`): the compression ratio of a whole stack, local or a public OME-Zarr on S3,
  measured slab by slab in tiles without writing a store, with a resumable JSON-lines record and a check of the offset
  map against the data.
- **README, how it works:** a worked example that follows one 64³ chunk of real data, a 5 × 5 patch and one voxel
  through every step (transform, noisy-pixel step, block matching, both filtering passes, aggregation, wavelet,
  quantization and outliers, range coding, the chunk's bytes, decoding, and the bound), with eleven new figures.
  `docs/how_it_works/run_trace.py` produces its numbers and checks them against the pipeline's own output.
- **README, PSNR and SSIM:** each coder's output against the uncompressed denoised volume, at each bound, on the test
  ROIs (Section 8.5, Fig. 19), set beside ratio, error and encoding speed in one table (Table 11; `docs/how_it_works/run_fidelity.py`).
- **`.ims` without imaris-io:** h5py finds the chunks and a thread pool reads and decodes them (LZ4, shuffle, deflate).
- **Calibration speed:** each frame's arithmetic runs in row bands on threads, the next frames are read while these
  are used, and `--workers` reads several captures at once (`--read-threads` per `.ims` file).
- **Viewer** (`tools/neuroglancer_visualization.py`): serves stores to Neuroglancer, decoding chunks on request on the GPU or CPU.
- **Tools:**
  - `tools/calibrate_camera.py`: per-pixel offset, read noise and gain from darks and flats larger than memory.
  - `tools/compare_pipelines.py`: three denoisers by three compressors, scored on held-out noise.
  - `tools/compare_large.py`: estimates a whole stack's compression from ROIs.
- **Checks:** a reference spacing larger than the block size is refused. It would leave voxels between blocks that no
  block covers.

### Removed before release

- The interpolation-prediction ("hybrid") chunk coder: the wavelet coder gives 1.7–1.8 times its ratio at the same
  speed. Stores written with it (`blockwave.hybrid`), or under the pre-release codec names, no longer open.
- The optical-resolution (PSF) map, z-ghost detection and Fourier-ring-correlation tools, and the earlier versions of
  the noisy-pixel kernel.
- The `blockwave-bench`, `-serve`, `-calibrate`, `-compare`, `-compare-large` and `-survey` console scripts: these are
  now scripts in `tools/` (`stream_sim.py`, `neuroglancer_visualization.py`, `calibrate_camera.py`,
  `compare_pipelines.py`, `compare_large.py`, `survey.py`).
- nvCOMP and zstandard are no longer dependencies of the library.
