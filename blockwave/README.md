# blockwave: GPU denoising and error-bounded compression of low-signal microscopy volumes

blockwave converts raw camera frames from a light-sheet or other volumetric microscope into a denoised, compressed,
multiscale zarr store, at the frame rate of the camera, on one or two GPUs. Each pixel is first mapped into units of
its own noise standard deviation σ with the generalized Anscombe transform, optionally after per-pixel offset and
read-noise maps have been applied. The volume is then denoised by block-matching collaborative filtering, the method of
BM4D [1], in a GPU implementation designed for throughput. The result is coded in independent 64³ voxel chunks with a
CDF 9/7 wavelet transform, as in SPERR [3], a uniform quantizer, an exact outlier correction that guarantees a maximum
error, and a context-adaptive binary range coder. The error of every voxel of the stored volume is at most the bound b
(in units of σ) from the denoised volume; the examples here use b = 1. On real low-signal light-sheet data with
2048 × 2048-pixel frames, the whole pipeline (camera model, denoising, coding, a three-level pyramid and the shard
writes) sustains 2.2 Gpixel/s on two NVIDIA RTX A6000 GPUs. Stores are 50–110 times smaller than the raw 16-bit data in
structured regions and thousands of times smaller in dim or empty ones. The denoiser is about 5,000 times faster than
the reference BM4D library on a 16-process CPU, and its output codes to the same size within 1 %; the coder's chunks
are 1.24 times smaller than SPERR's at the same bound on the same data. The pipeline is available as a library that
accepts frames streamed from a camera, numpy arrays and TIFF or zarr files, and that writes a store in parts across
processes, GPUs, or a dask or Ray cluster. The package also contains the tools that set up and evaluate the pipeline: a per-pixel camera calibration from dark and flat-field captures, a comparison of three
denoisers and three error-bounded compressors scored on held-out noise without ground truth, and an estimate of the
compression of a whole stack from a few regions of interest (ROIs).

**Contents**

- [Overview](#overview)
- [How it works](#how-it-works)
  - [1. Noise model and variance stabilization](#1-noise-model-and-variance-stabilization)
  - [2. Data layout and example chunk](#2-data-layout-and-example-chunk)
  - [3. Denoising](#3-denoising)
  - [4. Coding](#4-coding)
  - [5. Store format](#5-store-format)
  - [6. Reading and the inverse transform](#6-reading-and-the-inverse-transform)
  - [7. Rate–distortion: the bound b](#7-ratedistortion-the-bound-b)
  - [8. Speed, quality and ratio](#8-speed-quality-and-ratio)
- [Notation](#notation)
- [Install](#install)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Parameters](#parameters)
- [Testing and benchmarks](#testing-and-benchmarks)
- [Repository layout](#repository-layout)
- [Notes](#notes)
- [Citing](#citing)
- [References](#references)
- [Reproducibility](#reproducibility)

**Table 1.** Stages of the reference methods and of blockwave. [CHANGES_FROM_BM4D.md](docs/CHANGES_FROM_BM4D.md) and
[CHANGES_FROM_SPERR.md](docs/CHANGES_FROM_SPERR.md) give the details and the measured effect of each difference.

| Stage | Reference | blockwave |
|---|---|---|
| Noise model | BM4D: Gaussian noise of known σ; SPERR: none (a floating-point field) | Poisson–Gaussian camera model, variance-stabilized by the generalized Anscombe transform [5, 6]; optional per-pixel offset and read-noise maps |
| Pixels noisier than the model | Not handled | Pulled towards a weighted local mean before denoising, so that the noise seen by the denoiser is uniform |
| Block matching | BM4D: 4³ blocks, reference step 3, search ±3 voxels in x, y and z, 16 matches, re-matched for the Wiener pass | 4³ blocks (4 × 4 × 8 in the `quality` preset), reference step 3, search ±3 in x and y and ±1 in z, 8 matches, matches reused for the Wiener pass; the `full` preset uses the reference settings |
| Transforms | BM4D: bior1.5 in the block (hard-threshold pass), DCT (Wiener pass), Haar across the group | DCT in the block and across the group, in both passes |
| Filtering | Hard threshold 2.7σ, then empirical Wiener filter | Hard threshold 3.2σ, then empirical Wiener filter; blocks weighted by 1 / kept coefficients and 1 / Wiener energy |
| Flat regions | Processed like the rest | Tiles whose local means are flat to within 5/16 σ are skipped and filled from a smooth low-resolution estimate |
| Arithmetic | CPU, double and single precision | GPU tensor cores (FP16 inputs, FP32 accumulation), fixed-point accumulation in shared memory |
| Wavelet | SPERR: CDF 9/7 lifting, dyadic 3-D | Same filter constants and lifting, 5 levels on each 64³ chunk, single precision without fused multiply-add |
| Coefficient coding | SPERR: SPECK set-partitioning bit planes, then optional zstd | Uniform quantizer with step 1.5 b, then a context-adaptive binary range coder with 22 independent streams per chunk and trained initial probabilities |
| Error guarantee | SPERR: outlier correction to the point-wise bound | Same principle: each voxel off by more than b after reconstruction is stored with an exact correction |
| Container | BM4D: arrays in memory; SPERR: its own stream format | zarr v3 shards [16] with OME-Zarr metadata [17]; a CPU decoder for zarr-python, bit-identical to the GPU decoder |

---

## Overview

**Denoising before compression.** Most of the bits in a low-signal microscope recording encode photon shot noise and
read noise. No lossless coder can remove them, and an error-bounded lossy coder must preserve them to within its
bound. A denoised copy retains the structure and discards the noise, and therefore compresses by one to two further
orders of magnitude. blockwave is intended for such a copy, made after acquisition or alongside it; the raw recording
is best kept with a noise-bounded recording codec.

The limitation of this approach has been the speed of denoising. The reference BM4D library processes about
0.4–0.6 Mvoxel/s on 16 CPU processes, so that a 500-plane stack from a 150-Mpixel sensor would take days. The blockwave
denoiser processes 2.2 Gvoxel/s per GPU at its default setting, which makes denoising followed by compression practical
for whole datasets.

**Quality without ground truth.** A higher compression ratio can also indicate an oversmoothed image. We therefore score
every setting on held-out noise [19]: noise drawn from the camera model splits each test ROI into two copies with
independent noise, the pipeline processes one copy, and its mean squared error against the true scene is estimated from
the other copy, in units of the noise variance. The foreground error is the same quantity restricted to voxels on bright
structure, where denoising does harm; it is the main quality measure below. [COMPARISON.md](docs/COMPARISON.md)
reports all results.

**Comparison with the reference programs.** Table 2 compares the two denoisers and the two coders on one
256 × 1024 × 1024 block of a structured region, at bound 1.

**Table 2.** Compression ratio of the stored full-resolution volume, by denoiser and coder.

| Denoiser | blockwave coder | SPERR, 64³ chunks |
|---|---|---|
| BM4D, reference library (CPU) | 64.8 | 52.6 |
| blockwave, `balanced` (GPU) | 65.4 | 52.6 |

BM4D took 614 s on 16 CPU processes and the blockwave denoiser 0.124 s on one GPU, about 4,950 times faster; the
`full` preset, closest to BM4D's settings, took 0.784 s. The two outputs differ by 0.153σ RMS (0.117σ with `full`), and
blockwave's output is very slightly smoother at every brightness. The two denoised volumes code to within 1 % of each
other, so the 1.24-fold difference between the columns of Table 2 is due to the coder alone.

**Throughput.** Table 3 gives the sustained rate of the whole pipeline: synthetic camera, camera model, noise-unit
transform, noisy-pixel step, denoiser, coder, pyramid and shard writes.

**Table 3.** Sustained rate of the whole pipeline.

| Configuration | Hardware | Rate (Gpixel/s) | Store ratio |
|---|---|---|---|
| `balanced`, wavelet store, bound 1, 3 pyramid levels | 2 × RTX A6000, one process per GPU | 2.19 | 48.1 (structured region, all levels) |
| Same, bound 1.5, a region of median brightness | 2 × RTX A6000 | 2.28 | 627 |
| `balanced`, wavelet store, bound 1, 3 pyramid levels | 1 × RTX A6000 | 0.89 | – |
| `full`, same store | 1 × RTX A6000 | 0.26 | +1.5 % against `balanced` |
| Denoiser alone, `balanced`, 128 × 2048 × 2048 | 1 × RTX A6000 | 2.16 | – |

<sub>Each run used 2048 × 2048 frames, tiled from a real ROI by the synthetic camera, and two decoded slabs were
checked bit-exact against the coder's reconstruction. "–": not measured in that run.</sub>

---

## How it works

This section describes the default configuration. Raw values are given in DN (digital numbers, the integer reported by
the camera). σ denotes the noise standard deviation of a pixel at its signal level, and values after the transform are
given in units of σ ("T units"). The notation is summarized in [Notation](#notation) and all settings are listed in
[Parameters](#parameters).

### 1. Noise model and variance stabilization

**Camera model.** A pixel converts N photoelectrons into a raw value

x = o + N / g + ε,

where o is the offset (DN), g the gain (electrons per DN) and ε the read noise, Gaussian with standard deviation
σ<sub>r</sub> in electrons [7, 8]. Photon detection is a Poisson process, so the variance in electrons at mean signal
e is e + σ<sub>r</sub>².

**Variance stabilization.** The generalized Anscombe transform [5, 6]

T(x) = 2 √(e + σ<sub>r</sub>² + 3/8),   e = (x − o) · g,

makes the noise approximately 1 at every brightness. Below e = 0, where read noise makes dark pixels fall below the
offset, it continues as a straight line with matched slope, so that dark pixels are not biased. All later stages
operate in T units, so a given bound represents the same fraction of the noise at every signal level. For a typical
sCMOS sensor, bound 1 corresponds to ±4.6 DN at 0 e⁻, ±14 DN at 100 e⁻ and ±41 DN at 1,000 e⁻.

**Measurement on a real sensor.** The camera model was measured on a 150-Mpixel sCMOS sensor from dark stacks and from
LED flat fields at 11 levels through a diffuser, with on-camera corrections off (Fig. 1). The model line is not fitted
to the images: it is the noise model of the camera, variance = K · signal + σ<sub>d</sub>², drawn from two
sensor-wide quantities, the conversion factor K (DN per electron, the inverse of g) from the flat fields and the dark
noise σ<sub>d</sub>, the median over pixels of the temporal noise in the dark. The pipeline uses these single values as
g and σ<sub>r</sub> in T; the per-pixel offset and read-noise maps described below are separate inputs.

- *Photon transfer (Fig. 1a).* K = 1.390 DN/e⁻ (g = 0.720 e⁻/DN) and σ<sub>d</sub> = 3.64 DN (σ<sub>r</sub> = 2.62 e⁻).
  K was fitted on the levels up to half the power of the LED, where the whole-sensor medians lie within 3.1 % of the
  line, from 21 to 4,840 DN above the offset. The brightest level (7,470 DN) lies 7.6 % above it. Single pixels spread
  above the line at every level; these are the noisy pixels of Fig. 2.
- *Transform (Fig. 1b).* T against the raw value. Each recording is placed at its median raw value, with its measured
  temporal noise as a ±1σ bar.
- *Noise after the transform (Fig. 1c).* The noise of each recording, carried through T to first order as
  sd(x) · dT/dx, is 0.98–1.01σ from 15 to 3,500 e⁻ and 0.97σ in the dark. There the model gives
  √(σ<sub>r</sub>² / (σ<sub>r</sub>² + 3/8)) = 0.974, because the 3/8 term is a larger share of the constant. The
  brightest level reads 1.04σ, from its excess variance in Fig. 1a.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig01_calibration.png">
  <img width="800" alt="Photon transfer curve with single pixels, whole-sensor medians and the sensor-wide model; raw value to T with the recordings; noise after the transform against signal" src="docs/how_it_works/figs/fig01_calibration.png">
</picture>

**Figure 1.** a: Photon transfer curve, temporal variance against mean signal above the offset, for 5,000 single
pixels (grey) and the whole-sensor medians (circles); line: sensor-wide model; dashed: dark variance. b: The
generalized Anscombe transform, with the median raw value and ±1σ of each recording. c: Noise after the transform,
measured (circles) and from the sensor-wide model (line).

**Per-pixel maps.** In CMOS and sCMOS sensors the offset and the read noise vary from pixel to pixel [9]. An offset map
(DN) replaces o pixel by pixel and removes the fixed pattern. A read-noise map drives the noisy-pixel step, which pulls
pixels noisier than the median towards a weighted local mean. Each pixel receives the weight
w = min(v<sub>0</sub>/v, 1), where v is its noise variance and v<sub>0</sub> the variance of a pixel at the median read
noise at the same local brightness, and the output is m + (t − m) √w, where m is the local mean (Gaussian, σ = 1 voxel)
weighted by w. A pixel at the median noise is unchanged, and a pixel with four times the median noise variance keeps
half of its deviation from the local mean, so that the noise seen by the denoiser is nearly uniform. In a simulation
with 7 % of pixels at more than twice the median read noise, this step brought the error to within 8 % and the ratio to
within 4 % of those of data without noisy pixels; without it, the noisy pixels survived denoising and reduced the ratio
9- to 78-fold.

**Calibration.** The maps are computed by `tools/calibrate_camera.py` from the same kind of dark and flat-field stacks.

- *Offset.* The temporal mean of each pixel over the dark frames, after whole-frame level drift and one cosmic-ray hit
  per pixel have been removed.
- *Read noise.* The temporal standard deviation of each pixel over the same frames, converted to electrons.
- *Gain.* A per-pixel fit of temporal variance against mean across the flat-field levels. Each fit is shrunk towards
  the median gain of its column with the empirical-Bayes weight w = s² / (s² + se²), where s is the true spread between
  pixels (the spread of the fits less their typical error) and se the standard error of the pixel. On this sensor
  s = 0.62 % and se ≈ 1.43 % at 1,024 frames per level, so a typical pixel keeps about 16 % of its own deviation and
  the map consists mostly of the column gains, which appear as the vertical bands in Fig. 2.

Because the gain varies between pixels by less than it can be measured, the pipeline uses a single gain, the median;
the offset and read-noise maps are used in full. The offset map has a median of 34.9 DN, row and column structure, and
a pixel-to-pixel pattern of about 0.4 e⁻. The read-noise map has a median of 2.65 e⁻ and an RMS of 3.20 e⁻ over pixels;
3.3 % of pixels lie above twice the median and 0.35 % above five times the median. These pixels are isolated, many
occur in vertical pairs, and they are invisible in the block means but dominate the 64-pixel square of Fig. 2.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig02_maps.png">
  <img width="800" alt="Offset, read-noise and gain maps over the whole sensor, a 1024-pixel square and a 64-pixel square at the centre" src="docs/how_it_works/figs/fig02_maps.png">
</picture>

**Figure 2.** Offset, read-noise and gain maps over the whole sensor (16 × 16 block means), and a 1,024-pixel and a
64-pixel square at the centre at full resolution. Orange boxes: the next zoom. Values beyond each grey scale clip to
black or white.

[CALIBRATION.md](docs/CALIBRATION.md) describes the calibration in full: the method, the checks and the captures it
requires.

### 2. Data layout and example chunk

The pipeline processes the stack in slabs of whole frames along z, 64 planes when writing a store. Each slab carries a
halo of context planes from its neighbours: 4 planes for 4-plane blocks, and 8 for 8-plane blocks or the ±3 z search
of `full`. The denoised slab without its halo is cut into 64³ chunks, each coded independently, so that any region can
be read by decoding only the chunks it intersects. Chunks are grouped into shards, by default one file per
64 × 1024 × 1024 voxels (256 chunks).

On each GPU, two worker streams alternate slabs, so that the host-to-device copy of one slab overlaps the computation
on another. Raw frames wait in a ring of page-locked host buffers, and host threads write the finished shards.
[DESIGN.md](docs/DESIGN.md) gives the time taken by each stage.

**The example chunk.** Sections 3–7 follow one 64³ chunk through the pipeline. It lies in the structured ROI of
Section 8.2 (128 × 512 × 512 voxels of 0.748 × 0.748 × 2.0 µm, recorded with the sensor of Section 1), at z = 0,
y = 320, x = 192 of the ROI, and contains neurites crossing a dim background (Fig. 3). The ROI was processed as a
whole, as the pipeline would process it, with the offset and read-noise maps, a gain of 0.7195 e⁻/DN and σ<sub>r</sub> =
2.61 e⁻ (the median of the read-noise map). `docs/how_it_works/run_trace.py` records every number quoted here.

The sections trace a 5 × 5 patch in z plane 32 of the chunk, at the edge of a neurite, and the voxel at its centre:
chunk coordinates z = 32, y = 39, x = 36.

1. **Raw value.** 113 DN. The offset map gives 35.54 DN for this pixel and the read-noise map 4.36 e⁻, so
   e = (113 − 35.54) × 0.7195 = 55.73 e⁻.
2. **Transform.** T = 2 √(55.73 + 2.61² + 3/8) = 15.86σ. At this signal one σ is 12.0 DN.
3. **Denoising.** The noisy-pixel step moves the voxel to 15.93σ (Section 3.1), and the denoiser to 16.04σ
   (Sections 3.2–3.5).
4. **Coding.** The decoded value is 16.16σ, within the bound b = 1 of the denoised value (Sections 4–6).
5. **Reading.** The unbiased inverse transform returns 116 DN (Section 6).

The chunk's raw values reach 644 DN (mean 65 DN), and its T values range from −4.9 to 42.2σ.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig03_example_chunk.png">
  <img width="800" alt="Maximum projection of the structured ROI with the example chunk outlined; z plane 32 of the chunk in DN with the patch outlined; the 5 × 5 patch as raw values and in units of σ" src="docs/how_it_works/figs/fig03_example_chunk.png">
</picture>

**Figure 3.** a: The structured ROI, maximum projection over 128 planes, with the example chunk outlined. b: z plane 32
of the chunk, raw values; the box is the traced patch. c: The patch, raw values (DN). d: The patch after the transform
(σ). Orange: the traced voxel.

### 3. Denoising

The denoiser follows the two-pass structure of BM3D [2] and BM4D [1].

#### 3.1 The noisy-pixel step

Before denoising, pixels with more read noise than the median are pulled towards a weighted local mean (Section 1):
w = min(v<sub>0</sub>/v, 1), and the output is m + (t − m) √w. In this ROI 3.3 % of pixels lie above twice the median
read noise and 0.38 % above five times it. The traced pixel has 4.36 e⁻ against the median of 2.61 e⁻, so w = 0.84 at
its brightness, and it moves from 15.86 to 15.93σ. The noisiest pixel of plane 32 (Fig. 4) has 18.6 e⁻ of read noise
and w = 0.061. It reads 2.85σ in a neighbourhood of about 9.5σ, and the step moves it to 7.55σ, where the denoiser no
longer treats it as structure. Across the patch the step changes no value by more than 0.30σ.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig04_noisy_pixels.png">
  <img width="800" alt="Read-noise map and weight of plane 32; a 9 × 9 neighbourhood of the noisiest pixel before and after the step" src="docs/how_it_works/figs/fig04_noisy_pixels.png">
</picture>

**Figure 4.** a: The read-noise map over plane 32 of the chunk. b: The weight w at each pixel's brightness. c, d: A
9 × 9 neighbourhood of the noisiest pixel (orange), before and after the step, in σ. The pixel below it is the second of
a vertical pair.

#### 3.2 Block matching

Reference blocks of 4 × 4 × 4 voxels lie on a grid with spacing 3 in x, y and z: 43 × 171 × 171 = 1,257,363 reference
blocks in this ROI. For each reference block, the denoiser computes the sum of squared differences (SSD) to every block
within ±3 voxels in x and y and ±1 plane in z, 147 candidates in all, and keeps the 8 most similar. The reference
itself, at distance 0, is always among them. Together they form a group. The first pass matches on the output of the
noisy-pixel step, and the second reuses these matches by default; the `full` preset re-matches on the estimate of the
first pass, as BM4D does.

The traced voxel lies in the reference block at ROI position (30, 357, 225), at offset (2, 2, 3) within it. Its
group (Fig. 5) consists of the reference and the blocks shifted by (z, y, x) = (0, +1, −1), (+1, 0, 0), (0, −1, +1),
(−1, 0, 0), (+1, +1, −1), (−1, +1, −1) and (+1, −1, +1), all along the neurite. Their distances are 359–645σ². Two
blocks with the same signal and independent noise would differ by 2 × 64 = 128σ² on average. The ninth candidate
lies at 698σ², and the median candidate at 2,868σ².

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig05_block_matching.png">
  <img width="800" alt="The search window in three planes with the reference block and its seven matches outlined; the distance of all 147 candidates in order" src="docs/how_it_works/figs/fig05_block_matching.png">
</picture>

**Figure 5.** a–c: The search window in the planes one before, at and one after the reference block's first plane, with
the reference block (black, 1) and the matched blocks (orange, numbered by distance) that start in each plane. d: The
distance of all 147 candidates in order; orange: the group.

#### 3.3 First pass: hard thresholding

Each group is transformed with a DCT of length 8 across its blocks, then a 3-D DCT within each block, both orthonormal.
Coefficients below λσ are set to zero (λ = 3.2, σ = 1.25, Section 3.5; the DC coefficient is always kept), and the
group is transformed back. Each block is added to the estimate with weight 1 / (number of kept coefficients), and the
estimate is divided by the sum of the weights at each voxel.

In the traced group, 45 of the 512 coefficients exceed λσ = 4.0 (Fig. 6a). The largest is the DC term, 475.6σ, the
group's mean intensity; the next are 59.7σ and 52.0σ. The other 467 are set to zero. The group's weight is
1/45 = 0.022, and its estimate at the traced voxel is 16.66σ.

#### 3.4 Second pass: Wiener filtering

The same groups are extracted from the output of the noisy-pixel step and from the first-pass estimate p, and both are
transformed. Each noisy coefficient is multiplied by the empirical Wiener gain p² / (p² + σ²), and blocks are
aggregated with weight 1 / Σ gain².

Where the first-pass coefficient is large the gain is close to 1, and where it is small the gain is close to 0
(Fig. 6b). In the traced group the median gain is 0.036, and 15 % of the gains exceed 0.5. Σ gain² is 60.0, so the
group's weight is 0.017, and its estimate at the traced voxel is 16.17σ. Unlike the hard threshold, the Wiener filter
shrinks the intermediate coefficients rather than cutting them (Fig. 6c).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig06_filter_passes.png">
  <img width="800" alt="Coefficient magnitudes of the group with the threshold; Wiener gain against the first-pass coefficient; filtered against noisy coefficients for both passes" src="docs/how_it_works/figs/fig06_filter_passes.png">
</picture>

**Figure 6.** The traced group's 512 coefficients. a: Magnitudes in decreasing order, with the threshold λσ. b: The
Wiener gain of pass 2 against the magnitude of the first-pass coefficient. c: Each coefficient after filtering against
before, for pass 1 (zeros drawn at the bottom) and pass 2; dotted: unchanged.

**Aggregation.** Each voxel receives an estimate from every block, of every group, that covers it. The traced voxel is
covered by 13 blocks from 5 groups (Fig. 7). Their estimates range from 15.3 to 16.4σ, and their weighted mean is
16.04σ, against 15.93σ before denoising. Recomputed in double precision from the kernel's matches, the value agrees
with the FP32 kernel to 10⁻⁶σ. The default tensor-core kernel computes in FP16 and gives 16.04σ as well, 0.0013σ
higher; over the whole chunk the two kernels differ by 0.0008σ RMS.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig07_group_aggregation.png">
  <img width="800" alt="The eight blocks of the group, noisy and after each pass; the thirteen estimates of the traced voxel against their weights" src="docs/how_it_works/figs/fig07_group_aggregation.png">
</picture>

**Figure 7.** a: Plane 3 of each block of the traced group: after the noisy-pixel step and after each pass; black box:
the reference block; orange: the traced voxel. b: The 13 estimates of the traced voxel and their weights; line: the
weighted mean, the denoiser's output; dashed: the value before denoising.

#### 3.5 Strength

The filter strength is σ = 1.25 in T units, the strength at which the reference BM4D library is run in the comparisons.

#### 3.6 Flat-tile skipping

The volume is divided into 16 × 64 × 64 tiles. A tile is flat when every 4 × 8 × 8 box mean within it lies within
c · σ / 16 of the mean of the tile (c = 5). Reference blocks inside flat tiles are not processed; their voxels are
filled during the final division from a smooth low-resolution estimate, a trilinear interpolation of the box means.
Skipping changes nothing measurable on structured data and makes dim and empty regions several times faster. None of
the 512 tiles of the structured ROI is flat, so every reference block of the example is processed.

#### 3.7 Kernels

Both passes run as fused CUDA kernels. Matching uses one kernel per pass. The group transforms are small matrix
products, which the default filter computes on tensor cores (FP16 inputs, FP32 accumulation). Partial sums are
accumulated in shared memory as 32-bit fixed-point values, which replaces floating-point atomic additions to global
memory, and a single kernel walking along z divides by the weights and fills the skipped voxels. An FP32 filter covers
the settings that the tensor-core kernels do not support: 16 matches and 8-plane blocks. The reference spacing must not
exceed the block size, 4 in x and y and 4 planes in z (8 in z with 8-plane blocks); otherwise voxels between blocks
would not be covered.

### 4. Coding

The coder operates on each 64³ chunk of the denoised volume d, in T units, with bound b. The example uses b = 1.

#### 4.1 Transform

The mean of the chunk is subtracted, and a CDF 9/7 wavelet [10, 11] with SPERR's lifting constants and symmetric
extension is applied over 5 dyadic levels, in x, then y, then z at each level. This leaves 2³ approximation
coefficients and 7 detail bands per level (Fig. 8a). The detail bands are named by the axes along which they are
high-pass: band x of level 1 holds the finest detail along x. All arithmetic is in single precision without fused
multiply-add and in the same order on the GPU and in the CPU decoder, so that both reconstruct identical values.

The example chunk's mean is 10.36σ. Each voxel has one coefficient in each band of each level, at its position halved
once per level. At level 1, the traced voxel's coefficients are 1.72σ in band x (it lies at the edge of a neurite
running mostly along y), 0.66 and −0.60σ in bands y and yx, 0.61σ in band z, and less than 0.2σ in magnitude in the
other three.

#### 4.2 Quantization and the error guarantee

Every coefficient is rounded to a multiple of q = 1.5 b (mid-tread uniform quantizer), giving the integer k, and the
chunk is reconstructed exactly as the decoder will reconstruct it. Every voxel that differs from d by more than b is
stored as an outlier, by its index and a correction rint((d − d̂) / b) · b, which brings it to within b/2. Every voxel
of the decoded chunk is therefore within b of the denoised data. The step of 1.5 b was the best measured trade-off
between the bits spent on coefficients and on outliers. A chunk whose voxels all lie within b of its mean is stored as
that mean alone, in 5 bytes.

In the example, k = rint(1.72 / 1.5) = 1 in band x; the other six level-1 coefficients of the traced voxel round to 0.
Of the chunk's 262,144 coefficients, 10,188 (3.9 %) are nonzero (Fig. 8b, c). The finest level holds 229,376
coefficients, of which 3,478 (1.5 %) are nonzero; at levels 4 and 5 and in the approximation almost all are nonzero.
The approximation coefficients are k = 197, −86, −166, −161, 170, 41, 20 and 95.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig08_wavelet.png">
  <img width="800" alt="Plane 0 of the wavelet coefficients with the band boundaries; the quantized values of the same plane; total and nonzero coefficients per level" src="docs/how_it_works/figs/fig08_wavelet.png">
</picture>

**Figure 8.** a: Plane z = 0 of the chunk's wavelet coefficients (log of the magnitude), with the boundaries of the
bands of each level; the approximation is at the top left. b: The same plane after quantization, k. c: Coefficients and
nonzero k at each level (1 = finest; A = approximation).

Before the correction, the reconstruction differs from the denoised chunk by up to 2.09σ, with an RMS of 0.155σ. 55
voxels (0.021 %) lie beyond b = 1 (Fig. 9) and are stored as outliers; afterwards the largest error is 0.996σ. The
traced voxel decodes to 16.16σ, 0.12σ above its denoised value, and needs no correction.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig09_outliers.png">
  <img width="800" alt="Error of plane 32 before and after the outlier correction; histogram of the error of all voxels of the chunk" src="docs/how_it_works/figs/fig09_outliers.png">
</picture>

**Figure 9.** a, b: Decoded minus denoised value in plane 32, before the outlier correction and as stored; circles:
the plane's outliers. c: The error of all voxels of the chunk, before the correction and as stored; dashed: ±b.

#### 4.3 Range coding

The quantized coefficients are coded in band order, coarsest first, and in Morton order within a band, with an adaptive
binary range coder (that of LZMA: 12-bit probabilities, adaptation shift 5) [12, 13]. Each 4³ block of 64 coefficients
has a zero-block flag, whose context is formed from the 8 parent coefficients and the previous block. Each coefficient
in a nonzero block has a significance bit, with context from the level, the magnitude of the parent and the causal
neighbours in x, y and z; a bypass sign bit; and a magnitude coded in unary up to 14, followed by an adaptive
Exp-Golomb escape.

Each chunk is split into 22 independent streams, so that no single GPU thread carries most of a chunk: stream 0 holds
the approximation and every level except the two finest, the second-finest level has one stream per band, and the
finest level has two streams per band, each a contiguous range of whole 4³ blocks. The decoder runs stream 0 first,
then the second-finest bands, then the finest. The initial probabilities were trained on counts from real denoised
data, so that short streams spend fewer bits on adaptation. A stream with no nonzero coefficient is stored empty.

A range coder spends on each binary decision about −log₂ of the probability it assigned to the outcome, so a likely
outcome costs a fraction of a bit. The traced voxel's coefficient in band x of level 1 (k = +1) takes four decisions
in its stream (Table 4).

**Table 4.** The decisions that code the traced voxel's level-1 coefficients.

| Band | k | Decisions (outcome: bits) | Bits |
|---|---|---|---|
| x | +1 | block flag (nonzero: 1.52), significance (1: 2.14), sign (+: 1), magnitude above 1 (no: 0.13) | 4.79 |
| y | 0 | block flag (nonzero: 1.49), significance (0: 0.45) | 1.94 |
| z | 0 | block flag (nonzero: 1.91), significance (0: 0.30) | 2.21 |
| yx, zx, zy | 0 | block flag (all zero: 0.17, 0.15, 0.25) | 0.17, 0.15, 0.25 |
| zyx | 0 | none: the whole band is zero, and its two streams are empty | 0 |

<sub>A block flag is shared by the 64 coefficients of a 4³ block; its cost is listed once, with the coefficient that
it precedes.</sub>

Over the chunk, the coder takes 91,546 decisions. Their information content agrees with the bytes written to within
3–4 bytes per stream, the cost of closing a stream (Fig. 10a). Significance bits take 2,749 bytes, magnitudes 2,163, the
10,180 signs of the detail coefficients 1,272 (one bit each), escapes 266, zero-block flags 174 and the approximation 11
(Fig. 10b).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig10_range_coding.png">
  <img width="800" alt="Bytes written per stream with the information content; bytes by kind of decision" src="docs/how_it_works/figs/fig10_range_coding.png">
</picture>

**Figure 10.** a: Bytes written to each of the 22 streams of the chunk; black: the information content of the stream's
decisions, in bytes. b: The information content by kind of decision.

### 5. Store format

A store is an OME-Zarr 0.5 group [17] of zarr v3 arrays [16], one per level: `0` (full resolution), `1`, `2`, …. Each
level is the 2 × 2 × 2 mean of the denoised data in T units, coded at the same bound b. The shards use the standard
`sharding_indexed` codec with inner 64³ chunks in C order and a crc32c-checked index; only the inner chunk codec is
specific to blockwave, named `blockwave.wavelet` in `zarr.json`. The bound, the gain, offset
and read noise of the transform, and the configuration of the range coder are stored in the codec configuration, so
that a store is self-describing. Edge chunks are padded by replication to 64³, and zarr ignores the padding.

A wavelet chunk (kind 5) is stored as

```
[u8 kind = 5][f32 mean][varint outliers][varint stream mask][varint bytes per non-empty stream]
[the non-empty streams][outliers: u32 (voxel index << 14 | correction & 0x3FFF)]
```

and a constant chunk (kind 3) as `[u8 3][f32 mean]`.

The example chunk occupies 6,967 bytes, 0.21 bits per voxel, against 524,288 bytes raw: a ratio of 75 (Table 5,
Fig. 11). Its first bytes are `05` (kind 5), `fa b0 25 41` (the mean, 10.36σ, as a little-endian float), `37` (55
outliers) and `ff ff 3f` (the mask: streams 0–19 non-empty). The same chunk coded at bound 1 without denoising takes
87,041 bytes (6.0×), so that denoising makes it 12.5 times smaller.

**Table 5.** The bytes of the example chunk.

| Part | Bytes |
|---|---|
| Kind and mean | 5 |
| Varints: outliers, stream mask, 20 stream lengths | 1 + 3 + 33 |
| Stream 0 (approximation, levels 3–5) | 1,916 |
| Level-2 streams (7) | 2,694 |
| Level-1 streams (14, two empty) | 2,095 |
| Outliers (55 × 4) | 220 |
| Total | 6,967 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig11_chunk_bytes.png">
  <img width="800" alt="The chunk's size raw, coded without denoising and coded after denoising, to scale; the composition of the compressed chunk" src="docs/how_it_works/figs/fig11_chunk_bytes.png">
</picture>

**Figure 11.** a: The example chunk raw, coded at bound 1 without denoising, and coded after denoising, to scale.
b: The parts of the compressed chunk.

### 6. Reading and the inverse transform

`blockwave.store.read_slab` decodes a layer of chunks on the GPU, and `register_zarr_codec` allows zarr-python to read
any store with the CPU decoder (numba), bit-identical to the GPU decoder. Decoding inverts each stage: the streams give
back k, the inverse wavelet of k · q plus the mean gives the reconstruction, and the outlier corrections are added. For
the example chunk the CPU decoder reproduces the encoder's reconstruction bit for bit. Values are returned in T units,
electrons or DN. For denoised data the algebraic inverse of the transform is biased at low signal, so the conversion
uses the exact unbiased inverse [6]: a table of E[T] against e, computed by Gauss–Hermite quadrature and inverted by
interpolation. DN are given on the median offset of the sensor, so that the fixed pattern removed by an offset map
stays removed.

The traced voxel decodes to 16.16σ, which the unbiased inverse returns as 116 DN (Fig. 12); the denoised value, 16.04σ,
corresponds to 114.6 DN, and the raw value, put on the median offset, to 112.3 DN. The algebraic inverse would give
115.6 DN; over the dimmer half of the chunk it reads 0.36 DN low on average. Over the whole chunk (Table 6) the error
is at most 0.996σ, with an RMS of 0.155σ (1.47 DN) and a mean of −0.025 DN.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig12_decoding.png">
  <img width="800" alt="The patch denoised and decoded in units of σ, their difference, and the decoded patch in DN" src="docs/how_it_works/figs/fig12_decoding.png">
</picture>

**Figure 12.** The traced patch. a: Denoised. b: Decoded. c: Decoded minus denoised, on the scale of the bound.
d: Decoded, in DN.

**Table 6.** Decoding error over the example chunk, b = 1.

| Quantity | Value |
|---|---|
| Maximum error (σ) | 0.996 (the bound is 1) |
| RMS error (σ) | 0.155 |
| RMS error (DN) | 1.47 |
| Mean error, bias (DN) | −0.025 |
| Outliers | 55 of 262,144 voxels |

The error is measured against the denoised volume, which the bound refers to. The error against the true signal is
that of the denoiser plus that of the coder, as measured on held-out data in Section 8.

`tools/neuroglancer_visualization.py` serves stores over HTTP to Neuroglancer [18]. It decodes the requested chunks on the GPU (or on CPU
threads) in batches, with a cache. Lower pyramid levels can be virtual: computed on read from the level below instead
of being stored.

### 7. Rate–distortion: the bound b

b sets the trade-off between size and error. A larger b gives a coarser quantizer step q = 1.5 b, more zero
coefficients and a shorter code; the maximum error grows in proportion. Fig. 13 shows plane 32 of the example chunk
decoded at b = 1, 2 and 4 with its error on a common scale, and Table 7 gives the chunk's size and error at each bound.
The RMS error grows more slowly than the bound: at b = 4 it is 0.37σ.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig13_bound.png">
  <img width="800" alt="Plane 32 decoded at bounds 1, 2 and 4, and the error of each" src="docs/how_it_works/figs/fig13_bound.png">
</picture>

**Figure 13.** Plane 32 of the example chunk decoded at b = 1, 2 and 4 (top), with the compression ratio of the chunk,
and the error against the denoised chunk (bottom), on one scale.

**Table 7.** The example chunk at each bound.

| b (σ) | Compressed (bytes) | Ratio | Maximum error (σ) | RMS error (σ) | RMS error (DN) | Outliers |
|---|---|---|---|---|---|---|
| 0.5 | 12,489 | 42 | 0.499 | 0.097 | 0.88 | 178 |
| 1 | 6,967 | 75 | 0.996 | 0.155 | 1.47 | 55 |
| 1.5 | 4,915 | 107 | 1.500 | 0.203 | 1.99 | 24 |
| 2 | 3,769 | 139 | 1.996 | 0.244 | 2.44 | 8 |
| 3 | 2,585 | 203 | 2.824 | 0.312 | 3.16 | 3 |
| 4 | 1,980 | 265 | 3.959 | 0.368 | 3.75 | 1 |

### 8. Speed, quality and ratio

#### 8.1 Denoiser preset and bound

Three settings trade speed, quality and ratio: the denoiser preset (or the dial `--level`), the coder bound b and the
flat-tile threshold c. Table 8 lists their effect on a structured and a diffuse ROI.

**Table 8.** Held-out quality and ratio on a structured and a diffuse ROI, wavelet coder, bound 1 unless stated;
denoiser speed on one RTX A6000.

| Setting | Denoiser (Gpixel/s) | Structured: foreground error / ratio | Diffuse: foreground error / ratio |
|---|---|---|---|
| `balanced` (default) | 2.16 | 0.404 / 113 | 1.263 / 2,161 |
| `full` (BM4D's settings) | 0.37 | 0.376 / 112 | 1.19 / 1,497 |
| 3 passes | 1.55 | 0.386 / 110 | 1.252 / 2,094 |
| `s3r2` (search ±2) | 2.45 | 0.405 / 111 | 1.265 / 1,900 |
| `zs4` (z spacing 4) | 2.64 | 0.425 / 110 | 1.278 / 2,205 |
| `step4` (x/y spacing 4) | 3.16 | 0.487 / 103 | 1.309 / 2,079 |
| `fast` | 3.57 | 0.490 / 102 | 1.284 / 1,811 |
| 1 pass | 3.54 | 0.576 / 117 | 1.372 / 2,327 |
| `balanced`, bound 0.75 | – | 0.370 / 88 | 1.252 / 1,522 |
| `balanced`, bound 1.5 | – | 0.491 / 161 | 1.309 / 3,624 |
| `balanced`, bound 2 | – | 0.600 / 208 | 1.369 / 5,175 |

<sub>Foreground error: held-out mean squared error on bright structure, in units of the noise variance (lower is
better). An empty ROI codes to constant chunks at every setting (about 105,000×).</sub>

At matched quality, a looser bound is better than a lighter denoiser: `step4` reaches a foreground error of 0.487 at
103×, whereas `balanced` at bound 1.5 reaches 0.491 at 161×. The lighter presets therefore buy speed, not ratio. `full`
lowers the foreground error by 7 % on structured data, at the same ratio and 5.8 times the denoising time; on diffuse
data its ratio is 31 % lower, because it does not skip flat tiles. Raising c above 5 changes nothing on structured
data; on dim diffuse data it trades fine detail for ratio, and at c = 12 the foreground error rises by 37 % and the
ratio reaches 5,273×.

#### 8.2 Test ROIs and scoring

The remaining results use three 128 × 512 × 512 ROIs of a public light-sheet recording made with the sensor of Figs. 1
and 2, over the same planes and typed by the rule of `blockwave.compare_large`: a structured region with a neuron (mean
15 e⁻), a diffuse region with dim, sparse labelling (mean 8.5 e⁻), and an empty region with background only (mean
1.7 e⁻). The compression ratio is the number of raw bytes over the number of compressed bytes, data only. The error is
the RMS error against the true signal, in σ, from the held-out split (Overview). For copies that were not denoised,
the extra noise of the split is subtracted from the error, so that lossless storage of the raw data scores its own
noise, 1.10–1.12σ here; this is slightly above 1 because the measured noise is slightly above the sensor-wide model.
Fine detail is the fraction of the held-out signal of the raw data in the band from 0.25 to 0.5 of the Nyquist
frequency that survives (raw = 1); it is left blank where there is too little fine signal to measure.

#### 8.3 Which camera maps matter

Fig. 14 and Table 9 compare four versions of the blockwave denoiser (`balanced`), all with a single gain: with the
sensor-wide offset and read noise only (none), with the offset map (O), with the read-noise map through the noisy-pixel
step (R), and with both (OR), the configuration of every other result here. All four are scored on the same held-out
split, in the same units.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig14_map_choice.png">
  <img width="800" alt="For the structured, diffuse and empty ROIs: a raw image each, then the change in RMS error and in compression ratio that the offset map, the read-noise map and both make against no maps, grouped by ROI type, and the fine detail kept" src="docs/how_it_works/figs/fig14_map_choice.png">
</picture>

**Figure 14.** Effect of the camera maps on the structured, diffuse and empty ROIs. a–c: Raw data, maximum projection
over 128 planes (structured, diffuse) or the middle plane (empty). d: Change in RMS error against the true signal after
denoising, relative to the denoiser without maps, in percent (negative is better). e: Change in compression ratio of
the wavelet coder at bound 1, relative to the denoiser without maps, in percent (positive is better). f: Fine detail
kept; none for the empty ROI, which has no fine structure. Table 9 gives the absolute values.

**Table 9.** RMS error (σ) and compression ratio (wavelet coder, bound 1) by the camera maps used, read from Fig. 14.

| Maps | Structured: error | Structured: ratio | Diffuse: error | Diffuse: ratio | Empty: error | Empty: ratio |
|---|---|---|---|---|---|---|
| None | 0.152 | 152 | 0.184 | 541 | 0.120 | 11,513 |
| O | 0.141 | 151 | 0.172 | 520 | 0.068 | 11,267 |
| R | 0.155 | 161 | 0.184 | 653 | 0.119 | 24,892 |
| OR | 0.145 | 161 | 0.172 | 653 | 0.066 | 24,892 |

The offset map lowers the error by 7 % on the structured and diffuse ROIs and by 43 % on the empty ROI, where the
fixed pattern is a large share of what remains, and it barely changes the ratio. The read-noise map raises the ratio by
6 % (structured), 21 % (diffuse) and 2.2-fold (empty) at the same error: without it, noisy pixels survive denoising as
isolated points that the coder must preserve. Fine detail is about 0.90 on the structured ROI with any maps; on the
diffuse ROI it falls slightly with the offset map (0.37 → 0.33). blockwave uses a single gain, because the per-pixel
spread of the gain (Fig. 2) is smaller than it can be measured.

#### 8.4 Comparison with other coders, with and without denoising

Every pipeline in this comparison begins with the offset map, the transform and the noisy-pixel step with the
read-noise map. Then either the blockwave denoiser (`balanced`) runs or nothing does ("not denoised"), followed by one
of the coders of Table 10.

**Table 10.** Coders compared.

| Coder | Input | Chunks | Bound b |
|---|---|---|---|
| blockwave wavelet | T units | 64³ (in the store) | Maximum error, σ |
| SPERR [3] | T units | 128³ (HDF5) | Maximum error, σ |
| SZ3 [14] | T units | 128 × 256 × 256 (HDF5) | Maximum error, σ |
| ZFP [21] | T units | 128 × 256 × 256 (HDF5) | Accuracy tolerance, σ; ZFP lands far inside it, so it is shown up to 8 |
| JPEG-LS [22] | T × 16, as integers | Each plane | Near-lossless limit 16b, i.e. b σ (+1/32 σ from rounding) |
| Zstd [23], LZ4HC [24] | Output in whole DN, or the raw data | Whole ROI | Lossless (levels 1, 3, 19 and 1, 5, 9) |

The encoding speed is the encoding time alone, the best of several warm runs, in Mvoxel/s of the 33.5-Mvoxel ROI.
The wavelet coder runs on one GPU and the other coders on one CPU thread, so the two are not directly comparable; the
speed panels show the ratio of each coder against its cost on the hardware on which it runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig15_ratio_error_speed.png">
  <img width="800" alt="Compression ratio against RMS error (top) and against encode speed (bottom) for the structured, diffuse and empty ROIs: each coder with and without denoising, lossless coders on the denoised output and on the raw data" src="docs/how_it_works/figs/fig15_ratio_error_speed.png">
</picture>

**Figure 15.** Compression ratio against RMS error (a–c) and against encoding speed (d–f) on the structured (a, d),
diffuse (b, e) and empty (c, f) ROIs. Filled symbols and solid lines: after the blockwave denoiser; open symbols and
dashed lines: not denoised ("raw" in the legend). Numbers: bound of the wavelet coder (on the empty ROI, bounds 1–4 code to the same point).
a–c, solid horizontal line: the noise of the raw data; dotted line: the denoised volume before coding. d–f, dotted
line: the speed of the denoiser alone (GPU; "blockwave, denoised only" in the legend). In the legend, blockwave is the denoiser followed by the wavelet coder;
"Wavelet, raw" is the wavelet coder without the denoiser.

Denoising accounts for most of the compression. Coding the raw data at bound 1 gives at most 9.6×, with at least the
noise of the data as error, and lossless coders reach 1.5–3.4×. After denoising, the wavelet coder at bound 1 reaches
161×, 649× and 24,900× on the three ROIs, with RMS errors of 0.17σ, 0.18σ and 0.066σ, against 0.15σ, 0.17σ and
0.066σ before coding and 1.1σ for the raw data. Coding noisy data as coarsely as bound 4 also smooths it, so its error
falls below the noise (0.72σ at 78× on the structured ROI), but this smoothing disregards structure, and the error
remains far above that of the denoised copies.

- *Wavelet coder and SPERR.* On the structured ROI the two have the same error to within 0.015σ at every bound, and
  the wavelet coder reaches a 17–20 % higher ratio (161 against 137, 304 against 253, 586 against 488). On the diffuse
  ROI its ratio is 11–13 % higher at bounds 1 and 2 at the same error, and 47 % higher at bound 4 with 0.035σ more
  error. On the empty ROI SPERR codes the denoised background 1.1, 2.3 and 3.7 times smaller at bounds 1, 2 and 4, at
  the same error. The wavelet coder encodes at 1,300–2,400 Mvoxel/s on the GPU, SPERR at about 9 Mvoxel/s on one CPU
  thread.
- *SZ3* matches or exceeds the ratio of the wavelet coder at bound 1, with 1.4–4.6 times its RMS error. On the empty
  ROI its ratio falls at looser bounds (84,700 → 2,200 → 1,300×) as its error rises to 1.3σ: it codes structure that
  is not present in the data.
- *ZFP* adds little error at any tolerance but reaches only 11–41×.
- *JPEG-LS* spends its whole bound. On the flat empty ROI its reconstruction lies below the input almost everywhere,
  which appears as the darker column in Fig. 18; this is within its bound, but it is a bias. On the diffuse ROI it
  leaves horizontal streaks (Fig. 17).
- *Lossless coders on the denoised output*, in whole DN, keep the error of the denoiser. They reach 2.9–8.4× on the
  structured ROI, 4.0–17× on the diffuse ROI and 250–11,900× on the empty ROI. Zstd at level 19 runs at under
  1 Mvoxel/s except on the empty ROI.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig16_montage_structured.png">
  <img width="800" alt="Structured ROI: maximum projections in xy and xz and a zoom for raw data, raw data with the wavelet coder, BM4D, blockwave denoised only, blockwave (denoiser and wavelet coder), and the denoised output through each other coder" src="docs/how_it_works/figs/fig16_montage_structured.png">
</picture>

**Figure 16.** Structured ROI. Rows: maximum projection over all 128 planes in xy; the orange box at full resolution;
maximum projection in xz over the rows of the box. Columns: raw data; raw data through the wavelet coder at bound 1,
not denoised; the reference BM4D library, with the same input (offset map, transform, noisy-pixel step) and strength;
blockwave, denoised only (the denoiser's output before coding); blockwave, the denoiser followed by the wavelet coder at bound 1; the
denoised output through each other coder ("Denoised + SPERR 1" and so on; bound in σ), with the compression ratio under
each title. One grey scale in DN, set by the range of the denoised projection, so that the raw columns may clip; noise
raises a maximum projection, so the raw columns appear brighter than the denoised ones. The denoised columns have the
fixed pattern of the offset map removed. Voxel size 0.748 × 0.748 × 2.0 µm.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig17_montage_diffuse.png">
  <img width="800" alt="Diffuse ROI: the same views and columns as Figure 16" src="docs/how_it_works/figs/fig17_montage_diffuse.png">
</picture>

**Figure 17.** Diffuse ROI, with the views and columns of Fig. 16. JPEG-LS leaves horizontal streaks, and SZ3 faint
block edges in the zoom.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig18_montage_empty.png">
  <img width="800" alt="Empty ROI: the same columns as Figure 16, single planes" src="docs/how_it_works/figs/fig18_montage_empty.png">
</picture>

**Figure 18.** Empty ROI, with the columns of Fig. 16. Rows: single planes rather than projections, namely the middle xy
plane, the orange box at full resolution and the xz plane through the centre row of the box; with nothing to project,
a maximum projection would show only the maximum of the noise. Grey scale 30–50 DN, narrow enough to show any texture
left in the denoised columns. The coders reconstruct the background at levels that differ by a few DN, SZ3 higher than
the others; the JPEG-LS column is darker because of the bias described above.


#### 8.5 Fidelity to the denoised volume: PSNR and SSIM

Sections 8.1–8.4 score each pipeline against the true signal, on held-out noise. PSNR and SSIM measure something
narrower: how faithfully a coder reproduces its input, here the uncompressed output of the denoiser. Each ROI was
denoised once, and each coder's output at each bound was compared with that volume (`docs/how_it_works/run_fidelity.py`).
Both volumes were converted to DN with the unbiased inverse transform. R is the range of the denoised ROI: 1,048 DN for
the structured ROI and 562 DN for the diffuse ROI. PSNR = 10 log₁₀(R² / MSE). SSIM [25] uses a Gaussian window of
σ = 1.5 pixels with K₁ = 0.01 and K₂ = 0.03, and is computed in each xy plane and averaged over the planes.
Fig. 19e and f set PSNR against encoding speed, and Table 11 sets both measures beside the compression ratio, the error
against the true signal (Section 8.4) and the encoding speed of each pipeline. At bound 1, blockwave's coder encodes at
1,350–1,920 Mvoxel/s on the GPU. The two coders that match or exceed its PSNR run on one CPU thread: SPERR at about
9 Mvoxel/s, at a 10–15 % lower ratio, and ZFP at 57–79 Mvoxel/s, at ratios of only 11–38.

- **Wavelet coder.** At bound 1 the wavelet coder reproduces the denoised volume at 60.9 dB and an SSIM of 0.9996 on the
  structured ROI, and at 63.2 dB and 0.9997 on the diffuse ROI (RMS error 0.95 and 0.39 DN). The raw data differ from
  the same denoised volume by 43.7 dB (SSIM 0.960) and 39.6 dB (0.898). The coding error is therefore 17–24 dB below
  the noise that the denoiser removed.
- **SPERR.** On the structured ROI, SPERR comes within 0.4 dB of the wavelet coder at every bound, at a ratio 12–17 %
  lower. On the diffuse ROI the two agree up to bound 1. At bounds 2 and 4 the wavelet coder gives up 1.3 and 2.7 dB
  for a ratio 13 % and 47 % higher.
- **SZ3.** At the same bound, SZ3 is 5.8 dB (structured) and 8.5 dB (diffuse) below the wavelet coder. A predictor's
  errors spread evenly up to the bound, whereas most of the wavelet coder's errors lie far inside it.
- **ZFP.** ZFP gives the highest PSNR at every setting, since it lands far inside its tolerance, but at ratios of only
  11–38.
- **JPEG-LS.** JPEG-LS gives the lowest: 50.1 and 46.6 dB at bound 1. Its error fills the bound and adds the rounding of
  T to steps of 1/16 σ.
- **Empty ROI.** The denoised empty ROI spans only 0.9 DN, so PSNR and SSIM relative to its range carry no meaning
  there: a coder that is everywhere within 0.05 DN scores only 25 dB. Its RMS errors at bound 1 are 0.054 DN (wavelet),
  0.044 DN (SPERR), 0.025 DN (ZFP), 1.24 DN (SZ3) and 2.86 DN (JPEG-LS), which reflects the background levels noted
  under Fig. 18.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works/figs/dark/fig19_psnr_ssim.png">
  <img width="800" alt="PSNR and SSIM against compression ratio, and PSNR against encoding speed, for each coder on the denoised structured and diffuse ROIs, with the raw data for reference" src="docs/how_it_works/figs/fig19_psnr_ssim.png">
</picture>

**Figure 19.** PSNR (a, b) and SSIM (c, d) of each coder's output against the uncompressed denoised volume, against
compression ratio, and PSNR against encoding speed (e, f), on the structured (a, c, e) and diffuse (b, d, f) ROIs.
blockwave: the denoiser followed by the wavelet coder; the other coders code the same denoised volume. Each line runs
over the bounds (blockwave, SPERR and SZ3: 0.5, 1, 2, 4; ZFP: 1, 2, 4, 8; JPEG-LS: 1, 2, 4; speed was timed from bound
1); numbers: the bound of blockwave. Black line: the raw data against the same denoised volume, the noise that the
denoiser removed. e, f, dotted line: the speed of the denoiser alone ("blockwave, denoised only", GPU); blockwave's coder runs on the same GPU, the
other coders on one CPU thread. The wavelet coder, SPERR and ZFP lie within
0.002 of an SSIM of 1 at every bound; Table 11 gives the values.

**Table 11.** The pipelines at bound 1 (ZFP: tolerance 4) on each ROI: compression ratio; RMS error against the true
signal, on held-out noise (Fig. 15); PSNR and SSIM against the uncompressed denoised volume (Fig. 19); encoding speed.

| Pipeline | Ratio | Error vs true signal (σ) | PSNR vs denoised (dB) | SSIM vs denoised | Encode speed (Mvoxel/s) |
|---|---|---|---|---|---|
| **Structured ROI** | | | | | |
| Raw data, Zstd 19 (lossless) | 2.8 | 1.12 | 43.7 | 0.960 | 0.7 |
| Not denoised, wavelet 1 | 6.1 | 1.19 | – | – | 871 (GPU) |
| blockwave: denoised only, before coding | – | 0.145 | reference | reference | 1,753 (GPU) |
| blockwave: denoised, wavelet 1 | 161 | 0.173 | 60.9 | 0.9996 | 1,348 (GPU) |
| Denoised, SPERR 1 | 137 | 0.171 | 61.1 | 0.9996 | 8.7 |
| Denoised, SZ3 1 | 160 | 0.279 | 55.1 | 0.9986 | 50 |
| Denoised, ZFP 4 | 21.6 | 0.161 | 65.3 | 0.9998 | 69 |
| Denoised, JPEG-LS 1 | 63.9 | 0.509 | 50.1 | 0.9934 | 226 |
| Denoised, whole DN, Zstd 19 (lossless) | 8.4 | 0.153 | – | – | 0.7 |
| **Diffuse ROI** | | | | | |
| Raw data, Zstd 19 (lossless) | 3.1 | 1.12 | 39.6 | 0.898 | 0.6 |
| Not denoised, wavelet 1 | 6.2 | 1.20 | – | – | 864 (GPU) |
| blockwave: denoised only, before coding | – | 0.172 | reference | reference | 393 (GPU) |
| blockwave: denoised, wavelet 1 | 649 | 0.182 | 63.2 | 0.9997 | 1,922 (GPU) |
| Denoised, SPERR 1 | 584 | 0.181 | 63.5 | 0.9997 | 8.9 |
| Denoised, SZ3 1 | 1,351 | 0.258 | 54.7 | 0.9989 | 38 |
| Denoised, ZFP 4 | 32.0 | 0.178 | 65.4 | 0.9997 | 74 |
| Denoised, JPEG-LS 1 | 558 | 0.523 | 46.6 | 0.9948 | 463 |
| Denoised, whole DN, Zstd 19 (lossless) | 16.8 | 0.180 | – | – | 0.7 |
| **Empty ROI** | | | | | |
| Raw data, Zstd 19 (lossless) | 3.4 | 1.10 | – | – | 0.7 |
| Not denoised, wavelet 1 | 6.3 | 1.18 | – | – | 875 (GPU) |
| blockwave: denoised only, before coding | – | 0.066 | reference | reference | 3,242 (GPU) |
| blockwave: denoised, wavelet 1 | 24,892 | 0.066 | – | – | 2,442 (GPU) |
| Denoised, SPERR 1 | 28,280 | 0.066 | – | – | 9.2 |
| Denoised, SZ3 1 | 84,733 | 0.305 | – | – | 46 |
| Denoised, ZFP 4 | 37.9 | 0.069 | – | – | 78 |
| Denoised, JPEG-LS 1 | 4,599 | 0.707 | – | – | 514 |
| Denoised, whole DN, Zstd 19 (lossless) | 11,890 | 0.072 | – | – | 329 |

<sub>Error against the true signal: the held-out score of Section 8.2. PSNR and SSIM: as defined above, in DN; not
given for the empty ROI, whose denoised volume spans 0.9 DN, nor for the pipeline without denoising and the denoised
output in whole DN, which were not compared with the denoised volume (the latter differs from it only by rounding to
whole DN). Encoding speed: the coder alone, best of several warm runs, on one GPU (marked) or
one CPU thread (Section 8.4); the denoiser's speed includes the noisy-pixel step.</sub>

---

## Notation

| Symbol | Meaning |
|---|---|
| DN | Digital number, the integer value the camera reports |
| e⁻ | Photoelectron |
| o | Offset (DN), one value or a per-pixel map |
| g | Gain (e⁻/DN) |
| σ<sub>r</sub> | Read noise (e⁻), one value or a per-pixel map |
| e | Signal in electrons, (x − o) · g |
| T | Transformed value, 2 √(e + σ<sub>r</sub>² + 3/8); noise ≈ 1 |
| σ | Noise standard deviation; after the transform, 1 |
| b | Coder bound: the largest change to any voxel of the denoised volume (σ) |
| q | Quantizer step of the wavelet coefficients, 1.5 b |
| k | A quantized wavelet coefficient, rint(coefficient / q); what the range coder stores |
| Outlier | A voxel more than b from the denoised value after quantization, stored with an exact correction |
| Stream | One of 22 independently decodable range-coded parts of a chunk |
| c | Flat-tile threshold, in sixteenths of σ |
| Group | A reference block and its matched blocks |
| Slab, halo | Planes processed together; context planes on each side |
| Chunk, shard | The unit of coding (64³ voxels); one file of many chunks |
| Foreground error | Held-out mean squared error on bright structure, in units of the noise variance |

---

## Install

blockwave requires Python 3.10 or later, numpy and scipy. Denoising, coding, the store and camera ingest require an
NVIDIA GPU with CUDA 12 (developed on RTX A6000 cards); decoding also runs on the CPU, and the calibration and
comparison tools in `tools/` run on the CPU.

```bash
pip install ".[gpu,zarr]"       # the library: CuPy, numba, zarr-python
pip install ".[tools]"          # tools/: TIFF, HDF5 and .ims input; SPERR / SZ3 / ZFP through hdf5plugin, the bm4d library, CAREamics
pip install ".[gpu,docs]"       # redraw the README's figures (docs/how_it_works/): matplotlib, the comparison coders
pip install ".[dev]"            # tests and formatting
```

Some features require additional steps.

- *`.ims` input* is read through h5py with a parallel chunk decoder (LZ4, shuffle and deflate filters; `lz4` and
  `hdf5plugin` from pip), or through the separate Imaris reader `imaris-io` where it is installed.
- *PureDenoise*, in the comparison, is not available from pip and cannot be redistributed. It requires Java with
  `javac`, `PureDenoise_.jar` from the EPFL Biomedical Imaging Group and ImageJ's `ij.jar`; without it, use
  `--denoiser bm4d n2v`.
- *Windows.* Under the WDDM driver, CUDA pages GPU memory out to host memory instead of failing when a card is full,
  which slows a run without warning. Every entry point takes `pool_gb` (`--pool-gb`), a cap on the CuPy memory pool;
  set it below the card's free memory, especially on a card shared with other work.

To check the installation:

```bash
python -m pytest                       # GPU tests skip without a GPU
python validation/verify.py            # the coder against its frozen bitstreams
python examples/arrays.py
```

## Quick start

Arrays in, arrays out:

```python
import blockwave

cam = blockwave.Camera(gain=0.72, offset=34.0, read_noise=2.6)      # e-/DN, DN, e- (or Camera.from_calibration(...))
d = blockwave.denoise(raw, cam)                                     # raw: (Z, Y, X) uint16 DN -> denoised float32 DN
c = blockwave.compress(raw, cam, bound=1.0)                         # denoise + code -> blockwave.Compressed
out = blockwave.decompress(c)                                       # float32 DN, within the bound of d
print(c.ratio(), c.nbytes)
blockwave.save("volume.bw", raw, cam, bound=1.0); v = blockwave.load("volume.bw")
```

A stack into a zarr v3 store with an OME-Zarr pyramid, and read back:

```python
from blockwave import pipeline, store

pipeline.write_store("stack.tif", "out.ome.zarr", cam, bound=1.0, levels=3)     # or an array, .npy, zarr, HDF5
x = store.read_slab("out.ome.zarr/0", 0, gpu=True, units="DN")                 # planes 0-63, CuPy, padded to whole chunks
store.register_zarr_codec("DN"); import zarr
z = zarr.open_group("out.ome.zarr", mode="r")["1"][:]                          # level 1 through zarr-python (CPU decoder)
```

From a camera, through any driver with the BlockSource contract (here the simulator):

```bash
blockwave-record --source simulated --source-arg shape=2048,2048 --source-arg fps=100 --seconds 10 --out run.ome.zarr
python tools/neuroglancer_visualization.py . 8765 --gpu 0 --scale 1.0 0.748 0.748
# Neuroglancer layer source: zarr3://http://127.0.0.1:8765/run.ome.zarr/
```

`examples/` has each of these as a runnable script, and `tests/test_pipeline.py` and `tests/test_quickstart.py` run
them on synthetic frames.

---

## Usage

### Arrays

`blockwave.denoise`, `blockwave.compress` and `blockwave.decompress` take and return numpy arrays (CuPy arrays are
accepted too). The input is raw camera counts (DN), as uint16 or any integer or floating-point type, or, with
`units="T"`, a volume already in noise units. Volumes of any size are processed in slabs of 64 planes, each with the
halo of context planes the denoiser needs, so the result does not depend on how the volume is cut; only one slab and its
halo must fit on the GPU (see Streaming frames).

```python
import blockwave

d = blockwave.denoise(raw, cam, units="DN")                     # "DN", "e" (electrons) or "T" (noise units)
c = blockwave.compress(raw, cam, bound=0.5, config="balanced")  # denoise + code; the bound in noise units
c = blockwave.compress(dT, cam, bound=1.0, denoise=False, units="T")   # code an already-denoised volume
c = blockwave.compress(raw, cam, bound=1.0, codec="zstd")       # Blosc (lz4 / zstd) in place of the wavelet coder
out = blockwave.decompress(c, units="e")                        # gpu=None decodes on CPU threads, bit-identically
b = c.to_bytes(); c2 = blockwave.Compressed.from_bytes(b)       # a self-describing byte string
```

`Compressed` holds the shape, the codec configuration (bound, transform, coder version) and one blob per 64³ chunk.
`save(path, source, camera, **kw)` and `load(path)` write and read the byte string. Every voxel of the decompressed
volume is within the bound of the denoised volume in noise units (Section 4.2). With `denoise=False`, raw data are coded
without denoising (the ratio is then that of the noise; Section 8.4).

`codec="lz4"`, `"lz4hc"` or `"zstd"` replaces the wavelet coder with a general-purpose one (`blockwave.bytecoder`): each
voxel of the denoised volume is rounded to a multiple of 2b in noise units, which keeps it within the bound b, and each
64³ chunk of these integers is compressed by Blosc (default: bit shuffle, level 1, no predictor; `clevel`, `shuffle`
and `predictor` change them). Decoding needs only Blosc and runs about 20 times faster than the wavelet decoder on the
CPU, but the ratio is 4–8 times lower. Table 12 compares them on one structured 512³ ROI after denoising, with SZ3 [14]
(absolute bound, 64³ chunks, one thread, through HDF5) for reference. Encoding and GPU decoding include the copies
between host and GPU, from and to host memory; Blosc ran on 8 threads.

**Table 12.** Coders on a denoised 512³ ROI (ratio against 16-bit raw data; speed in MB/s of 16-bit voxels; one RTX A6000).

| Coder | Ratio at b = 0.25 / 0.5 / 1 | Encode | Decode, GPU | Decode, CPU |
|---|---|---|---|---|
| blockwave (wavelet) | 71 / 135 / 260 | 1,760–2,060 | 820–990 | 15 |
| Denoised + SZ3 | 63 / 118 / 199 | 100 (CPU) | – | 190 |
| Denoised + zstd, level 1 | 17 / 32 / 61 | 1,220–1,280 | 830–850 | 300 |
| Denoised + zstd, level 5 | 19 / 37 / 74 | 480–530 | 820–840 | – |
| Denoised + LZ4 | 9 / 16 / 30 | 1,390–1,450 | 890–910 | 280 |

On this ROI at bound 1, bit shuffle gave the highest ratio at level 1 (LZ4 30×, against 19× with byte shuffle and 15×
without); higher levels raised zstd from 61× to 93× (level 9, byte shuffle) at about a twentieth of the encoding speed.
A difference along x, or the 3-D Lorenzo predictor, before Blosc lowered the ratio at bounds 0.5 and 1 (zstd 61× → 58×
and 41×) and raised it only slightly at 0.25.

### Camera model

`Camera(gain, offset, read_noise)` takes one value of each, and `offset_map` and `read_noise_map` (DN and e⁻, the size
of the frame) add the per-pixel maps; with a read-noise map the noisy-pixel step runs.
`Camera.from_calibration("camera_cal.npz", origin=(y0, x0), frame_shape=(Y, X))` reads the output of
`tools/calibrate_camera.py`, cuts the maps to the region of the sensor in use and takes the median of the gain map as the
single gain (Section 1). The gain matters most: a gain wrong by a factor k makes the noise variance in T units about k,
so the denoiser and the bound are off by the same factor. Check it on a new camera by the held-out noise of a flat
region, which should be about 1 σ.

### zarr store

`pipeline.write_store(source, path, camera, bound=1.0, levels=3)` denoises and codes a whole stack into a zarr v3 store.
The source is a (Z, Y, X) numpy array, or anything that can be sliced as one (a zarr or h5py array, a memory-mapped
`.npy`, a dask array), or the path of a `.tif`/`.tiff`, `.zarr`, `.npy` or `.h5` file. It reads one slab and its halo at
a time, so the source can be larger than memory.

```python
import numpy as np, zarr
from blockwave import pipeline

pipeline.write_store(np.load("stack.npy", mmap_mode="r"), "a.ome.zarr", cam)          # an array
pipeline.write_store("stack.tif", "b.ome.zarr", cam)                                   # a TIFF stack
pipeline.write_store(zarr.open("raw.zarr", mode="r"), "c.ome.zarr", cam, bound=1.5)   # a zarr array
```

**Reading.** `store.read_slab(level_path, cz, gpu=True, units="DN")` decodes one 64-plane layer of a level on the GPU
(or CPU threads with `gpu=False`). `store.register_zarr_codec(units)` registers the chunk codec with zarr-python ≥ 3, so
that `zarr.open_group(path)["0"][...]` reads any region of any level, in T units, electrons or DN; any zarr-python based
viewer then reads the store too. Writing through zarr-python is not supported.

**The lower-level writer.** `store.Writer(path, shape, bound, levels=3, transform=..., shard=(64, 1024, 1024))` writes a
store as slabs of 64 planes arrive (`encode(z0, d)`, with d on the GPU in T units). It codes each pyramid level as soon as
both halves of a layer exist, writes shards from host threads, and flushes the last partial layers on `close()`.

### Multiscale pyramids

Every store is an OME-Zarr 0.5 multiscale group: level 0 at full resolution and `levels` levels above it, each the
2 × 2 × 2 mean of the level below. Each level is the exact mean of the denoised data, coded within its own bound
(`pyramid_from="input"`, the default), so the error does not accumulate up the pyramid (Section 5).

| Option | Default | Meaning |
|---|---|---|
| `levels` | 3 | Pyramid levels above full resolution; each halves z, y and x |
| `level_bound` | 1 | Level n coded at bound · level_boundⁿ |
| `virtual` | 0 | Levels 1 … `virtual` not stored: readers compute them from the level below |
| `pyramid_from` | `input` | `input`: exact means of the denoised data; `recon`: means of the coded level below |

`examples/write_pyramid.py` writes a store and reads every level back through blockwave and through zarr-python.

### Streaming frames

`pipeline.Stream` accepts frames as they arrive, one or several at a time, from numpy or CuPy buffers, which it copies so
the caller can reuse them. Slab k is denoised and coded as soon as frame 64(k + 1) + halo has arrived, and the last slabs
at `close()`. With `background=True` the slabs are processed on a separate thread, so `push()` returns as soon as the
frames are copied, and blocks only when `max_queued` slabs are waiting. When the length of the stack is not known in
advance (`planes=None`), the shape of the store is set from the frames received at `close()`.

```python
from blockwave import pipeline

with pipeline.Stream("out.ome.zarr", (2048, 2048), cam, planes=None, bound=1.0, levels=3, gpu=0, background=True) as s:
    for frame in camera.frames():          # your camera's acquisition loop: uint16 (Y, X) or (n, Y, X)
        s.push(frame)
print(s.stats)                             # bytes written, chunks, constant chunks
```

The whole frame and its slab must fit on the GPU: the GPU memory pool peaked at about 24 bytes per voxel of a 72-plane
slab, 7.3 GB for 2048 × 2048 frames with both maps. Larger frames must be split in y and x by the caller.

### Camera ingest

`blockwave.ingest` records from camera drivers through b4d's *BlockSource* contract, so the drivers written for b4d
(Euresys eGrabber, Hamamatsu DCAM, Teledyne PVCAM, Tucsen TUCam) record into blockwave unchanged. A block source owns a
pool of `nblocks` buffers of `frames_per_block` frames that the camera's DMA engine fills; `BlockRecorder` copies each
completed block into a `Stream` and releases it at once, and the stream denoises and codes on the GPU. The contract
(`src/blockwave/ingest/protocol.py`) is structural, so a camera package implements it without importing blockwave;
`examples/minimal_block_source.py` is the smallest implementation.

```python
from blockwave.ingest import BlockRecorder, RecorderConfig, SimulatedCameraSource

src = SimulatedCameraSource(shape=(2048, 2048), fps=100, frames_per_block=64, nblocks=3)
with BlockRecorder(src, RecorderConfig(path="run.ome.zarr", bound=1.0, levels=3, gpu=0)) as rec:
    rec.start(seconds=30)
    print(rec.report(rec.run()))
```

`RecorderConfig` holds the store and denoiser settings (path, bound, levels, config, level, gpu, pool_gb, shard,
verify); frame geometry and rate come from the source. The camera model is taken from `RecorderConfig.calibration` (a
`tools/calibrate_camera.py` output, cut at `origin`), else `RecorderConfig.camera = (gain, offset, read_noise)`, else the
source's `SourceInfo.camera_model` (conversion in DN/e⁻, so the gain is its inverse). A recording is *sustained* when the
source lost no frames; when the GPU falls behind, the stream's queue fills, the source's pool fills and frames are lost.
With `verify` (the default), the first slab is decoded from the store and checked against the bound.

### Scaling out

A store can be written in parts by separate processes, on separate GPUs or on separate machines with a shared file
system. `create_store()` writes the metadata once, and each part runs `write_store(..., z_range=(z0, z1), create=False)`.
The part boundaries must be multiples of `part_planes(levels)` planes (64 · 2<sup>levels</sup>, 512 for three pyramid
levels), so that every part writes its own shard files and complete pyramid layers; the last part may end at the end
of the stack. Each part reads the halo planes of its neighbours, so it sees the same slabs as a single run over the
whole stack. The result equals that of a single run up to the run-to-run floating-point differences of the denoiser
(about 10⁻⁵σ), which occasionally move a wavelet coefficient across a quantizer step; in our tests two single runs, and
a single run and a run in parts, differed in this way by up to 0.18σ in a few chunks, always within the bound of their
own denoised data.

The examples below use dask, a process pool and Ray; each was run on synthetic stacks and gave the same store as a
single run, to the differences described above. With dask (`pip install "dask[distributed]"`), one worker per GPU:

```python
from dask.distributed import Client, LocalCluster, get_worker
from blockwave import pipeline

SRC, OUT, Z, Y, X, LEVELS, GPUS = "raw.zarr", "out.ome.zarr", 4096, 2048, 2048, 3, [0, 1]

def part(cam, z_range):
    gpu = GPUS[int(get_worker().name) % len(GPUS)]       # LocalCluster names its workers 0, 1, ...
    return pipeline.write_store(SRC, OUT, cam, z_range=z_range, create=False, levels=LEVELS, gpu=gpu)

if __name__ == "__main__":
    cam = pipeline.Camera.from_calibration("camera_cal.npz", frame_shape=(Y, X))
    pipeline.create_store(OUT, (Z, Y, X), cam, levels=LEVELS)
    m = pipeline.part_planes(LEVELS)
    parts = [(z0, min(Z, z0 + m)) for z0 in range(0, Z, m)]
    with LocalCluster(n_workers=len(GPUS), threads_per_worker=1) as cluster, Client(cluster) as client:
        stats = client.gather([client.submit(part, cam, r, pure=False) for r in parts])
```

On Linux, `dask_cuda.LocalCUDACluster` instead gives each worker one GPU through `CUDA_VISIBLE_DEVICES`, and `gpu=0`
then selects it. For a cluster, the workers are started on the GPU nodes and the source and the store must be on a
file system that all of them can reach. Without dask, a process pool does the same on one machine:

```python
from concurrent.futures import ProcessPoolExecutor

def part(args):
    i, cam, z_range = args
    return pipeline.write_store(SRC, OUT, cam, z_range=z_range, create=False, levels=LEVELS, gpu=GPUS[i % len(GPUS)])

if __name__ == "__main__":
    ...                                                   # cam, create_store and parts as above
    with ProcessPoolExecutor(len(GPUS)) as ex:
        stats = list(ex.map(part, [(i, cam, r) for i, r in enumerate(parts)]))
```

With Ray (`pip install ray`), each task requests one GPU, and Ray sets `CUDA_VISIBLE_DEVICES` for it, so that `gpu=0`
is the GPU that it was given; `num_gpus=0.5` would run two parts on each GPU. On a cluster, `ray.init(address="auto")`
connects to the running cluster in place of starting a local one.

```python
import ray
from blockwave import pipeline

@ray.remote(num_gpus=1)
def part(cam, z_range):
    return pipeline.write_store(SRC, OUT, cam, z_range=z_range, create=False, levels=LEVELS, gpu=0)

if __name__ == "__main__":
    ...                                                   # cam, create_store and parts as above
    ray.init(num_cpus=len(GPUS), num_gpus=len(GPUS))
    stats = ray.get([part.remote(cam, r) for r in parts])
```

On Windows, `num_cpus` must be set: by default Ray starts one worker per CPU core, and in our tests the workers then
failed to register in time and were restarted without end.

A source that is itself a dask array (for example `dask.array.from_zarr`) can be given to `write_store()` directly:
each slab is computed when it is read. `tools/stream_sim.py` remains the fastest route on one machine, because it
overlaps the copy of each slab with the computation on another and runs two slabs per GPU.

### Denoiser and coder modules

```python
from blockwave import denoiser
d = denoiser.denoise(t, config="balanced")          # presets: fast, s3r2, step4, zs4, balanced, quality, full, reference
d = denoiser.denoise(t, level=5)                    # the dial: 1 (lightest) ... 3 (= balanced) ... 6 (strongest)
d = denoiser.denoise(t, config="full", skip=5.0)    # BM4D's settings, with flat-tile skipping turned back on
d = denoiser.denoise(t, denoiser="bm4d")            # the reference BM4D library on the CPU instead (pip install bm4d)
```

The input `t` is a (Z, Y, X) float32 CuPy array in T units (`store.Transform(gain, offset, read_noise).forward(raw)`).
The whole volume must fit on the GPU together with the working memory of the denoiser, several times the size of the
volume; `blockwave.denoise` processes larger volumes in slabs. `denoiser.settings` returns the filter settings of a
preset, and `denoiser.run_filter` runs the kernels directly. With `denoiser="bm4d"` the volume is split into
overlapping blocks distributed over CPU processes (`bm4d_procs`, default 16) and denoised at the same strength.

Single slabs are coded to chunk blobs with `wavelet_rc.encode_slab(d, b)` and decoded with
`wavelet_rc.decode_blobs_gpu` on the GPU or `wavelet_rc.decode_chunk_cpu` on the CPU, bit-identically.

### Command-line tools

```bash
blockwave-record --source simulated --source-arg shape=2048,2048 --source-arg fps=100 --seconds 10 --out run.ome.zarr
blockwave-record --source dcam_camera.source:DcamSource --calibration camera_cal.npz --seconds 60 --out D:/data/run1.ome.zarr
python tools/stream_sim.py --source roi.npy --maps-dir maps/ --planes 1024 --frame 2048 2048 --gpus 0 --out out.ome.zarr
python tools/calibrate_camera.py --dark dark.tif --flat f1.tif f2.tif ... --dark-end dark_end.tif -o camera_cal.npz
python tools/survey.py s3://bucket/path/image.ome.zarr --calibration camera_cal.npz --bound 1 --record survey.jsonl
python tools/compare_pipelines.py roi.tif out/roi.tif --calibration camera_cal.npz --error-bound 1 2 4
```

`blockwave-record` is installed with the package; the scripts in `tools/` run from a checkout and are described in
[tools/README.md](tools/README.md). Every command explains its options with `--help`.

### Viewing

`tools/neuroglancer_visualization.py ROOT [PORT] --gpu 0 --units DN --scale Z Y X --translation Z Y X` serves every
store under `ROOT`. A Neuroglancer image layer is pointed at `zarr3://http://127.0.0.1:PORT/<store>/`. Chunks are decoded
on request, in 4.3–8.3 ms per chunk on one GPU with 16 clients, or in about 54 ms per chunk with `--cpu 4` (four CPU
decoding threads instead of the GPU). Any zarr-python based viewer (napari, for example) reads a store after
`blockwave.store.register_zarr_codec("DN")`.

---

## Parameters

**Denoiser** (`blockwave.denoise`, `blockwave.compress`, `pipeline.write_store`, `denoiser.denoise`)

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `config` | `fast`, `s3r2`, `step4`, `zs4`, `balanced`, `quality`, `full`, `reference` | `balanced` | Preset (Table 8). `quality`: 4 × 4 × 8 blocks at z spacing 6. `reference`: threshold 2.7, no skipping |
| `level` | 1–6 | none | Dial: reference spacing (x/y, z) = (4, 4), (3, 4), (3, 3), (3, 2), (2, 3), (2, 2); overrides the preset's |
| `passes` | 1, 2, 3 | 2 | Hard threshold only; + Wiener; + a second Wiener pass (`denoiser.denoise`) |
| `lam` | > 0 | 3.2 | Hard threshold, in σ (`denoiser.denoise`) |
| `skip` | 0 or > 0 | 5 | Flat-tile threshold c; 0 = no skipping (`denoiser.denoise`, `tools/stream_sim.py`) |
| `sigma` | > 0 | 1.25 | Filter strength in T units |
| `filter` | `tcs`, `tc`, `fp32` | `tcs` | Tensor cores with shared-memory sums; tensor cores; FP32 (automatic where the tensor-core kernels don't apply) |
| `denoiser` | `blockwave`, `bm4d` | `blockwave` | The GPU denoiser, or the reference BM4D library on the CPU (`denoiser.denoise`, `tools/stream_sim.py`) |

**Coder and store** (`blockwave.compress`, `pipeline.write_store`, `pipeline.Stream`, `store.Writer`)

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `bound` | > 0 | 1 | Largest change to any voxel of the denoised data (σ) |
| `codec` | `wavelet`, `lz4`, `lz4hc`, `zstd` | `wavelet` | Chunk coder (`blockwave.compress` only) |
| `clevel`, `shuffle`, `predictor` | 0–9; `none`, `byte`, `bit`; `none`, `dx`, `lorenzo` | 1 (lz4hc 5); `bit`; `none` | Blosc settings of the lz4 / zstd codecs |
| `levels` | ≥ 0 | 3 (0 for `store.Writer`) | Pyramid levels above full resolution |
| `level_bound` | > 0 | 1 | Level n coded at bound · level_boundⁿ (`store.Writer`, `tools/stream_sim.py`) |
| `virtual` | 0 … levels | 0 | Levels computed on read instead of stored (`store.Writer`, `tools/stream_sim.py`) |
| `pyramid_from` | `input`, `recon` | `input` | Each level from the exact means, or from the coded level below (`store.Writer`) |
| `shard` | multiples of 64 | 64 × 1024 × 1024 | Shard shape (z fixed at 64) |
| `gpu`, `pool_gb` | device index; GiB | 0; none | GPU to use; cap on its CuPy memory pool |

**Camera** (`blockwave.Camera`, `tools/stream_sim.py`)

| Parameter | Default | Meaning |
|---|---|---|
| `gain` / `--gain` | required (0.72 in `stream_sim.py`) | e⁻ per DN |
| `offset` / `--offset` | required (34 in `stream_sim.py`) | DN; with an offset map, its median |
| `read_noise` / `--read-noise` | required (2.6 in `stream_sim.py`) | e⁻; with a read-noise map, its median |
| `offset_map`, `read_noise_map` / `--maps-dir` | none | Per-pixel maps, DN and e⁻ (`--maps-dir`: `offset.npy` + `read_noise.npy`, both DN, or the `r_mean.npy` / `r_var_nodrift.npy` of `tools/capture_stats.py`) |
| `origin` / `--map-origin Y X` | 0 0 | Position of the frame's first pixel on sensor-sized maps |

The camera defaults in `tools/stream_sim.py` are those of the sCMOS sensor used in development. Set your own.

**Recorder** (`blockwave.ingest.RecorderConfig`, `blockwave-record`)

| Parameter | Default | Meaning |
|---|---|---|
| `path` / `--out` | `recording.ome.zarr` | The store |
| `bound`, `levels`, `config`, `level` | 1, 3, `balanced`, none | As above |
| `calibration` / `--calibration`, `origin` / `--origin` | none, 0 0 | Camera model from a calibration file, cut at the frame's position |
| `camera` / `--camera G O R` | none | Camera model (e⁻/DN, DN, e⁻) without a calibration; else the source's `camera_model` |
| `gpu`, `pool_gb` | 0, none | GPU and its memory-pool cap |
| `max_queued` | 2 | Slabs waiting for the GPU before the copy blocks |
| `verify` / `--no-verify` | on | Decode the first slab from the store and check the bound |

**Streaming benchmark** (`tools/stream_sim.py`)

| Parameter | Default | Meaning |
|---|---|---|
| `--source` | a phantom | (planes, rows, cols) uint16 `.npy` ROI in DN, tiled to the frame |
| `--planes`, `--frame Y X` | 512, 2048 2048 | Stack size |
| `--gpus`, `--workers-per-gpu` | 0, 2 | Devices; slabs in flight per GPU |
| `--out` | none | Write the store here; without it the slabs are coded in memory only |
| `--pool-gb` | 36 | CuPy memory-pool cap per GPU (GiB); 0 = none |
| `--verify` | 2 | Slabs decoded and checked bit-exact (and read back from disk with `--out`) |
| `--gpudirect` | off | Frames already in GPU memory (no host ring) |

---

## Testing and benchmarks

```bash
python -m pytest
python validation/verify.py
```

The GPU tests cover the array functions, the coder, the store (GPU, CPU and zarr-python reads, pyramid, virtual
levels), every denoiser preset and dial level, camera ingest with the simulated camera, the streaming benchmark, the
server and the pipeline end to end, and the frozen bitstreams of `validation/`. They use synthetic data only, run on one
GPU (`BLOCKWAVE_TEST_GPU`, by default the last), cap the CuPy pool at 3 GiB, and are skipped without CuPy or a GPU. The
PureDenoise tests run only with `PUREDENOISE_JAR` and `IMAGEJ_JAR` set, the `.ims` tests only with an Imaris reader,
and the Noise2Void tests only with CAREamics. `tools/stream_sim.py` and `tools/stream_sim_mp.py` produce the throughput
figures of Table 3.

## Repository layout

```
blockwave/
  src/blockwave/   the package
    pipeline.py      the library: Camera, denoise / compress / decompress / save / load (arrays), Stream (frames),
                     write_store and create_store (a stack, in parts)
    denoiser.py      denoiser presets, the dial and the entry point
    _bm_*.py         denoiser kernels: matching (_bm_match), tensor-core filters (_bm_tcs, _bm_tc), FP32 filter
                     (_bm_fp32), division (_bm_divide); bm4d_reference.py runs the BM4D library in blocks
    flat.py          flat-tile test and low-resolution fill
    noisy_pixels.py  the noisy-pixel step (one fused kernel)
    wavelet.py       CDF 9/7 transform, quantizer and outlier correction (GPU and CPU)
    wavelet_rc.py    the chunk codec with the range coder; rangecoder.py, rc_tables.py
    store.py         zarr v3 / OME-Zarr store: Writer, read_slab, Transform, the zarr-python codec
    stack_io.py      stack readers: TIFF, zarr, OME-Zarr, HDF5, .ims, .npy
    ingest/          BlockSource contract (protocol.py), SimulatedCameraSource, BlockRecorder, blockwave-record
  tests/           pytest suite, synthetic data only
  validation/      the coder against frozen reference bitstreams (golden_bitstreams.json, verify.py)
  tools/           stream_sim.py (+ stream_sim_mp.py), calibrate_camera.py (+ capture_stats.py), survey.py,
                   compare_pipelines.py, compare_large.py, neuroglancer_visualization.py (tools/README.md)
  examples/        arrays.py, write_pyramid.py, stream_frames.py, record_simulated.py,
                   minimal_block_source.py (camera template)
  docs/            design notes and measurements (below);
                   how_it_works/ (figures of this README in figs/, and the scripts that make them)
  pyproject.toml   metadata, extras, the blockwave-record entry point
```

| Document | Content |
|---|---|
| [docs/CHANGES_FROM_BM4D.md](docs/CHANGES_FROM_BM4D.md) | How the denoiser differs from BM4D, and what each difference costs |
| [docs/CHANGES_FROM_SPERR.md](docs/CHANGES_FROM_SPERR.md) | How the coder differs from SPERR, and what each difference gains |
| [docs/DESIGN.md](docs/DESIGN.md) | The pipeline stage by stage, its measured times, and the ideas tried and rejected |
| [docs/COMPARISON.md](docs/COMPARISON.md) | Denoisers and compressors compared on held-out noise; the scoring method |
| [docs/CALIBRATION.md](docs/CALIBRATION.md) | Per-pixel camera calibration: method, checks, what to capture |
| [tools/README.md](tools/README.md) | Streaming benchmark, calibration, whole-stack survey, comparison, viewer |
| [validation/README.md](validation/README.md) | The coder against frozen reference bitstreams |
| [examples/](examples/) | Runnable examples: arrays, pyramid, frame stream, camera recording, a camera driver template |

## Notes

- The bound is relative to the denoised data, not to the raw recording: the denoiser determines what is discarded,
  and the bound limits what the coder adds.
- Stores and arrays read back in DN are on the median offset of the sensor, with the fixed pattern of the offset map
  removed.
- The coder is deterministic (`validation/`); the denoiser is not bit-deterministic on the GPU (floating-point
  reductions), so two runs on the same input can give slightly different stores, both within the bound of their own
  denoised data.
- On some Windows systems, page-locked host registrations of about 2 GB or more failed on copy. `tools/stream_sim.py`
  therefore keeps each page-locked buffer under 1.9 GB, copies large pageable arrays in pieces, and opens the context
  of every GPU before it pins memory. The cause of the fault was not found.
- The comparison tools use the `bm4d` package, which is free for non-commercial use only, and PureDenoise, which is
  for research use only. Neither is a dependency of the library.

## Citing

If you use blockwave, please cite it as given in [CITATION.cff](../CITATION.cff), together with BM4D [1] and SPERR [3],
whose ideas it reimplements.

---

## References

1. Maggioni M, Katkovnik V, Egiazarian K, Foi A. Nonlocal transform-domain filter for volumetric data denoising and
   reconstruction. IEEE Trans. Image Process. 22, 119–133 (2013). doi:[10.1109/TIP.2012.2210725](https://doi.org/10.1109/TIP.2012.2210725).
2. Dabov K, Foi A, Katkovnik V, Egiazarian K. Image denoising by sparse 3-D transform-domain collaborative filtering.
   IEEE Trans. Image Process. 16, 2080–2095 (2007). doi:[10.1109/TIP.2007.901238](https://doi.org/10.1109/TIP.2007.901238).
3. Li S, Lindstrom P, Clyne J. Lossy scientific data compression with SPERR. IEEE International Parallel and
   Distributed Processing Symposium (IPDPS) (2023). [github.com/NCAR/SPERR](https://github.com/NCAR/SPERR).
4. Pearlman WA, Islam A, Nagaraj N, Said A. Efficient, low-complexity image coding with a set-partitioning embedded
   block coder. IEEE Trans. Circuits Syst. Video Technol. 14, 1219–1235 (2004). doi:[10.1109/TCSVT.2004.835150](https://doi.org/10.1109/TCSVT.2004.835150).
5. Murtagh F, Starck JL, Bijaoui A. Image restoration with noise suppression using a multiresolution support.
   Astron. Astrophys. Suppl. Ser. 112, 179–189 (1995).
6. Mäkitalo M, Foi A. Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise. IEEE
   Trans. Image Process. 22, 91–103 (2013). doi:[10.1109/TIP.2012.2202675](https://doi.org/10.1109/TIP.2012.2202675).
7. Foi A, Trimeche M, Katkovnik V, Egiazarian K. Practical Poissonian-Gaussian noise modeling and fitting for
   single-image raw-data. IEEE Trans. Image Process. 17, 1737–1754 (2008). doi:[10.1109/TIP.2008.2001399](https://doi.org/10.1109/TIP.2008.2001399).
8. Janesick JR. Photon Transfer: DN → λ. SPIE Press (2007). doi:[10.1117/3.725073](https://doi.org/10.1117/3.725073).
9. Huang F, Hartwich TMP, Rivera-Molina FE, et al. Video-rate nanoscopy using sCMOS camera-specific single-molecule
   localization algorithms. Nat. Methods 10, 653–658 (2013). doi:[10.1038/nmeth.2488](https://doi.org/10.1038/nmeth.2488).
10. Cohen A, Daubechies I, Feauveau JC. Biorthogonal bases of compactly supported wavelets. Commun. Pure Appl. Math.
    45, 485–560 (1992). doi:[10.1002/cpa.3160450502](https://doi.org/10.1002/cpa.3160450502).
11. Daubechies I, Sweldens W. Factoring wavelet transforms into lifting steps. J. Fourier Anal. Appl. 4, 247–269
    (1998). doi:[10.1007/BF02476026](https://doi.org/10.1007/BF02476026).
12. Martin GNN. Range encoding: an algorithm for removing redundancy from a digitised message. Video & Data Recording
    Conference, Southampton (1979).
13. Pavlov I. LZMA SDK. [7-zip.org/sdk.html](https://www.7-zip.org/sdk.html).
14. Liang X, Zhao K, Di S, et al. SZ3: a modular framework for composing prediction-based error-bounded lossy
    compressors. IEEE Trans. Big Data 9, 485–498 (2023). doi:[10.1109/TBDATA.2022.3201176](https://doi.org/10.1109/TBDATA.2022.3201176).
15. Krull A, Buchholz TO, Jug F. Noise2Void – learning denoising from single noisy images. IEEE/CVF Conference on
    Computer Vision and Pattern Recognition (CVPR), 2129–2137 (2019).
16. Zarr Developers. Zarr storage specification, version 3, with the sharding codec.
    [zarr-specs.readthedocs.io](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html).
17. Moore J, Basurto-Lozada D, Besson S, et al. OME-Zarr: a cloud-optimized bioimaging file format with international
    community support. Histochem. Cell Biol. 160, 223–251 (2023). doi:[10.1007/s00418-023-02209-1](https://doi.org/10.1007/s00418-023-02209-1).
18. Neuroglancer. [github.com/google/neuroglancer](https://github.com/google/neuroglancer).
19. Pang T, Zheng H, Quan Y, Ji H. Recorrupted-to-Recorrupted: unsupervised deep learning for image denoising.
    IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (2021).
20. Luisier F, Vonesch C, Blu T, Unser M. Fast interscale wavelet denoising of Poisson-corrupted images. Signal
    Process. 90, 415–427 (2010). doi:[10.1016/j.sigpro.2009.07.009](https://doi.org/10.1016/j.sigpro.2009.07.009).
21. Lindstrom P. Fixed-rate compressed floating-point arrays. IEEE Trans. Vis. Comput. Graph. 20, 2674–2683 (2014).
    doi:[10.1109/TVCG.2014.2346458](https://doi.org/10.1109/TVCG.2014.2346458).
22. Weinberger MJ, Seroussi G, Sapiro G. The LOCO-I lossless image compression algorithm: principles and
    standardization into JPEG-LS. IEEE Trans. Image Process. 9, 1309–1324 (2000). doi:[10.1109/83.855427](https://doi.org/10.1109/83.855427).
23. Collet Y, Kucherawy M. Zstandard compression and the 'application/zstd' media type. RFC 8878 (2021).
    doi:[10.17487/RFC8878](https://doi.org/10.17487/RFC8878).
24. Collet Y. LZ4. [github.com/lz4/lz4](https://github.com/lz4/lz4).
25. Wang Z, Bovik AC, Sheikh HR, Simoncelli EP. Image quality assessment: from error visibility to structural
    similarity. IEEE Trans. Image Process. 13, 600–612 (2004). doi:[10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861).

## Reproducibility

All measurements were made on one workstation with an AMD EPYC 9754 (128 cores), 1.1 TB of DDR5 on 12 channels and two
NVIDIA RTX A6000 GPUs (48 GB, PCIe Gen4 x16), under Windows 11. The data were a public light-sheet microscopy recording
at low signal, 16-bit, from an sCMOS sensor with a gain of about 0.73 e⁻/DN and a read noise of about 2.6 e⁻.

- *Throughput (Table 3).* `tools/stream_sim_mp.py` and `tools/stream_sim.py`, fed with a 2048 × 2048-pixel ROI of a structured
  region (and one of median brightness), with the offset and read-noise maps of the sensor.
- *Comparison with the reference programs (Table 2).* One 256 × 1024 × 1024 block of the same region. The reference
  BM4D library ran with its default profile at the same strength, and SPERR through `hdf5plugin` on 64³ chunks.
- *Presets and bounds (Table 8).* ROIs of 128 × 512 × 512 voxels of each region type.
- *Calibration (Figs. 1 and 2).* Dark stacks and 11 LED flat-field levels, on-camera corrections off, processed with
  `tools/calibrate_camera.py`; `docs/how_it_works/make_ptc.py` reduces the per-level mean and variance maps to Fig. 1.
- *Camera maps and coder comparison (Figs. 14–18, Tables 9–11).* In `docs/how_it_works/`, `fetch_crops.py` downloads the
  three ROIs, `run_maps.py` runs the four map versions, `run_crops.py` runs every pipeline (blockwave on one GPU, the
  other coders through `hdf5plugin`, `imagecodecs`, `zstandard` and `lz4`), `run_bm4d.py` runs the reference BM4D
  library for the montages, and `make_figs.py` draws the figures.
- *Fidelity to the denoised volume (Fig. 19, Table 11).* `docs/how_it_works/run_fidelity.py` denoises each ROI once on
  one GPU, codes the result with every coder at every bound and computes PSNR and SSIM in DN against it.
- *Worked example (Figs. 3–13, Tables 4–7).* `docs/how_it_works/run_trace.py` runs the structured ROI through the
  pipeline on one GPU, recomputes the denoiser's steps for the traced voxel in double precision from the kernel's
  matches, decodes the example chunk on the CPU and counts the information content of the range coder's decisions,
  and checks each against the pipeline's own output; `make_figs.py` draws the figures.

## Authors

Adam Glaser and Claude (Anthropic's AI model), who wrote the code together.

## License and attribution

MIT; see `LICENSE`.

blockwave reimplements ideas from BM4D [1] and SPERR [3]. It contains none of their code, and it is not either
program. When you use it, please cite those works alongside this repository.
