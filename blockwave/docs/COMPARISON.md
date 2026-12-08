# Denoisers and compressors compared

This page compares denoise-then-compress pipelines on real low-signal light-sheet data, scored on held-out noise. It
describes the scoring method (Section 1), compares blockwave with the reference programs it is modelled on (Section 2),
compares three established denoisers by three error-bounded compressors through `tools/compare_pipelines.py` (Sections 3 and 4),
gives the ratios of compressing the raw data without denoising for scale (Section 5), and tests estimating a whole
stack from ROIs (Section 6). Section 7 states the limits of these results.

## Summary

- *Denoising first* raises the ratio by one to two orders of magnitude over compressing the raw data at a similar
  error.
- *Wavelet coding with an outlier correction* (SPERR [1], and blockwave's coder) gives the best ratio for its error.
  SZ3 [2] is close at small bounds, but its error jumps above bound 4. ZFP [3] stays far inside its bound and never
  passes about 40×.
- *BM4D* [4] gives the lowest error of the established denoisers. PureDenoise [5] is about 10 times faster and close to
  it at bound 4 and above. Noise2Void [6], trained on the stack itself, did not converge at the training lengths tried.
- *blockwave against the reference programs.* Its denoiser codes to the same size as BM4D's within 1 %, about 5,000
  times faster. Its coder's chunks are 1.2–1.25 times smaller than SPERR's at matched error, and about 10 times smaller
  on empty regions.

## 1. Scoring without ground truth

Each ROI is split into two copies with independent noise. If y is the ROI and n is fresh noise drawn from the camera
model (per pixel, from the calibration), the pipeline sees

y₁ = y + n/2,

whose noise variance is 1.25 v, and the result is scored against

y₂ = y − 2n,

whose noise is independent of y₁'s. The error is

mean((out − y₂)²) − 5 · mean(v).

Its expectation is the mean squared error against the true scene, in units of the noise variance [7]. The pipeline's
denoiser strength is 1.25σ, matching y₁'s noise.

**Foreground error.** The same error, over a mask of bright structure (a Gaussian of σ = 1.5 voxels above
median + 6 MAD). This is where oversmoothing does harm.

**Fine detail.** The cross-power of the output with y₂, relative to y₁, in the band from 0.25 to 0.5 of the Nyquist
frequency. 1 means all detail in that band is kept. It is left blank where there is too little signal to measure.

**Accuracy.** Absolute errors are good to about ±0.02. Differences between settings on the same ROI are more
reliable.

For the held-out noise to match, the noise level must be measured without capping (`measured_noise(..., cap=False)`).
A capped estimate made errors read too high by a factor of about 3.

## 2. blockwave against BM4D and SPERR

Table 1 gives the ratio on one 256 × 1024 × 1024 block of a structured region at bound 1, and Table 2 the ratio at
matched held-out foreground error, after the `balanced` denoiser, in five regions.

**Table 1.** Ratio at bound 1 on one structured block, by denoiser and coder.

| Denoiser | blockwave coder | SPERR, 64³ |
|---|---|---|
| BM4D (reference library, CPU) | 64.8× | 52.6× |
| blockwave `balanced` (GPU) | 65.4× | 52.6× |

**Table 2.** Ratio at matched held-out foreground error, after the `balanced` denoiser.

| Region | blockwave coder | SPERR, 64³ | Earlier hybrid coder (removed) |
|---|---|---|---|
| Dense structure | 82× | 66× | 37× |
| 90th brightness percentile | 504× | 404× | 276× |
| Median brightness | 919× | 767× | 555× |
| Empty | 98,000–103,000× | 7,000–11,500× | 97,000× |

Weighted by the share of the test dataset each region type covers, the whole-dataset ratio is about 2,000×, against
about 1,040× for the earlier hybrid coder (estimate). The hybrid coder (bitmaps of nonzero coefficients and zstd) was
faster to code but is not part of the release.

Speed: [CHANGES_FROM_BM4D.md](CHANGES_FROM_BM4D.md) and [CHANGES_FROM_SPERR.md](CHANGES_FROM_SPERR.md).

## 3. Three denoisers by three compressors

`tools/compare_pipelines.py` was run on three 128 × 256 × 256 ROIs (structured, diffuse, empty) of 16-bit sCMOS light-sheet
data with gain 0.77 e⁻/DN, offset 34 DN and read noise 3.48 e⁻. The camera's on-board pixel corrections were on.

- *Denoisers.* BM4D: the generalized Anscombe transform, the reference library, then the exact unbiased inverse.
  PureDenoise (PURE-LET): models Poisson + Gaussian noise itself, on the counts.
- *Compressors.* SPERR on 128³ cubes, SZ3 and ZFP on 128 × 256 × 256 tiles, all through HDF5, each at the bound in
  noise units.

In Tables 3–5 each cell is ratio (as a file) / error / fine detail kept. The empty ROI has no fine-detail figure.

**Table 3.** Structured ROI.

| Combination | Bound 1 | Bound 2 | Bound 4 | Bound 8 |
|---|---|---|---|---|
| BM4D + SPERR | 332× / 0.018 / 0.98 | 690× / 0.025 / 0.97 | 1,304× / 0.035 / 0.96 | 1,975× / 0.054 / 0.95 |
| BM4D + SZ3 | 436× / 0.051 / 0.97 | 896× / 0.117 / 0.96 | 1,503× / 0.286 / 0.94 | 2,046× / 2.139 / 0.92 |
| BM4D + ZFP | 15× / 0.009 / 0.98 | 20× / 0.011 / 0.98 | 26× / 0.014 / 0.98 | 32× / 0.019 / 0.98 |
| PureDenoise + SPERR | 227× / 0.022 / 0.96 | 599× / 0.027 / 0.95 | 1,295× / 0.037 / 0.95 | 2,017× / 0.055 / 0.94 |
| PureDenoise + SZ3 | 277× / 0.055 / 0.95 | 711× / 0.148 / 0.94 | 1,490× / 0.288 / 0.94 | 2,154× / 2.263 / 0.91 |
| PureDenoise + ZFP | 6× / 0.019 / 0.96 | 9× / 0.021 / 0.96 | 17× / 0.024 / 0.96 | 28× / 0.027 / 0.96 |

**Table 4.** Diffuse ROI.

| Combination | Bound 1 | Bound 2 | Bound 4 | Bound 8 |
|---|---|---|---|---|
| BM4D + SPERR | 172× / 0.048 / 0.71 | 340× / 0.063 / 0.66 | 688× / 0.091 / 0.58 | 1,326× / 0.136 / 0.47 |
| BM4D + SZ3 | 302× / 0.094 / 0.64 | 639× / 0.216 / 0.56 | 1,114× / 0.572 / 0.44 | 1,726× / 4.799 / 0.35 |
| BM4D + ZFP | 12× / 0.035 / 0.75 | 17× / 0.036 / 0.75 | 23× / 0.040 / 0.74 | 30× / 0.048 / 0.74 |
| PureDenoise + SPERR | 108× / 0.049 / 0.71 | 282× / 0.065 / 0.65 | 682× / 0.094 / 0.55 | 1,369× / 0.138 / 0.44 |
| PureDenoise + SZ3 | 169× / 0.095 / 0.64 | 486× / 0.230 / 0.54 | 1,199× / 0.605 / 0.41 | 1,786× / 5.097 / 0.33 |
| PureDenoise + ZFP | 5× / 0.040 / 0.74 | 7× / 0.043 / 0.74 | 13× / 0.048 / 0.74 | 24× / 0.054 / 0.73 |

**Table 5.** Empty ROI.

| Combination | Bound 1 | Bound 2 | Bound 4 | Bound 8 |
|---|---|---|---|---|
| BM4D + SPERR | 559× / 0.009 | 1,349× / 0.013 | 2,668× / 0.015 | 3,476× / 0.016 |
| BM4D + SZ3 | 764× / 0.073 | 1,472× / 0.111 | 2,565× / 0.116 | 2,822× / 2.332 |
| BM4D + ZFP | 18× / 0.001 | 25× / 0.003 | 31× / 0.005 | 37× / 0.010 |
| PureDenoise + SPERR | 1,658× / 0.015 | 3,007× / 0.015 | 3,404× / 0.016 | 3,558× / 0.016 |
| PureDenoise + SZ3 | 1,448× / 0.111 | 3,163× / 0.116 | 3,505× / 0.116 | 2,873× / 2.316 |
| PureDenoise + ZFP | 8× / 0.015 | 16× / 0.015 | 30× / 0.015 | 39× / 0.017 |

Table 6 gives the denoisers alone, before any compression, with CPU times for one ROI.

**Table 6.** Denoisers before compression.

| ROI | BM4D: error / fine detail / time | PureDenoise: error / fine detail / time |
|---|---|---|
| Structured | 0.009 / 0.98 / 135 s | 0.018 / 0.96 / 14 s |
| Diffuse | 0.034 / 0.75 / 183 s | 0.038 / 0.74 / 17 s |
| Empty | 0.000 / 0.20 / 169 s | 0.014 / 0.13 / 13 s |

SPERR gives the best ratio for its error: on the structured ROI at an error of about 0.05, SPERR reaches 1,975× and
SZ3 436×. SZ3's error jumps above bound 4, to 2.1 at bound 8, against 0.05 for SPERR. ZFP stays well inside its bound,
so it loses little but never passes about 40×. PureDenoise falls behind BM4D at low bounds (227× against 332× at
bound 1, structured); by bound 4 the two are close, though PureDenoise keeps slightly less fine detail.

Diffuse regions lose the most detail: with BM4D + SPERR, fine detail falls from 0.71 at bound 1 to 0.47 at bound 8.
Empty-region ratios count only if the region really is empty. BM4D keeps only 0.20 of the fine detail there even
before compression, and file ratios stop rising near 3,500×, where a few kB of HDF5 overhead dominate.

**Block shape.** Block shape matters for SPERR. A 64 × 128 × 128 block coded whole gave 24×, against 136× for 64³
cubes of the same ROI, so its chunks should be kept cubic.

## 4. Noise2Void

Table 7 gives Noise2Void on the held-out half of the structured ROI, with BM4D scored the same way for comparison.

**Table 7.** Noise2Void against BM4D on the structured ROI.

| Run | Time | Error | Foreground error | Fine detail |
|---|---|---|---|---|
| BM4D | 109 s | 0.009 | 0.11 | 0.98 |
| Noise2Void, 3,000 steps, first run | 476 s | 3.40 | 32.9 | 1.16 |
| Noise2Void, 3,000 steps, second run | 445 s | 0.98 | 9.59 | 0.59 |
| Noise2Void, 10,000 steps | 1,411 s | 0.26 | 1.91 | 0.87 |
| Noise2Void, 10,000 steps, patches steered to structure | 1,560 s | 0.43 | 3.84 | 1.05 |

The error falls with training, but identical runs differ widely and the brightness bias changes sign, so these are
unconverged results, not a verdict on Noise2Void. It has no input for position, so it learns one average noise model
across the sensor. Per-pixel camera maps reach it only through preprocessing.

## 5. Compressing raw data, without denoising

For scale, Table 8 gives the results on raw data at matched error (all 30 ROIs of 128 × 256 × 256, medians over
ROIs). The bound for SZ3 is the largest error in σ. ZFP lands far inside its bound, so it is matched by RMS error
instead.

**Table 8.** SZ3 and ZFP on raw data at matched error.

| Error level | Method | Ratio | RMS error (DN) | Worst voxel (σ) |
|---|---|---|---|---|
| ±0.5σ | SZ3, bound 0.5 | 6.76 | 1.52 | 0.53 |
| ±0.5σ | ZFP | 4.62 | 1.83 | 2.26 |
| ±1σ | SZ3, bound 1 | 10.49 | 3.04 | 1.09 |
| ±1σ | ZFP | 6.50 | 3.71 | 5.73 |
| ±2σ | SZ3, bound 2 | 22.99 | 5.36 | 2.32 |
| ±2σ | ZFP | 11.05 | 5.29 | 10.2 |

Above bound 2, SZ3 starts smoothing the noise away: at bound 4 it jumps to 139× with a worst voxel of 5.2σ. Denoising
first changes the scale: BM4D + SPERR at bound 1 gave 172–559× on the three ROIs above, 16 to 53 times the median ratio of SZ3
on raw data at ±1σ (10.49×).

## 6. Estimating a whole stack from ROIs

`tools/compare_large.py` surveys a stack plane by plane and types each ROI-sized tile from its image in noise units,
smoothed by a Gaussian of σ = 1.5. A tile is *empty* if under 0.1 % of its pixels stand 6σ above the tile's median;
otherwise it is *structured* if at least 0.3 % of its pixels stand 6 MAD above the median; and it is *diffuse* if
neither holds. The tool then runs the comparison on a few ROIs of each type and combines the types by compressed
bytes per raw byte. Averaging ratios directly would overstate the result.

**Typing against hand labels.** On 18 hand-labelled ROIs, typed on 16 planes each, the commonest type agreed in 15
(236 of 288 planes). The thresholds were chosen on the same ROIs, so this is optimistic.

**Estimate against the truth.** 30 ROIs were laid out as one 128 × 1280 × 1536 mosaic and run through PureDenoise +
SPERR in full. An estimate from 12 ROIs came out about 18 % above the true ratio (Table 9).

**Table 9.** Whole-mosaic ratio against the estimate from 12 ROIs, PureDenoise + SPERR.

| Bound | True ratio, all 30 ROIs | Estimate from 12 ROIs | Worst to best ROI |
|---|---|---|---|
| 1 | 292× | 342× | 172× to 3,595× |
| 2 | 835× | 997× | 478× to 16,184× |
| 4 | 2,297× | 2,719× | 1,268× to 43,363× |

The range is wide because a volume's ratio is very sensitive to its empty regions. This mosaic is easier than a real
stack in one way: ROIs and tiles line up exactly, and no ROI spans several region types in z.

## 7. Limits

- *Data.* One channel of one light-sheet dataset at low signal. Brighter or denser data will compress less.
- *Camera corrections.* The three-ROI comparison used data with the camera's pixel corrections on. Per-pixel maps
  from a calibration with corrections off may change the noisy-pixel results.
- *Scoring.* The held-out score assumes the camera model is right. A wrong gain or read noise shifts every error by
  the same amount, so settings should be compared on the same data.

## References

1. Li S, Lindstrom P, Clyne J. Lossy scientific data compression with SPERR. IEEE International Parallel and
   Distributed Processing Symposium (IPDPS) (2023). [github.com/NCAR/SPERR](https://github.com/NCAR/SPERR).
2. Liang X, Zhao K, Di S, et al. SZ3: a modular framework for composing prediction-based error-bounded lossy
   compressors. IEEE Trans. Big Data 9, 485–498 (2023). doi:[10.1109/TBDATA.2022.3201176](https://doi.org/10.1109/TBDATA.2022.3201176).
3. Lindstrom P. Fixed-rate compressed floating-point arrays. IEEE Trans. Vis. Comput. Graph. 20, 2674–2683 (2014).
   doi:[10.1109/TVCG.2014.2346458](https://doi.org/10.1109/TVCG.2014.2346458).
4. Maggioni M, Katkovnik V, Egiazarian K, Foi A. Nonlocal transform-domain filter for volumetric data denoising and
   reconstruction. IEEE Trans. Image Process. 22, 119–133 (2013). doi:[10.1109/TIP.2012.2210725](https://doi.org/10.1109/TIP.2012.2210725).
5. Luisier F, Vonesch C, Blu T, Unser M. Fast interscale wavelet denoising of Poisson-corrupted images. Signal
   Process. 90, 415–427 (2010). doi:[10.1016/j.sigpro.2009.07.009](https://doi.org/10.1016/j.sigpro.2009.07.009).
6. Krull A, Buchholz TO, Jug F. Noise2Void – learning denoising from single noisy images. IEEE/CVF Conference on
   Computer Vision and Pattern Recognition (CVPR), 2129–2137 (2019).
7. Pang T, Zheng H, Quan Y, Ji H. Recorrupted-to-Recorrupted: unsupervised deep learning for image denoising.
   IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (2021).
