# How the blockwave coder differs from SPERR

The blockwave coder keeps the approach of SPERR [1] in its maximum-error mode: a CDF 9/7 wavelet transform, quantization
of the coefficients, reconstruction, and an exact correction stored for every voxel that ends outside the bound, so
that the bound holds for every voxel. It replaces SPERR's set-partitioning (SPECK [2]) bit-plane coder with a uniform
quantizer and a context-adaptive range coder that runs on the GPU in many independent streams. It contains no SPERR
code. This page lists the differences (Table 1), the quantizer (Section 1) and range coder (Section 2), the steps by
which the coder reached its present ratio and speed (Section 3), a comparison with SPERR (Section 4), and a rejected
way of deriving pyramid levels from the transform (Section 5).

**Table 1.** Stages of SPERR and of the blockwave coder.

| Stage | SPERR | blockwave coder |
|---|---|---|
| Unit | A chunk of any size (cubic chunks work best) | A 64³ chunk, the store's chunk |
| Mean | Kept in the transform | Subtracted first, stored as one float |
| Wavelet | CDF 9/7 lifting, dyadic 3-D, symmetric extension | Same constants and extension; 5 levels; x, then y, then z at each level |
| Precision | Double | Single, without fused multiply-add, in the same order on the GPU and the CPU |
| Coefficient coding | SPECK set partitioning over bit planes, then optional zstd | Mid-tread uniform quantizer, step 1.5 b; binary range coder with contexts; 22 streams per chunk |
| Outliers | Corrected to the bound | Corrected to within b/2: rint((d − d̂) / b) · b, stored as index and correction |
| Constant chunks | Coded | Stored as the mean alone (5 bytes) when every voxel is within b of it |
| Decoder | CPU | GPU, and a CPU decoder (numba) that is bit-identical |
| Container | Its own stream | A zarr v3 inner chunk codec inside standard shards |

## 1. Quantizer and outliers

SPERR codes bit planes until the reconstruction meets the bound, then corrects the outliers. blockwave quantizes every
coefficient once with step q = 1.5 b, reconstructs, and corrects whatever falls outside b.

- *Choice of q.* A smaller step spends more bits on coefficients, and a larger one spends more on outliers. Steps of
  1.25, 1.75 and 2.0 b were measured, and 1.5 b gave the best ratio at matched error.
- *Dead zone.* A dead zone (rounding more coefficients to zero) gave 9–17 % more ratio at the same bound. At matched
  held-out foreground error, though, it lost 10–28 %, because it discards real structure. It is not used.
- *Centroid reconstruction.* Reconstructing each quantization bin at its centroid instead of its centre was simulated:
  foreground error fell by about 2 % at the finest level only, and outliers grew elsewhere. It is not used.

## 2. Range coder

Coefficients are coded in band order, coarsest first, and in Morton order within a band, so that neighbours in the code
stream are neighbours in space. The coder is the binary range coder of LZMA [3], with 12-bit probabilities and
adaptation shift 5. Its contexts are:

- *Zero-block flag:* per 4³ block of a band, from the level, whether any of the 8 parent coefficients is nonzero, and
  the previous block's flag.
- *Significance:* per coefficient, from the level, the parent's magnitude (0, 1, 2+) and the number of nonzero causal
  neighbours in x, y and z (0, 1, 2+).
- *Sign:* coded without a context.
- *Magnitude:* unary to 14 with contexts by level, parent and bin, then an adaptive Exp-Golomb escape.

**Parallel streams.** One GPU thread codes one stream, so the longest stream of a chunk sets the time. Each chunk is
therefore split into 22 streams: stream 0 holds the approximation and the coarse levels; each band of the second-finest
level has one stream; and each band of the finest level has two, each a contiguous range of whole 4³ blocks. A
neighbour before the start of a part counts as zero, so parts decode independently. With 8 streams, stream 0 held about
two thirds of a chunk's bytes. The 22-stream layout halved the coder kernel's time (26 to 13 ms per 64 × 2048 × 2048
slab).

**Trained initial probabilities.** Short streams pay to learn their probabilities. Starting each context at its
average probability on real denoised data, instead of 1/2, recovered that cost. Without training, the 22 streams cost
2.3–8.6 % more bytes than 8; with training, they cost 1.3–4.0 % fewer; and trained on one region and tested on another,
they still cost 0.9–2.7 % fewer. A store records which table it used.

**Contexts tried and rejected.** Two-rate probabilities, neighbour magnitudes, per-orientation contexts and sign
contexts were each within ±1.5 % or worse, because a 64³ chunk is too small to train more contexts. nvCOMP's ANS and
GDeflate coders, in place of the range coder, did worse than zstd. The range coder beat zstd.

## 3. How the coder got there

Table 2 traces the ratio and encoding time through the main steps of development, measured on real denoised slabs at
bound 1.5 in two regions: a dense structured one, and one of median brightness.

**Table 2.** Ratio and encoding time after each step.

| Step | Dense region | Median region | Encode time per 64 × 2048 × 2048 slab |
|---|---|---|---|
| Nonzero bitmap + zstd (nvCOMP), 3 levels, raster order | 67× | 549× | 104 ms |
| + Morton order in each band, 5 levels | 74× | 624× | 104 ms |
| Range coder in place of zstd | 96× | 813× | 133 ms |
| + fused lifting in shared memory, fused quantize / dequantize / outlier pass, coder overlapped with the inverse | 96× | 813× | 63 ms |
| + 22 streams, trained probabilities, fused constant-chunk test | about 97× | about 847× | 46–54 ms |

## 4. Comparison with SPERR

Table 3 gives the held-out ratio at the same foreground error, after blockwave's `balanced` denoiser, in five
light-sheet regions from dense to empty. SPERR ran on the CPU on 64³ chunks.

**Table 3.** Ratio at matched foreground error, blockwave coder and SPERR.

| Region | blockwave coder | SPERR, 64³ | blockwave / SPERR |
|---|---|---|---|
| Dense structure | 82× | 66× | 1.24 |
| 90th brightness percentile | 504× | 404× | 1.25 |
| Median brightness | 919× | 767× | 1.20 |
| 10th percentile | Lower error than SPERR at every bound; 5,600× at bound 3 | 2,211× at bound 2 | – |
| Empty | 98,000–103,000× | 7,000–11,500× | about 10 |

The fine detail kept is the same or slightly better at matched error.

**Empty regions.** On empty regions most chunks are constant within the bound. blockwave stores those as 5 bytes,
while SPERR codes each one.

**Matched error and matched bound.** At the same bound on the same 256 × 1024 × 1024 block, blockwave's chunks were
1.24 times smaller than SPERR's (65.4× against 52.6×). Both guarantee the bound per voxel, and both had an RMS error of
about 0.17 at bound 1.

**Speed.** SPERR on the CPU takes about 0.2 s per 128 × 256 × 256 ROI. blockwave codes a 64 × 2048 × 2048 slab
(268 Mvoxel) in about 50 ms on one GPU, and the decoder reads a chunk in 4–8 ms when serving.

## 5. Pyramid levels from the transform

The wavelet's low-pass bands are a 2ⁿ-downsampled volume, so in principle they could serve as pyramid levels without
being stored. This was measured and not adopted, for two reasons. The bands are per 64³ chunk, so chunk faces show
seams of up to 7–11σ near bright structure; and a level-1 view would read 63–94 % of the full-resolution bytes.
blockwave instead stores each level from the exact 2 × 2 × 2 means of the denoised data (`pyramid_from="input"`).
Optionally, levels can be computed on read (`virtual`).

## References

1. Li S, Lindstrom P, Clyne J. Lossy scientific data compression with SPERR. IEEE International Parallel and
   Distributed Processing Symposium (IPDPS) (2023). [github.com/NCAR/SPERR](https://github.com/NCAR/SPERR).
2. Pearlman WA, Islam A, Nagaraj N, Said A. Efficient, low-complexity image coding with a set-partitioning embedded
   block coder. IEEE Trans. Circuits Syst. Video Technol. 14, 1219–1235 (2004). doi:[10.1109/TCSVT.2004.835150](https://doi.org/10.1109/TCSVT.2004.835150).
3. Pavlov I. LZMA SDK. [7-zip.org/sdk.html](https://www.7-zip.org/sdk.html).
