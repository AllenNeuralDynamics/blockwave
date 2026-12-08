# How the blockwave denoiser differs from BM4D

The blockwave denoiser keeps the method of BM4D [1], which extends BM3D [2] to volumes. Similar blocks are grouped;
each group is filtered in a transform domain where the signal is sparse, first by a hard threshold and then by an
empirical Wiener filter against the first estimate; and the overlapping blocks are averaged back. blockwave is a
reimplementation for GPUs, not a port. It contains no BM4D code, and its output is close to BM4D's but not equal to it.
This page lists the differences (Table 1) and what each one costs or gains.

The comparisons on this page denoised one 256 × 1024 × 1024 block of a structured light-sheet region three ways: with
the reference `bm4d` library (CPU, default profile, strength 1.25σ, 16 processes), with blockwave's `balanced` preset,
and with blockwave's `full` preset. All values are in noise units (T).

**Table 1.** Stages of BM4D and of the two blockwave presets, with time and agreement on one block.

| Stage | BM4D (reference library) | blockwave `balanced` | blockwave `full` |
|---|---|---|---|
| Noise | Gaussian with known σ, or a noise spectrum | Gaussian with σ = 1 after the variance-stabilizing transform; noisy pixels equalized first | Same |
| Block | 4 × 4 × 4 | 4 × 4 × 4 (4 × 4 × 8 in `quality`) | 4 × 4 × 4 |
| Reference grid | Step 3 | Step 3 (dial: 2–4 in x/y, 2–4 in z) | Step 3 |
| Search | ±3 in x, y and z | ±3 in x and y, ±1 in z | ±3 in x, y and z |
| Matches per group | 16 (hard threshold), 32 (Wiener) | 8 | 16 (both passes) |
| Matching for the Wiener pass | Re-matched on the first estimate | Matches of pass 1 reused | Re-matched |
| Block transform | bior1.5 (hard threshold), DCT (Wiener) | DCT | DCT |
| Wiener block | 5 × 5 × 5 | 4 × 4 × 4 | 4 × 4 × 4 |
| Transform across the group | Haar | DCT of length 8 | DCT of length 16 |
| Hard threshold | 2.7σ | 3.2σ | 2.7σ |
| Flat regions | Processed | Skipped and filled from a low-resolution estimate | Processed |
| Arithmetic | CPU | GPU tensor cores, FP16 inputs, FP32 sums, fixed-point aggregation | GPU, FP32 |
| Time for the block | 614 s (16 CPU processes) | 0.124 s (one GPU) | 0.784 s |
| RMS distance to BM4D's output | – | 0.153 | 0.117 |
| Ratio after the blockwave coder at bound 1 | 64.8 | 65.4 | – |

## 1. Noise model

BM4D assumes additive Gaussian noise of a known level. Camera data is Poisson–Gaussian, with a variance that grows
with the signal and differs from pixel to pixel. blockwave handles this outside the filter, in three steps. The
generalized Anscombe transform makes the noise about 1 at every brightness; the offset map removes the sensor's fixed
pattern; and the noisy-pixel step pulls each pixel noisier than the median towards a weighted local mean, by the factor
that equalizes its noise. The filter then sees nearly uniform noise of σ = 1, which is what BM4D's model assumes.

The same preprocessing is used when the reference library runs through `--denoiser bm4d`. BM4D's own way of taking
uneven noise is a frequency-domain noise spectrum, not a per-pixel map, so it cannot use the maps directly. A
simulation bounded what a map-aware filter could add over this preprocessing: error within 8 % of data with no noisy
pixels, and ratio within 4 %.

## 2. Block matching

Matching is the most expensive stage on a GPU after the group filter. The two settings that cost the most time are the
z search and the number of matches.

- *z search ±1 instead of ±3.* This gives three times fewer candidates. In the block comparison, `full` with the search
  cut to ±1 moved from 0.117 to 0.135 RMS distance from BM4D, so the wider z search accounts for most of `full`'s
  closeness to BM4D.
- *8 matches instead of 16.* The tensor-core filter works on groups of 8. `full` with 8 matches gave 0.123.
- *Reusing the matches of pass 1.* This saves one full matching pass.

The kernels cannot reproduce three of BM4D's settings: 32 matches for the Wiener pass (capped at 16 here), 5³ Wiener
blocks, and the bior1.5 block transform. `full` runs everything else at BM4D's settings.

## 3. Transforms and threshold

blockwave uses one transform everywhere: the DCT in both passes and across the group, so that one matrix product on the
tensor cores does every transform. The default presets threshold at 3.2σ instead of 2.7σ; `reference` and `full` keep
2.7σ. The aggregation weights are BM4D's form: 1 / (kept coefficients) after the hard threshold, and 1 / Σ(Wiener
gain²) after the Wiener filter.

## 4. Flat-tile skipping

Light-sheet volumes are mostly dim background. A 16 × 64 × 64 tile whose 4 × 8 × 8 box means are all within 5/16 σ of
the tile's mean is not filtered, and its voxels are filled with a smooth low-resolution estimate inside the final
division. On structured data this changes nothing measurable. On diffuse and empty data it makes the denoiser several
times faster, and it is the main reason `full`, which does not skip, gives a 31 % lower ratio than `balanced` on a
diffuse ROI.

## 5. Precision

The group transforms run as FP16 × FP16 → FP32 matrix products on tensor cores. Aggregation sums go into shared memory
as 32-bit fixed point, scaled from the slab's maximum, and are flushed once per tile. This removed the floating-point
atomics that dominated an earlier version.

Against the FP32 filter, the tensor-core result differs by far less than the bound of the coder that follows, and the
tests check that the two agree.

## 6. What the differences cost

At the default strength, on held-out noise, the differences cost the following.

- *Foreground error.* `balanced` is 7 % above `full` on structured data (0.404 against 0.376), at the same compression
  ratio and 1/5.8 of the time.
- *Fine detail.* Both keep the same share (0.934).
- *Smoothness.* blockwave's output is very slightly smoother than BM4D's at every brightness: its fine-scale residual is
  1.5–4 % lower in each brightness quartile.
- *Ratio.* The coded sizes of BM4D's and blockwave's outputs are within 1 % of each other.

## References

1. Maggioni M, Katkovnik V, Egiazarian K, Foi A. Nonlocal transform-domain filter for volumetric data denoising and
   reconstruction. IEEE Trans. Image Process. 22, 119–133 (2013). doi:[10.1109/TIP.2012.2210725](https://doi.org/10.1109/TIP.2012.2210725).
2. Dabov K, Foi A, Katkovnik V, Egiazarian K. Image denoising by sparse 3-D transform-domain collaborative filtering.
   IEEE Trans. Image Process. 16, 2080–2095 (2007). doi:[10.1109/TIP.2007.901238](https://doi.org/10.1109/TIP.2007.901238).
