# Pipeline design

This page describes how `tools/stream_sim.py` moves a stack from camera frames to a store (Section 1), what each stage
costs (Sections 2 and 3), how pyramid levels are built (Section 4), how GPU and host memory are managed (Section 5),
and the ideas that were tried and rejected on the way (Section 6).

All times were measured on one NVIDIA RTX A6000 (PCIe Gen4 x16) unless marked as estimates. The host was an AMD EPYC
9754 under Windows 11 (WDDM driver), and the frames were 2048 × 2048 of real light-sheet data tiled by the synthetic
camera.

## 1. The pipeline, stage by stage

```
camera / synthetic camera ──► ring of page-locked host buffers (uint16 DN)
   ──► per GPU, two worker streams, one slab each (64 planes + halo):
         copy to the GPU ─► offset map + transform to T units ─► noisy-pixel step
         ─► flat-tile test ─► match ─► pass 1 filter ─► divide ─► pass 2 filter ─► divide + fill
         ─► coder (level 0) ─► pyramid levels when their layer is complete ─► compressed chunks to the host
   ──► shard assembly and file writes on host threads
```

**Producer.** A real camera driver, or the synthetic camera, writes frames into a ring of page-locked buffers. Each
buffer holds one slab plus its halo. The synthetic camera tiles a real ROI to the frame size with varied offsets,
using `--copy-threads` host threads.

**Workers.** Each GPU runs two worker streams by default (`--workers-per-gpu 2`). While one slab computes, the
host-to-device copy of the next one runs. Each worker owns its output buffers, so its slabs never share memory with the
other stream.

**One process per GPU.** `tools/stream_sim_mp.py` runs one process per GPU, each coding every N-th slab, and releases them
together through a file barrier. The two-GPU figures on this page were measured this way. It also avoids opening a
second GPU's context after large host registrations, which failed on the development machine.

**Writers.** Compressed chunks come back to the host already in shard order. Host threads add the shard index and
write each shard file. No compression runs on the CPU.

**Verification.** `--verify N` decodes N slabs from the files after the run and compares them bit for bit with the
coder's own reconstruction.

## 2. Time per slab

Table 1 gives the time of each denoiser stage on a structured 72-plane slab of 2048 × 2048, and Table 2 that of each
part of the wavelet coder on a 64 × 2048 × 2048 slab, 53 ms in all.

**Table 1.** Denoiser time per slab.

| Stage | ms |
|---|---|
| Noisy-pixel step (one fused kernel) | 19 |
| Matching | 35 |
| Pass 1 filter | 35 |
| Pass 2 filter | 46 |
| Divide (two passes) | 11 |
| Denoiser total | 134 |

**Table 2.** Wavelet coder time per slab.

| Part | ms |
|---|---|
| Chunk means | 1.6 |
| Subtract and transform | 10.4 |
| Quantize | 6.6 |
| Range coder | 12.8 |
| Inverse transform | 7.3 |
| Outliers and constant chunks | 4.7 |
| Stream sizes (varints) | 1.4 |
| Copy to the host | 2.0 |
| Other | about 3 |

The filter is limited by its arithmetic (the transforms on the tensor cores, index arithmetic and shared-memory sums),
not by memory: removing every global load from it saves only 12 % (Table 5). Running the coder
unsynchronized took 53 ms, and with a sync after every statement 50 ms. The GPU is already full, so overlapping stages
on more streams does not help; only less work does.

## 3. Throughput by region type

Table 3 gives the throughput on two GPUs, from host memory, with `balanced`, maps on, and an earlier, faster chunk coder
(a hybrid of bitmaps and zstd, since removed; Table 2 of [COMPARISON.md](COMPARISON.md)) at bound
0.75; every checked slab was exact.

**Table 3.** Pipeline throughput by region type and slab depth.

| Region | 64-plane slabs | 128-plane slabs |
|---|---|---|
| Structured | 2.63 Gpixel/s | 2.72 Gpixel/s |
| Diffuse | 3.26 Gpixel/s | 3.60 Gpixel/s |
| Empty | 6.10 Gpixel/s | 6.51 Gpixel/s |

Dim and empty regions are faster because flat tiles skip the filter. 128-plane slabs save some halo work and copies,
at about twice the GPU memory (29 GB against 16). With the wavelet store at bound 1, the structured rate is
2.12–2.19 Gpixel/s (README, Table 3).

## 4. Pyramid

Level n + 1 is the 2 × 2 × 2 mean of level n. With the wavelet coder each level is built from the exact means of the
denoised data (`pyramid_from="input"`), not from the coded level below. Against building from the coded level, the
size is the same within ±1 %, the worst-case error at level 1 is halved (at bound 1 it is 1.000, against 1.604 when
built from the coded level), and the RMS error is about 5 % lower.

A level is coded once both halves of its chunk layer have arrived, in the same call as the next full-resolution slab.
The range coder's time is set by its longest stream, so a small layer alone would cost almost as much as a full slab.
Table 4 lists the pyramid options.

**Table 4.** Pyramid options.

| Option | Effect, structured region, bound 1, 2 GPUs |
|---|---|
| Every level stored, same bound (default) | 2.16 Gpixel/s, store 48.0× |
| Level 1 computed on read (`virtual=1`) | 2.25 Gpixel/s, store 60.4×; level 1 has no seams and reads in 112 ms per layer on the GPU |
| Level bound 1.5 (level n at 1.5ⁿ b) | +12 % store ratio; level 1 worst case 1.5 b |
| Level bound 2 | +18 % store ratio |

## 5. Memory

**Pool cap.** CuPy's memory pool is capped per GPU (`--pool-gb`, default 36 GiB). Under WDDM, filling a card pages GPU
memory to host memory instead of failing. In one test with two workers per GPU and no cap, a process ran 5–12 times
slower in 4 of 7 runs, with its coder at 1.9–5.4 s per slab instead of 0.18. With the cap, 4 of 4 runs were fast.

**Page-locked buffers.** Each buffer is a numpy array registered with `cudaHostRegister` and kept under 1.9 GB, and
each copy stays inside one registration. On the development machine, copies from single registrations of about
2,040 MB or more failed; `cudaHostAlloc` failed after 1.5–3 GB in total; and large pageable copies sometimes failed and
work in 64 MB pieces. The cause was not found. These rules avoid it, and each buffer is touched once by every GPU
before the clock starts, because the first DMA into new page-locked memory is slow.

## 6. Tried and rejected

Table 5 lists the ideas that were measured and not adopted.

**Table 5.** Ideas tried and rejected.

| Idea | Result |
|---|---|
| Dead-zone quantizer | +9–17 % ratio at the same bound, −10 to −28 % at matched held-out foreground error |
| Centroid dequantization | Foreground error −2 % at the finest level only; outliers grow elsewhere; about 2–3 % ratio at best (estimate) |
| Gaussian post-filter on decode | Foreground error +29 to +142 %: it smooths real detail |
| Quantizer step 1.25, 1.75, 2.0 b | 1.5 b is best at matched error |
| More range-coder contexts | Within ±1.5 %, some −5 to −13 %: 64³ chunks are too small to train them |
| nvCOMP ANS or GDeflate instead of zstd | Worse than zstd; the range coder beats both |
| Pyramid from the wavelet's low-pass bands | Seams of 7–11σ at chunk faces; a level-1 view reads 63–94 % of the full-resolution bytes |
| Interpolation predictors (SZ3 family) | SPERR already beat SZ3 by about 4.5 times at matched error on denoised data, and this coder beats SPERR |
| More streams per chunk | At most about 4 % of the slab time, for 1–5 % ratio |
| Range coder overlapped with the inverse on a side stream | Saves nothing: the GPU is full |
| Matching kernels with shared-memory staging, precomputed sums, or 4 lanes per reference | One variant kept (−4 to −9 %); the others slower |
| Staging the filter's gather in shared memory | Slower |
| Folding pass 2's divide into the coder | About 1.5 % of the slab time, across two modules; not done |
| Three filter passes | Foreground error −4.3 %, ratio −3 %, 28 % slower; available as `passes=3` |
| A lighter denoiser at a tighter bound | Worse than `balanced` at a looser bound at every matched quality (README, Section 8) |
| FP16 copy of the input for the filter's block reads | 3 % slower. With every global load removed the filter is only 12 % faster, and without its shared-memory sums 4 %: it is limited by arithmetic, not memory bandwidth |
| Matches shared between neighbouring references (searched on every second reference in x, or on one of each 2 × 2, the others take a neighbour's matches shifted by the grid step) | Held-out foreground error +3 % (structured) and +11 to +18 % (diffuse), fine detail lower |
| Stopping a search row once its partial distances all exceed the K-th best (exact) | No gain (35.8 against 35.9 ms per slab) |
| Lighter presets in diffuse regions only | They lose as much there as in structure (`step4`: foreground error +9 % diffuse, +21 % structured; ratio −8 %); the flat-tile skip already does the useful part |
| A small 3-D network (U-Net, FP16, cuDNN) trained to reproduce the `full` preset | Worse and no faster: held-out foreground error 0.685 against 0.251 (structured), ratio at bound 1 62–150× against 161×; 157–337 ms per 64-plane slab with its 16-plane halo, against 139 ms |
