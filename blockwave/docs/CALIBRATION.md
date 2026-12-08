# Per-pixel camera calibration

`tools/calibrate_camera.py` measures the offset, read noise and gain of each pixel from dark and flat-field captures. The
pipeline uses the offset and read-noise maps (README, Section 1), and the output `.npz` also serves any code that needs
a per-pixel noise model. This page describes what the calibration measures (Section 1), the checks it runs (Section 2),
what to capture (Section 3), the two input forms it accepts (Section 4), its behaviour in simulation (Section 5) and its
limits (Section 6).

```bash
python tools/calibrate_camera.py --dark dark.tif --flat f1.tif f2.tif ... f11.tif --dark-end dark_end.tif -o camera_cal.npz --max-ram 64
```

## 1. What it measures

**Offset and read noise.** The offset and read noise of each pixel are taken from its temporal mean and variance in the
dark capture.

**Gain.** The gain is taken from the flats, as a per-pixel fit of variance against mean across the light levels,

variance = read variance + (mean − offset) / gain.

Each level is weighted by the variance that the sensor-wide curve predicts, not by the pixel's own noisy variance;
weighting by the pixel's own variance biased the gain at low frame counts (Table 4). The per-pixel gain is then shrunk
towards the column median by how well each pixel is measured.

**Drift.** Drift is removed per frame using the whole-frame level. In a single pass, frames are put on the first frame's
level, and the result is moved to the mean level at the end. Mean + variance images cannot be corrected frame by frame,
so for them drift is removed as its expected share of the variance.

**Cosmic-ray hits.** One hit per pixel is taken back out of both stacks and images, judged on drift-free frames with a
running maximum. This needs at least 32 frames. Two hits in one pixel stay in.

**Output.** The keys of the output `.npz` are listed in Table 1.

**Table 1.** Keys of the calibration output.

| Key | Meaning |
|---|---|
| `offset` | DN |
| `read_noise` | Electrons |
| `gain` | Electrons per DN, shrunk |
| `gain_raw`, `gain_se` | The unshrunk fit and its standard error |
| `read_noise_dn` | Read noise in DN |
| `response` | Flat mean over a local mean (quantum efficiency × gain); not used by the noise model |
| `replaced` | Pixels the camera appears to rebuild from their neighbours |
| `levels_used` | The flat levels that entered the fit |
| `saturation_dn` | Per-pixel saturation, above the offset |
| `meta` | JSON, including warnings |

## 2. Checks

The calibration runs five checks on its inputs.

- *On-camera filtering and rebuilt pixels.* These show up as correlation between a pixel and its neighbours over
  time. The check uses up to 256 raw dark frames. It needs at least 32, and with 16 it found none in simulation.
- *Dual-gain knees.* Some sensors switch gain partway up the range, and the fit warns when the sensor-wide variance
  curve bends.
- *Offset drift* between the dark at the start (`--dark`) and the one at the end (`--dark-end`).
- *Saturation,* judged per pixel, so that a flat whose centre clips still calibrates its dim edges.
- *Memory.* The calibration refuses to start if `--max-ram` cannot hold its working set.

## 3. What to capture

The captures should use the camera mode in which the images will be taken: readout mode, bit depth, exposure, and any
on-camera corrections, because the maps must describe the data the pipeline will see. A short extra dark with the
corrections off, given to a separate run, shows what they change. Table 2 lists the captures.

**Table 2.** Captures for one calibration.

| Capture | Frames | Purpose |
|---|---|---|
| Dark (light fully blocked) | 5,000–10,000 | Offset and read-noise maps; at 10,000 frames each pixel's read noise is measured to about ±1.4 % (√(2/(n − 1))) |
| Flats, about 10 levels | At least 500 per level | Gain map |
| Dark at the end of the session | 500–1,000 | Drift check (`--dark-end`) |

**Flats.** The flats should be taken with an LED through a diffuser, not a laser, after letting the LED warm up.
Streaks in the light bias the gain, as only whole-frame levels are removed, and a diffuser removes them. Speckle that is
constant across frames is fine, because the fit uses each pixel's variation over time, and uneven light is fine,
because each pixel is fitted on its own. The levels should be spaced roughly evenly on a log scale, up to about 80 % of
full well, with the dimmest edges reaching at least 500 e⁻ at the brightest usable level. Full well need not be known:
the tool finds saturation itself.

At least 500 frames per level should be used. The fit no longer biases the gain at low frame counts, but the per-pixel
gain stays noisy: at 500 frames per level each pixel was measured to about ±2.1 % in simulation, about the size of a
typical 2 % spread between pixels.

**When to repeat.** Darks should be repeated when exposure, temperature or readout mode changes; flats only when the
readout mode changes.

**Settings to record.** Exposure, readout and gain mode, on-camera corrections, any on-camera filter, temperature, and
any region of interest, flips, rotation or binning should be recorded. Maps cover the sensor, so the position of an ROI
on it must be known (`--origin`, `--map-origin`).

## 4. Stacks or mean + variance images

Each capture can be a full stack of frames, or mean + variance images that replace it.

**Stacks.** Stacks may be TIFF (including OME-TIFF), OME-Zarr or Imaris `.ims`, and also `.npy`, HDF5 or a plain zarr
array, one file per dark or flat level, with frames as z planes. For an OME-Zarr image the full-resolution level is
read, and `--channel` and `--timepoint` select one channel and timepoint of a 4-D or 5-D image, as they do for `.ims`.
They can be far larger than memory: frames are read a few at a time and processed one at a time, in a single pass.
Cosmic-ray removal and the rebuilt-pixel check come from the stack itself. For chunked `.ims`, if `--max-ram` cannot
hold a layer of chunks, each layer is decoded once into a temporary memory-mapped file (`--tmp`).

**Mean + variance images.** `capture_stats.FrameStats (tools/)` (numpy only) cuts a large sensor's calibration captures
from terabytes to tens of GB:

```python
from capture_stats import FrameStats
stats = FrameStats(frame_shape)          # 4 threads by default
for frame in frames:                     # uint16
    stats.add(frame)
stats.save("dark.npz")
```

Each `.npz` holds the mean and variance, as 32-bit floats from 64-bit running sums; the frame count; each frame's
whole-frame mean, for drift; and the per-pixel maximum, for cosmic rays. If 32–64 raw dark frames are saved beside it
with `_raw` added to the name (`dark_raw.npy` for `dark.npz`), the rebuilt-pixel check uses them. Only frames passed to
`add` are counted, so skipping frames when they arrive too fast is fine.

## 5. Measured in simulation

**Mean + variance images against full stacks.** The two routes were compared on a 512 × 512 sensor with 1,000 dark
frames, 10 flat levels of 50 frames and 0.5 % lamp drift, through the real `.npz` route (Table 3).

**Table 3.** Full stacks against mean + variance images, in simulation.

| Result | Full stacks | Mean + variance |
|---|---|---|
| Offset | Reference | Identical |
| Read-noise error (median) | 1.56 % | 1.57 % |
| Noisy pixels found | 2,620 of 2,626 | 2,620 of 2,626 |
| Sensor-wide gain (true 1.30) | 1.301 | 1.302 |
| Rebuilt pixels found | 120 of 120, 3 extra | 120 of 120, 3 extra (64 raw frames) |

The raw per-pixel gain differed from the stack result by a median of 1.9 %, and the final shrunk gain by 0.7 %,
because drift cannot be removed exactly from a finished variance image. Without the per-frame levels, the gain read
1.224 and the tool falsely warned of a dual-gain mode.

**Gain bias.** Table 4 gives the gain error with a steady lamp and a true per-pixel spread of 2 %. "Pixel-weighted" is
the fit when each level was weighted by the pixel's own variance.

**Table 4.** Gain error against frames per level.

| Frames per level | Sensor-wide gain, pixel-weighted | Per-pixel gain, pixel-weighted | Sensor-wide gain, now | Per-pixel gain, now |
|---|---|---|---|---|
| 50 | +1.41 % | +8.31 % | −0.04 % | +0.07 % |
| 100 | +0.69 % | +3.92 % | −0.03 % | −0.07 % |
| 200 | +0.35 % | +1.91 % | 0.00 % | −0.08 % |
| 500 | +0.14 % | +0.75 % | 0.00 % | −0.06 % |
| 1,000 | +0.09 % | +0.37 % | +0.02 % | −0.04 % |

**Memory.** The working set is about 72 bytes per pixel at the fit's peak, plus 0.5 GB for Python, so a 150-Mpixel
sensor needs about 12 GB as the lowest `--max-ram`. A real run at 4096 × 4096 with `--max-ram 2` peaked at 1.88 GB
resident. On chunked `.ims` at `--max-ram 1.2`, the temporary-file route read 256 frames of 2048 × 2048 in the same
4 s as whole chunks at 8 GB, with identical maps; decoding chunks repeatedly took 10 s.

## 6. Limits

- *Real sensors.* The method has been validated in simulation. It has not yet been checked against an independent
  calibration of a real large sensor.
- *Stuck pixels.* Pixels with no temporal variation at all are not yet handled.
- *Repeatability.* Comparing two independent darks for repeatability, or combining them into one map, is not built.
