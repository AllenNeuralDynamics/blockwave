# Data behind the README's figures and tables

The numbers and images that `../make_figs.py` reads to draw the README's figures (`../figs/`, light, and
`../figs/dark/`). `make_figs.py` only reads them; it measures nothing. Each file is written by one of the scripts
next to it, from the camera's dark and flat captures and from three test ROIs of a public light-sheet recording
(`../fetch_crops.py` downloads them).

```
python make_figs.py                               # light theme
BLOCKWAVE_FIG_THEME=dark python make_figs.py      # figs/dark/
```

To measure everything again (one GPU; the scripts take `--gpu`):

```
python make_ptc.py   --maps <calibration maps>                                 # Fig. 1
python fetch_crops.py --out <cache dir>                                         # the three ROIs
python run_maps.py   --crops <cache dir> --maps <dark maps> --gain <e-/DN>      # Fig. 14, Table 9
python run_crops.py  --crops <cache dir> --maps <dark maps> --gain <e-/DN>      # Figs. 15-18, Table 11
python run_bm4d.py   --crops <cache dir> --maps <dark maps> --gain <e-/DN>      # the BM4D column of Figs. 16-18 (CPU)
python run_trace.py  --crops <cache dir> --maps <dark maps> --gain <e-/DN>      # Figs. 3-13, Tables 4-7
python run_fidelity.py --crops <cache dir> --maps <dark maps> --gain <e-/DN>    # Fig. 19, Table 11
```

## Files

| File | Written by | What | README |
|---|---|---|---|
| `ptc.json` | `make_ptc.py` | Photon transfer: per-level whole-sensor mean and variance, the fitted gain and read noise, the residuals | Fig. 1 |
| `ptc_pixels.npz` | `make_ptc.py` | Signal and temporal variance of a random sample of single pixels at each light level | Fig. 1 |
| `sensor_maps.npz` | – | Offset, read-noise and gain maps (`tools/calibrate_camera.py`'s output, reduced once and kept: no script here writes it): 16 × 16 block means of the whole sensor and two full-resolution zooms, in 16-bit steps | Fig. 2 |
| `trace.json`, `trace.npz` | `run_trace.py` | The worked example: one 64³ chunk, a 5 × 5 patch and one voxel through every step of the pipeline, with the arrays the figures show | Figs. 3–13, Tables 4–7 |
| `maps_<roi>.json` | `run_maps.py` | Error and ratio of each ROI with no camera maps, the offset map, the read-noise map and both | Fig. 14, Table 9 |
| `results_<roi>.json` | `run_crops.py` | Every pipeline on each ROI: ratio, held-out error, fine detail, encoding speed | Fig. 15, Table 11 |
| `montage_<roi>.npz` | `run_crops.py`, `run_bm4d.py` | The views of the montages: raw, each pipeline's output and BM4D, as maximum projections (or single planes for the empty ROI) | Figs. 16–18 |
| `fidelity_<roi>.json` | `run_fidelity.py` | PSNR and SSIM of each coder's output against the uncompressed denoised volume, at each bound | Fig. 19, Table 11 |
| `facts.json` | `make_figs.py` | Derived numbers quoted in the README's text (gain, read noise, departures from the fits), for checking the text | – |

`<roi>` is `structured`, `diffuse` or `empty`: 128 × 512 × 512 voxels each.
