"""Figures for README.md: the camera calibration (photon transfer, transform, noise after the transform); which camera
maps matter (data/maps_*.json from run_maps.py); compression ratio against held-out error and encode speed, and image
montages, for the three test ROIs (data/results_*.json, data/montage_*.npz from run_crops.py); the per-pixel maps
(Fig. 2, data/sensor_maps.npz: 16 x 16 block means of the whole sensor and two full-resolution zooms, stored in 16-bit steps); the worked example of one chunk (Figs. 3-13, data/trace.json and data/trace.npz from run_trace.py);
PSNR and SSIM against the denoised volume (Fig. 19, data/fidelity_*.json from run_fidelity.py). data/README.md lists the files.

    python docs/how_it_works/make_figs.py                          # figs/*.png
    BLOCKWAVE_FIG_THEME=dark python docs/how_it_works/make_figs.py # figs/dark/*.png, for a dark page

Style: Arial 12 pt everywhere (panel letters 14 pt bold), figures 1600 px wide (shown at 800 px), plot axes with outward major and minor ticks and no
top / right spines, every data plot in a 4:3 box. Figures carry panel titles and axis labels only; the explanation is in the
markdown."""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
THEME = os.environ.get("BLOCKWAVE_FIG_THEME", "light"); assert THEME in ("light", "dark"), THEME
FIG = os.path.join(HERE, "figs", *(["dark"] if THEME == "dark" else [])); os.makedirs(FIG, exist_ok=True)

# ================================================================================================================ style
STYLE = {"font.family": "Arial", "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 12,
         "ytick.labelsize": 12, "legend.fontsize": 12, "figure.titlesize": 12,
         "axes.linewidth": 1.0, "lines.linewidth": 1.0, "patch.linewidth": 1.0, "hatch.linewidth": 1.0, "grid.linewidth": 1.0,
         "lines.markeredgewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.minor.width": 1.0,
         "ytick.minor.width": 1.0, "xtick.major.size": 5, "ytick.major.size": 5, "xtick.minor.size": 3, "ytick.minor.size": 3,
         "xtick.direction": "out", "ytick.direction": "out", "xtick.minor.visible": True,
         "ytick.minor.visible": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
         "savefig.dpi": 1600 / (14.0 * 0.8), "figure.dpi": 100, "image.interpolation": "nearest",
         "axes.unicode_minus": True, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
         "mathtext.bf": "Arial:bold", "mathtext.default": "regular",
         "legend.handlelength": 1.2, "legend.borderaxespad": 0, "legend.columnspacing": 0.8}
if THEME == "dark":                                      # GitHub's dark page
    PAPER, INK, MUTED, GRIDLINE, LIGHT = "#0d1117", "#e6edf3", "#8b949e", "#3d444d", "#3d444d"
else:
    PAPER, INK, MUTED, GRIDLINE, LIGHT = "#ffffff", "#0b0b0b", "#8c8b87", "#d4d3cf", "#d4d3cf"
STYLE.update({"savefig.facecolor": PAPER, "figure.facecolor": PAPER, "axes.facecolor": PAPER, "text.color": INK,
              "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK})
plt.rcParams.update(STYLE)
FS = 12; CFS = 12
C_T = "#2a78d6"
COL = dict(wavelet="#7b4fc9", sperr="#2a78d6", sz3="#eb6834", zfp="#1baf7a", jpegls="#eda100", zstd="#e87ba4", lz4hc="#008300")
MARK = dict(wavelet="o", sperr="s", sz3="^", zfp="v", jpegls="P", zstd="X", lz4hc="d")
NAME = dict(wavelet="blockwave wavelet", sperr="SPERR", sz3="SZ3", zfp="ZFP", jpegls="JPEG-LS", zstd="Zstd", lz4hc="LZ4HC")
VOX = (2.0, 0.748, 0.748)                                # z, y, x voxel size of the test crops (um)

SCALE = 0.8                                              # geometry in inches x 0.8 (the layout was drawn for 8 pt text)
_figure = plt.figure


def _scaled_figure(*a, figsize=None, **kw):
    if figsize is not None:
        figsize = (figsize[0] * SCALE, figsize[1] * SCALE)
    return _figure(*a, figsize=figsize, **kw)


plt.figure = _scaled_figure
PAGE_IN = 14.0 * 0.8                                     # 1600 px at savefig.dpi; every figure is padded to this width


def row_fig(widths, height, gap=0.9, left=0.25, right=0.25, top=0.55, bottom=0.25):
    """one row of panels, sizes in (unscaled) inches; every panel's title at the same height (title())"""
    W = left + sum(widths) + gap * (len(widths) - 1) + right; H = top + height + bottom
    fig = plt.figure(figsize=(W, H)); axs = []; x = left
    for w_ in widths:
        axs.append(fig.add_axes([x / W, bottom / H, w_ / W, height / H])); x += w_ + gap
    fig._geom = (W, H, top, bottom, height)
    return fig, axs


def title(fig, ax, s):
    W, H, top, bottom, height = fig._geom
    b = ax.get_position()
    t = fig.text((b.x0 + b.x1) / 2, (bottom + height + 0.18) / H, s, ha="center", va="bottom", fontsize=FS, color=INK)
    if not hasattr(fig, "_titled"):
        fig._titled = []
    fig._titled.append((ax, t))


def minor_ticks(fig):
    for ax in fig.axes:
        if not ax.axison or ax.name == "3d":
            continue
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale != "linear" or isinstance(axis.get_major_locator(), mt.FixedLocator):
                continue
            if isinstance(axis.get_minor_locator(), mt.NullLocator) and len(axis.get_majorticklocs()) > 1:
                axis.set_minor_locator(mt.AutoMinorLocator())


def aspect43(fig):
    """every data plot (axes drawn, no image) in a 4:3 box, centred in the space it was given"""
    for ax in fig.axes:
        if not ax.axison or ax.images or getattr(ax, "_free", False) or getattr(fig, "_free", False):
            continue
        y1 = ax.get_position().y1
        ax.set_box_aspect(3 / 4); ax.apply_aspect()
        b = ax.get_position(); ax.set_position(b); ax.set_box_aspect(None)
        for a_, t in getattr(fig, "_titled", []):
            if a_ is ax:
                t.set_y(t.get_position()[1] - (y1 - b.y1))


def spread(fig):
    """widen the figure to the page (PAGE_IN): every axes keeps its size and the gaps grow evenly"""
    W, H = fig.get_size_inches()
    if abs(W - PAGE_IN) < 1e-6:
        return
    axes = [a for a in fig.axes if a.get_visible()]
    old = {a: a.get_position() for a in axes}
    lo = min(axes, key=lambda a: old[a].x0); hi = max(axes, key=lambda a: old[a].x1)
    cl, wl = (old[lo].x0 + old[lo].x1) / 2 * W, old[lo].width * W
    cr, wr = (old[hi].x0 + old[hi].x1) / 2 * W, old[hi].width * W
    target_hi = PAGE_IN - (W - old[hi].x1 * W)
    if cr - cl > 1e-6:
        b_ = ((target_hi - wr / 2) - (old[lo].x0 * W + wl / 2)) / (cr - cl); a_ = old[lo].x0 * W + wl / 2 - b_ * cl
    else:
        b_, a_ = 1.0, (PAGE_IN - W) / 2
    new = {}
    for a, b in old.items():
        x0, x1 = b.x0 * W, b.x1 * W; c = (x0 + x1) / 2; w = x1 - x0
        new[a] = (a_ + b_ * c - w / 2, a_ + b_ * c + w / 2)
    for t in fig.texts:
        x, y = t.get_position(); t.set_x((a_ + b_ * x * W) / PAGE_IN)
    fig.set_size_inches(PAGE_IN, H)
    for a in axes:
        b = old[a]; x0, x1 = new[a]
        a.set_position([x0 / PAGE_IN, b.y0, (x1 - x0) / PAGE_IN, b.height])
    for a, t in getattr(fig, "_titled", []):
        b = a.get_position(); t.set_x((b.x0 + b.x1) / 2)


def letters(fig):
    """bold 14 pt a, b, c ... at the top left of each titled panel, level with its title; none on a single panel"""
    tl = getattr(fig, "_titled", [])
    if len(tl) < 2:
        return
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    items = []
    for a, t in tl:
        bb = a.get_tightbbox(r).transformed(inv); tb = t.get_window_extent(r).transformed(inv)
        items.append((round(-tb.y0, 2), bb.x0, max(bb.y1, tb.y1)))
    for i, (_, x0, ytop) in enumerate(sorted(items)):                # reading order: by title row, then left to right
        fig.text(max(x0, 0.002), ytop, "abcdefghijklmnop"[i], fontsize=14, fontweight="bold", fontfamily="Arial",
                 ha="left", va="top", color=INK)


def save(fig, name, keep_width=False):
    from PIL import Image
    minor_ticks(fig); aspect43(fig)
    if not keep_width:
        spread(fig)
    letters(fig)
    pth = os.path.join(FIG, name); fig.savefig(pth); plt.close(fig)
    im = Image.open(pth).convert("RGB"); wpx = int(round(PAGE_IN * plt.rcParams["savefig.dpi"]))
    if im.width > wpx:
        raise ValueError(f"{name} is wider than the page canvas ({im.width} > {wpx} px)")
    if im.width < wpx:
        c = Image.new("RGB", (wpx, im.height), PAPER); c.paste(im, (0, 0)); im = c
    im.save(pth); print(pth, im.size)


def log_axis(axis, lo_dec=None):
    axis.set_major_locator(mt.LogLocator(base=10, numticks=12))
    axis.set_minor_locator(mt.LogLocator(base=10, subs=np.arange(2, 10), numticks=12)); axis.set_minor_formatter(mt.NullFormatter())


def scalebar(ax, length, label, color, fx=0.06, fy=0.08):
    xl, yl = ax.get_xlim(), ax.get_ylim()
    x0 = xl[0] + fx * (xl[1] - xl[0]); yb = yl[0] + fy * (yl[1] - yl[0])
    ax.plot([x0, x0 + length], [yb, yb], color=color, lw=2.0, solid_capstyle="butt")
    if label:
        ax.text(x0, yb + 0.03 * (yl[1] - yl[0]), label, color=color, ha="left", va="bottom", fontsize=CFS)
    ax.set_xlim(xl); ax.set_ylim(yl)


facts = {}

# ======================================================================================== Fig. 1: camera calibration
PTC = json.load(open(os.path.join(DATA, "ptc.json"))); PX = np.load(os.path.join(DATA, "ptc_pixels.npz"))
ps, pv = np.array(PTC["signal_DN"]), np.array(PTC["variance_DN2"]); vd, K = PTC["dark_variance_DN2"], PTC["K_DN_per_e"]
GAIN = 1 / K; RN = math.sqrt(vd) * GAIN; CC = RN ** 2 + 0.375                     # e-/DN, e-, the transform's constant
OFF = PTC["offset_DN"]                                                             # DN, the sensor's median offset
facts["camera"] = dict(gain_e_per_DN=GAIN, read_noise_e=RN, read_noise_DN=math.sqrt(vd), K_DN_per_e=K)
PW = (PAGE_IN / SCALE - 1.0 - 2 * 1.0 - 0.25) / 3; PH = 0.75 * PW
fig, axs = row_fig([PW, PW, PW], PH, gap=1.0, left=1.0, bottom=0.85, top=0.6)
ax = axs[0]
pm, pp = PX["signal_DN"], PX["variance_DN2"]; ok = pm > 0.5
ax.scatter(pm[ok], pp[ok], s=1, color=LIGHT, lw=0, rasterized=True, label="Single pixels", zorder=1)
xe = np.logspace(0, 4.1, 100)
ax.plot(xe, K * xe + vd, color=C_T, label="Sensor-wide model", zorder=2)               # photon + read variance, in DN²
ax.axhline(vd, color=MUTED, ls="--", zorder=1)
ax.text(1e4, vd * 0.85, "read-noise variance", color=MUTED, ha="right", va="top", fontsize=CFS)
ax.plot(ps, pv, ls="none", marker="o", ms=6, mfc=PAPER, mec=INK, zorder=3, label="Whole sensor")
ax.set(xscale="log", yscale="log", xlim=(1, 2e4), ylim=(5, 10 ** 4.5))
log_axis(ax.xaxis); log_axis(ax.yaxis)
ax.set_xlabel("Mean signal above offset (DN)"); ax.set_ylabel("Temporal variance (DN²)")
ax.legend(loc="upper left", fontsize=CFS, handlelength=1.2)
facts["ptc"] = dict(largest_departure_percent=float(np.max(np.abs(PTC["residual_percent"]))))
title(fig, ax, "Photon transfer curve")

ax = axs[1]
T = lambda x: np.where((x - OFF) * GAIN >= 0, 2 * np.sqrt(np.maximum((x - OFF) * GAIN, 0) + CC), 2 * math.sqrt(CC) + (x - OFF) * GAIN / math.sqrt(CC))
xs = np.arange(0, 1501)
ax.plot(xs, T(xs), color=C_T, label="Generalized Anscombe")
for nm, d in PTC["recordings"].items():
    lvl = OFF + d["signal_DN"]; s = math.sqrt(d["raw_var_DN2"])
    if lvl + s < 1500:
        ax.errorbar([lvl], [T(lvl)], xerr=[[s], [s]], fmt="o", ms=6, mfc=PAPER, mec=INK, ecolor=INK, capsize=3, lw=1,
                    label="Recordings, ±1σ" if nm == "dark_pre" else None)
ax.set_xlabel("Raw value (DN)"); ax.set_ylabel("T (σ)"); ax.set_xlim(0, 1500); ax.set_ylim(-5, 60)
ax.legend(loc="lower right", fontsize=CFS, handlelength=1.5)
title(fig, ax, "Raw value to T")

ax = axs[2]
# noise after the transform, to first order: sd(T) = sd(x) T'(mean x) = sd(x) g / sqrt(e + rn² + 3/8)
se = np.concatenate([[0], ps * GAIN]); sv = np.concatenate([[vd], pv])
sdT = np.sqrt(sv) * GAIN / np.sqrt(se + CC)
el = np.concatenate([np.linspace(0, 1, 50), np.logspace(0, 4, 200)])
ax.plot(el, np.sqrt((el + RN ** 2) / (el + CC)), color=C_T, label="Sensor-wide model")
ax.axhline(1, color=MUTED, ls="--", label="1σ")
ax.plot(se, sdT, ls="none", marker="o", ms=6, mfc=PAPER, mec=INK, zorder=3, label="Whole sensor")
ax.set_xscale("symlog", linthresh=1, linscale=0.5); ax.set_xlim(-0.3, 8000); ax.set_ylim(0.9, 1.05)
ax.xaxis.set_major_locator(mt.FixedLocator([0, 1, 10, 100, 1000])); ax.xaxis.set_major_formatter(mt.FixedFormatter(["0", "1", "10", "100", "1000"]))
ax.xaxis.set_minor_locator(mt.FixedLocator(list(np.arange(0.1, 1, 0.1)) + [v * 10 ** e for e in range(0, 4) for v in range(2, 10)]))
ax.yaxis.set_major_locator(mt.MultipleLocator(0.05)); ax.yaxis.set_minor_locator(mt.MultipleLocator(0.01))
ax.set_xlabel("Signal (electrons)"); ax.set_ylabel("Noise after the transform (σ)")
ax.legend(loc="lower right", fontsize=CFS, handlelength=1.5)
facts["noise_T"] = dict(signal_e=[float(v) for v in se], sd_T=[float(v) for v in sdT])
title(fig, ax, "Noise after the transform")
save(fig, "fig01_calibration.png")

# ============================================================== Fig. 2: per-pixel maps (data/sensor_maps.npz, 16-bit steps)
SM = np.load(os.path.join(DATA, "sensor_maps.npz")); cy, cx, z1, z2, Ys, Xs, blk = (int(v) for v in SM["zoom"])
smap = lambda k, v: (SM[f"{k}_q"][0] + SM[f"{k}_q"][1] * SM[f"{k}_{v}"].astype(np.float64)).astype(np.float32)
h = 2.9; wf = h * Xs / Ys; gap, cbg, cbw = 0.3, 0.15, 0.12; hg, top, bottom = 0.25, 0.6, 0.15
Wp = PAGE_IN / SCALE; used = wf + 2 * h + 2 * gap + cbg + cbw; left = (Wp - used - 1.0) / 2
Hp = top + 3 * h + 2 * hg + bottom
fig = plt.figure(figsize=(Wp, Hp)); fig._free = True
MROWS = [("offset", "Offset (DN)", (34, 37), 1), ("read_noise", "Read noise (e$^-$)", (2, 5), 1), ("gain", "Gain (e$^-$/DN)", (0.71, 0.74), 0.01)]
xs_ = [left, left + wf + gap, left + wf + gap + h + gap]; ws_ = [wf, h, h]
for i, (k, lab, (lo, hi), step) in enumerate(MROWS):
    y = Hp - top - (i + 1) * h - i * hg
    ext = [[0, Xs, Ys, 0], [cx - z1, cx + z1, cy + z1, cy - z1], [cx - z2, cx + z2, cy + z2, cy - z2]]
    axs_ = []
    for j, v in enumerate(("full", "z1", "z2")):
        a = fig.add_axes([xs_[j] / Wp, y / Hp, ws_[j] / Wp, h / Hp])
        hnd = a.imshow(smap(k, v), cmap="gray", vmin=lo, vmax=hi, extent=ext[j], aspect="equal"); a.set_axis_off(); axs_.append(a)
    axs_[0].add_patch(Rectangle((cx - z1, cy - z1), 2 * z1, 2 * z1, fill=False, ec=COL["sz3"], lw=1.5))
    axs_[1].add_patch(Rectangle((cx - z2, cy - z2), 2 * z2, 2 * z2, fill=False, ec=COL["sz3"], lw=1.5))
    scalebar(axs_[0], 2000, "2000 px", "white"); scalebar(axs_[1], 100, "100 px", "white"); scalebar(axs_[2], 10, "10 px", "white")
    cax = fig.add_axes([(xs_[2] + h + cbg) / Wp, y / Hp, cbw / Wp, h / Hp])
    cb = fig.colorbar(hnd, cax=cax); cb.set_label(lab); cb.outline.set_linewidth(1); cb.outline.set_edgecolor(INK)
    cb.ax.yaxis.set_major_locator(mt.FixedLocator(np.round(np.arange(lo, hi + step / 2, step), 6)))
    cb.ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%g")); cb.ax.yaxis.set_minor_locator(mt.AutoMinorLocator(5))
    if i == 0:
        for j, t in enumerate((f"Whole sensor, {Xs:,} × {Ys:,} px", f"Centre, {2 * z1:,} × {2 * z1:,} px", f"Centre, {2 * z2} × {2 * z2} px")):
            fig.text((xs_[j] + ws_[j] / 2) / Wp, (Hp - top + 0.12) / Hp, t, ha="center", va="bottom", fontsize=FS, color=INK)
save(fig, "fig02_maps.png", keep_width=True)

# ===================================================================== shared: crops, results, a generic panel grid
CROPS = ("structured", "diffuse", "empty")
RES = {c: json.load(open(os.path.join(DATA, f"results_{c}.json"))) for c in CROPS}
MAPS = {c: json.load(open(os.path.join(DATA, f"maps_{c}.json"))) for c in CROPS}
MONT = {c: np.load(os.path.join(DATA, f"montage_{c}.npz")) for c in CROPS}
rms = lambda m: math.sqrt(max(m, 1e-6))
PW = (PAGE_IN / SCALE - 1.0 - 2 * 1.0 - 0.25) / 3; PH = 0.75 * PW


def grid_fig(heights, gaps, ncol=3, left=1.0, gap=1.0, right=0.25, top=0.6, bottom=0.85):
    """rows of ncol panels (PW wide; heights per row, inches unscaled), filling the page width"""
    W = left + ncol * PW + (ncol - 1) * gap + right; H = top + sum(heights) + sum(gaps) + bottom
    fig = plt.figure(figsize=(W, H)); axs = []; y = H - top
    for i, h in enumerate(heights):
        y -= h; axs.append([fig.add_axes([(left + j * (PW + gap)) / W, y / H, PW / W, h / H]) for j in range(ncol)])
        y -= gaps[i] if i < len(gaps) else 0
    fig._wh = (W, H); return fig, axs


def gtitle(fig, ax, s):
    W, H = fig._wh; b = ax.get_position()
    t = fig.text((b.x0 + b.x1) / 2, b.y1 + 0.18 / H, s, ha="center", va="bottom", fontsize=FS, color=INK)
    if not hasattr(fig, "_titled"):
        fig._titled = []
    fig._titled.append((ax, t))


def plain_log(axis, ticks):
    axis.set_major_locator(mt.FixedLocator(ticks)); axis.set_major_formatter(mt.FixedFormatter([f"{t:g}" if t < 1e4 else f"$10^{{{round(math.log10(t))}}}$" for t in ticks]))
    axis.set_minor_locator(mt.LogLocator(base=10, subs=np.arange(2, 10), numticks=30)); axis.set_minor_formatter(mt.NullFormatter())


def lossless_raw(crop, comp="zstd", level=19):
    return [r for r in RES[crop]["rows"] if r["data"] == "raw" and r["compressor"] == comp and r.get("level") == level][0]["ratio_data"]


def ratio_axis(ax, crop):
    hi = {"structured": 2e3, "diffuse": 2e4, "empty": 2e5}[crop]
    ax.set_xscale("log"); ax.set_xlim(1, hi); plain_log(ax.xaxis, [t for t in (1, 10, 100, 1000, 10000, 100000) if t <= hi])


# ===================================================================== Fig. 14: which maps matter (blockwave, wavelet 1)
# top: each ROI's raw image; bottom: the change each map makes against no maps, grouped by ROI type so the empty ROI's
# larger effect reads directly (linear axes; the absolute values are in README Table 5), and the fine detail kept
VERS = ["raw", "none", "O", "R", "OR"]
MV = ["O", "R", "OR"]
MLAB = {"none": "No maps", "O": "Offset map (O)", "R": "Read-noise map (R)", "OR": "Both (OR)"}
VCOL = {"none": MUTED, "O": "#1baf7a", "R": "#eda100", "OR": C_T}
fig, axs = grid_fig([PW, PH], [0.75], bottom=1.4)
dy, dx = VOX[1], VOX[2]
for j, crop in enumerate(CROPS):
    im = MONT[crop]["raw__xy"].astype(np.float32); Yc, Xc = im.shape
    a = axs[0][j]; a.imshow(im, cmap="gray", vmin=np.percentile(im, 0.5), vmax=np.percentile(im, 99.8), extent=[0, Xc * dx, Yc * dy, 0])
    a.set_axis_off(); gtitle(fig, a, f"{crop.capitalize()} ROI, raw")
    xl, yl = a.get_xlim(), a.get_ylim(); x0 = xl[0] + 0.06 * (xl[1] - xl[0]); yb = yl[0] + 0.08 * (yl[1] - yl[0])
    a.plot([x0, x0 + 50], [yb, yb], color="white", lw=2, solid_capstyle="butt")
    a.text(x0, yb + 0.03 * (yl[1] - yl[0]), "50 µm", color="white", ha="left", va="bottom", fontsize=CFS); a.set_xlim(xl); a.set_ylim(yl)
    rows = {r["version"]: r for r in MAPS[crop]["rows"]}; f = facts.setdefault(f"maps_{crop}", {})
    f.update({v: dict(rms=round(rms(rows[v]["mse"]), 4), ratio=None if v == "raw" else round(rows[v]["ratio_wavelet1"], 1),
                      fine_detail=rows[v]["fine_detail"]) for v in VERS})
    f["raw_zstd19"] = round(lossless_raw(crop), 2)
R_ = {c: {r["version"]: r for r in MAPS[c]["rows"]} for c in CROPS}
gx = np.arange(len(CROPS)); bw = 0.3
signed = lambda y: "0" if round(y) == 0 else f"{round(y):d}".replace("-", "−")


def change_panel(a, val, ylim, step, ylabel, title_):
    for i, v in enumerate(MV):
        ch = [100 * (val(R_[c][v]) / val(R_[c]["none"]) - 1) for c in CROPS]
        xs = gx + (i - 1) * bw
        a.bar(xs, ch, width=bw * 0.92, color=VCOL[v], label=MLAB[v], zorder=2)
        for x, y in zip(xs, ch):
            if abs(y) >= 30:                                  # tall bars: the value inside, upright, so neighbours don't collide
                a.text(x, y - np.sign(y) * 0.02 * (ylim[1] - ylim[0]), signed(y), ha="center", va="top" if y > 0 else "bottom",
                       rotation=90, fontsize=CFS, color="white")
            else:
                a.text(x, y + (0.02 if y >= 0 else -0.02) * (ylim[1] - ylim[0]), signed(y), ha="center",
                       va="bottom" if y >= 0 else "top", fontsize=CFS, color=INK)
    a.axhline(0, color=INK, lw=1.0, zorder=3)
    a.set_ylim(*ylim); a.yaxis.set_major_locator(mt.MultipleLocator(step)); a.yaxis.set_minor_locator(mt.MultipleLocator(step / 5))
    a.yaxis.set_major_formatter(mt.FuncFormatter(lambda y, _: signed(y)))
    a.set_ylabel(ylabel); gtitle(fig, a, title_)


change_panel(axs[1][0], lambda r: rms(r["mse"]), (-60, 15), 20, "Error vs no maps (%)", "Error after denoising")
change_panel(axs[1][1], lambda r: r["ratio_wavelet1"], (-20, 140), 20, "Ratio vs no maps (%)",
             "Ratio, wavelet coder at bound 1")
a = axs[1][2]
for i, v in enumerate(["none"] + MV):
    xs = gx[:2] + (i - 1.5) * 0.2
    a.bar(xs, [R_[c][v]["fine_detail"] for c in CROPS[:2]], width=0.2 * 0.92, color=VCOL[v], zorder=2,
          label=MLAB[v] if v == "none" else None)
a.text(gx[2], 0.5, "no fine\nstructure\nto keep", ha="center", va="center", color=MUTED, fontsize=CFS)
a.set_ylim(0, 1.05); a.yaxis.set_major_locator(mt.MultipleLocator(0.2)); a.yaxis.set_minor_locator(mt.MultipleLocator(0.05))
a.set_ylabel("Fine detail kept (raw = 1)"); gtitle(fig, a, "Fine detail")
for a in axs[1]:
    a.set_xticks(gx); a.set_xticklabels([c.capitalize() for c in CROPS]); a.tick_params(axis="x", which="minor", bottom=False)
    a.set_xlim(-0.6, len(CROPS) - 0.4); a.set_xlabel("ROI type")
hs = [Rectangle((0, 0), 1, 1, color=VCOL[v]) for v in ["none"] + MV]
fig.legend(hs, [MLAB[v] for v in ["none"] + MV], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), fontsize=CFS,
           handlelength=1.2, columnspacing=1.6)
save(fig, "fig14_map_choice.png", keep_width=True)

# ===================================================== Fig. 15: ratio against held-out error (top), against encode speed (bottom)
fig, axs = grid_fig([PH, PH], [1.25], bottom=2.3)
for j, crop in enumerate(CROPS):
    rows = RES[crop]["rows"]; f = facts.setdefault(crop, {}); info = RES[crop]["info"]
    sel = lambda **kw: [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    raw_noise = rms(sel(data="raw", compressor="none")[0]["mse"]); den = rms(sel(data="denoised", compressor="none")[0]["mse"])
    top, bot = axs[0][j], axs[1][j]
    top.axhline(raw_noise, color=INK, lw=1.0, label="Raw data, lossless (error = its noise)")
    top.axhline(den, color=MUTED, ls=":", label="blockwave denoiser alone")
    bot.axhline(info["blockwave_mvox_s"], color=MUTED, ls=":")
    for data, ls, filled in (("raw", "--", False), ("denoised", "-", True)):
        for comp in ("wavelet", "sperr", "sz3", "zfp", "jpegls"):
            s = sorted(sel(data=data, compressor=comp), key=lambda r: r["bound"])
            kw = dict(ls=ls, color=COL[comp], marker=MARK[comp], ms=5, mfc=COL[comp] if filled else PAPER, mec=COL[comp],
                      zorder=4 if comp == "wavelet" else 3)
            top.plot([r["ratio_data"] for r in s], [rms(r["mse"]) for r in s], label=f"{NAME[comp]}, {'denoised' if filled else 'not denoised'}", **kw)
            bot.plot([r["ratio_data"] for r in s], [r["mvox_s"] for r in s], **kw)
            f[f"{data}_{comp}"] = {r["bound"]: (round(r["ratio_data"], 1), round(rms(r["mse"]), 3), round(r["mvox_s"], 1)) for r in s}
            if comp == "wavelet":
                grp = []                                  # bounds that code to the same point share one label ("1-4")
                for r in s:
                    if grp and abs(grp[-1][0]["ratio_data"] / r["ratio_data"] - 1) < 1e-3 and abs(rms(grp[-1][0]["mse"]) - rms(r["mse"])) < 1e-3:
                        grp[-1].append(r)
                    else:
                        grp.append([r])
                for k, g_ in enumerate(grp):              # bound labels, alternately above and below so close points stay legible
                    r = g_[0]; lab = f"{g_[0]['bound']:g}" if len(g_) == 1 else f"{g_[0]['bound']:g}–{g_[-1]['bound']:g}"
                    top.annotate(lab, (r["ratio_data"], rms(r["mse"])), xytext=(0, 6 if k % 2 == 0 else -6),
                                 textcoords="offset points", ha="center", va="bottom" if k % 2 == 0 else "top", fontsize=CFS, color=COL[comp])
    for comp in ("zstd", "lz4hc"):
        p = sorted(sel(data="denoised_dn", compressor=comp), key=lambda r: r["level"])
        kw = dict(color=COL[comp], marker=MARK[comp], ms=5, zorder=4)
        top.plot([r["ratio_data"] for r in p], [rms(r["mse"]) for r in p], label=f"{NAME[comp]}, denoised, whole DN", **kw)
        bot.plot([r["ratio_data"] for r in p], [r["mvox_s"] for r in p], **kw)
        p = sorted(sel(data="raw", compressor=comp), key=lambda r: r["level"])
        kw = dict(color=INK, mec=INK, mfc=PAPER, marker=MARK[comp], ms=5, zorder=5)
        top.plot([r["ratio_data"] for r in p], [raw_noise] * len(p), label=f"{NAME[comp]}, raw data", **kw)
        bot.plot([r["ratio_data"] for r in p], [r["mvox_s"] for r in p], **kw)
        f[f"raw_{comp}"] = [(round(r["ratio_data"], 2), round(r["mvox_s"], 1)) for r in p]
        f[f"denoised_dn_{comp}"] = [(round(r["ratio_data"], 2), round(r["mvox_s"], 1)) for r in sel(data="denoised_dn", compressor=comp)]
    f["raw_noise_rms"] = round(raw_noise, 3); f["denoiser_alone_rms"] = round(den, 3); f["denoiser_mvox_s"] = round(info["blockwave_mvox_s"], 1)
    for a in (top, bot):
        ratio_axis(a, crop); a.set_xlabel("Compression ratio")
    top.set_yscale("log"); top.set_ylim(0.05, 4); plain_log(top.yaxis, [0.05, 0.1, 0.2, 0.5, 1, 2])
    top.set_ylabel("RMS error vs true signal (σ)"); gtitle(fig, top, f"{crop.capitalize()} ROI: error")
    bot.set_yscale("log"); bot.set_ylim(0.1, 2e4); plain_log(bot.yaxis, [0.1, 1, 10, 100, 1000, 10000])
    bot.set_ylabel("Encode speed (Mvoxel/s)"); gtitle(fig, bot, f"{crop.capitalize()} ROI: speed")
h, l = axs[0][0].get_legend_handles_labels()
order = ([f"{NAME[c]}, denoised" for c in ("wavelet", "sperr", "sz3", "zfp", "jpegls")] +
         ["Zstd, denoised, whole DN", "LZ4HC, denoised, whole DN", "blockwave denoiser alone"] +
         [f"{NAME[c]}, not denoised" for c in ("wavelet", "sperr", "sz3", "zfp", "jpegls")] +
         ["Raw data, lossless (error = its noise)", "Zstd, raw data", "LZ4HC, raw data"])
idx = [l.index(n) for n in order]
short = lambda t: (t.replace("blockwave wavelet, denoised", "blockwave").replace("blockwave wavelet", "Wavelet").replace("not denoised", "raw").replace(", whole DN", " (DN)")
                   .replace("Raw data, lossless (error = its noise)", "Raw data (error = its noise)").replace("blockwave denoiser alone", "blockwave, denoised only"))
fig.legend([h[i] for i in idx], [short(l[i]) for i in idx], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), fontsize=CFS,
           handlelength=2.4, columnspacing=1.2)
save(fig, "fig15_ratio_error_speed.png", keep_width=True)

# ===================================================================================== Figs. 16-18: image montages
COLS = [("raw", "Raw", None), ("raw_wavelet1", "Raw\n+ wavelet 1", ("raw", "wavelet", 1)), ("bm4d", "BM4D\n(reference)", None),
        ("denoised", "blockwave\n(denoised\nonly)", None), ("denoised_wavelet1", "blockwave\n(wavelet 1)", ("denoised", "wavelet", 1)),
        ("denoised_sperr1", "Denoised\n+ SPERR 1", ("denoised", "sperr", 1)), ("denoised_sz31", "Denoised\n+ SZ3 1", ("denoised", "sz3", 1)),
        ("denoised_zfp4", "Denoised\n+ ZFP 4", ("denoised", "zfp", 4)), ("denoised_jpegls1", "Denoised\n+ JPEG-LS 1", ("denoised", "jpegls", 1)),
        ("denoised_dn", "Denoised\n+ Zstd 19", ("denoised_dn", "zstd", 19))]


for k_, crop in enumerate(CROPS):
    M = MONT[crop]; info = RES[crop]["info"]; rows = RES[crop]["rows"]
    cols = [c for c in COLS if f"{c[0]}__xy" in M.files]
    Z, Yc, Xc = info["shape"]; y0, x0, n = info["zoom"]; dz, dy, dx = VOX
    nc = len(cols); left, right, gap, cbw, cbg = 0.45, 0.85, 0.06, 0.1, 0.15
    Wp = PAGE_IN / SCALE; w = min((Wp - left - right - cbw - cbg - gap * (nc - 1)) / nc, 1.3)
    hxy = w * Yc / Xc; hz = w; hxz = w * (Z * dz) / (Xc * dx); top, bottom, hg = 0.95, 0.1, 0.08
    Hp = top + hxy + hz + hxz + 2 * hg + bottom
    fig = plt.figure(figsize=(Wp, Hp)); fig._free = True
    den, raw = M["denoised__xy"].astype(np.float32), M["raw__xy"].astype(np.float32)
    if crop in ("structured", "diffuse"):                # the denoised projection's range; the raw columns may clip
        lo, hi = np.percentile(den, 0.5), np.percentile(den, 99.8)
    else:                                              # empty: a fixed narrow window, so any residual texture shows
        lo, hi = 30.0, 50.0
    tv = mt.MaxNLocator(4).tick_values(lo, hi); step = tv[1] - tv[0]
    lo, hi = float(np.floor(lo / step) * step), float(np.ceil(hi / step) * step)
    ys = [Hp - top - hxy, Hp - top - hxy - hg - hz, Hp - top - hxy - hg - hz - hg - hxz]; hs = [hxy, hz, hxz]
    for j, (key, ttl, rk) in enumerate(cols):
        xa = left + j * (w + gap)
        ims = [(M[f"{key}__xy"], [0, Xc * dx, Yc * dy, 0]), (M[f"{key}__zoom"], [x0 * dx, (x0 + n) * dx, (y0 + n) * dy, y0 * dy]),
               (M[f"{key}__xz"], [0, Xc * dx, Z * dz, 0])]
        axs_ = []
        for i, (im, ext) in enumerate(ims):
            a = fig.add_axes([xa / Wp, ys[i] / Hp, w / Wp, hs[i] / Hp])
            hnd = a.imshow(im.astype(np.float32), cmap="gray", vmin=lo, vmax=hi, extent=ext, aspect="auto"); a.set_axis_off(); axs_.append(a)
        axs_[0].add_patch(Rectangle((x0 * dx, y0 * dy), n * dx, n * dy, fill=False, ec=COL["sz3"], lw=1))
        t = ttl
        if rk:
            data, comp, b = rk
            r = [r for r in rows if r["data"] == data and r["compressor"] == comp and (r.get("bound") == b or r.get("level") == b)][0]
            t += f"\n{r['ratio_data']:,.0f}×"
        fig.text((xa + w / 2) / Wp, (Hp - top + 0.08) / Hp, t, ha="center", va="bottom", fontsize=FS, color=INK)
        if j == 0:
            scalebar(axs_[0], 50, "50 µm", "white"); scalebar(axs_[1], 10, "10 µm", "white"); scalebar(axs_[2], 50, "", "white")
    mip = str(M["views_kind"]) == "mip"
    for i, s in enumerate(["xy, max", "zoom", "xz, max"] if mip else ["xy plane", "zoom", "xz plane"]):
        fig.text((left - 0.1) / Wp, (ys[i] + hs[i] / 2) / Hp, s, rotation=90, ha="right", va="center", fontsize=FS, color=INK)
    xa = left + nc * (w + gap) - gap + cbg
    cax = fig.add_axes([xa / Wp, ys[2] / Hp, cbw / Wp, (ys[0] + hxy - ys[2]) / Hp])
    cb = fig.colorbar(hnd, cax=cax); cb.set_label("Intensity (DN)"); cb.outline.set_linewidth(1); cb.outline.set_edgecolor(INK)
    cb.ax.yaxis.set_major_locator(mt.FixedLocator(np.round(np.arange(lo, hi + step / 2, step), 6)))
    cb.ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%g")); cb.ax.yaxis.set_minor_locator(mt.AutoMinorLocator(5))
    facts.setdefault(crop, {})["montage_grey_DN"] = [lo, hi]
    save(fig, f"fig{16 + k_}_montage_{crop}.png", keep_width=True)


# ============================================================ Figs. 3-13: the worked example (data/trace.json, data/trace.npz)
TR = json.load(open(os.path.join(DATA, "trace.json"))); TN = np.load(os.path.join(DATA, "trace.npz"))
from matplotlib.colors import LinearSegmentedColormap
DIV = LinearSegmentedColormap.from_list("div", [C_T, "#30363d" if THEME == "dark" else "#e8e7e3", "#eb6834"])
HL = COL["sz3"]                                          # highlight: the traced voxel, patch and blocks
vz_, vy_, vx_ = (int(v) for v in TN["voxel"]); PATCH = (vy_ - 2, vx_ - 2)
WP = PAGE_IN / SCALE                                     # page width in unscaled inches


def free_fig(W, H):
    fig = plt.figure(figsize=(W, H)); fig._wh = (W, H); return fig


def place(fig, x, y, w, h):
    """axes at x, y (inches from the top left), w x h inches"""
    W, H = fig._wh; return fig.add_axes([x / W, (H - y - h) / H, w / W, h / H])


def cells(ax, a, fmt, vmin, vmax, cmap="gray", box=None, fs=CFS):
    """a small array as coloured cells with its values written in; box: (row, col) outlined"""
    cm = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    h = ax.imshow(a, cmap=cm, vmin=vmin, vmax=vmax)
    for (i, j), v in np.ndenumerate(a):
        r, g, b, _ = cm(np.clip((v - vmin) / (vmax - vmin), 0, 1)); lum = 0.299 * r + 0.587 * g + 0.114 * b
        ax.text(j, i, fmt.format(v).replace("-", "−"), ha="center", va="center", fontsize=fs, color="black" if lum > 0.55 else "white")
    if box is not None:
        ax.add_patch(Rectangle((box[1] - 0.5, box[0] - 0.5), 1, 1, fill=False, ec=HL, lw=2.5))
    ax.set_axis_off(); return h


def cbar(fig, ax, h, label, ticks=None, fmt="%g"):
    b = ax.get_position(); W, H = fig._wh
    cax = fig.add_axes([b.x1 + 0.12 / W, b.y0, 0.12 / W, b.height]); cax._free = True
    cb = fig.colorbar(h, cax=cax); cb.set_label(label); cb.outline.set_linewidth(1); cb.outline.set_edgecolor(INK)
    if ticks is not None:
        cb.ax.yaxis.set_major_locator(mt.FixedLocator(ticks))
    cb.ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: (fmt % v).replace("-", "−"))); cb.ax.yaxis.set_minor_locator(mt.AutoMinorLocator(2))
    return cb


def box(ax, y, x, n, color=HL, lw=2, ls="-"):
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), n, n, fill=False, ec=color, lw=lw, ls=ls))


f_ = facts.setdefault("trace", {})
# ---------------------------------------------------------------------------------------- Fig. 3: the example chunk
s = 2.75; g = 1.15; W = WP; H = 0.6 + s + 0.3
fig = free_fig(W, H); x = 0.25
roi = TN["roi_mip"]; cz, cy, cx = TR["chunk"]["origin"]
a = place(fig, x, 0.6, s, s); a.imshow(roi, cmap="gray", vmin=np.percentile(roi, 0.5), vmax=np.percentile(roi, 99.8)); a.set_axis_off()
box(a, cy, cx, 64, lw=1.5); gtitle(fig, a, "ROI, max projection"); scalebar(a, 50 / VOX[1], "50 µm", "white")
x += s + 0.35
pl = TN["chunk_raw_plane"]; a = place(fig, x, 0.6, s, s)
h = a.imshow(pl, cmap="gray", vmin=30, vmax=np.ceil(np.percentile(pl, 99.8) / 10) * 10); a.set_axis_off(); box(a, PATCH[0], PATCH[1], 5, lw=1.5)
gtitle(fig, a, f"Chunk, z plane {vz_} (DN)"); scalebar(a, 10 / VOX[1], "10 µm", "white"); cbar(fig, a, h, "Raw value (DN)")
x += s + g
cells(a := place(fig, x, 0.6, s, s), TN["patch_raw"], "{:.0f}", 30, float(TN["patch_raw"].max()), box=(2, 2)); gtitle(fig, a, "Patch, raw value (DN)")
x += s + 0.35
cells(a := place(fig, x, 0.6, s, s), TN["patch_T"], "{:.1f}", 2.0, float(TN["patch_T"].max()), box=(2, 2)); gtitle(fig, a, "Patch, T (σ)")
save(fig, "fig03_example_chunk.png", keep_width=True)

# ---------------------------------------------------------------------------------------- Fig. 4: the noisy-pixel step
NZ = TR["noisy"]["noisiest"]; ny, nx = NZ["yx"]; zs = (slice(ny - 4, ny + 5), slice(nx - 4, nx + 5))
fig = free_fig(W, H); x = 0.25
a = place(fig, x, 0.6, s, s); h = a.imshow(TN["plane_rn"], cmap="gray", vmin=2, vmax=8); a.set_axis_off()
box(a, ny - 4, nx - 4, 9, lw=1.5); gtitle(fig, a, "Read-noise map"); cbar(fig, a, h, "Read noise (e$^-$)", ticks=[2, 4, 6, 8])
x += s + g
a = place(fig, x, 0.6, s, s); h = a.imshow(TN["plane_w"], cmap="gray", vmin=0, vmax=1); a.set_axis_off()
box(a, ny - 4, nx - 4, 9, lw=1.5); gtitle(fig, a, "Weight w"); cbar(fig, a, h, "w", ticks=[0, 0.5, 1])
x += s + g
lo_, hi_ = 0.0, 16.0
cells(a := place(fig, x, 0.6, s, s), TN["chunk_T_plane"][zs], "{:.0f}", lo_, hi_, box=(4, 4)); gtitle(fig, a, "Before (σ)")
x += s + 0.35
cells(a := place(fig, x, 0.6, s, s), TN["plane_t1"][zs], "{:.0f}", lo_, hi_, box=(4, 4)); gtitle(fig, a, "After (σ)")
save(fig, "fig04_noisy_pixels.png", keep_width=True)

# ---------------------------------------------------------------------------------------- Fig. 5: block matching
win = TN["window"]; mo = TN["match_offsets"]; R_ = 3
fig = free_fig(W, H); x = 0.25; vlo, vhi = float(np.percentile(win, 1)), float(np.percentile(win, 99))
for k, dz in enumerate((-1, 0, 1)):
    a = place(fig, x, 0.6, s, s); a.imshow(win[k], cmap="gray", vmin=vlo, vmax=vhi); a.set_axis_off()
    for i, (oz, oy, ox) in enumerate(mo):
        if oz == dz:
            box(a, R_ + oy, R_ + ox, 4, color=INK if i == 0 else HL, lw=3 if i == 0 else 2, ls="-" if i == 0 else "--")
            a.text(R_ + ox - 0.4, R_ + oy - 0.4, str(i + 1), color=INK if i == 0 else HL, fontsize=CFS, ha="left", va="top", fontweight="bold",
                   bbox=dict(boxstyle="square,pad=0.1", fc=PAPER, ec="none"))
    gtitle(fig, a, f"Search window, Δz = {dz:+d}".replace("+0", "0").replace("-", "−"))
    x += s + 0.35
a = place(fig, x + 0.75, 0.6, W - x - 1.0, s)
sd = np.sort(TN["search_ssd"][:, 3]); n8 = len(mo)
a.plot(np.arange(1, n8 + 1), sd[:n8], ls="none", marker="o", ms=6, color=HL, label="The group (8)")
a.plot(np.arange(n8 + 1, len(sd) + 1), sd[n8:], ls="none", marker="o", ms=4, mfc=PAPER, mec=MUTED, label="Not chosen")
a.axhline(128, color=MUTED, ls="--"); a.text(len(sd), 128 * 0.85, "two blocks of pure noise", color=MUTED, ha="right", va="top", fontsize=CFS)
a.set_yscale("symlog", linthresh=100, linscale=0.3); a.set_ylim(0, 2e4); a.set_xlim(0, len(sd) + 3)
a.yaxis.set_major_locator(mt.FixedLocator([0, 100, 1000, 10000])); a.yaxis.set_major_formatter(mt.FixedFormatter(["0", "100", "1000", "$10^4$"]))
a.yaxis.set_minor_locator(mt.FixedLocator([v * 10 ** e for e in (2, 3) for v in range(2, 10)]))
a.set_xlabel("Candidate, by distance"); a.set_ylabel("Distance (σ²)"); a.legend(loc="upper left", fontsize=CFS)
gtitle(fig, a, f"All {len(sd)} candidates")
save(fig, "fig05_block_matching.png", keep_width=True)

# ---------------------------------------------------------------------------------------- Fig. 6: the two filtering passes
c1 = np.abs(TN["coef1"]).ravel(); k1 = TN["keep1"].ravel(); thr = TR["pass1"]["threshold"]
fig, axs = row_fig([PW, PW, PW], PH, gap=1.0, left=1.0, bottom=0.85, top=0.6)
a = axs[0]; o = np.argsort(-c1); rk = np.arange(1, c1.size + 1)
a.plot(rk[k1[o]], c1[o][k1[o]], ls="none", marker="o", ms=4, color=C_T, label=f"Kept ({int(k1.sum())})")
a.plot(rk[~k1[o]], c1[o][~k1[o]], ls="none", marker="o", ms=3, mfc=PAPER, mec=MUTED, label=f"Set to zero ({int((~k1).sum())})")
a.axhline(thr, color=INK, ls="--"); a.text(c1.size, thr * 1.15, f"λσ = {thr:g}", color=INK, ha="right", va="bottom", fontsize=CFS)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.8, 700); a.set_ylim(1e-3, 1e3); log_axis(a.xaxis); log_axis(a.yaxis)
a.set_xlabel("Coefficient, by magnitude"); a.set_ylabel("|Coefficient| (σ)"); a.legend(loc="lower left", fontsize=CFS)
title(fig, a, "Pass 1: hard threshold")
a = axs[1]; p2c = np.abs(TN["pilot2"]).ravel(); w2 = TN["wien2"].ravel(); xx = np.logspace(-3, 3, 200); sg = TR["pass1"]["threshold"] / 3.2
a.plot(xx, xx ** 2 / (xx ** 2 + sg ** 2), color=INK, label="p² / (p² + σ²)", zorder=1)
a.plot(p2c, w2, ls="none", marker="o", ms=4, mfc=PAPER, mec=C_T, label="The group's 512", zorder=2)
a.set_xscale("log"); a.set_xlim(1e-3, 1e3); log_axis(a.xaxis); a.set_ylim(0, 1.05)
a.yaxis.set_major_locator(mt.MultipleLocator(0.25))
a.set_xlabel("|Pass-1 coefficient p| (σ)"); a.set_ylabel("Wiener gain"); a.legend(loc="upper left", fontsize=CFS)
title(fig, a, "Pass 2: Wiener filter")
a = axs[2]; g2 = np.abs(TN["coef2"]).ravel(); fl_ = 1e-3
a.plot([1e-3, 1e3], [1e-3, 1e3], color=MUTED, ls=":", zorder=1)
a.plot(c1, np.where(k1, c1, fl_), ls="none", marker="o", ms=4, mfc=PAPER, mec=MUTED, label="Pass 1 (zeros at the bottom)", zorder=2)
a.plot(g2, np.maximum(g2 * w2, fl_), ls="none", marker="o", ms=3, color=C_T, label="Pass 2", zorder=3)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-3, 1e3); a.set_ylim(5e-4, 1e3); log_axis(a.xaxis); log_axis(a.yaxis)
a.set_xlabel("|Noisy coefficient| (σ)"); a.set_ylabel("|Filtered coefficient| (σ)"); a.legend(loc="upper left", fontsize=CFS)
title(fig, a, "Coefficients kept")
save(fig, "fig06_filter_passes.png")

# ---------------------------------------------------------------------------------------- Fig. 7: the group and aggregation
zb = TR["group_voxel"]["in_block"][0]; bs = 0.62; bg = 0.08; rows = [("group_noisy", "Noisy"), ("group_p1", "Pass 1"), ("group_p2", "Pass 2")]
gw = 8 * bs * 4 / 4 + 7 * bg; left = 1.15; Hh = 0.6 + 3 * bs + 2 * 0.15 + 0.3
pw = 3.4; H7 = 0.6 + max(3 * bs + 2 * 0.15, 0.75 * pw) + 0.95
fig = free_fig(W, H7); allv = np.concatenate([TN[k][:, zb].ravel() for k, _ in rows]); vlo, vhi = float(allv.min()), float(allv.max())
for r, (k, lab) in enumerate(rows):
    y = 0.6 + r * (bs + 0.15)
    for i in range(8):
        a = place(fig, left + i * (bs + bg), y, bs, bs); a.imshow(TN[k][i, zb], cmap="gray", vmin=vlo, vmax=vhi); a.set_axis_off()
        if i == 0:
            a.add_patch(Rectangle((-0.5, -0.5), 4, 4, fill=False, ec=INK, lw=2))
            vyb, vxb = TR["group_voxel"]["in_block"][1:]; a.add_patch(Rectangle((vxb - 0.5, vyb - 0.5), 1, 1, fill=False, ec=HL, lw=2))
        if r == 2:
            a.text(1.5, 4.0, str(i + 1), ha="center", va="top", fontsize=CFS, color=INK)
    fig.text((left - 0.15) / W, 1 - (y + bs / 2) / H7, lab, ha="right", va="center", fontsize=CFS, color=INK)
fig.text((left + gw / 2) / W, 1 - 0.18 / H7, f"The group: plane {zb + 1} of each 4³ block", ha="center", va="top", fontsize=FS, color=INK)
fig._titled = [(fig.axes[0], fig.texts[-1])]
a = place(fig, left + gw + 1.5, 0.6, pw, 0.75 * pw); av, aw = TN["agg_vals"], TN["agg_w"]
a.plot(aw * 1000, av, ls="none", marker="o", ms=6, mfc=PAPER, mec=C_T, label="One block's estimate")
a.axhline(TR["aggregate"]["pass2_numpy"], color=C_T, label=f"Weighted mean: {TR['aggregate']['pass2_numpy']:.2f}σ")
a.axhline(TR["group_voxel"]["noisy"], color=MUTED, ls="--", label=f"Noisy value: {TR['group_voxel']['noisy']:.2f}σ")
a.set_xlabel("Weight (× 10$^{-3}$)"); a.set_ylabel("Value at the traced voxel (σ)"); a.legend(loc="lower right", fontsize=CFS)
a.set_ylim(min(av.min(), TR["group_voxel"]["noisy"]) - 1.5, max(av.max(), TR["group_voxel"]["noisy"]) + 0.5)
gtitle(fig, a, f"Aggregation: {len(av)} blocks"); a._free = True
fig._titled = [(fig.axes[0], [t for t in fig.texts if t.get_text().startswith("The group")][0])] + fig._titled[-1:]
save(fig, "fig07_group_aggregation.png", keep_width=True)

# ---------------------------------------------------------------------------------------- Fig. 8: the wavelet transform
LEVN = TR["wavelet"]["levels"]
fig = free_fig(W, H); x = 0.25
cz0 = TN["coef_z0"]; a = place(fig, x, 0.6, s, s)
h = a.imshow(np.log10(np.abs(cz0) + 1e-3), cmap="gray", vmin=-2, vmax=2.5); a.set_axis_off()
for l in range(LEVN):
    m = 64 >> (l + 1); a.plot([m - 0.5, m - 0.5], [-0.5, 2 * m - 0.5], color=HL, lw=1); a.plot([-0.5, 2 * m - 0.5], [m - 0.5, m - 0.5], color=HL, lw=1)
gtitle(fig, a, "Coefficients, plane z = 0"); cbar(fig, a, h, "log$_{10}$ |coefficient| (σ)", ticks=[-2, -1, 0, 1, 2])
x += s + g
kz0 = TN["k_z0"]; a = place(fig, x, 0.6, s, s); h = a.imshow(np.clip(kz0, -3, 3), cmap=DIV, vmin=-3, vmax=3); a.set_axis_off()
for l in range(LEVN):
    m = 64 >> (l + 1); a.plot([m - 0.5, m - 0.5], [-0.5, 2 * m - 0.5], color=MUTED, lw=1); a.plot([-0.5, 2 * m - 0.5], [m - 0.5, m - 0.5], color=MUTED, lw=1)
gtitle(fig, a, "Quantized, k"); cbar(fig, a, h, "k (clipped to ±3)", ticks=[-3, -2, -1, 0, 1, 2, 3], fmt="%d")
x += s + g + 0.75
a = place(fig, x, 0.6, s / 0.75, s); a._free = True
bands = TR["wavelet"]["bands"]; levs = list(range(1, LEVN + 1)) + [LEVN + 1]
tot = [sum(b["n"] for b in bands if b["level"] == L) for L in levs]; nz = [sum(b["nonzero"] for b in bands if b["level"] == L) for L in levs]
xs = np.arange(len(levs))
a.bar(xs - 0.2, tot, width=0.38, color=LIGHT, label="Coefficients"); a.bar(xs + 0.2, nz, width=0.38, color=C_T, label="Nonzero k")
a.set_yscale("log"); a.set_ylim(1, 3e5); log_axis(a.yaxis); a.set_xticks(xs); a.set_xticklabels([f"{L}" for L in levs[:-1]] + ["A"])
a.tick_params(axis="x", which="minor", bottom=False); a.set_xlabel("Level (1 = finest; A = approximation)"); a.set_ylabel("Count")
a.legend(loc="upper right", fontsize=CFS); gtitle(fig, a, "Nonzero after quantization")
save(fig, "fig08_wavelet.png", keep_width=True)

# ---------------------------------------------------------------------------------------- Fig. 9: quantization and outliers
fig = free_fig(W, H); x = 0.25
for k, (key, ttl) in enumerate((("err_pre_plane", "Before correction"), ("err_plane", "Stored"))):
    a = place(fig, x, 0.6, s, s); h = a.imshow(TN[key], cmap=DIV, vmin=-2, vmax=2); a.set_axis_off(); gtitle(fig, a, ttl + " (σ)")
    if k == 0:
        oy, ox = np.nonzero(TN["outlier_mask_plane"]); a.plot(ox, oy, ls="none", marker="o", ms=10, mfc="none", mec=INK, mew=1.5)
    x += s + (0.35 if k == 0 else g)
cbar(fig, a, h, "Decoded − denoised (σ)", ticks=[-2, -1, 0, 1, 2])
a = place(fig, x + 0.75, 0.6, s / 0.75, s); a._free = True
bins = np.linspace(-2.25, 2.25, 91)
a.hist(TN["err_pre_all"], bins=bins, histtype="step", color=MUTED, lw=1.5, label="Before correction")
a.hist(TN["err_all"], bins=bins, histtype="step", color=C_T, lw=1.5, label="Stored")
for v in (-1, 1): a.axvline(v, color=INK, ls="--")
a.set_yscale("log"); a.set_ylim(0.8, 3e7); log_axis(a.yaxis); a.set_xlim(-2.25, 2.25); a.xaxis.set_major_locator(mt.MultipleLocator(1))
a.set_xlabel("Decoded − denoised (σ)"); a.set_ylabel("Voxels")
lg = a.legend(loc="upper left", fontsize=CFS, frameon=True, framealpha=1, facecolor=PAPER, edgecolor="none"); lg.set_zorder(5)
gtitle(fig, a, "All 262,144 voxels")
save(fig, "fig09_outliers.png", keep_width=True)

# ---------------------------------------------------------------------------------------- Fig. 10: range coding
rc = TR["rc"]; nst = rc["streams"]
fig, axs = row_fig([PW * 1.6, PW * 1.1], PH, gap=2.2, left=1.0, bottom=0.85, top=0.6)
a = axs[0]; xs = np.arange(nst); GC = [C_T] + ["#7b4fc9"] * 7 + ["#1baf7a"] * (nst - 8)
a.bar(xs, rc["stream_bytes"], width=0.8, color=GC)
a.plot(xs, np.array(rc["stream_bits_model"]) / 8, ls="none", marker="_", ms=10, mew=2, color=INK)
a.set_xticks([0, 1, 7, 8, 14, 21]); a.set_xlim(-0.8, nst - 0.2); a.tick_params(axis="x", which="minor", bottom=False)
a.set_ylim(0, 3600); a.yaxis.set_major_locator(mt.MultipleLocator(1000)); a.set_xlabel("Stream"); a.set_ylabel("Bytes")
a.legend([Rectangle((0, 0), 1, 1, color=C_T), Rectangle((0, 0), 1, 1, color="#7b4fc9"), Rectangle((0, 0), 1, 1, color="#1baf7a"),
          Line2D([], [], ls="none", marker="_", ms=10, mew=2, color=INK)],
         ["Stream 0", "Level 2", "Level 1", "Information content"], loc="upper right", ncol=2, fontsize=CFS, handlelength=1.0, columnspacing=1.0)
title(fig, a, "The 22 streams of the chunk")
a = axs[1]; kd = rc["bits_by_kind"]; order = [("sig", "Significance"), ("mag", "Magnitude"), ("sign", "Sign"), ("esc", "Escape"),
                                             ("blk", "Zero-block flags"), ("approx", "Approximation")]
vals = [kd.get(k, 0) / 8 for k, _ in order]; ys = np.arange(len(order))[::-1]
a.barh(ys, vals, color=C_T, height=0.7)
for y_, v in zip(ys, vals): a.text(v + 60, y_, f"{v:,.0f}", va="center", ha="left", fontsize=CFS, color=INK)
a.set_yticks(ys); a.set_yticklabels([n for _, n in order]); a.tick_params(axis="y", which="minor", left=False)
a.set_xlim(0, 3600); a.set_xlabel("Bytes"); title(fig, a, "By kind of decision")
save(fig, "fig10_range_coding.png")

# ---------------------------------------------------------------------------------------- Fig. 11: the chunk's bytes
ct = TR["container"]; fig = free_fig(W, 0.6 + 2.4 + 0.9 + 1.0 + 1.75)
a = place(fig, 4.6, 0.6, W - 5.0, 2.4); a._free = True
bars = [("Raw chunk", TR["chunk"]["raw_bytes"], LIGHT), ("Raw data, wavelet coder, bound 1", ct["raw_T_bytes"], MUTED),
        ("Denoised, wavelet coder, bound 1", ct["total"], C_T)]
for i, (lab, v, col) in enumerate(bars):
    a.barh(-i, v, color=col, height=0.6); a.text(v + 6000, -i, f"{v:,} bytes" + ("" if i == 0 else f"  ({TR['chunk']['raw_bytes'] / v:.1f}×)"),
                                                 va="center", ha="left", fontsize=CFS, color=INK)
a.set_yticks([-i for i in range(3)]); a.set_yticklabels([b[0] for b in bars]); a.tick_params(axis="y", which="minor", left=False)
a.set_xlim(0, 650000); a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
a.set_xlabel("Bytes, to scale"); a.spines["left"].set_visible(False); gtitle(fig, a, "The chunk, raw and compressed")
a = place(fig, 4.6, 0.6 + 2.4 + 0.9 + 0.2, W - 5.0, 0.8); a._free = True
st = ct["streams"]; sb = rc["stream_bytes"]; parts = [("Header", ct["header"], INK), ("Stream 0", sb[0], C_T), ("Level-2 streams", sum(sb[1:8]), "#7b4fc9"),
                                                         ("Level-1 streams", sum(sb[8:]), "#1baf7a"), ("Outliers", ct["outliers"], HL)]
x0 = 0
for lab, v, col in parts:
    a.barh(0, v, left=x0, color=col, height=0.6, edgecolor=PAPER, lw=1.5); x0 += v
a.set_xlim(0, ct["total"]); a.set_yticks([]); a.spines["left"].set_visible(False)
a.xaxis.set_major_locator(mt.MultipleLocator(1000)); a.set_xlabel("Bytes")
a.legend([Rectangle((0, 0), 1, 1, color=c_) for _, _, c_ in parts], [f"{l}: {v:,}" for l, v, _ in parts], loc="upper center",
         bbox_to_anchor=(0.5, -1.05), ncol=3, fontsize=CFS, handlelength=1.0, columnspacing=1.2)
gtitle(fig, a, f"The {ct['total']:,} compressed bytes")
save(fig, "fig11_chunk_bytes.png", keep_width=True)

# ---------------------------------------------------------------------------------------- Fig. 12: decoding
fig = free_fig(W, H); x = 0.25; pd = TN["patch_den"]; lo_, hi_ = 2.0, float(max(pd.max(), TN["patch_recon"].max()))
cells(a := place(fig, x, 0.6, s, s), pd, "{:.1f}", lo_, hi_, box=(2, 2)); gtitle(fig, a, "Denoised (σ)"); x += s + 0.35
cells(a := place(fig, x, 0.6, s, s), TN["patch_recon"], "{:.1f}", lo_, hi_, box=(2, 2)); gtitle(fig, a, "Decoded (σ)"); x += s + 0.35
h = cells(a := place(fig, x, 0.6, s, s), TN["patch_err"], "{:.2f}", -1, 1, cmap=DIV, box=(2, 2)); gtitle(fig, a, "Decoded − denoised (σ)")
x += s + 0.35
cells(a := place(fig, x, 0.6, s, s), TN["patch_dn_rec"], "{:.0f}", 30, float(TN["patch_dn_rec"].max()), box=(2, 2)); gtitle(fig, a, "Decoded (DN)")
save(fig, "fig12_decoding.png", keep_width=True)

# ---------------------------------------------------------------------------------------- Fig. 13: the bound
s2 = 2.9; fig = free_fig(W, 0.6 + 2 * s2 + 0.75 + 0.3); x0 = (W - 3 * s2 - 2 * 0.35 - 1.2) / 2
pl = TN["plane_den"]; vlo, vhi = float(np.percentile(pl, 0.5)), float(np.percentile(pl, 99.8))
for k, b in enumerate((1, 2, 4)):
    sw = [r for r in TR["sweep"] if r["bound"] == b][0]
    a = place(fig, x0 + k * (s2 + 0.35), 0.6, s2, s2); h1 = a.imshow(TN[f"sweep_plane_{b}"], cmap="gray", vmin=vlo, vmax=vhi); a.set_axis_off()
    gtitle(fig, a, f"Bound {b}: {sw['ratio']:.0f}×")
    a = place(fig, x0 + k * (s2 + 0.35), 0.6 + s2 + 0.75, s2, s2); h2 = a.imshow(TN[f"sweep_err_{b}"], cmap=DIV, vmin=-4, vmax=4); a.set_axis_off()
    gtitle(fig, a, f"Error, at most {sw['max_err']:.2f}σ")
    if k == 2:
        cbar(fig, fig.axes[-2], h1, "T (σ)"); cbar(fig, fig.axes[-2], h2, "Decoded − denoised (σ)", ticks=[-4, -2, 0, 2, 4])
save(fig, "fig13_bound.png", keep_width=True)
f_.update(dict(voxel=TR["voxel"], container=TR["container"]))

# ======================= Fig. 19: PSNR and SSIM of each coder against the uncompressed denoised volume; PSNR against encode speed
FID = {c: json.load(open(os.path.join(DATA, f"fidelity_{c}.json"))) for c in CROPS[:2]}   # the empty ROI: see the README
_pw = PW; PW = (PAGE_IN / SCALE - 1.0 - 1.4 - 0.25) / 2            # two wider columns fill the page
fig, axs = grid_fig([0.62 * PW] * 3, [1.25, 1.25], ncol=2, gap=1.4, bottom=2.1); PW = _pw
for j, crop in enumerate(CROPS[:2]):
    rows = FID[crop]["rows"]; top, bot, spd = axs[0][j], axs[1][j], axs[2][j]; ref = rows[0]
    MV = {(r["compressor"], r["bound"]): r["mvox_s"] for r in RES[crop]["rows"] if r.get("data") == "denoised" and r.get("mvox_s")}
    spd.axhline(ref["psnr_db"], color=INK, lw=1.0)
    spd.axvline(RES[crop]["info"]["blockwave_mvox_s"], color=MUTED, ls=":", label="blockwave, denoised only (GPU)")
    top.axhline(ref["psnr_db"], color=INK, lw=1.0, label="Raw data (the noise the denoiser removed)")
    bot.axhline(ref["ssim"], color=INK, lw=1.0)
    for comp in ("wavelet", "sperr", "sz3", "zfp", "jpegls"):
        s = sorted([r for r in rows if r["compressor"] == comp], key=lambda r: r["bound"])
        kw = dict(color=COL[comp], marker=MARK[comp], ms=5, zorder=4 if comp == "wavelet" else 3)
        top.plot([r["ratio"] for r in s], [r["psnr_db"] for r in s], label=NAME[comp], **kw)
        bot.plot([r["ratio"] for r in s], [r["ssim"] for r in s], **kw)
        t_ = [r for r in s if (comp, r["bound"]) in MV]                   # encode speed was timed at bounds >= 1 (run_crops.py)
        spd.plot([MV[(comp, r["bound"])] for r in t_], [r["psnr_db"] for r in t_], **kw)
        if comp == "wavelet":
            for k, r in enumerate(t_):
                spd.annotate(f"{r['bound']:g}", (MV[(comp, r["bound"])], r["psnr_db"]), xytext=(8, 0), textcoords="offset points",
                             ha="left", va="center", fontsize=CFS, color=COL[comp])
        if comp == "wavelet":
            for k, r in enumerate(s):
                top.annotate(f"{r['bound']:g}", (r["ratio"], r["psnr_db"]), xytext=(0, 6), textcoords="offset points",
                             ha="center", va="bottom", fontsize=CFS, color=COL[comp])
    facts.setdefault(crop, {})["fidelity"] = {f"{r['compressor']}_{r['bound']}": (round(r["ratio"], 1), round(r["psnr_db"], 2),
                                                                                round(r["ssim"], 5)) for r in rows}
    for a in (top, bot):
        ratio_axis(a, crop); a.set_xlabel("Compression ratio")
    top.set_ylim(35, 80); top.set_ylabel("PSNR vs denoised (dB)"); gtitle(fig, top, f"{crop.capitalize()} ROI: PSNR")
    lo = {"structured": 0.94, "diffuse": 0.88}[crop]; bot.set_ylim(lo, 1.0)
    bot.yaxis.set_major_locator(mt.MultipleLocator(0.02)); bot.yaxis.set_minor_locator(mt.MultipleLocator(0.01))
    bot.yaxis.set_major_formatter(mt.FormatStrFormatter("%.2f")); bot.set_ylabel("SSIM vs denoised"); gtitle(fig, bot, f"{crop.capitalize()} ROI: SSIM")
    spd.set_xscale("log"); spd.set_xlim(1, 1e4); plain_log(spd.xaxis, [1, 10, 100, 1000, 10000]); spd.set_xlabel("Encode speed (Mvoxel/s)")
    spd.set_ylim(35, 80); spd.set_ylabel("PSNR vs denoised (dB)"); gtitle(fig, spd, f"{crop.capitalize()} ROI: PSNR and speed")
h, l = axs[0][0].get_legend_handles_labels(); h, l = h[1:] + h[:1], l[1:] + l[:1]
h2, l2 = axs[2][0].get_legend_handles_labels(); h, l = h + h2, l + l2
fig.legend(h, [t.replace("blockwave wavelet", "blockwave") for t in l], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01),
           fontsize=CFS, handlelength=2.4, columnspacing=1.2)
save(fig, "fig19_psnr_ssim.png", keep_width=True)

json.dump(facts, open(os.path.join(DATA, "facts.json"), "w"), indent=1)
print(json.dumps({k: facts[k] for k in ("camera", "ptc")}, indent=1))
