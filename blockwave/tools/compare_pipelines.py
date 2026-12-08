#!/usr/bin/env python3
"""Compare three denoisers followed by three compressors on a stack that fits in memory, or a crop of a larger one: nine combinations, each
saved as the image it decodes to. compare_large.py chooses the crops for a whole stack and estimates its overall ratio from them.

    python tools/compare_pipelines.py input.tif output.tif --gain 0.77 --offset 34 --read-noise 3.48 \\
        --puredenoise-jar PureDenoise_.jar --imagej-jar ij-1.54p.jar

    denoisers    bm4d         variance-stabilising transform, then BM4D, then the exact unbiased inverse
                 n2v          Noise2Void (CAREamics), trained on the stack itself, on the transformed stack
                 puredenoise  PURE-LET wavelet denoising (EPFL), which models Poisson + Gaussian noise itself, on the counts
    compressors  sperr, sz3, zfp, each at --error-bound, in units of the noise

Writes output_bm4d_sperr.tif and so on, and output_results.csv. Each TIFF is the image as it looks after compression: an ordinary
full-size stack, so its file size says nothing about compression. The ratio a compressed file would reach is in the table instead,
measured from a real temporary HDF5 file.

A high ratio alone can mean an oversmoothed image, so each combination is also scored without a ground truth: noise matching the
camera splits a crop into two halves with independent noise, the combination sees one, and its error is measured on the other.
That reruns every denoiser, so it about doubles the time; --no-score skips it. Lower error is better; 1.0 is the noise variance.
Fine detail is the signal kept in the band from a quarter to half of the highest spatial frequency, where 1 is all of it.

Camera inputs, from flags or from --calibration (tools/calibrate_camera.py's output), where a flag wins:

    --gain        electrons per DN, one number. A calibration's gain map is reduced to its median.
    --offset      DN, one number or a (rows, cols) map (.npy/.tif). A map also removes the sensor's fixed pattern, and the
                  outputs stay corrected: every pixel ends up on the map's median level.
    --read-noise  electrons, one number or a (rows, cols) map (.npy/.tif). A map also pulls pixels noisier than the median towards
                  their neighbours before any denoiser, as a denoiser working to one noise level leaves very noisy pixels as specks.

BM4D's noise level is measured from the stack, so the camera values need not be exact; --noise-sd overrides it. Maps cover the
sensor; --origin says where the stack's first pixel sits on them if it is a region of interest.

The input is TIFF or Imaris .ims (--channel, --timepoint), and also .npy, .h5/.hdf5 or .zarr. --crop-start and --crop-size read a region without
loading the rest. An .ims file may not record where it sits on the sensor, so give that with --origin; a crop's own position is then added to it.

Install: pip install careamics bm4d hdf5plugin h5py tifffile scipy, and pip install -e path/to/imaris-io for .ims. PureDenoise needs Java with javac, its jar (not on pip, see
bigwww.epfl.ch/algorithms/denoise) and ImageJ's ij.jar (jars/ij-*.jar in Fiji). Leave a denoiser out with --denoiser if you lack it.

BM4D's licence allows non-commercial use only, and PureDenoise's research use only, without redistribution.
"""
import argparse, csv, importlib.util, os, shutil, subprocess, sys, tempfile, time
import numpy as np
from blockwave.stack_io import GB, open_volume

MIN_SIDE = 16                 # the smallest stack all three denoisers accept
TILE = (128, 256, 256)        # SZ3 and ZFP code this much at a time; SZ3 gains from long runs, ZFP does not care
DENOISERS = ("bm4d", "n2v", "puredenoise")
COMPRESSORS = ("sperr", "sz3", "zfp")
NEEDS = dict(bm4d=["bm4d"], n2v=["careamics"], puredenoise=[])
HALF = 1.25                   # the noise variance of the half a denoiser sees, as a multiple of the stack's
COPIES = 6                    # float32 copies of the stack held at once: transform, flattened, denoised, decoded, and two more while scoring

# calls the classes the PureDenoise plugin calls, with no ImageJ window; the macro route needs a display
PURE_JAVA = """
import denoise.Denoising; import denoise.Operations; import imageware.Builder; import imageware.ImageWare;
import java.io.*; import java.nio.*; import java.nio.channels.FileChannel;
public class PureRun {
    public static void main(String[] a) throws Exception {
        int nz = Integer.parseInt(a[2]), ny = Integer.parseInt(a[3]), nx = Integer.parseInt(a[4]), n = 16;
        double alpha = Double.parseDouble(a[5]), delta = Double.parseDouble(a[6]), sigma = Double.parseDouble(a[7]);
        int frames = Integer.parseInt(a[8]), cycles = Integer.parseInt(a[9]);
        ImageWare in = Builder.create(nx, ny, nz, ImageWare.DOUBLE);
        double[][] plane = new double[nx][ny];
        ByteBuffer buf = ByteBuffer.allocate(nx * ny * 8).order(ByteOrder.LITTLE_ENDIAN);
        try (FileChannel ch = new FileInputStream(a[0]).getChannel()) {
            for (int z = 0; z < nz; z++) {
                buf.clear(); while (buf.hasRemaining() && ch.read(buf) > 0) { } buf.flip();
                DoubleBuffer d = buf.asDoubleBuffer();
                for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) plane[x][y] = d.get();
                in.putXY(0, 0, z, plane);
            }
        }
        int nxe = (int) (Math.ceil((double) nx / n) * n), nye = (int) (Math.ceil((double) ny / n) * n);
        int[] ext = new int[2];
        if (nxe != nx || nye != ny) in = Operations.symextend2D(in, nxe, nye, ext);
        double[] ah = new double[nz], dh = new double[nz], sh = new double[nz];
        for (int i = 0; i < nz; i++) { ah[i] = alpha; dh[i] = delta; sh[i] = sigma; }
        Denoising den = new Denoising(in, ah, dh, sh, false, 1, 0);
        den.setLog(false); den.setCycleSpins(cycles); den.setMultiFrame(Math.max(1, Math.min(nz, frames)));
        den.perform();
        ImageWare out = den.getOutput();
        if (nxe != nx || nye != ny) out = Operations.crop2D(out, nx, ny, ext);
        try (FileChannel ch = new FileOutputStream(a[1]).getChannel()) {
            for (int z = 0; z < nz; z++) {
                out.getXY(0, 0, z, plane);
                buf.clear(); DoubleBuffer d = buf.asDoubleBuffer();
                for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) d.put(plane[x][y]);
                buf.limit(nx * ny * 8); buf.position(0); while (buf.hasRemaining()) ch.write(buf);
            }
        }
        System.exit(0);
    }
}
"""


class Model:
    """The variance-stabilising transform for Poisson + Gaussian noise: T(x) = 2 sqrt(e + rn^2 + 3/8), the generalized Anscombe
    transform, which makes the noise about 1 at every brightness. It continues in a straight line below e = 0."""

    def __init__(self, gain, offset, read_noise):
        self.gain = float(gain); self.offset = offset; self.level = float(np.median(offset)); self.read_noise = float(read_noise)
        self.c = self.read_noise ** 2 + 0.375; self.root = np.sqrt(self.c); self.y0 = 2 * self.root
        # a denoiser estimates the mean of T, which sits below T of the mean; this table relates the two, for an unbiased inverse
        g, w = np.polynomial.hermite_e.hermegauss(33); w = w / w.sum()
        self.grid = np.concatenate((np.linspace(-1e6, -200.5, 200), np.linspace(-200, 200, 801), np.geomspace(200.5, 1e7, 4000)))
        sd = np.sqrt(np.maximum(self.grid, 0) + self.read_noise ** 2)
        self.mean_t = (self._t(self.grid[:, None] + sd[:, None] * g) * w).sum(1)

    def _t(self, e):
        return np.where(e >= 0, 2 * np.sqrt(np.maximum(e, 0) + self.c), self.y0 + e / self.root)

    def forward(self, x):
        return self._t((np.asarray(x, np.float32) - self.offset) * self.gain).astype(np.float32)

    def plain_inverse(self, t):
        """undoes forward exactly, for noisy data, in DN on the sensor's level"""
        t = np.asarray(t, np.float64)
        return self.level + np.where(t >= self.y0, (t / 2) ** 2 - self.c, (t - self.y0) * self.root) / self.gain

    def inverse(self, t):
        """the unbiased inverse, for a denoised estimate, in DN on the sensor's level"""
        return self.level + np.interp(t, self.mean_t, self.grid) / self.gain

    def from_mean(self, dn):
        """the opposite of inverse: T for an estimate of the mean in DN"""
        return np.interp((np.asarray(dn) - self.level) * self.gain, self.grid, self.mean_t).astype(np.float32)


def flatten_noisy(t, read_noise, model):
    """Pulls pixels noisier than the median towards a weighted local mean, so the noise a denoiser sees is close to uniform"""
    from scipy.ndimage import gaussian_filter
    e = np.maximum((gaussian_filter(t, 2.0) / 2) ** 2 - model.c, 0)
    v = (e + read_noise ** 2) / (e + model.c); v0 = (e + model.read_noise ** 2) / (e + model.c)
    w = np.minimum(v0 / np.maximum(v, 1e-6), 1).astype(np.float32)
    m = gaussian_filter(t * w, 1.0) / gaussian_filter(w, 1.0)
    return m + (t - m) * np.sqrt(w)


def measured_noise(t, planes=64, cap=True):
    """Noise sd in T units, from second differences along z, which remove what is smooth in z; 1 means the camera model fits.
    Squares are capped at 16 x the level the median gives, so a few very noisy pixels or fast-changing structures do not count.
    Without the cap it is the mean level, which the held-out split must match or its error scores carry an offset."""
    idx = np.unique(np.linspace(1, t.shape[0] - 2, min(planes, t.shape[0] - 2)).astype(int))
    r = np.concatenate([((2 * t[i] - t[i - 1] - t[i + 1]) / np.sqrt(6)).ravel() for i in idx])
    r2 = r * r
    return float(np.sqrt(np.minimum(r2, 16 * np.median(r2) / 0.4549).mean() if cap else r2.mean()))


def spans(n, block, overlap):
    """(start, stop, weights) along one axis. Weights fall linearly across an overlap and sum to 1, so blocks fade into each other."""
    count = max(1, int(np.ceil((n - overlap) / (block - overlap))))
    length = int(np.ceil((n + (count - 1) * overlap) / count))
    starts = np.rint(np.linspace(0, n - length, count)).astype(int)
    out = []
    for i, s in enumerate(starts):
        w = np.ones(length, np.float32)
        if i > 0:
            k = starts[i - 1] + length - s; w[:k] *= (np.arange(k) + 0.5) / k
        if i < count - 1:
            k = s + length - starts[i + 1]; w[-k:] *= ((np.arange(k) + 0.5) / k)[::-1]
        out.append((int(s), int(s) + length, w))
    return out


def denoise_bm4d(t, sd, k, model, a, log=print):
    """VST + BM4D, over overlapping blocks: t is already stabilised, and to_image applies the unbiased inverse"""
    import bm4d
    grid = [spans(n, b, a.overlap) for n, b in zip(t.shape, a.block)]
    total = len(grid[0]) * len(grid[1]) * len(grid[2]); out = np.zeros_like(t); done = 0; t0 = time.perf_counter()
    for z0, z1, wz in grid[0]:
        for y0, y1, wy in grid[1]:
            for x0, x1, wx in grid[2]:
                d = np.asarray(bm4d.bm4d(t[z0:z1, y0:y1, x0:x1], a.strength * sd), np.float32)
                out[z0:z1, y0:y1, x0:x1] += d * wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
                done += 1; el = time.perf_counter() - t0
                log(f"    BM4D block {done}/{total}: {el:.0f} s so far, about {el * (total - done) / done:.0f} s left")
    return out


def denoise_n2v(t, sd, k, model, a, log=print):
    """Noise2Void learns what each voxel can be predicted to be from its neighbours, so it needs no noise level"""
    from careamics import CAREamist
    from careamics.config import create_advanced_n2v_config
    side = min(t.shape[1:]) // 8 * 8                                  # CAREamics wants patches and tiles square in YX
    patch = [min(a.n2v_patch[0], t.shape[0] // 8 * 8), min(a.n2v_patch[1], side), min(a.n2v_patch[1], side)]
    tile = [min(64, t.shape[0] // 8 * 8), min(256, side), min(256, side)]
    # too few patches to set some aside: validate on the stack itself, which is what it is being trained to denoise anyway
    few = int(np.prod([n // p for n, p in zip(t.shape, patch)])) < 32
    with tempfile.TemporaryDirectory(dir=a.tmp) as work:
        cfg = create_advanced_n2v_config(experiment_name="n2v", data_type="array", axes="ZYX", patch_size=patch, batch_size=a.n2v_batch,
                                         num_epochs=a.n2v_epochs, num_steps=a.n2v_steps, num_workers=0)
        c = CAREamist(cfg, work_dir=work, enable_progress_bar=False)
        c.train(train_data=t, **(dict(val_data=t) if few else {}))
        pred = c.predict(t, tile_size=tile, tile_overlap=[min(o, s // 2 // 2 * 2) for o, s in zip((16, 48, 48), tile)], axes="ZYX")
    out = np.squeeze(np.asarray(pred[0][0] if isinstance(pred, tuple) else pred[0])).astype(np.float32)
    if out.shape != t.shape:
        raise RuntimeError(f"Noise2Void returned shape {out.shape} for a stack of {t.shape}")
    return out


def denoise_pure(t, sd, k, model, a, log=print):
    """PureDenoise models y = alpha Poisson(x) + N(delta, sigma^2) on counts, so it gets DN, not the transform. Its result is
    an estimate of the mean in DN, which from_mean turns into T so that all three denoisers meet the compressors alike."""
    alpha = k / model.gain; sigma = np.sqrt(k) * model.read_noise / model.gain      # the half has k x the noise variance
    java = a.java; javac = os.path.join(os.path.dirname(java), "javac") if os.path.dirname(java) else "javac"
    with tempfile.TemporaryDirectory(dir=a.tmp) as work:
        with open(os.path.join(work, "PureRun.java"), "w") as f:
            f.write(PURE_JAVA)
        cp = os.pathsep.join((os.path.abspath(a.puredenoise_jar), os.path.abspath(a.imagej_jar), work))
        subprocess.run([javac, "-nowarn", "-cp", cp, "-d", work, os.path.join(work, "PureRun.java")], check=True, capture_output=True, text=True)
        src, dst = os.path.join(work, "in.raw"), os.path.join(work, "out.raw")
        with open(src, "wb") as f:
            for plane in t:
                model.plain_inverse(plane).astype("<f8").tofile(f)
        mem = int(0.75 * os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30) if hasattr(os, "sysconf") else 8
        subprocess.run([java, "-Djava.awt.headless=true", f"-Xmx{max(mem, 1)}g", "-cp", cp, "PureRun", src, dst, *map(str, t.shape), repr(alpha),
                        repr(model.level), repr(float(sigma)), str(a.pure_frames), str(a.pure_cycles)], check=True, capture_output=True, text=True)
        out = np.empty(t.shape, np.float32)
        with open(dst, "rb") as f:
            for i in range(t.shape[0]):
                out[i] = model.from_mean(np.fromfile(f, "<f8", t.shape[1] * t.shape[2]).reshape(t.shape[1:]))
    return out


RUN = dict(bm4d=denoise_bm4d, n2v=denoise_n2v, puredenoise=denoise_pure)


def chunk_shape(name, shape, cube=128):
    """What each compressor codes at a time. SPERR's ratio falls several times on anything but a cube, so its chunks stay cubic."""
    if name == "sperr":
        return (min(cube, *shape),) * 3
    return tuple(min(a, b) for a, b in zip(TILE, shape))


def compress(t, name, bound, cube=128, tmp_dir=None):
    """Writes t to a real HDF5 file and reads it back. Returns (decoded, bytes of compressed data, bytes of the file, seconds, seconds)."""
    import h5py, hdf5plugin
    flt = dict(sperr=lambda: hdf5plugin.Sperr(absolute=float(bound)), sz3=lambda: hdf5plugin.SZ3(absolute=float(bound)),
               zfp=lambda: hdf5plugin.Zfp(accuracy=float(bound)))[name]()
    # HDF5 pads the last chunks to full size; the median keeps the step at the stack's edge small
    fill = float(np.median(t[::4, ::4, ::4]))
    fd, path = tempfile.mkstemp(suffix=".h5", dir=tmp_dir); os.close(fd)
    try:
        t0 = time.perf_counter()
        with h5py.File(path, "w") as f:
            data = f.create_dataset("t", data=t, chunks=chunk_shape(name, t.shape, cube), fillvalue=fill, **flt)
            stored = int(data.id.get_storage_size())
        t1 = time.perf_counter(); size = os.path.getsize(path)
        with h5py.File(path, "r") as f:
            out = f["t"][:]
        return out, stored, size, t1 - t0, time.perf_counter() - t1
    finally:
        os.remove(path)


def to_image(decoded, model, dtype, as_float=False):
    """The decoded stack in DN, in the input's integer type unless asked for float or the input is float"""
    integer = np.issubdtype(dtype, np.integer) and not as_float
    out = np.empty(decoded.shape, dtype if integer else np.float32)
    lim = np.iinfo(dtype) if integer else None
    for i, plane in enumerate(decoded):
        dn = model.inverse(plane)
        out[i] = np.clip(np.rint(dn), lim.min, lim.max) if integer else dn
    return out


class HeldOut:
    """Two halves with independent noise, from noise matching the camera's: y1 = z + n/2 for the denoiser, y2 = z - 2n for scoring.
    What y2's noise adds to an error is known, so it can be taken off. The match holds to second order, as heavy tails are not reproduced."""

    def __init__(self, z, read_noise, model, measured, seed=1):
        from scipy.ndimage import gaussian_filter
        e = np.maximum((gaussian_filter(z, 2.0) / 2) ** 2 - model.c, 0)
        v = np.broadcast_to((e + read_noise ** 2) / (e + model.c), z.shape).astype(np.float32)
        v = v * (measured ** 2 / float(v.mean()))
        n = np.random.default_rng(seed).standard_normal(z.shape, np.float32) * np.sqrt(v)
        self.y1 = z + n / 2; self.y2 = z - 2 * n; self.v = v; self.noise = 5 * float(v.mean())
        g = gaussian_filter(self.y2, 1.5); sd = 1.4826 * np.median(np.abs(g - np.median(g)))
        self.fg = g > np.median(g) + 6 * sd
        f = [np.fft.fftfreq(s) * 2 for s in z.shape[:-1]] + [np.fft.rfftfreq(z.shape[-1]) * 2]
        r = np.sqrt(sum(a ** 2 for a in np.meshgrid(*f, indexing="ij"))); self.band = (r >= 0.25) & (r < 0.5)
        self.weight = np.ones_like(r); self.weight[..., 1:-1] = 2       # what rfft leaves out
        self.f2 = np.fft.rfftn(self.y2 - self.y2.mean())[self.band]; self.weight = self.weight[self.band]
        self.den = self._cross(self.y1)
        # the denominator's own noise; below this there is too little fine signal in the crop to say how much was kept
        self.floor = 5 * np.sqrt(2 * self.band.sum()) * z.size * np.sqrt(HALF * 5) * float(v.mean())

    def _cross(self, x):
        return float(((np.fft.rfftn(x - x.mean())[self.band] * np.conj(self.f2)).real * self.weight).sum())

    def score(self, out):
        d = out - self.y2; d = d * d
        fg = float(d[self.fg].mean() - 5 * self.v[self.fg].mean()) if self.fg.sum() > 500 else None
        return dict(mse=float(d.mean() - self.noise), mse_foreground=fg, fine_detail=self._cross(out) / self.den if self.den > self.floor else None)


def _value_or_map(v):
    """a number or the path of a 2-D map"""
    try:
        return float(v)
    except ValueError:
        pass
    if str(v).lower().endswith(".npy"):
        m = np.load(v)
    else:
        import tifffile
        m = tifffile.imread(v)
    m = np.squeeze(m)
    if m.ndim != 2:
        raise SystemExit(f"{v}: expected a (rows, cols) map, got shape {m.shape}")
    return m.astype(np.float32)


def _region(m, origin, shape, name):
    if np.ndim(m) == 0:
        return float(m)
    r, c = origin
    if r < 0 or c < 0 or r + shape[0] > m.shape[0] or c + shape[1] > m.shape[1]:
        raise SystemExit(f"{name}: map of {m.shape} does not cover frames of {tuple(shape)} at origin {tuple(origin)}")
    m = m[r:r + shape[0], c:c + shape[1]]
    if not np.isfinite(m).all():
        raise SystemExit(f"{name}: the map holds values that are not finite")
    return m


def camera_maps(a):
    """gain, offset and read noise, numbers or whole maps, from the flags, then the calibration file"""
    gain = a.gain
    offset = _value_or_map(a.offset) if a.offset is not None else None
    rn = _value_or_map(a.read_noise) if a.read_noise is not None else None
    if a.calibration:
        cal = np.load(a.calibration)
        if gain is None and "gain" in cal:
            gain = float(np.median(cal["gain"]))
        if offset is None and "offset" in cal:
            offset = cal["offset"].astype(np.float32)
        if rn is None and "read_noise" in cal:
            rn = cal["read_noise"].astype(np.float32)
        elif rn is None and "read_noise_dn" in cal and gain is not None:
            rn = cal["read_noise_dn"].astype(np.float32) * gain
    missing = [n for n, v in (("--gain", gain), ("--offset", offset), ("--read-noise", rn)) if v is None]
    if missing:
        raise SystemExit("missing " + ", ".join(missing) + ": give them as flags or through --calibration")
    if gain <= 0:
        raise SystemExit("--gain must be above 0 (electrons per DN)")
    return gain, offset, rn


def camera_inputs(a, frame, origin=None):
    """gain, and offset and read noise for frames of this shape at this place on the maps"""
    gain, offset, rn = camera_maps(a)
    origin = a.origin if origin is None else origin
    return gain, _region(offset, origin, frame, "--offset"), _region(rn, origin, frame, "--read-noise")


def check_requirements(a):
    """Stops before any slow step rather than hours into it"""
    if a.overlap < 0 or min(a.block) < MIN_SIDE or min(a.block) <= a.overlap:
        raise SystemExit(f"--block must be at least {MIN_SIDE} and larger than --overlap")
    if a.cube < 8 or min(a.error_bound) <= 0 or a.strength <= 0:
        raise SystemExit("--cube must be at least 8; --error-bound and --strength must be above 0")
    for mod in ["tifffile", "h5py", "hdf5plugin", "scipy"] + [m for d in a.denoiser for m in NEEDS[d]]:
        if importlib.util.find_spec(mod) is None:
            raise SystemExit(f"Python package {mod} is missing: see the install line in --help, or leave out what needs it with --denoiser")
    if "puredenoise" in a.denoiser:
        for flag, p in (("--puredenoise-jar", a.puredenoise_jar), ("--imagej-jar", a.imagej_jar)):
            if not p or not os.path.exists(p):
                raise SystemExit(f"PureDenoise needs {flag}, the path of its jar (see --help), or leave it out with --denoiser bm4d n2v")
        if shutil.which(a.java) is None:
            raise SystemExit(f"PureDenoise needs Java: {a.java} was not found (--java)")


def output_names(output, denoisers, compressors, bounds):
    stem, ext = os.path.splitext(output); names = {}
    for d in denoisers:
        for c in compressors:
            for b in bounds:
                tag = (f"_{d}" if len(denoisers) > 1 else "") + (f"_{c}" if len(compressors) > 1 else "") + (f"_e{b:g}" if len(bounds) > 1 else "")
                names[d, c, b] = stem + tag + ext
    return names


def _fmt(v, n=3):
    return "-" if v is None else f"{v:.{n}f}"


def add_arguments(ap):
    """Everything about how a crop is run, shared with compare_large.py"""
    ap.add_argument("--gain", type=float, help="electrons per DN")
    ap.add_argument("--offset", help="DN: a number or a (rows, cols) map, .npy or .tif")
    ap.add_argument("--read-noise", help="electrons: a number or a (rows, cols) map, .npy or .tif")
    ap.add_argument("--calibration", help="calibrate_camera.py's .npz, for whichever of the three are not given")
    ap.add_argument("--origin", type=int, nargs=2, default=(0, 0), metavar=("ROW", "COL"), help="where the stack's first pixel sits on the maps")
    ap.add_argument("--channel", type=int, default=0, help=".ims channel (default 0)")
    ap.add_argument("--timepoint", type=int, default=0, help=".ims timepoint (default 0)")
    ap.add_argument("--h5-dataset", default="data", help="dataset in .h5/.hdf5 input (default data)")
    ap.add_argument("--max-ram", type=float, default=16.0, help="GB; a stack that would need more is refused (default 16)")
    ap.add_argument("--no-images", action="store_true", help="skip the decoded TIFFs and only report the numbers")
    ap.add_argument("--denoiser", nargs="+", choices=DENOISERS, default=list(DENOISERS), help="default: all three")
    ap.add_argument("--compressor", nargs="+", choices=COMPRESSORS, default=list(COMPRESSORS), help="default: all three")
    ap.add_argument("--error-bound", type=float, nargs="+", default=[1.0], help="largest change a compressor may make, in units of the noise; several values each give rows and TIFFs (default 1)")
    ap.add_argument("--cube", type=int, default=128, help="side of the cubes SPERR codes separately (default 128)")
    ap.add_argument("--float32", action="store_true", help="write 32-bit float instead of rounding to the input's integer type")
    ap.add_argument("--no-score", action="store_true", help="skip the held-out scoring, which about doubles the time")
    ap.add_argument("--score-crop", type=int, nargs=3, default=(128, 256, 256), metavar=("Z", "Y", "X"), help="size of the central crop to score on (default 128 256 256)")
    b = ap.add_argument_group("BM4D")
    b.add_argument("--strength", type=float, default=1.25, help="noise setting as a multiple of the noise (default 1.25)")
    b.add_argument("--noise-sd", type=float, help="use this noise level, where the camera model predicts about 1, instead of measuring it")
    b.add_argument("--block", type=int, nargs=3, default=(128, 256, 256), metavar=("Z", "Y", "X"), help="size of the blocks it works on (default 128 256 256)")
    b.add_argument("--overlap", type=int, default=16, help="voxels shared by neighbouring blocks (default 16)")
    n = ap.add_argument_group("Noise2Void")
    n.add_argument("--n2v-epochs", type=int, default=30, help="training epochs (default 30)")
    n.add_argument("--n2v-steps", type=int, default=100, help="batches in an epoch (default 100)")
    n.add_argument("--n2v-batch", type=int, default=8, help="batch size (default 8)")
    n.add_argument("--n2v-patch", type=int, nargs=2, default=(32, 64), metavar=("Z", "YX"), help="training patch, multiples of 8 (default 32 64)")
    p = ap.add_argument_group("PureDenoise")
    p.add_argument("--puredenoise-jar", help="PureDenoise_.jar")
    p.add_argument("--imagej-jar", help="ImageJ's ij.jar, or jars/ij-*.jar in Fiji")
    p.add_argument("--java", default="java", help="the Java to run it with; javac must sit beside it (default: java on the path)")
    p.add_argument("--pure-frames", type=int, default=3, help="adjacent planes used for each plane, odd (default 3, the plugin's)")
    p.add_argument("--pure-cycles", type=int, default=4, help="cycle spins, 1 to 10 (default 4, the plugin's)")


def compare(stack, a, output, offset, rn, gain):
    """Runs the combinations on an array in memory and writes the outputs. Returns the rows, also saved as output_results.csv."""
    import tifffile
    model = Model(gain, offset, np.median(rn))
    a.tmp = os.path.dirname(os.path.abspath(output)); os.makedirs(a.tmp, exist_ok=True)
    print(f"camera: gain {gain:g} e-/DN, offset {'map, median ' if np.ndim(offset) else ''}{model.level:g} DN, "
          f"read noise {'map, median ' if np.ndim(rn) else ''}{model.read_noise:g} e-")

    t = model.forward(stack)
    measured = measured_noise(t)
    if not 0.7 <= measured <= 1.4:
        print(f"WARNING: noise measured at {measured:.2f} where the camera values predict about 1: check --gain, --offset and --read-noise")
    prepare = (lambda x, r: flatten_noisy(x, r, model)) if np.ndim(rn) else (lambda x, r: x)
    noisy = prepare(t, rn)
    sd = measured_noise(noisy) if a.noise_sd is None else a.noise_sd
    print(f"noise {sd:.3f} after the transform, where the camera model predicts about 1")

    names = output_names(output, a.denoiser, a.compressor, a.error_bound); rows = {}; times = {}
    for den in a.denoiser:
        print(f"{den}: denoising the stack"); t0 = time.perf_counter()
        d = RUN[den](noisy, sd, 1.0, model, a); times[den] = time.perf_counter() - t0
        print(f"  {times[den]:.0f} s")
        for comp in a.compressor:
            for bound in a.error_bound:
                decoded, stored, size, enc, dec = compress(d, comp, bound, a.cube, a.tmp)
                path = names[den, comp, bound]
                if not a.no_images:
                    tifffile.imwrite(path, to_image(decoded, model, stack.dtype, a.float32), photometric="minisblack")
                rows[den, comp, bound] = dict(denoiser=den, compressor=comp, bound=bound, ratio_file=stack.nbytes / size, ratio_data=stack.nbytes / stored,
                                              denoise_s=times[den], compress_s=enc, decode_s=dec, output="" if a.no_images else path)
                print(f"  {comp} at {bound:g}: {stack.nbytes / size:.1f}x" + ("" if a.no_images else f", wrote {path}"))
    del noisy

    if not a.no_score:
        crop = tuple(slice((s - min(c, s)) // 2, (s - min(c, s)) // 2 + min(c, s)) for s, c in zip(stack.shape, a.score_crop))
        rc = rn[crop[1:]] if np.ndim(rn) else rn
        shape = tuple(s.stop - s.start for s in crop)
        print(f"scoring on a held-out noise split of the central {' x '.join(map(str, shape))}")
        h = HeldOut(t[crop], rc, model, measured_noise(t[crop], cap=False)); y = prepare(h.y1, rc); sd1 = sd * np.sqrt(HALF)
        for den in a.denoiser:
            print(f"{den}: denoising the half")
            d = RUN[den](y, sd1, HALF, model, a)
            s = h.score(d)
            print(f"  {den} before compression: error {_fmt(s['mse'])}, foreground {_fmt(s['mse_foreground'])}, fine detail {_fmt(s['fine_detail'])}")
            for comp in a.compressor:
                for bound in a.error_bound:
                    rows[den, comp, bound].update(h.score(compress(d, comp, bound, a.cube, a.tmp)[0]))
    del t

    head = ("denoiser", "compressor", "bound", "ratio as a file", "ratio, data only", "error", "foreground error", "fine detail", "denoise s", "compress s", "decode s")
    table = [(r["denoiser"], r["compressor"], f"{r['bound']:g}", f"{r['ratio_file']:.1f}x", f"{r['ratio_data']:.1f}x", _fmt(r.get("mse")), _fmt(r.get("mse_foreground")),
              _fmt(r.get("fine_detail")), f"{r['denoise_s']:.0f}", f"{r['compress_s']:.1f}", f"{r['decode_s']:.1f}") for r in rows.values()]
    wid = [max(len(r[i]) for r in table + [head]) for i in range(len(head))]
    print()
    for r in [head] + table:
        print("  ".join(v.ljust(k) for v, k in zip(r, wid)).rstrip())
    results = os.path.splitext(output)[0] + "_results.csv"
    keys = ["denoiser", "compressor", "bound", "ratio_file", "ratio_data", "mse", "mse_foreground", "fine_detail", "denoise_s", "compress_s", "decode_s", "output"]
    with open(results, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows.values())
    return list(rows.values()), results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="stack, (planes, rows, cols): .tif, .ims, .npy, .h5 or .zarr")
    ap.add_argument("output", help="TIFF name to build the outputs' names from")
    ap.add_argument("--crop-start", type=int, nargs=3, default=(0, 0, 0), metavar=("Z", "Y", "X"), help="first voxel of the region to read (default the start)")
    ap.add_argument("--crop-size", type=int, nargs=3, metavar=("Z", "Y", "X"), help="size of the region to read (default up to the end of the stack)")
    add_arguments(ap)
    a = ap.parse_args(argv)
    check_requirements(a)
    vol = open_volume(a.input, h5_dataset=a.h5_dataset, channel=a.channel, timepoint=a.timepoint, max_ram=a.max_ram)
    start = tuple(a.crop_start); size = tuple(a.crop_size) if a.crop_size else tuple(n - s for n, s in zip(vol.shape, start))
    if min(start) < 0 or any(s + c > n for s, c, n in zip(start, size, vol.shape)):
        raise SystemExit(f"{a.input}: a crop of {size} at {start} does not fit a stack of {vol.shape}")
    if min(size) < MIN_SIDE:
        raise SystemExit(f"{a.input}: every side must be at least {MIN_SIDE} voxels, got shape {size}")
    need = int(np.prod(size)) * (vol.dtype.itemsize + COPIES * 4)
    if need > a.max_ram * GB:
        raise SystemExit(f"{a.input}: {' x '.join(map(str, size))} needs about {need / GB:.0f} GB, above --max-ram {a.max_ram:g}. Use --crop-size, "
                         "or compare_large.py for a whole stack")
    gain, offset, rn = camera_inputs(a, size[1:], (a.origin[0] + start[1], a.origin[1] + start[2]))
    stack = vol.read(start[0], start[0] + size[0], start[1], start[1] + size[1], start[2], start[2] + size[2])
    print(f"{a.input}: {' x '.join(map(str, stack.shape))}, {stack.dtype}, {stack.nbytes / 1e6:.1f} MB")
    results = compare(stack, a, a.output, offset, rn, gain)[1]
    print("\nError is on the held-out half, where 1 is the noise variance; lower is better. Compare ratios at similar error: the same bound\n"
          "means different things to each compressor, so use several --error-bound values to line them up. A file adds a few kB to\n"
          f"the data, which only matters on small stacks. Wrote {results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
