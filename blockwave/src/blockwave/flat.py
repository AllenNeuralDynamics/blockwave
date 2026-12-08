"""Fast flat-tile test and fill for in-kernel skipping (GPU, no sorting, no ndimage)."""
import cupy as cp, numpy as np


def flat_tiles(x, sig, c, tile=(16, 64, 64)):
    """per tile: flat if every 4x8x8 box mean is within c * sig/16 of the tile's mean box mean. Edge remainders: not flat."""
    Z, Y, X = x.shape; tz, ty, tx = tile; nz, ny, nx = Z // tz, Y // ty, X // tx
    v = box_means(x)[:nz * (tz // 4), :ny * (ty // 8), :nx * (tx // 8)].reshape(nz, tz // 4, ny, ty // 8, nx, tx // 8)   # (nz, 4, ny, 8, nx, 8)
    m = v.mean((1, 3, 5), keepdims=True); dev = cp.abs(v - m).max((1, 3, 5))
    fl = cp.zeros((-(-Z // tz), -(-Y // ty), -(-X // tx)), bool); fl[:nz, :ny, :nx] = dev < c * sig / 16; return fl


def _box1(a, n, axis):
    """moving average of width n (odd) along axis, edges replicated; slices only (no gathers)"""
    h = n // 2; pad = [(0, 0)] * a.ndim; pad[axis] = (h + 1, h)
    c = cp.cumsum(cp.pad(a, pad, mode="edge"), axis=axis, dtype=cp.float32)
    sl = lambda lo, hi: tuple(slice(lo, hi) if d == axis else slice(None) for d in range(a.ndim))
    L = a.shape[axis]
    return (c[sl(n, n + L)] - c[sl(0, L)]) / n


def fill_smooth(x, size=(9, 17, 17)):
    """separable box smooth of 9 x 17 x 17 (noise about sigma / 51), applied twice for a smoother kernel"""
    a = x
    for _ in range(2):
        for ax, n in enumerate(size): a = _box1(a, n, ax)
    return a


_tri = cp.ElementwiseKernel(
    "raw float32 lo, int32 nz, int32 ny, int32 nx, int32 Y, int32 X", "float32 out",
    """
    int x = i % X, y = (i / X) % Y, z = i / (X * Y);
    float fz = fminf(fmaxf((z - 1.5f) / 4.f, 0.f), nz - 1.f), fy = fminf(fmaxf((y - 3.5f) / 8.f, 0.f), ny - 1.f), fx = fminf(fmaxf((x - 3.5f) / 8.f, 0.f), nx - 1.f);
    int z0 = min((int)fz, nz - 2 < 0 ? 0 : nz - 2), y0 = min((int)fy, ny - 2 < 0 ? 0 : ny - 2), x0 = min((int)fx, nx - 2 < 0 ? 0 : nx - 2);
    int z1 = min(z0 + 1, nz - 1), y1 = min(y0 + 1, ny - 1), x1 = min(x0 + 1, nx - 1);
    float az = fz - z0, ay = fy - y0, ax = fx - x0;
    #define L(a, b, c) lo[((long)(a) * ny + (b)) * nx + (c)]
    float c00 = L(z0, y0, x0) * (1 - ax) + L(z0, y0, x1) * ax, c01 = L(z0, y1, x0) * (1 - ax) + L(z0, y1, x1) * ax;
    float c10 = L(z1, y0, x0) * (1 - ax) + L(z1, y0, x1) * ax, c11 = L(z1, y1, x0) * (1 - ax) + L(z1, y1, x1) * ax;
    out = (c00 * (1 - ay) + c01 * ay) * (1 - az) + (c10 * (1 - ay) + c11 * ay) * az;
    #undef L
    """, "trilinear_up")


def fill_lowres(x):
    """box means on 4x8x8 cells, smoothed by a 3x3x3 mean (noise about sigma / 80), upsampled trilinearly: one pass over x"""
    import cupyx.scipy.ndimage as cnd
    Z, Y, X = x.shape; nz, ny, nx = Z // 4, Y // 8, X // 8
    v = x[:nz * 4, :ny * 8, :nx * 8].reshape(nz, 4, ny, 8, nx, 8).mean((1, 3, 5))
    v = cp.ascontiguousarray(cnd.uniform_filter(v, size=3, mode="nearest"), dtype=cp.float32)
    out = cp.empty(x.shape, cp.float32)
    return _tri(v, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(Y), np.int32(X), out)


def lowres_grid(x):
    """fill_lowres's smoothed 4x8x8 grid (the small array the trilinear fill reads)"""
    import cupyx.scipy.ndimage as cnd
    v = box_means(x)
    return cp.ascontiguousarray(cnd.uniform_filter(v, size=3, mode="nearest"), dtype=cp.float32)


_trifill = cp.ElementwiseKernel(
    "raw float32 lo, int32 nz, int32 ny, int32 nx, int32 Y, int32 X", "float32 a",
    """
    if (isnan(a)) {
    int x = i % X, y = (i / X) % Y, z = i / (X * Y);
    float fz = fminf(fmaxf((z - 1.5f) / 4.f, 0.f), nz - 1.f), fy = fminf(fmaxf((y - 3.5f) / 8.f, 0.f), ny - 1.f), fx = fminf(fmaxf((x - 3.5f) / 8.f, 0.f), nx - 1.f);
    int z0 = min((int)fz, nz - 2 < 0 ? 0 : nz - 2), y0 = min((int)fy, ny - 2 < 0 ? 0 : ny - 2), x0 = min((int)fx, nx - 2 < 0 ? 0 : nx - 2);
    int z1 = min(z0 + 1, nz - 1), y1 = min(y0 + 1, ny - 1), x1 = min(x0 + 1, nx - 1);
    float az = fz - z0, ay = fy - y0, ax = fx - x0;
    #define L(a, b, c) lo[((long)(a) * ny + (b)) * nx + (c)]
    float c00 = L(z0, y0, x0) * (1 - ax) + L(z0, y0, x1) * ax, c01 = L(z0, y1, x0) * (1 - ax) + L(z0, y1, x1) * ax;
    float c10 = L(z1, y0, x0) * (1 - ax) + L(z1, y0, x1) * ax, c11 = L(z1, y1, x0) * (1 - ax) + L(z1, y1, x1) * ax;
    a = (c00 * (1 - ay) + c01 * ay) * (1 - az) + (c10 * (1 - ay) + c11 * ay) * az;
    #undef L
    }
    """, "trilinear_fill")


def fill_nan_lowres(a, grid):
    """in place: NaN voxels of a -> the trilinear low-resolution fill (same values as fill_lowres), one pass over a"""
    Z, Y, X = a.shape; nz, ny, nx = grid.shape
    _trifill(grid, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(Y), np.int32(X), a)
    return a


_box_src = r"""
extern "C" __global__ void box488(const float* __restrict__ x, int Y, int X, int ny, int nx, float* __restrict__ out) {
    // one thread per (cell z, cell y, voxel x): the 4 x 8 column sum, then the 8 x-lanes of a cell are summed by shuffles
    int xi = blockIdx.x * blockDim.x + threadIdx.x, cy = blockIdx.y, cz = blockIdx.z;
    float s = 0.f;
    if (xi < nx * 8) {
        const float* p = x + ((long)(4 * cz) * Y + 8 * cy) * X + xi;
        #pragma unroll
        for (int a = 0; a < 4; a++)
            #pragma unroll
            for (int b = 0; b < 8; b++) s += p[((long)a * Y + b) * X];
    }
    s += __shfl_xor_sync(0xffffffff, s, 1); s += __shfl_xor_sync(0xffffffff, s, 2); s += __shfl_xor_sync(0xffffffff, s, 4);
    if (xi < nx * 8 && (xi & 7) == 0) out[((long)cz * ny + cy) * nx + (xi >> 3)] = s * (1.f / 256.f);
}
"""
_boxk = {}


def box_means(x):
    """4 x 8 x 8 box means of x (whole cells only), float32 (nz, ny, nx): as x[...].reshape(...).mean((1, 3, 5)), ~2.5x faster"""
    d = cp.cuda.Device().id
    if d not in _boxk: _boxk[d] = cp.RawKernel(_box_src, "box488")
    x = cp.ascontiguousarray(x, dtype=cp.float32); Z, Y, X = x.shape; nz, ny, nx = Z // 4, Y // 8, X // 8
    out = cp.empty((nz, ny, nx), cp.float32)
    if out.size: _boxk[d](((nx * 8 + 255) // 256, ny, nz), (256,), (x, np.int32(Y), np.int32(X), np.int32(ny), np.int32(nx), out))
    return out
