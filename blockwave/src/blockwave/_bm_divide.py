"""divide_t: _bm_fp32.divide_box (out = num / sum of den over the 4 x 4 x 4 block corners that cover each voxel; NaN where
none does) as a tiled, separable box sum in shared memory. divide_box made 64 loads per voxel (through L1); here a block
loads its den tile plus a 3-voxel halo once, sums along x, then y, then z. Same sums in a different order (last-bit
differences; NaN where divide_box gives NaN, checked during development). 4 x 4 x 4 blocks only.

    from blockwave import _bm_divide as DF; out = DF.divide(num, den, shape)
"""
import numpy as np, cupy as cp

SRC = r"""
#define TZ 4
#define TY 8
#define TX 64
#define AZ (TZ + 3)
#define AY (TY + 3)
#define AX (TX + 3)
extern "C" __global__ void __launch_bounds__(256) divide_t(const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ out,
                                                         int Z, int Y, int X) {
    __shared__ float A[AZ * AY * AX];                 // den tile with the halo behind it; reused for the y sums
    __shared__ float Bx[AZ * AY * TX];                // x sums
    int z0 = blockIdx.z * TZ, y0 = blockIdx.y * TY, x0 = blockIdx.x * TX;
    for (int i = threadIdx.x; i < AZ * AY * AX; i += 256) {
        int ax = i % AX, ay = (i / AX) % AY, az = i / (AX * AY);
        int gz = z0 - 3 + az, gy = y0 - 3 + ay, gx = x0 - 3 + ax;
        A[i] = (gz >= 0 && gz < Z && gy >= 0 && gy < Y && gx >= 0 && gx < X) ? den[((long)gz * Y + gy) * X + gx] : 0.f;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < AZ * AY * TX; i += 256) {
        int tx = i % TX, r = i / TX; const float* a = A + r * AX + tx;
        Bx[i] = ((a[3] + a[2]) + a[1]) + a[0];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < AZ * TY * TX; i += 256) {          // y sums into A (as AZ x TY x TX)
        int tx = i % TX, ty = (i / TX) % TY, az = i / (TX * TY); const float* b = Bx + (az * AY + ty) * TX + tx;
        A[i] = ((b[3 * TX] + b[2 * TX]) + b[TX]) + b[0];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < TZ * TY * TX; i += 256) {
        int tx = i % TX, ty = (i / TX) % TY, tz = i / (TX * TY); int gz = z0 + tz, gy = y0 + ty, gx = x0 + tx;
        if (gz >= Z || gy >= Y || gx >= X) continue;
        const float* a = A + (tz * TY + ty) * TX + tx; const int s = TY * TX;
        float d = ((a[3 * s] + a[2 * s]) + a[s]) + a[0];
        long gi = ((long)gz * Y + gy) * X + gx;
        out[gi] = d > 0.f ? num[gi] / d : __int_as_float(0x7fc00000);
    }
}

// divide_z: the same, one block per 8 x 64 column of the volume, walking z with the last 4 planes' xy sums in registers (no z halo)
#define ZY 8
#define ZX 64
// a voxel no block covers: NaN, or (lo given) flat's trilinear low-resolution fill, same expression as _trifill
__device__ __forceinline__ float uncovered(const float* __restrict__ lo, int nz, int ny, int nx, int z, int y, int x) {
    if (!lo) return __int_as_float(0x7fc00000);
    float fz = fminf(fmaxf((z - 1.5f) / 4.f, 0.f), nz - 1.f), fy = fminf(fmaxf((y - 3.5f) / 8.f, 0.f), ny - 1.f), fx = fminf(fmaxf((x - 3.5f) / 8.f, 0.f), nx - 1.f);
    int z0 = min((int)fz, nz - 2 < 0 ? 0 : nz - 2), y0 = min((int)fy, ny - 2 < 0 ? 0 : ny - 2), x0 = min((int)fx, nx - 2 < 0 ? 0 : nx - 2);
    int z1 = min(z0 + 1, nz - 1), y1 = min(y0 + 1, ny - 1), x1 = min(x0 + 1, nx - 1);
    float az = fz - z0, ay = fy - y0, ax = fx - x0;
    #define L(a, b, c) lo[((long)(a) * ny + (b)) * nx + (c)]
    float c00 = L(z0, y0, x0) * (1 - ax) + L(z0, y0, x1) * ax, c01 = L(z0, y1, x0) * (1 - ax) + L(z0, y1, x1) * ax;
    float c10 = L(z1, y0, x0) * (1 - ax) + L(z1, y0, x1) * ax, c11 = L(z1, y1, x0) * (1 - ax) + L(z1, y1, x1) * ax;
    #undef L
    return (c00 * (1 - ay) + c01 * ay) * (1 - az) + (c10 * (1 - ay) + c11 * ay) * az;
}
extern "C" __global__ void __launch_bounds__(256) divide_z(const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ out,
                                                         int Z, int Y, int X, int zc, const float* __restrict__ lo, int nz, int ny, int nx, const float* __restrict__ alt) {
    __shared__ float P[(ZY + 3) * (ZX + 3)];
    __shared__ float Q[(ZY + 3) * ZX];
    int y0 = blockIdx.y * ZY, x0 = blockIdx.x * ZX, zb = blockIdx.z * zc, ze = min(Z, zb + zc);
    int t = threadIdx.x, tx = t % ZX, ty0 = t / ZX;                       // each thread: x = tx, y = ty0 and ty0 + 4
    float h0[4] = {0.f, 0.f, 0.f, 0.f}, h1[4] = {0.f, 0.f, 0.f, 0.f};    // xy sums of planes z-3 .. z
    for (int z = max(0, zb - 3); z < ze; z++) {
        __syncthreads();
        for (int i = t; i < (ZY + 3) * (ZX + 3); i += 256) {
            int ax = i % (ZX + 3), ay = i / (ZX + 3), gy = y0 - 3 + ay, gx = x0 - 3 + ax;
            P[i] = (gy >= 0 && gy < Y && gx >= 0 && gx < X) ? den[((long)z * Y + gy) * X + gx] : 0.f;
        }
        __syncthreads();
        for (int i = t; i < (ZY + 3) * ZX; i += 256) { int qx = i % ZX, qy = i / ZX; const float* a = P + qy * (ZX + 3) + qx; Q[i] = ((a[3] + a[2]) + a[1]) + a[0]; }
        __syncthreads();
        const float* b0 = Q + ty0 * ZX + tx; const float* b1 = Q + (ty0 + 4) * ZX + tx;
        float s0 = ((b0[3 * ZX] + b0[2 * ZX]) + b0[ZX]) + b0[0], s1 = ((b1[3 * ZX] + b1[2 * ZX]) + b1[ZX]) + b1[0];
        h0[0] = h0[1]; h0[1] = h0[2]; h0[2] = h0[3]; h0[3] = s0; h1[0] = h1[1]; h1[1] = h1[2]; h1[2] = h1[3]; h1[3] = s1;
        if (z < zb) continue;
        float d0 = ((h0[3] + h0[2]) + h0[1]) + h0[0], d1 = ((h1[3] + h1[2]) + h1[1]) + h1[0];
        int gx = x0 + tx, gy0 = y0 + ty0, gy1 = gy0 + 4;
        if (gx < X) {
            if (gy0 < Y) { long gi = ((long)z * Y + gy0) * X + gx; out[gi] = d0 > 0.f ? num[gi] / d0 : (alt ? alt[gi] : uncovered(lo, nz, ny, nx, z, gy0, gx)); }
            if (gy1 < Y) { long gi = ((long)z * Y + gy1) * X + gx; out[gi] = d1 > 0.f ? num[gi] / d1 : (alt ? alt[gi] : uncovered(lo, nz, ny, nx, z, gy1, gx)); }
        }
    }
}
"""
_k = {}


ZCHUNK = [24]                                                                # planes per block (more blocks than SMs at 72 planes)


def divide_zwalk(num, den, shape, out=None, grid=None, alt=None):
    """grid (flat.lowres_grid): uncovered voxels get the low-resolution fill instead of NaN (divide + fill in one pass);
    alt (an array of the volume's shape): uncovered voxels take alt's value instead (pass 2 limited to some tiles)"""
    d = ("z", cp.cuda.Device().id)
    if d not in _k: _k[d] = cp.RawKernel(SRC, "divide_z", options=("--use_fast_math",))
    Z, Y, X = shape; out = out if out is not None else cp.empty(shape, cp.float32); zc = ZCHUNK[0]
    g = (grid, np.int32(grid.shape[0]), np.int32(grid.shape[1]), np.int32(grid.shape[2])) if grid is not None else (np.uint64(0), np.int32(0), np.int32(0), np.int32(0))
    _k[d](((X + 63) // 64, (Y + 7) // 8, (Z + zc - 1) // zc), (256,), (num, den, out, np.int32(Z), np.int32(Y), np.int32(X), np.int32(zc)) + g + (alt if alt is not None else np.uint64(0),))
    return out


def divide(num, den, shape, out=None):
    d = cp.cuda.Device().id
    if d not in _k: _k[d] = cp.RawKernel(SRC, "divide_t", options=("--use_fast_math",))
    Z, Y, X = shape; out = out if out is not None else cp.empty(shape, cp.float32)
    _k[d](((X + 63) // 64, (Y + 7) // 8, (Z + 3) // 4), (256,), (num, den, out, np.int32(Z), np.int32(Y), np.int32(X)))
    return out
