"""The noisy-pixel step on the GPU, in one kernel: pixels noisier than the sensor's median are pulled towards a weighted
local mean, by the factor that equalizes their noise (README, Section 3.1).

g = trilinear interpolation of 4 x 8 x 8 box means (blockwave.flat); w = min(1, v0 / v), the ratio of the noise variance a
median pixel would have at signal g to this pixel's (from the read-noise map); out = m + (t - m) sqrt(w), with
m = G1(t w) / G1(w) and G1 a 3-D Gaussian of sigma 1 (radius 4, reflected edges).

A block owns a 16 x 64 (y, x) column of the output and walks down z. For each plane it computes w and t w on the column
plus a 4-voxel halo (into shared memory), blurs along x, then y, and pushes the result into a 9-plane window held in
registers; once the window is full it blurs along z and writes the output plane. It reads t (plus the halo, mostly from
L2) and writes the output once.

    from blockwave import noisy_pixels as NP; out = NP.run(t, rn, c, rn0)
    # t: (Z, Y, X) float32 in T units; rn: (Y, X) read-noise map (e-); c = rn0^2 + 3/8; rn0: the map's median
"""
import numpy as np, cupy as cp
from . import flat as FS

# the device helpers shared with the kernel below (box-mean interpolation, weights, Gaussian taps)
_BASE_SRC = r"""
#define RAD 4
#define TW 256
extern "C" {
__constant__ float GW[2 * RAD + 1];

__device__ __forceinline__ int refl(int i, int n) {                // scipy 'reflect' (d c b a | a b c d | d c b a)
    while (i < 0 || i >= n) { if (i < 0) i = -i - 1; if (i >= n) i = 2 * n - 1 - i; }
    return i;
}
// trilinear from the box-mean grid lo (nz, ny, nx), identical to flat._tri
__device__ __forceinline__ float tri(const float* __restrict__ lo, int nz, int ny, int nx, int z, int y, int x) {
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
// the weight w
__device__ __forceinline__ float weight(float g, float r, float c, float rn0) {
    float e = fmaxf(g * g * 0.25f - c, 0.f);
    float v = (e + r * r) / (e + c), v0 = (e + rn0 * rn0) / (e + c);
    return fminf(v0 / fmaxf(v, 1e-6f), 1.f);
}

__global__ void blur_x(const float* __restrict__ t, const float* __restrict__ lo, int nz, int ny, int nx,
                       const float* __restrict__ rn, long rnsize, float c, float rn0, int Z, int Y, int X,
                       float* __restrict__ A, float* __restrict__ B) {
    __shared__ float sa[TW + 2 * RAD], sb[TW + 2 * RAD];
    int z = blockIdx.z, y = blockIdx.y; int x0 = blockIdx.x * TW;
    long rowoff = ((long)z * Y + y) * X;
    for (int j = threadIdx.x; j < TW + 2 * RAD; j += blockDim.x) {
        int xi = refl(x0 - RAD + j, X); long i = rowoff + xi;
        float tv = t[i]; float w = weight(tri(lo, nz, ny, nx, z, y, xi), rn[i % rnsize], c, rn0);
        sa[j] = tv * w; sb[j] = w;
    }
    __syncthreads();
    int x = x0 + threadIdx.x; if (x >= X) return;
    float a = 0.f, b = 0.f;
    #pragma unroll
    for (int k = 0; k <= 2 * RAD; k++) { a += GW[k] * sa[threadIdx.x + k]; b += GW[k] * sb[threadIdx.x + k]; }
    A[rowoff + x] = a; B[rowoff + x] = b;
}

// sliding 9-tap window along an axis of length n and stride st, starting at base; writes to oa, ob (or the final output)
__global__ void blur_y(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ OA, float* __restrict__ OB, int Z, int Y, int X) {
    long id = (long)blockIdx.x * blockDim.x + threadIdx.x; if (id >= (long)Z * X) return;
    int x = id % X, z = id / X; long base = (long)z * Y * X + x; long st = X;
    float wa[2 * RAD + 1], wb[2 * RAD + 1];
    #pragma unroll
    for (int k = 0; k < 2 * RAD; k++) { int yi = refl(k - RAD, Y); wa[k + 1] = A[base + yi * st]; wb[k + 1] = B[base + yi * st]; }
    for (int y = 0; y < Y; y++) {
        #pragma unroll
        for (int k = 0; k < 2 * RAD; k++) { wa[k] = wa[k + 1]; wb[k] = wb[k + 1]; }
        int yi = refl(y + RAD, Y); wa[2 * RAD] = A[base + yi * st]; wb[2 * RAD] = B[base + yi * st];
        float a = 0.f, b = 0.f;
        #pragma unroll
        for (int k = 0; k <= 2 * RAD; k++) { a += GW[k] * wa[k]; b += GW[k] * wb[k]; }
        OA[base + y * st] = a; OB[base + y * st] = b;
    }
}

__global__ void blur_z_out(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ t,
                           const float* __restrict__ lo, int nz, int ny, int nx, const float* __restrict__ rn, long rnsize,
                           float c, float rn0, int Z, int Y, int X, float* __restrict__ out) {
    long id = (long)blockIdx.x * blockDim.x + threadIdx.x; if (id >= (long)Y * X) return;
    int x = id % X, y = id / X; long base = id; long st = (long)Y * X;
    float wa[2 * RAD + 1], wb[2 * RAD + 1];
    #pragma unroll
    for (int k = 0; k < 2 * RAD; k++) { int zi = refl(k - RAD, Z); wa[k + 1] = A[base + zi * st]; wb[k + 1] = B[base + zi * st]; }
    for (int z = 0; z < Z; z++) {
        #pragma unroll
        for (int k = 0; k < 2 * RAD; k++) { wa[k] = wa[k + 1]; wb[k] = wb[k + 1]; }
        int zi = refl(z + RAD, Z); wa[2 * RAD] = A[base + zi * st]; wb[2 * RAD] = B[base + zi * st];
        float a = 0.f, b = 0.f;
        #pragma unroll
        for (int k = 0; k <= 2 * RAD; k++) { a += GW[k] * wa[k]; b += GW[k] * wb[k]; }
        long i = base + z * st; float tv = t[i];
        float w = weight(tri(lo, nz, ny, nx, z, y, x), rn[i % rnsize], c, rn0);
        float m = a / b; out[i] = m + (tv - m) * sqrtf(w);
    }
}
}
"""

SRC = r"""
#ifndef FY
#define FY 16
#endif
#ifndef NT
#define NT 256
#endif
#define FX 64
#define HY (FY + 2 * RAD)
#define HX (FX + 2 * RAD)
#define RNI(yy, xx, gg) (rnplane ? (yy) * X + (xx) : (gg) % rnsize)   // the map is one frame (Y x X) in streaming
#define RS (NT / FX)                               // rows per sweep
#define NO (FY / RS)                               // outputs per thread (rows ty, ty + RS, ...)
extern "C" __global__ void __launch_bounds__(NT) flat_fused(
        const float* __restrict__ t, const float* __restrict__ lo, int nz, int ny, int nx,
        const float* __restrict__ rn, long rnsize, float c, float rn0, int Z, int Y, int X, int zc, float* __restrict__ out) {
    const bool rnplane = rnsize == (long)Y * X;
    __shared__ float SA[HY * HX], SB[HY * HX];
    __shared__ float XA[HY * FX], XB[HY * FX];
    const int y0 = blockIdx.y * FY, x0 = blockIdx.x * FX, zb = blockIdx.z * zc, ze = min(Z, zb + zc);
    const int tid = threadIdx.x, tx = tid % FX, ty = tid / FX;
    float ra[NO][2 * RAD + 1], rb[NO][2 * RAD + 1];
    for (int zz = zb - RAD; zz < ze + RAD; zz++) {
        const int z = (zz >= 0 && zz < Z) ? zz : refl(zz, Z);
        __syncthreads();
        for (int i = tid; i < HY * HX; i += NT) {
            int hx = i % HX, hy = i / HX; int xr = x0 - RAD + hx, yr = y0 - RAD + hy; int xi = (xr >= 0 && xr < X) ? xr : refl(xr, X), yi = (yr >= 0 && yr < Y) ? yr : refl(yr, Y);
            long g = ((long)z * Y + yi) * X + xi;
            float tv = t[g]; float w = weight(tri(lo, nz, ny, nx, z, yi, xi), rn[RNI(yi, xi, g)], c, rn0);
            SA[i] = tv * w; SB[i] = w;
        }
        __syncthreads();
        for (int i = tid; i < HY * FX; i += NT) {
            int qx = i % FX, hy = i / FX; const float* a = SA + hy * HX + qx; const float* b = SB + hy * HX + qx;
            float sa = 0.f, sb = 0.f;
            #pragma unroll
            for (int k = 0; k <= 2 * RAD; k++) { sa += GW[k] * a[k]; sb += GW[k] * b[k]; }
            XA[i] = sa; XB[i] = sb;
        }
        __syncthreads();
        #pragma unroll
        for (int o = 0; o < NO; o++) {
            int yy = ty + RS * o; float sa = 0.f, sb = 0.f;
            #pragma unroll
            for (int k = 0; k <= 2 * RAD; k++) { sa += GW[k] * XA[(yy + k) * FX + tx]; sb += GW[k] * XB[(yy + k) * FX + tx]; }
            #pragma unroll
            for (int k = 0; k < 2 * RAD; k++) { ra[o][k] = ra[o][k + 1]; rb[o][k] = rb[o][k + 1]; }
            ra[o][2 * RAD] = sa; rb[o][2 * RAD] = sb;
        }
        const int zo = zz - RAD;                                             // the plane whose window is now complete
        if (zo < zb) continue;
        #pragma unroll
        for (int o = 0; o < NO; o++) {
            int y = y0 + ty + RS * o, x = x0 + tx; if (y >= Y || x >= X) continue;
            float a = 0.f, b = 0.f;
            #pragma unroll
            for (int k = 0; k <= 2 * RAD; k++) { a += GW[k] * ra[o][k]; b += GW[k] * rb[o][k]; }
            long i = ((long)zo * Y + y) * X + x; float tv = t[i];
            float w = weight(tri(lo, nz, ny, nx, zo, y, x), rn[RNI(y, x, i)], c, rn0);
            float m = a / b; out[i] = m + (tv - m) * sqrtf(w);
        }
    }
}

#undef FY
#undef NO
#undef HY
#define FY 16
#define FX 64
#define HY (FY + 2 * RAD)
#define HX (FX + 2 * RAD)
#define RNI(yy, xx, gg) (rnplane ? (yy) * X + (xx) : (gg) % rnsize)   // the map is one frame (Y x X) in streaming
#define NO 4                                       // outputs per thread (rows ty, ty + 4, ty + 8, ty + 12)
extern "C" __global__ void __launch_bounds__(256) flat_fused_ring(
        const float* __restrict__ t, const float* __restrict__ lo, int nz, int ny, int nx,
        const float* __restrict__ rn, long rnsize, float c, float rn0, int Z, int Y, int X, int zc, float* __restrict__ out) {
    const bool rnplane = rnsize == (long)Y * X;
    __shared__ float SA[HY * HX], SB[HY * HX];
    __shared__ float XA[HY * FX], XB[HY * FX];
    __shared__ float ST[FY * FX];                  // the plane's t at the tile (no halo)
    const int y0 = blockIdx.y * FY, x0 = blockIdx.x * FX, zb = blockIdx.z * zc, ze = min(Z, zb + zc);
    const int tid = threadIdx.x, tx = tid % FX, ty = tid / FX;
    float ra[NO][2 * RAD + 1], rb[NO][2 * RAD + 1];
    float rw[NO][RAD + 1], rt[NO][RAD + 1];        // w and t at the thread's outputs, last RAD + 1 planes
    for (int zz = zb - RAD; zz < ze + RAD; zz++) {
        const int z = (zz >= 0 && zz < Z) ? zz : refl(zz, Z);
        __syncthreads();
        for (int i = tid; i < HY * HX; i += 256) {
            int hx = i % HX, hy = i / HX; int xr = x0 - RAD + hx, yr = y0 - RAD + hy; int xi = (xr >= 0 && xr < X) ? xr : refl(xr, X), yi = (yr >= 0 && yr < Y) ? yr : refl(yr, Y);
            long g = ((long)z * Y + yi) * X + xi;
            float tv = t[g]; float w = weight(tri(lo, nz, ny, nx, z, yi, xi), rn[RNI(yi, xi, g)], c, rn0);
            SA[i] = tv * w; SB[i] = w;
            if (hx >= RAD && hx < RAD + FX && hy >= RAD && hy < RAD + FY) ST[(hy - RAD) * FX + hx - RAD] = tv;
        }
        __syncthreads();
        for (int i = tid; i < HY * FX; i += 256) {
            int qx = i % FX, hy = i / FX; const float* a = SA + hy * HX + qx; const float* b = SB + hy * HX + qx;
            float sa = 0.f, sb = 0.f;
            #pragma unroll
            for (int k = 0; k <= 2 * RAD; k++) { sa += GW[k] * a[k]; sb += GW[k] * b[k]; }
            XA[i] = sa; XB[i] = sb;
        }
        __syncthreads();
        #pragma unroll
        for (int o = 0; o < NO; o++) {
            int yy = ty + 4 * o; float sa = 0.f, sb = 0.f;
            #pragma unroll
            for (int k = 0; k <= 2 * RAD; k++) { sa += GW[k] * XA[(yy + k) * FX + tx]; sb += GW[k] * XB[(yy + k) * FX + tx]; }
            #pragma unroll
            for (int k = 0; k < 2 * RAD; k++) { ra[o][k] = ra[o][k + 1]; rb[o][k] = rb[o][k + 1]; }
            ra[o][2 * RAD] = sa; rb[o][2 * RAD] = sb;
            #pragma unroll
            for (int k = 0; k < RAD; k++) { rw[o][k] = rw[o][k + 1]; rt[o][k] = rt[o][k + 1]; }
            rw[o][RAD] = SB[(yy + RAD) * HX + tx + RAD]; rt[o][RAD] = ST[yy * FX + tx];
        }
        const int zo = zz - RAD;                                             // the plane whose window is now complete
        if (zo < zb) continue;
        #pragma unroll
        for (int o = 0; o < NO; o++) {
            int y = y0 + ty + 4 * o, x = x0 + tx; if (y >= Y || x >= X) continue;
            float a = 0.f, b = 0.f;
            #pragma unroll
            for (int k = 0; k <= 2 * RAD; k++) { a += GW[k] * ra[o][k]; b += GW[k] * rb[o][k]; }
            long i = ((long)zo * Y + y) * X + x; float tv = rt[o][0], w = rw[o][0];
            float m = a / b; out[i] = m + (tv - m) * sqrtf(w);
        }
    }
}
"""
_mod = {}
WF = r"""__device__ __forceinline__ float weight_f(float g, float r, float c, float rn0) {   // = weight(): v0 / v with (e + c) cancelled
    float e = fmaxf(g * g * 0.25f - c, 0.f);
    return fminf(__fdividef(e + rn0 * rn0, fmaxf(e + r * r, 1e-6f * (e + c))), 1.f);
}
"""
RING = [False]                                                               # reuse the plane's w and t at the output: bit-identical but slower (24.1 vs 20.9 ms, register pressure)
FTILE = [(16, 512)]                                                          # rows per block, threads (flat_fused); 512: -5% vs 256, same output
FASTW = [True]                                                               # one division in the weight: (e + rn0^2) / (e + r^2), the (e + c) terms cancel (not bit-identical)
ZCHUNK = [0]                                                                 # planes per block; 0 = the whole slab


def _module():
    d = (cp.cuda.Device().id, FASTW[0], RING[0], FTILE[0])
    if d not in _mod:
        src = _BASE_SRC + SRC
        if FASTW[0]: src = src.replace("weight(", "weight_f(").replace("__device__ __forceinline__ float weight_f(", WF + "__device__ __forceinline__ float weight_unused(", 1)
        m = cp.RawModule(code=src, options=(f"-DFY={FTILE[0][0]}", f"-DNT={FTILE[0][1]}"))                                           # F2's helpers (refl, tri, weight, GW) + the fused kernel
        x = np.arange(-4, 5, dtype=np.float64); g = np.exp(-0.5 * x * x); g /= g.sum()
        cp.ndarray((9,), cp.float32, m.get_global("GW")).set(g.astype(np.float32)); _mod[d] = m
    return _mod[d]


def run(t, rn, c, rn0, out=None):
    t = cp.ascontiguousarray(t, dtype=cp.float32); rn = cp.ascontiguousarray(rn, dtype=cp.float32)
    Z, Y, X = t.shape; nz, ny, nx = Z // 4, Y // 8, X // 8; assert nz >= 1 and ny >= 1 and nx >= 1 and Z >= 5
    lo = FS.box_means(t)                                                       # 4 x 8 x 8 box means (fast kernel)
    out = out if out is not None else cp.empty(t.shape, cp.float32); zc = ZCHUNK[0] or Z
    fy, nt = (16, 256) if RING[0] else FTILE[0]
    _module().get_function("flat_fused_ring" if RING[0] else "flat_fused")(((X + 63) // 64, (Y + fy - 1) // fy, (Z + zc - 1) // zc), (nt,),
        (t, lo, np.int32(nz), np.int32(ny), np.int32(nx), rn, np.int64(rn.size), np.float32(c), np.float32(rn0), np.int32(Z), np.int32(Y), np.int32(X), np.int32(zc), out))
    return out
