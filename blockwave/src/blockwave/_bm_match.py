"""match3: block matching (_bm_fp32.match2) with the search region staged in shared memory.

match2 runs one thread per reference and reads every candidate row from global memory (through L1). Neighbouring threads'
references are STEP voxels apart, so each warp load touches 3-4 cache lines. match3 gives a thread block a tile of 32 x TY
references (x by y, one reference plane), copies the region they search (BZ + 2 Rz planes, rows and columns of the tile
plus R on each side) into shared memory once, coalesced, then runs exactly match2's loops on it. Same summation order,
same visiting order and tie-breaking, so the matches are bit-identical to match2 (checked during development).
Only 4 x 4 x 4 blocks (BZ = 4). An even STEP would give 4-way bank conflicts, so columns are swizzled then.

    from blockwave import _bm_match as M; pos = M.match(x, step=3, R=3, Rz=1, K=8, active=act)
"""
import numpy as np, cupy as cp; from . import _bm_fp32 as L

SRC = r"""
#include <cuda_fp16.h>
#define B 4
#define BZ 4
#define NV 64
#define RL (B + 2 * RR)
#define ND (2 * RR + 1)
#define NZP (BZ + 2 * RZ)
#define NYP (STEP * (TY - 1) + B + 2 * RR)
#define NXP (STEP * 31 + B + 2 * RR)
#if STEP % 2 == 0
#define SW(p) ((p) + ((p) >> 5))
#define NXPP (NXP + NXP / 32 + 1)
#else
#define SW(p) (p)
#define NXPP NXP
#endif
extern "C" {
__global__ void __launch_bounds__(128, MINB) match4(const float* __restrict__ x, int Z, int Y, int X,
                       const int* __restrict__ rz, int nz, const int* __restrict__ ry, int ny, const int* __restrict__ rx, int nx,
                       int Rz, int* __restrict__ out, const unsigned char* __restrict__ active)
{
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x; long nref = (long)nz * ny * nx; if (r >= nref) return;
    if (active && !active[r]) return;                                    // skipped reference (flat tile)
    int ix = r % nx, iy = (r / nx) % ny, iz = r / ((long)nx * ny);
    int z0 = rz[iz], y0 = ry[iy], x0 = rx[ix];
    float ref[NV];
    #pragma unroll
    for (int u = 0; u < NV; u++) ref[u] = x[((long)(z0 + u / 16) * Y + (y0 + (u / 4) % 4)) * X + (x0 + u % 4)];
    float best[KK]; int bi[KK];
    #pragma unroll
    for (int k = 0; k < KK; k++) { best[k] = 3.0e38f; bi[k] = -1; }
    int xs = x0 - RR;                                                    // first voxel of the candidate rows
    for (int dz = -Rz; dz <= Rz; dz++) { int z = z0 + dz; if (z < 0 || z > Z - BZ) continue;
    for (int dy = -RR; dy <= RR; dy++) { int y = y0 + dy; if (y < 0 || y > Y - B) continue;
        float s[ND];
        #pragma unroll
        for (int d = 0; d < ND; d++) s[d] = 0.f;
        #pragma unroll
        for (int a = 0; a < BZ; a++) {
            #pragma unroll
            for (int b = 0; b < B; b++) {
                const float* row = x + ((long)(z + a) * Y + (y + b)) * X;
                float v[RL];
                #pragma unroll
                for (int i = 0; i < RL; i++) { int xi = min(max(xs + i, 0), X - 1); v[i] = row[xi]; }
                #pragma unroll
                for (int d = 0; d < ND; d++) {
                    #pragma unroll
                    for (int c = 0; c < B; c++) { float e = ref[a * 16 + b * 4 + c] - v[d + c]; s[d] += e * e; }
                }
            }
        }
        #pragma unroll
        for (int d = 0; d < ND; d++) {
            int xx = xs + d; if (xx < 0 || xx > X - B) continue;
            float sv = s[d];
            if (sv < best[KK - 1]) {                                     // register-only insertion: same order as match2
                int id = (int)(((long)z * Y + y) * X + xx); bool ins = false;   // once placed, the rest shift down by one
                #pragma unroll
                for (int k = 0; k < KK; k++) { bool lt = ins || sv < best[k]; ins = lt; float tb = best[k]; int ti = bi[k];
                    best[k] = lt ? sv : tb; bi[k] = lt ? id : ti; sv = lt ? tb : sv; id = lt ? ti : id; }
            }
        }
    }}
    #pragma unroll
    for (int k = 0; k < KK; k++) out[r * KK + k] = bi[k];
}


}
extern "C" __global__ void match3(const float* __restrict__ x, int Z, int Y, int X,
                                  const int* __restrict__ rz, int nz, const int* __restrict__ ry, int ny, const int* __restrict__ rx, int nx,
                                  int* __restrict__ out, const unsigned char* __restrict__ active)
{
    extern __shared__ float sm[];
    int ix = blockIdx.x * 32 + (threadIdx.x & 31), iy = blockIdx.y * TY + (threadIdx.x >> 5), iz = blockIdx.z;
    bool valid = ix < nx && iy < ny;
    long r = ((long)iz * ny + iy) * nx + ix;
    bool act = valid && (!active || active[r]);
    if (!__syncthreads_or(act)) return;                                   // whole tile flat: nothing to do
    int xo = rx[blockIdx.x * 32] - RR, yo = ry[blockIdx.y * TY] - RR, zo = rz[iz] - RZ;
    for (int i = threadIdx.x; i < NZP * NYP * NXP; i += blockDim.x) {
        int px = i % NXP, py = (i / NXP) % NYP, pz = i / (NXP * NYP);
        int gx = min(max(xo + px, 0), X - 1), gy = min(max(yo + py, 0), Y - 1), gz = min(max(zo + pz, 0), Z - 1);
        sm[(pz * NYP + py) * NXPP + SW(px)] = x[((long)gz * Y + gy) * X + gx];
    }
    __syncthreads();
    if (!act) return;
    int z0 = rz[iz], y0 = ry[iy], x0 = rx[ix];
    int lx = x0 - xo, ly = y0 - yo;                                       // the reference's corner in the staged region
    float ref[NV];
    #pragma unroll
    for (int u = 0; u < NV; u++) ref[u] = sm[((RZ + u / 16) * NYP + ly + (u / 4) % 4) * NXPP + SW(lx + u % 4)];
    float best[KK]; int bi[KK];
    #pragma unroll
    for (int k = 0; k < KK; k++) { best[k] = 3.0e38f; bi[k] = -1; }
    int xs = x0 - RR;
    for (int dz = -RZ; dz <= RZ; dz++) { int z = z0 + dz; if (z < 0 || z > Z - BZ) continue;
    for (int dy = -RR; dy <= RR; dy++) { int y = y0 + dy; if (y < 0 || y > Y - B) continue;
        float s[ND];
        #pragma unroll
        for (int d = 0; d < ND; d++) s[d] = 0.f;
        #pragma unroll
        for (int a = 0; a < BZ; a++) {
            #pragma unroll
            for (int b = 0; b < B; b++) {
                const float* row = sm + ((RZ + dz + a) * NYP + ly + dy + b) * NXPP;
                float v[RL];
                #pragma unroll
                for (int i = 0; i < RL; i++) v[i] = row[SW(lx - RR + i)];
                #pragma unroll
                for (int d = 0; d < ND; d++) {
                    #pragma unroll
                    for (int c = 0; c < B; c++) { float e = ref[a * 16 + b * 4 + c] - v[d + c]; s[d] += e * e; }
                }
            }
        }
        #pragma unroll
        for (int d = 0; d < ND; d++) {
            int xx = xs + d; if (xx < 0 || xx > X - B) continue;
            float sv = s[d];
            if (sv < best[KK - 1]) {
                int k = KK - 1;
                while (k > 0 && best[k - 1] > sv) { best[k] = best[k - 1]; bi[k] = bi[k - 1]; k--; }
                best[k] = sv; bi[k] = (int)(((long)z * Y + y) * X + xx);
            }
        }
    }}
    #pragma unroll
    for (int k = 0; k < KK; k++) out[r * KK + k] = bi[k];
}

extern "C" __global__ void __launch_bounds__(32 * TY, MINB) match6(const float* __restrict__ x, int Z, int Y, int X,
                                  const int* __restrict__ rz, int nz, const int* __restrict__ ry, int ny, const int* __restrict__ rx, int nx,
                                  int* __restrict__ out, const unsigned char* __restrict__ active)
{
    extern __shared__ float sm[];
    int ix = blockIdx.x * 32 + (threadIdx.x & 31), iy = blockIdx.y * TY + (threadIdx.x >> 5), iz = blockIdx.z;
    bool valid = ix < nx && iy < ny;
    long r = ((long)iz * ny + iy) * nx + ix;
    bool act = valid && (!active || active[r]);
    if (!__syncthreads_or(act)) return;                                   // whole tile flat: nothing to do
    int xo = rx[blockIdx.x * 32] - RR, yo = ry[blockIdx.y * TY] - RR, zo = rz[iz] - RZ;
    for (int i = threadIdx.x; i < NZP * NYP * NXP; i += blockDim.x) {
        int px = i % NXP, py = (i / NXP) % NYP, pz = i / (NXP * NYP);
        int gx = min(max(xo + px, 0), X - 1), gy = min(max(yo + py, 0), Y - 1), gz = min(max(zo + pz, 0), Z - 1);
        sm[(pz * NYP + py) * NXPP + SW(px)] = x[((long)gz * Y + gy) * X + gx];
    }
    __syncthreads();
    if (!act) return;
    int z0 = rz[iz], y0 = ry[iy], x0 = rx[ix];
    int lx = x0 - xo, ly = y0 - yo;                                       // the reference's corner in the staged region
    float ref[NV];
    #pragma unroll
    for (int u = 0; u < NV; u++) ref[u] = sm[((RZ + u / 16) * NYP + ly + (u / 4) % 4) * NXPP + SW(lx + u % 4)];
    float best[KK]; int bi[KK];
    #pragma unroll
    for (int k = 0; k < KK; k++) { best[k] = 3.0e38f; bi[k] = -1; }
    int xs = x0 - RR;
    for (int dz = -RZ; dz <= RZ; dz++) { int z = z0 + dz; if (z < 0 || z > Z - BZ) continue;
    for (int dy = -RR; dy <= RR; dy++) { int y = y0 + dy; if (y < 0 || y > Y - B) continue;
        float s[ND];
        #pragma unroll
        for (int d = 0; d < ND; d++) s[d] = 0.f;
        #pragma unroll
        for (int a = 0; a < BZ; a++) {
            #pragma unroll
            for (int b = 0; b < B; b++) {
                const float* row = sm + ((RZ + dz + a) * NYP + ly + dy + b) * NXPP;
                float v[RL];
                #pragma unroll
                for (int i = 0; i < RL; i++) v[i] = row[SW(lx - RR + i)];
                #pragma unroll
                for (int d = 0; d < ND; d++) {
                    #pragma unroll
                    for (int c = 0; c < B; c++) { float e = ref[a * 16 + b * 4 + c] - v[d + c]; s[d] += e * e; }
                }
            }
        }
        #pragma unroll
        for (int d = 0; d < ND; d++) {
            int xx = xs + d; if (xx < 0 || xx > X - B) continue;
            float sv = s[d];
            if (sv < best[KK - 1]) {
                int id = (int)(((long)z * Y + y) * X + xx); bool ins = false;
                #pragma unroll
                for (int k = 0; k < KK; k++) { bool lt = ins || sv < best[k]; ins = lt; float tb = best[k]; int ti = bi[k];
                    best[k] = lt ? sv : tb; bi[k] = lt ? id : ti; sv = lt ? tb : sv; id = lt ? ti : id; }
            }
        }
    }}
    #pragma unroll
    for (int k = 0; k < KK; k++) out[r * KK + k] = bi[k];
}

// match9: match6 with the staged search region in FP16 (half the shared memory: 4 blocks per SM instead of 2). Distances are
// still summed in FP32, but on inputs rounded to FP16 (~5e-4 relative): not bit-identical to match6.
extern "C" __global__ void __launch_bounds__(32 * TY, MINB) match9(const float* __restrict__ x, int Z, int Y, int X,
                                  const int* __restrict__ rz, int nz, const int* __restrict__ ry, int ny, const int* __restrict__ rx, int nx,
                                  int* __restrict__ out, const unsigned char* __restrict__ active)
{
    extern __shared__ __half smh[];
    int ix = blockIdx.x * 32 + (threadIdx.x & 31), iy = blockIdx.y * TY + (threadIdx.x >> 5), iz = blockIdx.z;
    bool valid = ix < nx && iy < ny;
    long r = ((long)iz * ny + iy) * nx + ix;
    bool act = valid && (!active || active[r]);
    if (!__syncthreads_or(act)) return;                                   // whole tile flat: nothing to do
    int xo = rx[blockIdx.x * 32] - RR, yo = ry[blockIdx.y * TY] - RR, zo = rz[iz] - RZ;
    for (int i = threadIdx.x; i < NZP * NYP * NXP; i += blockDim.x) {
        int px = i % NXP, py = (i / NXP) % NYP, pz = i / (NXP * NYP);
        int gx = min(max(xo + px, 0), X - 1), gy = min(max(yo + py, 0), Y - 1), gz = min(max(zo + pz, 0), Z - 1);
        smh[(pz * NYP + py) * NXPP + SW(px)] = __float2half_rn(x[((long)gz * Y + gy) * X + gx]);
    }
    __syncthreads();
    if (!act) return;
    int z0 = rz[iz], y0 = ry[iy], x0 = rx[ix];
    int lx = x0 - xo, ly = y0 - yo;                                       // the reference's corner in the staged region
    float ref[NV];
    #pragma unroll
    for (int u = 0; u < NV; u++) ref[u] = __half2float(smh[((RZ + u / 16) * NYP + ly + (u / 4) % 4) * NXPP + SW(lx + u % 4)]);
    float best[KK]; int bi[KK];
    #pragma unroll
    for (int k = 0; k < KK; k++) { best[k] = 3.0e38f; bi[k] = -1; }
    int xs = x0 - RR;
    for (int dz = -RZ; dz <= RZ; dz++) { int z = z0 + dz; if (z < 0 || z > Z - BZ) continue;
    for (int dy = -RR; dy <= RR; dy++) { int y = y0 + dy; if (y < 0 || y > Y - B) continue;
        float s[ND];
        #pragma unroll
        for (int d = 0; d < ND; d++) s[d] = 0.f;
        #pragma unroll
        for (int a = 0; a < BZ; a++) {
            #pragma unroll
            for (int b = 0; b < B; b++) {
                const __half* row = smh + ((RZ + dz + a) * NYP + ly + dy + b) * NXPP;
                float v[RL];
                #pragma unroll
                for (int i = 0; i < RL; i++) v[i] = __half2float(row[SW(lx - RR + i)]);
                #pragma unroll
                for (int d = 0; d < ND; d++) {
                    #pragma unroll
                    for (int c = 0; c < B; c++) { float e = ref[a * 16 + b * 4 + c] - v[d + c]; s[d] += e * e; }
                }
            }
        }
        #pragma unroll
        for (int d = 0; d < ND; d++) {
            int xx = xs + d; if (xx < 0 || xx > X - B) continue;
            float sv = s[d];
            if (sv < best[KK - 1]) {
                int id = (int)(((long)z * Y + y) * X + xx); bool ins = false;
                #pragma unroll
                for (int k = 0; k < KK; k++) { bool lt = ins || sv < best[k]; ins = lt; float tb = best[k]; int ti = bi[k];
                    best[k] = lt ? sv : tb; bi[k] = lt ? id : ti; sv = lt ? tb : sv; id = lt ? ti : id; }
            }
        }
    }}
    #pragma unroll
    for (int k = 0; k < KK; k++) out[r * KK + k] = bi[k];
}

// match8: match6 ranking by |c|^2 - 2 r.c (|r|^2 is the same for every candidate of a reference), with |c|^2 the 4 x 4 x 4
// box sum of x^2 at each block corner (boxsq_z, once per volume): one FMA per voxel and shift instead of a subtract and an
// FMA. Not bit-identical to match6 (a different float sum): equal distances in exact arithmetic can rank differently.
extern "C" __global__ void __launch_bounds__(32 * TY, MINB) match8(const float* __restrict__ x, const float* __restrict__ s2b, int Z, int Y, int X,
                                  const int* __restrict__ rz, int nz, const int* __restrict__ ry, int ny, const int* __restrict__ rx, int nx,
                                  int* __restrict__ out, const unsigned char* __restrict__ active)
{
    extern __shared__ float sm[];
    int ix = blockIdx.x * 32 + (threadIdx.x & 31), iy = blockIdx.y * TY + (threadIdx.x >> 5), iz = blockIdx.z;
    bool valid = ix < nx && iy < ny;
    long r = ((long)iz * ny + iy) * nx + ix;
    bool act = valid && (!active || active[r]);
    if (!__syncthreads_or(act)) return;                                   // whole tile flat: nothing to do
    int xo = rx[blockIdx.x * 32] - RR, yo = ry[blockIdx.y * TY] - RR, zo = rz[iz] - RZ;
    for (int i = threadIdx.x; i < NZP * NYP * NXP; i += blockDim.x) {
        int px = i % NXP, py = (i / NXP) % NYP, pz = i / (NXP * NYP);
        int gx = min(max(xo + px, 0), X - 1), gy = min(max(yo + py, 0), Y - 1), gz = min(max(zo + pz, 0), Z - 1);
        sm[(pz * NYP + py) * NXPP + SW(px)] = x[((long)gz * Y + gy) * X + gx];
    }
    __syncthreads();
    if (!act) return;
    int z0 = rz[iz], y0 = ry[iy], x0 = rx[ix];
    int lx = x0 - xo, ly = y0 - yo;                                       // the reference's corner in the staged region
    float ref[NV];
    #pragma unroll
    for (int u = 0; u < NV; u++) ref[u] = 2.f * sm[((RZ + u / 16) * NYP + ly + (u / 4) % 4) * NXPP + SW(lx + u % 4)];
    float best[KK]; int bi[KK];
    #pragma unroll
    for (int k = 0; k < KK; k++) { best[k] = 3.0e38f; bi[k] = -1; }
    int xs = x0 - RR;
    for (int dz = -RZ; dz <= RZ; dz++) { int z = z0 + dz; if (z < 0 || z > Z - BZ) continue;
    for (int dy = -RR; dy <= RR; dy++) { int y = y0 + dy; if (y < 0 || y > Y - B) continue;
        const float* srow = s2b + ((long)(z + 3) * Y + (y + 3)) * X + 3;   // |c|^2 at each candidate corner, loaded first
        float c2[ND];                                                       // (their latency hides behind the dot products)
        #pragma unroll
        for (int d = 0; d < ND; d++) c2[d] = srow[min(max(xs + d, 0), X - B)];
        float s[ND];
        #pragma unroll
        for (int d = 0; d < ND; d++) s[d] = 0.f;
        #pragma unroll
        for (int a = 0; a < BZ; a++) {
            #pragma unroll
            for (int b = 0; b < B; b++) {
                const float* row = sm + ((RZ + dz + a) * NYP + ly + dy + b) * NXPP;
                float v[RL];
                #pragma unroll
                for (int i = 0; i < RL; i++) v[i] = row[SW(lx - RR + i)];
                #pragma unroll
                for (int d = 0; d < ND; d++) {
                    #pragma unroll
                    for (int c = 0; c < B; c++) s[d] = fmaf(ref[a * 16 + b * 4 + c], v[d + c], s[d]);
                }
            }
        }
        #pragma unroll
        for (int d = 0; d < ND; d++) {
            int xx = xs + d; if (xx < 0 || xx > X - B) continue;
            float sv = c2[d] - s[d];                                      // |r - c|^2 - |r|^2
            if (sv < best[KK - 1]) {
                int id = (int)(((long)z * Y + y) * X + xx); bool ins = false;
                #pragma unroll
                for (int k = 0; k < KK; k++) { bool lt = ins || sv < best[k]; ins = lt; float tb = best[k]; int ti = bi[k];
                    best[k] = lt ? sv : tb; bi[k] = lt ? id : ti; sv = lt ? tb : sv; id = lt ? ti : id; }
            }
        }
    }}
    #pragma unroll
    for (int k = 0; k < KK; k++) out[r * KK + k] = bi[k];
}
"""
_k = {}
TY = [4]
MINB = [3]


def match4(xm, step=3, R=3, Rz=1, K=8, active=None, out=None, BZ=4, zstep=None, minb=None):
    """match2 with register-only top-K insertion and capped registers (__launch_bounds__(128, MINB)); same matches"""
    minb = minb or MINB[0]; key = (cp.cuda.Device().id, "m4", K, R, BZ, minb)
    if key not in _k:
        _k[key] = cp.RawKernel(SRC, "match4", options=("--use_fast_math", f"-DKK={K}", f"-DRR={R}", f"-DRZ={Rz}", "-DSTEP=3", "-DTY=4", f"-DMINB={minb}", f"-DBZ_={BZ}"))
    kern = _k[key]; Z, Y, X = xm.shape; rz, ry, rx = L.ref_grid(xm.shape, step, BZ, zstep); nref = len(rz) * len(ry) * len(rx)
    pos = out if out is not None else cp.empty(nref * K, cp.int32)
    kern(((nref + 127) // 128,), (128,), (xm, np.int32(Z), np.int32(Y), np.int32(X), rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)),
                                       np.int32(Rz), pos, active if active is not None else np.uint64(0)))
    return pos


def _kernel(K, R, Rz, step, ty):
    key = (cp.cuda.Device().id, K, R, Rz, step, ty)
    if key not in _k:
        kern = cp.RawKernel(SRC, "match3", options=("--use_fast_math", f"-DKK={K}", f"-DRR={R}", f"-DRZ={Rz}", f"-DSTEP={step}", f"-DTY={ty}"))
        nxp = step * 31 + 4 + 2 * R; nxpp = nxp + nxp // 32 + 1 if step % 2 == 0 else nxp
        smem = (4 + 2 * Rz) * (step * (ty - 1) + 4 + 2 * R) * nxpp * 4
        kern.max_dynamic_shared_size_bytes = smem
        _k[key] = (kern, smem)
    return _k[key]


def supported(BZ=4, zstep=None, step=3):
    return BZ == 4 and (zstep is None or zstep == step)


def match(xm, step=3, R=3, Rz=1, K=8, active=None, out=None, BZ=4, zstep=None):
    """pos (int32, nref x K) for match_on array xm; same as _bm_fp32.match2 for 4 x 4 x 4 blocks"""
    assert supported(BZ, zstep, step) and xm.dtype == cp.float32 and xm.flags.c_contiguous
    Z, Y, X = xm.shape; rz, ry, rx = L.ref_grid(xm.shape, step, 4, zstep); ty = TY[0]
    kern, smem = _kernel(K, R, Rz, step, ty)
    nref = len(rz) * len(ry) * len(rx); pos = out if out is not None else cp.empty(nref * K, cp.int32)
    kern(((len(rx) + 31) // 32, (len(ry) + ty - 1) // ty, len(rz)), (32 * ty,),
         (xm, np.int32(Z), np.int32(Y), np.int32(X), rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)),
          pos, active if active is not None else np.uint64(0)), shared_mem=smem)
    return pos


# ---------------------------------------------------------------- match5: SSD as sum(v^2) - 2 sum(r v)
# ||r - v||^2 = ||r||^2 + ||v||^2 - 2 r.v; ||r||^2 is the same for every candidate of a reference, so candidates are ranked
# by S2[v] - 2 r.v, with S2 (the 4 x 4 x 4 box sum of x^2 at every block corner) computed once per volume. The inner loop is
# then one FMA per voxel and shift instead of a subtract and an FMA. Not bit-identical to match2 (float rounding of a
# different sum): checked during development (share of identical matches, crop scores).
SRC5 = r"""
#define B 4
#define BZ 4
#define NV 64
#define RL (B + 2 * RR)
#define ND (2 * RR + 1)
extern "C" {
// backward 4 x 4 x 4 box sum of x^2 (S2b[p] = sum over p - (0..3)^3), one block per 8 x 64 column walking z (as divide_z)
__global__ void __launch_bounds__(256) boxsq_z(const float* __restrict__ x, float* __restrict__ out, int Z, int Y, int X) {
    __shared__ float P[11 * 67];
    __shared__ float Q[11 * 64];
    int y0 = blockIdx.y * 8, x0 = blockIdx.x * 64; int t = threadIdx.x, tx = t % 64, ty0 = t / 64;
    float h0[4] = {0.f, 0.f, 0.f, 0.f}, h1[4] = {0.f, 0.f, 0.f, 0.f};
    for (int z = 0; z < Z; z++) {
        __syncthreads();
        for (int i = t; i < 11 * 67; i += 256) {
            int ax = i % 67, ay = i / 67, gy = y0 - 3 + ay, gx = x0 - 3 + ax;
            float v = (gy >= 0 && gy < Y && gx >= 0 && gx < X) ? x[((long)z * Y + gy) * X + gx] : 0.f; P[i] = v * v;
        }
        __syncthreads();
        for (int i = t; i < 11 * 64; i += 256) { int qx = i % 64, qy = i / 64; const float* a = P + qy * 67 + qx; Q[i] = ((a[3] + a[2]) + a[1]) + a[0]; }
        __syncthreads();
        const float* b0 = Q + ty0 * 64 + tx; const float* b1 = Q + (ty0 + 4) * 64 + tx;
        float s0 = ((b0[3 * 64] + b0[2 * 64]) + b0[64]) + b0[0], s1 = ((b1[3 * 64] + b1[2 * 64]) + b1[64]) + b1[0];
        h0[0] = h0[1]; h0[1] = h0[2]; h0[2] = h0[3]; h0[3] = s0; h1[0] = h1[1]; h1[1] = h1[2]; h1[2] = h1[3]; h1[3] = s1;
        int gx = x0 + tx, gy0 = y0 + ty0, gy1 = gy0 + 4;
        if (gx < X) {
            if (gy0 < Y) out[((long)z * Y + gy0) * X + gx] = ((h0[3] + h0[2]) + h0[1]) + h0[0];
            if (gy1 < Y) out[((long)z * Y + gy1) * X + gx] = ((h1[3] + h1[2]) + h1[1]) + h1[0];
        }
    }
}
__global__ void __launch_bounds__(128, MINB) match5(const float* __restrict__ x, const float* __restrict__ s2b, int Z, int Y, int X,
                       const int* __restrict__ rz, int nz, const int* __restrict__ ry, int ny, const int* __restrict__ rx, int nx,
                       int Rz, int* __restrict__ out, const unsigned char* __restrict__ active)
{
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x; long nref = (long)nz * ny * nx; if (r >= nref) return;
    if (active && !active[r]) return;
    int ix = r % nx, iy = (r / nx) % ny, iz = r / ((long)nx * ny);
    int z0 = rz[iz], y0 = ry[iy], x0 = rx[ix];
    float ref[NV];
    #pragma unroll
    for (int u = 0; u < NV; u++) ref[u] = 2.f * x[((long)(z0 + u / 16) * Y + (y0 + (u / 4) % 4)) * X + (x0 + u % 4)];   // 2 r
    float best[KK]; int bi[KK];
    #pragma unroll
    for (int k = 0; k < KK; k++) { best[k] = 3.0e38f; bi[k] = -1; }
    int xs = x0 - RR;
    for (int dz = -Rz; dz <= Rz; dz++) { int z = z0 + dz; if (z < 0 || z > Z - BZ) continue;
    for (int dy = -RR; dy <= RR; dy++) { int y = y0 + dy; if (y < 0 || y > Y - B) continue;
        float s[ND];
        #pragma unroll
        for (int d = 0; d < ND; d++) s[d] = 0.f;
        #pragma unroll
        for (int a = 0; a < BZ; a++) {
            #pragma unroll
            for (int b = 0; b < B; b++) {
                const float* row = x + ((long)(z + a) * Y + (y + b)) * X;
                float v[RL];
                #pragma unroll
                for (int i = 0; i < RL; i++) { int xi = min(max(xs + i, 0), X - 1); v[i] = row[xi]; }
                #pragma unroll
                for (int d = 0; d < ND; d++) {
                    #pragma unroll
                    for (int c = 0; c < B; c++) s[d] = fmaf(ref[a * 16 + b * 4 + c], v[d + c], s[d]);
                }
            }
        }
        const float* srow = s2b + ((long)(z + 3) * Y + (y + 3)) * X + 3;
        #pragma unroll
        for (int d = 0; d < ND; d++) {
            int xx = xs + d; if (xx < 0 || xx > X - B) continue;
            float sv = srow[xx] - s[d];
            if (sv < best[KK - 1]) {
                int id = (int)(((long)z * Y + y) * X + xx); bool ins = false;
                #pragma unroll
                for (int k = 0; k < KK; k++) { bool lt = ins || sv < best[k]; ins = lt; float tb = best[k]; int ti = bi[k];
                    best[k] = lt ? sv : tb; bi[k] = lt ? id : ti; sv = lt ? tb : sv; id = lt ? ti : id; }
            }
        }
    }}
    #pragma unroll
    for (int k = 0; k < KK; k++) out[r * KK + k] = bi[k];
}
}
"""


def boxsq(x, out=None):
    d = ("bsq", cp.cuda.Device().id)
    if d not in _k: _k[d] = cp.RawModule(code=SRC5, options=("--use_fast_math", "-DKK=8", "-DRR=3", "-DMINB=2")).get_function("boxsq_z")
    Z, Y, X = x.shape; out = out if out is not None else cp.empty(x.shape, cp.float32)
    _k[d](((X + 63) // 64, (Y + 7) // 8), (256,), (x, out, np.int32(Z), np.int32(Y), np.int32(X)))
    return out


def match5(xm, step=3, R=3, Rz=1, K=8, active=None, out=None, BZ=4, zstep=None, minb=2, s2b=None):
    """as match4, ranking by S2 - 2 r.v (see SRC5)"""
    assert BZ == 4
    key = (cp.cuda.Device().id, "m5", K, R, minb)
    if key not in _k:
        _k[key] = cp.RawModule(code=SRC5, options=("--use_fast_math", f"-DKK={K}", f"-DRR={R}", f"-DMINB={minb}")).get_function("match5")
    s2b = s2b if s2b is not None else boxsq(xm)
    kern = _k[key]; Z, Y, X = xm.shape; rz, ry, rx = L.ref_grid(xm.shape, step, BZ, zstep); nref = len(rz) * len(ry) * len(rx)
    pos = out if out is not None else cp.empty(nref * K, cp.int32)
    kern(((nref + 127) // 128,), (128,), (xm, s2b, np.int32(Z), np.int32(Y), np.int32(X), rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)),
                                       np.int32(Rz), pos, active if active is not None else np.uint64(0)))
    return pos


def match8(xm, step=3, R=3, Rz=1, K=8, active=None, out=None, BZ=4, zstep=None, ty=4, minb=2, s2b=None):
    """match6 ranking by |c|^2 - 2 r.c (see the note above match8 in SRC): about 40% fewer inner-loop instructions"""
    assert supported(BZ, zstep, step) and xm.dtype == cp.float32 and xm.flags.c_contiguous
    Z, Y, X = xm.shape; rz, ry, rx = L.ref_grid(xm.shape, step, 4, zstep)
    key = (cp.cuda.Device().id, "m8", K, R, Rz, step, ty, minb)
    if key not in _k:
        kern = cp.RawKernel(SRC, "match8", options=("--use_fast_math", f"-DKK={K}", f"-DRR={R}", f"-DRZ={Rz}", f"-DSTEP={step}", f"-DTY={ty}", f"-DMINB={minb}"))
        nxp = step * 31 + 4 + 2 * R; nxpp = nxp + nxp // 32 + 1 if step % 2 == 0 else nxp
        smem = (4 + 2 * Rz) * (step * (ty - 1) + 4 + 2 * R) * nxpp * 4
        kern.max_dynamic_shared_size_bytes = smem; _k[key] = (kern, smem)
    kern, smem = _k[key]
    s2b = s2b if s2b is not None else boxsq(xm)
    nref = len(rz) * len(ry) * len(rx); pos = out if out is not None else cp.empty(nref * K, cp.int32)
    kern(((len(rx) + 31) // 32, (len(ry) + ty - 1) // ty, len(rz)), (32 * ty,),
         (xm, s2b, np.int32(Z), np.int32(Y), np.int32(X), rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)),
          pos, active if active is not None else np.uint64(0)), shared_mem=smem)
    return pos


def match9(xm, step=3, R=3, Rz=1, K=8, active=None, out=None, BZ=4, zstep=None, ty=4, minb=4):
    """match6 with the search region staged in FP16 (see the note above match9 in SRC)"""
    assert supported(BZ, zstep, step) and xm.dtype == cp.float32 and xm.flags.c_contiguous
    Z, Y, X = xm.shape; rz, ry, rx = L.ref_grid(xm.shape, step, 4, zstep)
    key = (cp.cuda.Device().id, "m9", K, R, Rz, step, ty, minb)
    if key not in _k:
        kern = cp.RawKernel(SRC, "match9", options=("--use_fast_math", f"-DKK={K}", f"-DRR={R}", f"-DRZ={Rz}", f"-DSTEP={step}", f"-DTY={ty}", f"-DMINB={minb}"))
        nxp = step * 31 + 4 + 2 * R; nxpp = nxp + nxp // 32 + 1 if step % 2 == 0 else nxp
        smem = (4 + 2 * Rz) * (step * (ty - 1) + 4 + 2 * R) * nxpp * 2
        kern.max_dynamic_shared_size_bytes = smem; _k[key] = (kern, smem)
    kern, smem = _k[key]
    nref = len(rz) * len(ry) * len(rx); pos = out if out is not None else cp.empty(nref * K, cp.int32)
    kern(((len(rx) + 31) // 32, (len(ry) + ty - 1) // ty, len(rz)), (32 * ty,),
         (xm, np.int32(Z), np.int32(Y), np.int32(X), rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)),
          pos, active if active is not None else np.uint64(0)), shared_mem=smem)
    return pos


def match6(xm, step=3, R=3, Rz=1, K=8, active=None, out=None, BZ=4, zstep=None, ty=4, minb=2):
    """match3 (search region in shared memory) with match4's register-only insertion: bit-identical to match2"""
    assert supported(BZ, zstep, step) and xm.dtype == cp.float32 and xm.flags.c_contiguous
    Z, Y, X = xm.shape; rz, ry, rx = L.ref_grid(xm.shape, step, 4, zstep)
    key = (cp.cuda.Device().id, "m6", K, R, Rz, step, ty, minb)
    if key not in _k:
        kern = cp.RawKernel(SRC, "match6", options=("--use_fast_math", f"-DKK={K}", f"-DRR={R}", f"-DRZ={Rz}", f"-DSTEP={step}", f"-DTY={ty}", f"-DMINB={minb}"))
        nxp = step * 31 + 4 + 2 * R; nxpp = nxp + nxp // 32 + 1 if step % 2 == 0 else nxp
        smem = (4 + 2 * Rz) * (step * (ty - 1) + 4 + 2 * R) * nxpp * 4
        kern.max_dynamic_shared_size_bytes = smem; _k[key] = (kern, smem)
    kern, smem = _k[key]
    nref = len(rz) * len(ry) * len(rx); pos = out if out is not None else cp.empty(nref * K, cp.int32)
    kern(((len(rx) + 31) // 32, (len(ry) + ty - 1) // ty, len(rz)), (32 * ty,),
         (xm, np.int32(Z), np.int32(Y), np.int32(X), rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)),
          pos, active if active is not None else np.uint64(0)), shared_mem=smem)
    return pos


# ---------------------------------------------------------------- match7: one reference on 4 threads (search rows split)
# match4 runs one reference per thread through all (2 Rz + 1) x (2 R + 1) search rows: long serial work at low occupancy.
# Here 4 neighbouring lanes share a reference; lane part p takes the search rows (dz, dy) with flat index i % 4 == p, keeping
# its own top-K in registers, and the 4 lists are merged by shuffles. Ties are broken by visiting order exactly as in match2
# (a candidate visited earlier wins a tie), so the matches are bit-identical (checked during development).
SRC7 = r"""
#define B 4
#define BZ 4
#define NV 64
#define RL (B + 2 * RR)
#define ND (2 * RR + 1)
extern "C" __global__ void __launch_bounds__(128, MINB) match7(const float* __restrict__ x, int Z, int Y, int X,
                       const int* __restrict__ rz, int nz, const int* __restrict__ ry, int ny, const int* __restrict__ rx, int nx,
                       int Rz, int* __restrict__ out, const unsigned char* __restrict__ active)
{
    long g = ((long)blockIdx.x * blockDim.x + threadIdx.x); long r = g >> 2; int part = g & 3; long nref = (long)nz * ny * nx;
    bool live = r < nref && (!active || active[r]);
    unsigned grp = 0xfu << (threadIdx.x & 28);                            // the 4 lanes of this reference
    if (__all_sync(0xffffffff, !live)) return;
    float best[KK]; int bi[KK]; int ord[KK];                              // ord: visiting order (search row index * ND + d)
    #pragma unroll
    for (int k = 0; k < KK; k++) { best[k] = 3.0e38f; bi[k] = -1; ord[k] = 0x7fffffff; }
    if (live) {
        int ix = r % nx, iy = (r / nx) % ny, iz = r / ((long)nx * ny);
        int z0 = rz[iz], y0 = ry[iy], x0 = rx[ix];
        float ref[NV];
        #pragma unroll
        for (int u = 0; u < NV; u++) ref[u] = x[((long)(z0 + u / 16) * Y + (y0 + (u / 4) % 4)) * X + (x0 + u % 4)];
        int xs = x0 - RR, nrow = (2 * Rz + 1) * (2 * RR + 1);
        for (int row = part; row < nrow; row += 4) {
            int dz = row / (2 * RR + 1) - Rz, dy = row % (2 * RR + 1) - RR;
            int z = z0 + dz, y = y0 + dy; if (z < 0 || z > Z - BZ || y < 0 || y > Y - B) continue;
            float s[ND];
            #pragma unroll
            for (int d = 0; d < ND; d++) s[d] = 0.f;
            #pragma unroll
            for (int a = 0; a < BZ; a++) {
                #pragma unroll
                for (int b = 0; b < B; b++) {
                    const float* rw = x + ((long)(z + a) * Y + (y + b)) * X;
                    float v[RL];
                    #pragma unroll
                    for (int i = 0; i < RL; i++) { int xi = min(max(xs + i, 0), X - 1); v[i] = rw[xi]; }
                    #pragma unroll
                    for (int d = 0; d < ND; d++) {
                        #pragma unroll
                        for (int c = 0; c < B; c++) { float e = ref[a * 16 + b * 4 + c] - v[d + c]; s[d] += e * e; }
                    }
                }
            }
            #pragma unroll
            for (int d = 0; d < ND; d++) {
                int xx = xs + d; if (xx < 0 || xx > X - B) continue;
                float sv = s[d];
                if (sv < best[KK - 1]) {                                     // within one lane, visits are in order: strict < as match2
                    int id = (int)(((long)z * Y + y) * X + xx), od = row * ND + d; bool ins = false;
                    #pragma unroll
                    for (int k = 0; k < KK; k++) { bool lt = ins || sv < best[k]; ins = lt;
                        float tb = best[k]; int ti = bi[k], to = ord[k];
                        best[k] = lt ? sv : tb; bi[k] = lt ? id : ti; ord[k] = lt ? od : to; sv = lt ? tb : sv; id = lt ? ti : id; od = lt ? to : od; }
                }
            }
        }
    }
    // merge: partner lists inserted with ties broken by visiting order (smaller ord first) -> the sequential result
    #pragma unroll
    for (int w = 1; w <= 2; w <<= 1) {
        float pb[KK]; int pi[KK], po[KK];
        #pragma unroll
        for (int k = 0; k < KK; k++) { pb[k] = __shfl_xor_sync(0xffffffff, best[k], w); pi[k] = __shfl_xor_sync(0xffffffff, bi[k], w); po[k] = __shfl_xor_sync(0xffffffff, ord[k], w); }
        #pragma unroll
        for (int m = 0; m < KK; m++) {
            float sv = pb[m]; int id = pi[m], od = po[m]; bool ins = false;
            #pragma unroll
            for (int k = 0; k < KK; k++) { bool lt = ins || sv < best[k] || (sv == best[k] && od < ord[k]); ins = lt;
                float tb = best[k]; int ti = bi[k], to = ord[k];
                best[k] = lt ? sv : tb; bi[k] = lt ? id : ti; ord[k] = lt ? od : to; sv = lt ? tb : sv; id = lt ? ti : id; od = lt ? to : od; }
        }
    }
    if (live && part == 0) {
        #pragma unroll
        for (int k = 0; k < KK; k++) out[r * KK + k] = bi[k];
    }
}
"""


def match7(xm, step=3, R=3, Rz=1, K=8, active=None, out=None, BZ=4, zstep=None, minb=2):
    assert BZ == 4
    key = (cp.cuda.Device().id, "m7", K, R, minb)
    if key not in _k:
        _k[key] = cp.RawKernel(SRC7, "match7", options=("--use_fast_math", f"-DKK={K}", f"-DRR={R}", f"-DMINB={minb}"))
    kern = _k[key]; Z, Y, X = xm.shape; rz, ry, rx = L.ref_grid(xm.shape, step, BZ, zstep); nref = len(rz) * len(ry) * len(rx)
    pos = out if out is not None else cp.empty(nref * K, cp.int32)
    kern(((4 * nref + 127) // 128,), (128,), (xm, np.int32(Z), np.int32(Y), np.int32(X), rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)),
                                           np.int32(Rz), pos, active if active is not None else np.uint64(0)))
    return pos
