"""_bm_tc's tensor-core filter with the outputs summed in shared memory first (filter_tcs), and match4 for the matching.

In filter_tc, 58% of the time was its atomic adds to global memory (ptx_ablate.py: 0.113 -> 0.048 s per 128-plane pass
with the num atomics off). Each reference group writes 8 x 64 voxel sums plus 8 weights, about 19 global atomics per voxel
per pass. Here a thread block takes a tile of TZ x TY x TX neighbouring references; every block their groups can touch lies
in the tile's footprint (the references plus the search range), so the sums go to shared memory (fast atomics) and the
footprint is added to global memory once at the end, skipping zeros: about 4-5x fewer global atomics at step 3, R 3, Rz 1.
The sums are the same but in a different order, so results differ from _bm_tc in the last bits.

    from blockwave import _bm_tcs as PS; d = PS.denoise(x, sigma, R=3, Rz=1, K=8, step=3, rematch=False, active=..., fill=...)
"""
import numpy as np, cupy as cp
from . import _bm_fp32 as L; from . import _bm_tc as P; from . import _bm_match as M; from . import _bm_divide as DF; from . import flat as FS

SRC = r"""
#ifndef MINBLK
#define MINBLK 1
#endif
#ifndef YC
#define YC Y                                                                   // frame height and width: compile-time constants (-DYC, -DXC) make the
#define XC X                                                                   // divisions of match positions multiplies (~2-4% of the filter's time)
#endif
#define NZP (STEPZ * (TZ - 1) + 4 + 2 * RZ)
#define NYP (STEP * (TY - 1) + 4 + 2 * RR)
#define NXP (STEP * (TX - 1) + 4 + 2 * RR)
#ifdef NXQPAD
#define NXQ NXQPAD                                                             // row stride, padded so rows y and y + 1 of a block use disjoint banks
#else
#define NXQ (NXP | 1)
#endif
#define NSM (NZP * NYP * NXQ)
#ifdef SDCOMPACT                                                            // weights only land on block corners: corner-range array
#define SDY (NYP - 3)
#define SDX (NXP - 3)
#define SDN ((NZP - 3) * SDY * SDX)
#define DI(z, y, x) (((z) * SDY + (y)) * SDX + (x))
#define DIN(z, y, x) ((z) < NZP - 3 && (y) < SDY && (x) < SDX)
#else
#define SDN NSM
#define DI(z, y, x) (((z) * NYP + (y)) * NXQ + (x))
#define DIN(z, y, x) true
#endif
extern "C" __global__ void __launch_bounds__(32 * NW, MINBLK) filter_tcs(
        const float* __restrict__ x, const float* __restrict__ pilot, const int* __restrict__ pos,
        const int* __restrict__ rz, int nz, const int* __restrict__ ry, int ny, const int* __restrict__ rx, int nx,
        int Z, int Y, int X, float sigma, float lam, float* __restrict__ num, float* __restrict__ den,
        const unsigned char* __restrict__ active, const unsigned* __restrict__ tab, float scale) {
#ifdef INTACC
    __shared__ int snum[NSM]; __shared__ float sden[SDN];                 // values in fixed point (value * scale, native integer shared atomics); weights stay float (few, and small)
    const float inv = 1.f / scale;
#define ACC(p, v) atomicAdd(p, __float2int_rn((v) * scale))
#define VAL(a) ((float)(a) * inv)
#else
    __shared__ float snum[NSM], sden[SDN];
#define ACC(p, v) atomicAdd(p, v)
#define VAL(a) (a)
#endif
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int iz0 = blockIdx.z * TZ, iy0 = blockIdx.y * TY, ix0 = blockIdx.x * TX;
    bool any = false;
    for (int t = threadIdx.x; t < TZ * TY * TX; t += 32 * NW) {
        int a = t / (TY * TX), b = (t / TX) % TY, cc = t % TX, iz = iz0 + a, iy = iy0 + b, ix = ix0 + cc;
        if (iz < nz && iy < ny && ix < nx && (!active || active[((long)iz * ny + iy) * nx + ix])) any = true;
    }
    if (!__syncthreads_or(any)) return;
    for (int t = threadIdx.x; t < NSM; t += 32 * NW) { snum[t] = 0; if (t < SDN) sden[t] = 0.f; }
    const int zo = rz[iz0] - RZ, yo = ry[iy0] - RR, xo = rx[ix0] - RR;
    const long YX = (long)Y * X;
    unsigned CXY[4], CXYT[4], ZT[2][4][2], ZZ[2][4][2];
    const unsigned* tb = tab + lane * 40;
    #pragma unroll
    for (int i = 0; i < 4; i++) { CXY[i] = tb[i]; CXYT[i] = tb[4 + i]; }
    #pragma unroll
    for (int s = 0; s < 2; s++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int h = 0; h < 2; h++) { ZT[s][j][h] = tb[8 + s * 8 + j * 2 + h]; ZZ[s][j][h] = tb[24 + s * 8 + j * 2 + h]; }
    const int g = lane >> 2, m = lane & 3;
    const int off_in = (m >> 1) * X + 2 * (m & 1);
    const int lo_out = (lane >> 4) * NXQ + ((lane >> 2) & 3);
    const float R512 = 22.62741699796952f;
    __syncthreads();
    for (int t = wid; t < TZ * TY * TX; t += NW) {
        int a = t / (TY * TX), b = (t / TX) % TY, cc = t % TX, iz = iz0 + a, iy = iy0 + b, ix = ix0 + cc;
        if (iz >= nz || iy >= ny || ix >= nx) continue;
        long r = ((long)iz * ny + iy) * nx + ix;
        if (active && !active[r]) continue;                                  // warp-uniform
        float U[4][4], c; fwd(x, (long)pos[r * 8 + g] + off_in, X, YX, lane, CXY, ZT, U, c);
        float acc = 0.f, dcv = 0.f;
        if (pilot) {
            float Pp[4][4], cq; fwd(pilot, (long)pos[r * 8 + g] + off_in, X, YX, lane, CXY, ZT, Pp, cq);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    bool dc = (lane == 0 && j == 0 && e == 0);
                    float pv = Pp[j][e] + (dc ? cq * R512 : 0.f), uv = U[j][e] + (dc ? c * R512 : 0.f);
                    float P2 = pv * pv, W = P2 / (P2 + sigma * sigma); uv *= W; acc += W * W;
                    if (dc) { dcv = uv; uv = 0.f; }
                    U[j][e] = uv;
                }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    bool dc = (lane == 0 && j == 0 && e == 0);
                    bool keep = fabsf(U[j][e]) > lam * sigma || dc; acc += keep ? 1.f : 0.f;
                    if (dc) { dcv = U[j][e] + c * R512; U[j][e] = 0.f; } else if (!keep) U[j][e] = 0.f;
                }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        float w = 1.f / fmaxf(acc, 1e-3f);
        float add = __shfl_sync(0xffffffff, dcv, 0) / R512;
        float V[4][4];
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            unsigned A[4] = {pk(U[2 * s][0], U[2 * s][1]), pk(U[2 * s][2], U[2 * s][3]), pk(U[2 * s + 1][0], U[2 * s + 1][1]), pk(U[2 * s + 1][2], U[2 * s + 1][3])};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (s == 0) mma(V[j], A, ZZ[0][j][0], ZZ[0][j][1], 0.f, 0.f, 0.f, 0.f);
                else        mma(V[j], A, ZZ[1][j][0], ZZ[1][j][1], V[j][0], V[j][1], V[j][2], V[j][3]);
            }
        }
        int q[2], qd[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {                                        // the block's corner in the footprint
            int p = pos[r * 8 + 2 * m + h]; int pz = p / (YC * XC), py = (p / XC) % YC, px = p % XC;
            q[h] = ((pz - zo) * NYP + (py - yo)) * NXQ + (px - xo); qd[h] = DI(pz - zo, py - yo, px - xo);
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float Dp[4]; mma(Dp, CXYT, trans(pk(V[j][0], V[j][1])), trans(pk(V[j][2], V[j][3])), add, add, add, add);
            int o = j * NYP * NXQ + lo_out;
            ACC(&snum[q[0] + o], Dp[0] * w);           ACC(&snum[q[1] + o], Dp[1] * w);
            ACC(&snum[q[0] + o + 2 * NXQ], Dp[2] * w); ACC(&snum[q[1] + o + 2 * NXQ], Dp[3] * w);
        }
        if (lane < 4) { atomicAdd(&sden[qd[0]], w); atomicAdd(&sden[qd[1]], w); }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < NZP * NYP * NXP; t += 32 * NW) {             // footprint -> global, zeros skipped
        int px = t % NXP, py = (t / NXP) % NYP, pz = t / (NXP * NYP); int s = (pz * NYP + py) * NXQ + px;
        float vn = VAL(snum[s]), vd = DIN(pz, py, px) ? sden[DI(pz, py, px)] : 0.f;
        if (vn == 0.f && vd == 0.f) continue;
        long gi = ((long)(zo + pz) * Y + (yo + py)) * X + (xo + px);
        if (vn != 0.f) atomicAdd(&num[gi], vn);
        if (vd != 0.f) atomicAdd(&den[gi], vd);
    }
}

#define NZP (STEPZ * (TZ - 1) + 4 + 2 * RZ)
#define NYP (STEP * (TY - 1) + 4 + 2 * RR)
#define NXP (STEP * (TX - 1) + 4 + 2 * RR)
#ifdef NXQPAD
#define NXQ NXQPAD                                                             // row stride, padded so rows y and y + 1 of a block use disjoint banks
#else
#define NXQ (NXP | 1)
#endif
#define NSM (NZP * NYP * NXQ)
#ifdef SDCOMPACT                                                            // weights only land on block corners: corner-range array
#define SDY (NYP - 3)
#define SDX (NXP - 3)
#define SDN ((NZP - 3) * SDY * SDX)
#define DI(z, y, x) (((z) * SDY + (y)) * SDX + (x))
#define DIN(z, y, x) ((z) < NZP - 3 && (y) < SDY && (x) < SDX)
#else
#define SDN NSM
#define DI(z, y, x) (((z) * NYP + (y)) * NXQ + (x))
#define DIN(z, y, x) true
#endif
extern "C" __global__ void __launch_bounds__(32 * NW) filter_tcs_st(
        const float* __restrict__ x, const float* __restrict__ pilot, const int* __restrict__ pos,
        const int* __restrict__ rz, int nz, const int* __restrict__ ry, int ny, const int* __restrict__ rx, int nx,
        int Z, int Y, int X, float sigma, float lam, float* __restrict__ num, float* __restrict__ den,
        const unsigned char* __restrict__ active, const unsigned* __restrict__ tab, float scale) {
#ifdef INTACC
    __shared__ int snum[NSM]; __shared__ float sden[SDN];                 // values in fixed point (value * scale, native integer shared atomics); weights stay float (few, and small)
    const float inv = 1.f / scale;
#define ACC(p, v) atomicAdd(p, __float2int_rn((v) * scale))
#define VAL(a) ((float)(a) * inv)
#else
    __shared__ float snum[NSM], sden[SDN];
#define ACC(p, v) atomicAdd(p, v)
#define VAL(a) (a)
#endif
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int iz0 = blockIdx.z * TZ, iy0 = blockIdx.y * TY, ix0 = blockIdx.x * TX;
    bool any = false;
    for (int t = threadIdx.x; t < TZ * TY * TX; t += 32 * NW) {
        int a = t / (TY * TX), b = (t / TX) % TY, cc = t % TX, iz = iz0 + a, iy = iy0 + b, ix = ix0 + cc;
        if (iz < nz && iy < ny && ix < nx && (!active || active[((long)iz * ny + iy) * nx + ix])) any = true;
    }
    if (!__syncthreads_or(any)) return;
    for (int t = threadIdx.x; t < NSM; t += 32 * NW) { snum[t] = 0; if (t < SDN) sden[t] = 0.f; }
    const int zo = rz[iz0] - RZ, yo = ry[iy0] - RR, xo = rx[ix0] - RR;
    const long YX = (long)Y * X;
    extern __shared__ float sin_[];                                       // x's footprint, then the pilot's (every matched block lies inside)
    for (int t = threadIdx.x; t < NZP * NYP * NXP; t += 32 * NW) {
        int px = t % NXP, py = (t / NXP) % NYP, pz = t / (NXP * NYP); int s = (pz * NYP + py) * NXQ + px;
        int gz = zo + pz, gy = yo + py, gx = xo + px; bool in = gz >= 0 && gz < Z && gy >= 0 && gy < Y && gx >= 0 && gx < X;
        long gi = ((long)gz * Y + gy) * X + gx;
        sin_[s] = in ? x[gi] : 0.f; if (pilot) sin_[NSM + s] = in ? pilot[gi] : 0.f;
    }
    unsigned CXY[4], CXYT[4], ZT[2][4][2], ZZ[2][4][2];
    const unsigned* tb = tab + lane * 40;
    #pragma unroll
    for (int i = 0; i < 4; i++) { CXY[i] = tb[i]; CXYT[i] = tb[4 + i]; }
    #pragma unroll
    for (int s = 0; s < 2; s++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int h = 0; h < 2; h++) { ZT[s][j][h] = tb[8 + s * 8 + j * 2 + h]; ZZ[s][j][h] = tb[24 + s * 8 + j * 2 + h]; }
    const int g = lane >> 2, m = lane & 3;
    const int off_in = (m >> 1) * NXQ + 2 * (m & 1);
    const int lo_out = (lane >> 4) * NXQ + ((lane >> 2) & 3);
    const float R512 = 22.62741699796952f;
    __syncthreads();
    for (int t = wid; t < TZ * TY * TX; t += NW) {
        int a = t / (TY * TX), b = (t / TX) % TY, cc = t % TX, iz = iz0 + a, iy = iy0 + b, ix = ix0 + cc;
        if (iz >= nz || iy >= ny || ix >= nx) continue;
        long r = ((long)iz * ny + iy) * nx + ix;
        if (active && !active[r]) continue;                                  // warp-uniform
        int pg = pos[r * 8 + g]; int qg = ((pg / (YC * XC) - zo) * NYP + ((pg / XC) % YC - yo)) * NXQ + (pg % XC - xo);
        float U[4][4], c; fwd(sin_, (long)qg + off_in, NXQ, (long)NYP * NXQ, lane, CXY, ZT, U, c);
        float acc = 0.f, dcv = 0.f;
        if (pilot) {
            float Pp[4][4], cq; fwd(sin_ + NSM, (long)qg + off_in, NXQ, (long)NYP * NXQ, lane, CXY, ZT, Pp, cq);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    bool dc = (lane == 0 && j == 0 && e == 0);
                    float pv = Pp[j][e] + (dc ? cq * R512 : 0.f), uv = U[j][e] + (dc ? c * R512 : 0.f);
                    float P2 = pv * pv, W = P2 / (P2 + sigma * sigma); uv *= W; acc += W * W;
                    if (dc) { dcv = uv; uv = 0.f; }
                    U[j][e] = uv;
                }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    bool dc = (lane == 0 && j == 0 && e == 0);
                    bool keep = fabsf(U[j][e]) > lam * sigma || dc; acc += keep ? 1.f : 0.f;
                    if (dc) { dcv = U[j][e] + c * R512; U[j][e] = 0.f; } else if (!keep) U[j][e] = 0.f;
                }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        float w = 1.f / fmaxf(acc, 1e-3f);
        float add = __shfl_sync(0xffffffff, dcv, 0) / R512;
        float V[4][4];
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            unsigned A[4] = {pk(U[2 * s][0], U[2 * s][1]), pk(U[2 * s][2], U[2 * s][3]), pk(U[2 * s + 1][0], U[2 * s + 1][1]), pk(U[2 * s + 1][2], U[2 * s + 1][3])};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (s == 0) mma(V[j], A, ZZ[0][j][0], ZZ[0][j][1], 0.f, 0.f, 0.f, 0.f);
                else        mma(V[j], A, ZZ[1][j][0], ZZ[1][j][1], V[j][0], V[j][1], V[j][2], V[j][3]);
            }
        }
        int q[2], qd[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {                                        // the block's corner in the footprint
            int p = pos[r * 8 + 2 * m + h]; int pz = p / (YC * XC), py = (p / XC) % YC, px = p % XC;
            q[h] = ((pz - zo) * NYP + (py - yo)) * NXQ + (px - xo); qd[h] = DI(pz - zo, py - yo, px - xo);
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float Dp[4]; mma(Dp, CXYT, trans(pk(V[j][0], V[j][1])), trans(pk(V[j][2], V[j][3])), add, add, add, add);
            int o = j * NYP * NXQ + lo_out;
            ACC(&snum[q[0] + o], Dp[0] * w);           ACC(&snum[q[1] + o], Dp[1] * w);
            ACC(&snum[q[0] + o + 2 * NXQ], Dp[2] * w); ACC(&snum[q[1] + o + 2 * NXQ], Dp[3] * w);
        }
        if (lane < 4) { atomicAdd(&sden[qd[0]], w); atomicAdd(&sden[qd[1]], w); }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < NZP * NYP * NXP; t += 32 * NW) {             // footprint -> global, zeros skipped
        int px = t % NXP, py = (t / NXP) % NYP, pz = t / (NXP * NYP); int s = (pz * NYP + py) * NXQ + px;
        float vn = VAL(snum[s]), vd = DIN(pz, py, px) ? sden[DI(pz, py, px)] : 0.f;
        if (vn == 0.f && vd == 0.f) continue;
        long gi = ((long)(zo + pz) * Y + (yo + py)) * X + (xo + px);
        if (vn != 0.f) atomicAdd(&num[gi], vn);
        if (vd != 0.f) atomicAdd(&den[gi], vd);
    }
}
"""
_mod = {}
TILE = [(2, 4, 8, 8)]                                                        # TZ, TY, TX references, NW warps (ptxs_test_int2.log)
MATCH = ["auto"]                                                            # auto: match6 (identical, -9%) for step 3, R 3, Rz 1, else match4; or "match4", "match5", "match8" (|c|^2 - 2 r.c ranking: slower end to end),
                                                                             # "match9" (FP16 search region: matching -12..21%, ~98% identical match sets; quality to be checked)
FUSEFILL = [True]                                                            # low-resolution fill of uncovered voxels inside the divide
STAGE = [False]                                                              # input footprints in shared memory (filter_tcs_st): same output, slower at every tile (stage_test.log)
STILE = [(2, 4, 4, 8)]                                                       # its tile (TZ, TY, TX, NW)
INTACC = [True]                                                              # fixed-point value sums (False: float shared atomics, slow)
PADROWS = [False]                                                            # shared row stride = 4..28 mod 32 banks: half the bank conflicts, no faster (ncu)
COMPACTDEN = [True]                                                          # weights summed over the block-corner range only (they land nowhere else): ~10 kB less shared memory
MINBLK = ["auto"]                                                           # __launch_bounds__ minimum blocks per SM (caps registers); auto: 3 where 3 blocks' shared sums fit
                                                                             # (structured slab: denoiser -3.9%), else 1


def _nxq(nxp):
    if not PADROWS[0]: return nxp | 1
    n = nxp
    while not 4 <= n % 32 <= 28: n += 1
    return n


def _smem(nzp, nyp, nxp):
    """bytes of the static shared sums"""
    return 4 * (nzp * nyp * _nxq(nxp) + ((nzp - 3) * (nyp - 3) * (nxp - 3) if COMPACTDEN[0] else nzp * nyp * _nxq(nxp)))


def _minblk(R, Rz, step, tz, ty, tx, nw, zs):
    if MINBLK[0] != "auto": return MINBLK[0]
    zs = zs or step; sm = _smem(zs * (tz - 1) + 4 + 2 * Rz, step * (ty - 1) + 4 + 2 * R, step * (tx - 1) + 4 + 2 * R)
    return 3 if 3 * (sm + 1024) <= 100 * 1024 and 3 * 32 * nw <= 1536 else 1     # 100 kB shared per SM (1 kB reserved per block) on sm_86


def _tile(R, Rz, step, zs):
    """TILE if its footprint fits the 48 kB of static shared memory, else smaller tiles"""
    for tz, ty, tx, nw in (TILE[0], (2, 4, 4, 4), (1, 4, 4, 4), (1, 2, 4, 4)):
        nzp, nyp, nxp = zs * (tz - 1) + 4 + 2 * Rz, step * (ty - 1) + 4 + 2 * R, step * (tx - 1) + 4 + 2 * R
        if _smem(nzp, nyp, nxp) <= 48 * 1024: return (tz, ty, tx, nw)
    raise ValueError("no tile fits")


def _nsm(R, Rz, step, zs, tile):
    tz, ty, tx = tile[:3]
    return (zs * (tz - 1) + 4 + 2 * Rz) * (step * (ty - 1) + 4 + 2 * R) * _nxq(step * (tx - 1) + 4 + 2 * R)


def _stile(R, Rz, step, zs, two):
    """STILE if its sums (static) plus staged input (dynamic) fit 99 kB, else None (the unstaged kernel)"""
    n = _nsm(R, Rz, step, zs, STILE[0])
    return STILE[0] if n * 8 <= 48 * 1024 and n * 4 * (4 if two else 3) <= 99 * 1024 else None


_absmax = cp.ReductionKernel("float32 v", "float32 y", "v != v ? __int_as_float(2143289344) : fabsf(v)",
                             "(a != a || b != b) ? __int_as_float(2143289344) : fmaxf(a, b)", "y = a", "0", "bw_absmax")   # max |v| in one pass (NaN if any NaN), no temporary
_nanabsmax = cp.ReductionKernel("float32 v", "float32 y", "v != v ? 0.f : fabsf(v)", "fmaxf(a, b)", "y = a", "0", "bw_nanabsmax")


def _scale(x, pilot):
    """fixed-point scale: a power of two such that |sum| over a footprint voxel stays below 2^30. A voxel's sum is at most
    (groups touching it) x 8 x max|value| x w (w <= 1); <= 512 contributions is a safe bound for step >= 3, R <= 3, Rz <= 1."""
    if not INTACC[0]: return 1.0
    mx = float(_absmax(x)) + 1.0
    if pilot is not None: mx = max(mx, float(_nanabsmax(pilot)) + 1.0)
    return float(2.0 ** np.floor(np.log2(2.0 ** 30 / (512 * 4 * mx))))


def _module(R, Rz, step, tile, zs=None, yx=None):
    d = cp.cuda.Device().id; key = (d, R, Rz, step, tile, zs, yx)
    if key not in _mod:
        tz, ty, tx, nw = tile[:4]
        nxp = step * (tx - 1) + 4 + 2 * R
        opts = (("-DINTACC",) if INTACC[0] else ()) + ((f"-DNXQPAD={_nxq(nxp)}",) if PADROWS[0] else ()) + (("-DSDCOMPACT",) if COMPACTDEN[0] else ()) + (f"-DMINBLK={_minblk(R, Rz, step, tz, ty, tx, nw, zs)}",) + ("--use_fast_math", "-DKK=8", f"-DRR={R}", "-DBZ=4", f"-DRZ={Rz}", f"-DSTEP={step}", f"-DSTEPZ={zs or step}", f"-DTZ={tz}", f"-DTY={ty}", f"-DTX={tx}", f"-DNW={nw}") + ((f"-DYC={yx[0]}", f"-DXC={yx[1]}") if yx else ())
        m = cp.RawModule(code=L.SRC + P.PTX_SRC + SRC, options=opts)
        for name, val in (("C4", L._dct(4).ravel()), ("CK", L._dct(8).ravel()), ("CZ8", L._dct(4).ravel())):
            cp.ndarray((val.size,), cp.float32, m.get_global(name)).set(val)
        _mod[key] = m
    P._module(R)
    return _mod[key], P._tab[d]


def stage(x, sigma, R=3, Rz=1, K=8, lam=2.7, pilot=None, timings=None, step=3, pos=None, match_on=None, active=None, BZ=4, zstep=None, scale=None, grid=None, alt=None):
    assert K == 8 and BZ == 4 and x.dtype == cp.float32 and x.flags.c_contiguous and x.size < 2 ** 31
    st = STAGE[0]; zs = zstep or step
    tile = _stile(R, Rz, step, zs, pilot is not None) if st else None
    if tile is None: st = False; tile = _tile(R, Rz, step, zs)
    Z, Y, X = x.shape
    m, tab = _module(R, Rz, step, tile + (INTACC[0], PADROWS[0], COMPACTDEN[0], MINBLK[0]), zs, (Y, X))
    rz, ry, rx = L.ref_grid(x.shape, step, BZ, zstep)
    ev = [cp.cuda.Event() for _ in range(4)]; ev[0].record()
    if pos is None:
        xm = match_on if match_on is not None else (pilot if pilot is not None else x)
        if MATCH[0] == "match5": pos = M.match5(xm, step, R, Rz, K, active, BZ=BZ, zstep=zstep)
        elif MATCH[0] == "auto" and (step, R, Rz) == (3, 3, 1) and M.supported(BZ, zstep, step) and xm.flags.c_contiguous: pos = M.match6(xm, step, R, Rz, K, active, BZ=BZ, zstep=zstep, ty=4, minb=2)
        elif MATCH[0] == "match9" and (step, R, Rz) == (3, 3, 1) and M.supported(BZ, zstep, step) and xm.flags.c_contiguous: pos = M.match9(xm, step, R, Rz, K, active, BZ=BZ, zstep=zstep, ty=4, minb=3)
        elif MATCH[0] == "match8" and (step, R, Rz) == (3, 3, 1) and M.supported(BZ, zstep, step) and xm.flags.c_contiguous: pos = M.match8(xm, step, R, Rz, K, active, BZ=BZ, zstep=zstep, ty=4, minb=2)
        else: pos = M.match4(xm, step, R, Rz, K, active, minb=2, BZ=BZ, zstep=zstep)
    ev[1].record()
    num = cp.zeros(x.size, cp.float32); den = cp.zeros(x.size, cp.float32)
    tz, ty, tx, nw = tile
    if st:
        f = m.get_function("filter_tcs_st"); nsm = _nsm(R, Rz, step, zs, tile); dyn = nsm * 4 * (2 if pilot is not None else 1)
        f.max_dynamic_shared_size_bytes = dyn
    else: f = m.get_function("filter_tcs"); dyn = 0
    f(((len(rx) + tx - 1) // tx, (len(ry) + ty - 1) // ty, (len(rz) + tz - 1) // tz), (32 * nw,),
                                 (x, pilot if pilot is not None else np.uint64(0), pos, rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)),
                                  np.int32(Z), np.int32(Y), np.int32(X), np.float32(sigma), np.float32(lam), num, den,
                                  active if active is not None else np.uint64(0), tab, np.float32(scale if scale is not None else _scale(x, pilot))), shared_mem=dyn)
    ev[2].record()
    out = DF.divide_zwalk(num, den, x.shape, grid=grid, alt=alt)
    ev[3].record()
    if timings is not None:
        ev[3].synchronize()
        timings.append(dict(match=cp.cuda.get_elapsed_time(ev[0], ev[1]) / 1e3, filter=cp.cuda.get_elapsed_time(ev[1], ev[2]) / 1e3,
                            divide=cp.cuda.get_elapsed_time(ev[2], ev[3]) / 1e3))
    return out, pos


def supported(K=8, BZ=4, **_):
    return K == 8 and BZ == 4


def denoise(x, sigma, R=3, Rz=1, K=8, lam=2.7, timings=None, step=3, rematch=True, passes=2, active=None, fill=None, BZ=4, zstep=None, active2=None):
    """same as _bm_tc.denoise (match4, z-walking divide, fused fill); filter_tcs. The fixed-point scale comes from max |x|
    once per call (the pilot stays within the data's range; _scale has a 4x margin)."""
    if active is not None and callable(fill) and not isinstance(fill, L._Once): fill = L._Once(fill)
    sc = _scale(x, None)
    kw = dict(timings=timings, step=step, active=active, BZ=BZ, zstep=zstep, scale=sc)
    if FUSEFILL[0] and active is not None and getattr(fill, "f", None) is FS.fill_lowres:   # fill inside the divide
        if not bool(active.all()):
            if getattr(fill, "grid", None) is None: fill.grid = FS.lowres_grid(x)
            kw["grid"] = fill.grid
        fl = lambda a: a
    else: fl = (lambda a: P._fill(a, x, fill, active)) if active is not None else (lambda a: a)
    basic, pos = stage(x, sigma, R, Rz, K, lam, **kw)
    basic = fl(basic)
    if passes == 1: return basic
    if active2 is not None:                                                 # pass 2 only on these references; elsewhere pass 1's result
        assert not rematch and active is not None
        kw2 = dict(kw, active=active2); kw2.pop("grid", None)
        return stage(x, sigma, R, Rz, K, lam, pilot=basic, pos=pos, alt=basic, **kw2)[0]
    out, pos2 = stage(x, sigma, R, Rz, K, lam, pilot=basic, pos=None if rematch else pos, **kw)
    for _ in range(passes - 2):
        out = stage(x, sigma, R, Rz, K, lam, pilot=fl(out), pos=pos2, **kw)[0]
    return fl(out)
