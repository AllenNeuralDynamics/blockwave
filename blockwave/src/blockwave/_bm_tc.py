"""_bm_fp32's filter on tensor cores with raw PTX mma.m16n8k16 (FP16 in, FP32 accumulate), registers only.

The group (4 x 4 x 4 blocks, K = 8, BZ = 4) is a 16 x 32 matrix D: rows xy = 4 y + x, columns zk = 8 z + k.
  forward   U  = Cxy D Czk^T       Cxy = kron(C4, C4), Czk = kron(C4, C8)
  inverse   D' = Cxy^T U' Czk
With m16n8k16 per warp:
  T_j = Cxy (A, constant) x D_j (B, loaded from global straight into the fragment layout), j = the 4 column tiles (z)
  U_j = sum_s A_s(T) x Czk^T[s, j]: the accumulators of tiles 2s, 2s+1 repacked as FP16 are the A fragment of k-step s
        (the flash-attention trick), so nothing goes through shared memory
  V_j = sum_s A_s(U') x Czk[s, j]
  D'_j = Cxy^T (A) x V_j^T-as-B: V's accumulator layout is the transpose of the B layout, fixed with movmatrix.trans
Thread layout: lane l, g = l / 4, m = l % 4. Loads: block k = g, voxels x = 2 (m & 1) + {0, 1}, y = m / 2 (+ 2), all z.
Outputs: voxel y = l / 16 (+ 2), x = (l / 4) % 4, blocks k = 2 m + {0, 1}, all z.
Precision: each group is transformed as D - c (c = one voxel, FP32), and the DC coefficient is handled in FP32 outside the
FP16 inverse, so FP16 only carries deviations (measured during development: FP16 transform inputs left error and ratio unchanged).
Each warp takes a short contiguous run of references (REFS_PER_WARP, 4) and loads the constant fragments once. Long runs
(persistent warps, 16+ references each) were 2-4x slower, and so was a grid-stride loop; the cause was not pinned down. (A
grid-stride loop was 4x slower: all resident warps then work on one narrow band, and their atomics collide.)

    from blockwave import _bm_tc as P; d = P.denoise(x, sigma, R=3, Rz=1, K=8, step=3, rematch=False, active=..., fill=...)  # as _bm_fp32
"""
import numpy as np, cupy as cp
from . import _bm_fp32 as L; from . import _bm_match as M; from . import _bm_divide as DF; from . import flat as FS

PTX_SRC = r"""
extern "C" {
__device__ __forceinline__ unsigned pk(float lo, float hi) { unsigned d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, float c0, float c1, float c2, float c3) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
__device__ __forceinline__ unsigned trans(unsigned s) { unsigned d; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(s)); return d; }

// forward transform of the group whose block k = lane/4 starts at bk; returns U (accumulator layout) and the offset c
__device__ __forceinline__ void fwd(const float* __restrict__ src, long p0, int X, long YX, int lane,
                                    const unsigned (&CXY)[4], const unsigned (&ZT)[2][4][2], float (&U)[4][4], float& c) {
    float v[4][4];
    #pragma unroll
    for (int j = 0; j < 4; j++) { long p = p0 + j * YX; v[j][0] = src[p]; v[j][1] = src[p + 1]; v[j][2] = src[p + 2 * X]; v[j][3] = src[p + 2 * X + 1]; }
    c = __shfl_sync(0xffffffff, v[0][0], 0);
    float T[4][4];
    #pragma unroll
    for (int j = 0; j < 4; j++) mma(T[j], CXY, pk(v[j][0] - c, v[j][1] - c), pk(v[j][2] - c, v[j][3] - c), 0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int s = 0; s < 2; s++) {
        unsigned A[4] = {pk(T[2 * s][0], T[2 * s][1]), pk(T[2 * s][2], T[2 * s][3]), pk(T[2 * s + 1][0], T[2 * s + 1][1]), pk(T[2 * s + 1][2], T[2 * s + 1][3])};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (s == 0) mma(U[j], A, ZT[0][j][0], ZT[0][j][1], 0.f, 0.f, 0.f, 0.f);
            else        mma(U[j], A, ZT[1][j][0], ZT[1][j][1], U[j][0], U[j][1], U[j][2], U[j][3]);
        }
    }
}

__global__ void filter_tc(const float* __restrict__ x, const float* __restrict__ pilot, const int* __restrict__ pos, long nref,
                          int Y, int X, float sigma, float lam, float* __restrict__ num, float* __restrict__ den,
                          const unsigned char* __restrict__ active, const unsigned* __restrict__ tab) {
    int lane = threadIdx.x & 31;
    long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5, nw = ((long)gridDim.x * blockDim.x) >> 5;
    unsigned CXY[4], CXYT[4], ZT[2][4][2], ZZ[2][4][2];
    const unsigned* t = tab + lane * 40;
    #pragma unroll
    for (int i = 0; i < 4; i++) { CXY[i] = t[i]; CXYT[i] = t[4 + i]; }
    #pragma unroll
    for (int s = 0; s < 2; s++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int h = 0; h < 2; h++) { ZT[s][j][h] = t[8 + s * 8 + j * 2 + h]; ZZ[s][j][h] = t[24 + s * 8 + j * 2 + h]; }
    const int g = lane >> 2, m = lane & 3; const long YX = (long)Y * X;
    const int off_in = (m >> 1) * X + 2 * (m & 1);
    const int off_out = (lane >> 4) * X + ((lane >> 2) & 3);
    const float R512 = 22.62741699796952f;
    long per = (nref + nw - 1) / nw, r0 = warp * per, r1 = min(nref, r0 + per);   // contiguous runs: resident warps spread over the volume
    for (long r = r0; r < r1; r++) {
        if (active && !active[r]) continue;                                 // warp-uniform
        float U[4][4], c; fwd(x, (long)pos[r * 8 + g] + off_in, X, YX, lane, CXY, ZT, U, c);
        float acc = 0.f, dcv = 0.f;
        if (pilot) {
            float P[4][4], cq; fwd(pilot, (long)pos[r * 8 + g] + off_in, X, YX, lane, CXY, ZT, P, cq);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    bool dc = (lane == 0 && j == 0 && e == 0);
                    float pv = P[j][e] + (dc ? cq * R512 : 0.f), uv = U[j][e] + (dc ? c * R512 : 0.f);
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
        float add = __shfl_sync(0xffffffff, dcv, 0) / R512;                   // the DC coefficient's share of every voxel, FP32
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
        long q0 = pos[r * 8 + 2 * m], q1 = pos[r * 8 + 2 * m + 1];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float Dp[4]; mma(Dp, CXYT, trans(pk(V[j][0], V[j][1])), trans(pk(V[j][2], V[j][3])), add, add, add, add);
            long o = j * YX + off_out;
            atomicAdd(&num[q0 + o], Dp[0] * w);         atomicAdd(&num[q1 + o], Dp[1] * w);
            atomicAdd(&num[q0 + o + 2 * X], Dp[2] * w); atomicAdd(&num[q1 + o + 2 * X], Dp[3] * w);
        }
        if (lane < 4) { atomicAdd(&den[q0], w); atomicAdd(&den[q1], w); }
    }
}
}
"""

_mod, _tab = {}, {}
DIVIDE = ["zwalk"]                                                          # or "box" (_bm_fp32.divide_box)
MATCH = ["match4"]                                                          # or "match2"
REFS_PER_WARP = [4]                                                         # 2-4 best; 16+ is 2-4x slower (measured, cause not known)


def _f16pair(lo, hi):
    return (np.uint32(np.float16(lo).view(np.uint16)) | (np.uint32(np.float16(hi).view(np.uint16)) << np.uint32(16)))


def tables():
    """per lane, 40 uint32: A fragments of Cxy and Cxy^T, B fragments of Czk^T and Czk (2 k-steps x 4 column tiles x 2 regs)"""
    c4, c8 = L._dct(4).astype(np.float64), L._dct(8).astype(np.float64)
    cxy, czk = np.kron(c4, c4), np.kron(c4, c8)
    t = np.zeros((32, 40), np.uint32)
    for l in range(32):
        g, m = l >> 2, l & 3
        for i, M in enumerate((cxy, cxy.T)):
            t[l, 4 * i:4 * i + 4] = [_f16pair(M[g, 2 * m], M[g, 2 * m + 1]), _f16pair(M[g + 8, 2 * m], M[g + 8, 2 * m + 1]),
                                     _f16pair(M[g, 2 * m + 8], M[g, 2 * m + 9]), _f16pair(M[g + 8, 2 * m + 8], M[g + 8, 2 * m + 9])]
        for i, Bm in enumerate((czk.T, czk)):                               # B[k][n] = Bm[16 s + k][8 j + n]
            for s in range(2):
                for j in range(4):
                    k0, n = 16 * s + 2 * m, 8 * j + g
                    t[l, 8 + 16 * i + s * 8 + j * 2 + 0] = _f16pair(Bm[k0, n], Bm[k0 + 1, n])
                    t[l, 8 + 16 * i + s * 8 + j * 2 + 1] = _f16pair(Bm[k0 + 8, n], Bm[k0 + 9, n])
    return t.ravel()


def _module(R):
    d = cp.cuda.Device().id; key = (d, R)
    if key not in _mod:
        _mod[key] = cp.RawModule(code=L.SRC + PTX_SRC, options=("--use_fast_math", "-DKK=8", f"-DRR={R}", "-DBZ=4"))
        m = _mod[key]                                                       # match2 / divide_box need _bm_fp32's constants
        for name, val in (("C4", L._dct(4).ravel()), ("CK", L._dct(8).ravel()), ("CZ8", L._dct(4).ravel())):
            cp.ndarray((val.size,), cp.float32, m.get_global(name)).set(val)
    if d not in _tab: _tab[d] = cp.asarray(tables())
    return _mod[key], _tab[d]


def stage(x, sigma, R=3, Rz=1, K=8, lam=2.7, pilot=None, timings=None, step=3, pos=None, warps=4, match_on=None, active=None, BZ=4, zstep=None):
    assert K == 8 and BZ == 4 and x.dtype == cp.float32 and x.flags.c_contiguous and x.size < 2 ** 31
    m, tab = _module(R); Z, Y, X = x.shape; rz, ry, rx = L.ref_grid(x.shape, step, BZ, zstep); nref = len(rz) * len(ry) * len(rx)
    ev = [cp.cuda.Event() for _ in range(4)]; ev[0].record()
    if pos is None and MATCH[0] == "match4":                               # same matches as match2, 30-45% faster
        pos = M.match4(match_on if match_on is not None else (pilot if pilot is not None else x), step, R, Rz, K, active, minb=2, BZ=BZ, zstep=zstep)
    if pos is None:
        pos = cp.empty(nref * K, cp.int32)
        m.get_function("match2")(((nref + 127) // 128,), (128,), (match_on if match_on is not None else (pilot if pilot is not None else x), np.int32(Z), np.int32(Y), np.int32(X),
                                 rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)), np.int32(Rz), pos,
                                 active if active is not None else np.uint64(0)))
    ev[1].record()
    num = cp.zeros(x.size, cp.float32); den = cp.zeros(x.size, cp.float32)
    m.get_function("filter_tc")((-(-nref // (4 * REFS_PER_WARP[0])),), (128,), (x, pilot if pilot is not None else np.uint64(0), pos, np.int64(nref),
                                np.int32(Y), np.int32(X), np.float32(sigma), np.float32(lam), num, den, active if active is not None else np.uint64(0), tab))
    ev[2].record()
    if DIVIDE[0] == "zwalk": out = DF.divide_zwalk(num, den, x.shape)       # 2.2x faster, same NaNs, last-bit differences
    else:
        out = cp.empty_like(x)
        m.get_function("divide_box")(((x.size + 255) // 256,), (256,), (num, den, out, np.int32(Z), np.int32(Y), np.int32(X)))
    ev[3].record()
    if timings is not None:                                                 # no host sync otherwise
        ev[3].synchronize()
        timings.append(dict(match=cp.cuda.get_elapsed_time(ev[0], ev[1]) / 1e3, filter=cp.cuda.get_elapsed_time(ev[1], ev[2]) / 1e3,
                            divide=cp.cuda.get_elapsed_time(ev[2], ev[3]) / 1e3))
    return out, pos


FILL = ["fused"]                                                            # or "where" (_bm_fp32._fill)


def _fill(a, x, fill, active):
    """NaN voxels (covered by no active block) -> fill. Fused when the fill is flat.fill_lowres: no NaN scan if every
    reference is active (then every voxel is covered), the small grid computed once, one in-place pass (same values)."""
    if FILL[0] != "fused" or getattr(fill, "f", None) is not FS.fill_lowres: return L._fill(a, x, fill)
    if bool(active.all()): return a
    if getattr(fill, "grid", None) is None: fill.grid = FS.lowres_grid(x)
    return FS.fill_nan_lowres(a, fill.grid)


def denoise(x, sigma, R=3, Rz=1, K=8, lam=2.7, timings=None, step=3, rematch=True, passes=2, active=None, fill=None, BZ=4, zstep=None):
    """same as _bm_fp32.denoise, filter on tensor cores"""
    if active is not None and callable(fill) and not isinstance(fill, L._Once): fill = L._Once(fill)
    basic, pos = stage(x, sigma, R, Rz, K, lam, timings=timings, step=step, active=active, BZ=BZ, zstep=zstep)
    if active is not None: basic = _fill(basic, x, fill, active)
    if passes == 1: return basic
    out, pos2 = stage(x, sigma, R, Rz, K, lam, pilot=basic, timings=timings, step=step, pos=None if rematch else pos, active=active, BZ=BZ, zstep=zstep)
    for _ in range(passes - 2):
        if active is not None: out = _fill(out, x, fill, active)
        out = stage(x, sigma, R, Rz, K, lam, pilot=out, timings=timings, step=step, pos=pos2, active=active, BZ=BZ, zstep=zstep)[0]
    return _fill(out, x, fill, active) if active is not None else out
