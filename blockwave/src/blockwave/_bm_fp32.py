"""_bm_fp32: lite_cuda3 generalised to blocks of 4 x 4 x BZ voxels (BZ = 4 or 8; z reference step set separately).
BZ = 8 with Rz = 0 matched 4^3 blocks with Rz = 1 in the CuPy prototype (proto_track.py, P8) at a third of the matching.

Earlier notes (lite_cuda.py, version 2): same algorithm and API, faster kernels.

match2  one thread per reference block, as before, but each candidate row of 4 + 2R voxels is loaded once and used for all
        2R + 1 x-shifts (about 2.8x fewer loads at R = 3). Same visiting order and tie-breaking as version 1.
filter2 one warp per group. Lane t holds voxels u = t and u = t + 32 of the 4^3 block (z = t / 16 and z + 2) for all K blocks
        in registers; the 4-point DCTs along x, y, z use warp shuffles and the K-point DCT across the group runs in registers.
        No shared memory and no barriers.

    import lite_cuda2 as L; d = L.denoise(x_gpu, sigma, R=3, Rz=1, K=8, step=3, rematch=False)
"""
import numpy as np, cupy as cp

SRC = r"""
#define B 4
#define NS (BZ / 2)
#define NV (16 * BZ)
#define RL (B + 2 * RR)
#define ND (2 * RR + 1)
extern "C" {
__constant__ float C4[16];
__constant__ float CZ8[BZ * BZ];
__constant__ float CK[KK * KK];

__global__ void match2(const float* __restrict__ x, int Z, int Y, int X,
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

// 4-point DCT across the 4 lanes that differ in the bits of `mask` (x: 3, y: 12), for one register; inv = transpose
__device__ __forceinline__ float lanes4(float v, int lane, int shift, bool inv) {
    int me = (lane >> shift) & 3; int base = lane & ~(3 << shift); float o = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float w = __shfl_sync(0xffffffff, v, base | (j << shift));
        o += (inv ? C4[j * 4 + me] : C4[me * 4 + j]) * w;
    }
    return o;
}
// z: lane holds z = zl + 2 s in slot s (zl = lane bit 4); the partner lane (bit 4 flipped) holds the other parity
__device__ __forceinline__ void lanesz(float (&a)[NS], int lane, bool inv) {
    int zl = (lane >> 4) & 1; float w[BZ];
    #pragma unroll
    for (int s = 0; s < NS; s++) { float o = __shfl_xor_sync(0xffffffff, a[s], 16); w[2 * s + zl] = a[s]; w[2 * s + 1 - zl] = o; }
    #pragma unroll
    for (int s = 0; s < NS; s++) { int zi = zl + 2 * s; float o = 0.f;
        #pragma unroll
        for (int j = 0; j < BZ; j++) o += (inv ? CZ8[j * BZ + zi] : CZ8[zi * BZ + j]) * w[j];
        a[s] = o; }
}
__device__ __forceinline__ void xform(float (&v)[NS][KK], int lane, bool inv) {
    if (!inv) {                                                          // across the group first (in registers)
        #pragma unroll
        for (int s = 0; s < NS; s++) { float o[KK];
            #pragma unroll
            for (int i = 0; i < KK; i++) { float a = 0.f;
                #pragma unroll
                for (int j = 0; j < KK; j++) a += CK[i * KK + j] * v[s][j]; o[i] = a; }
            #pragma unroll
            for (int i = 0; i < KK; i++) v[s][i] = o[i]; }
    }
    #pragma unroll
    for (int k = 0; k < KK; k++) { float t[NS];
        #pragma unroll
        for (int s = 0; s < NS; s++) { t[s] = lanes4(v[s][k], lane, 0, inv); t[s] = lanes4(t[s], lane, 2, inv); }   // x, y
        lanesz(t, lane, inv);                                                                                        // z
        #pragma unroll
        for (int s = 0; s < NS; s++) v[s][k] = t[s];
    }
    if (inv) {
        #pragma unroll
        for (int s = 0; s < NS; s++) { float o[KK];
            #pragma unroll
            for (int i = 0; i < KK; i++) { float a = 0.f;
                #pragma unroll
                for (int j = 0; j < KK; j++) a += CK[j * KK + i] * v[s][j]; o[i] = a; }
            #pragma unroll
            for (int i = 0; i < KK; i++) v[s][i] = o[i]; }
    }
}

__global__ void filter2(const float* __restrict__ x, const float* __restrict__ pilot, const int* __restrict__ pos, long nref,
                        int Y, int X, float sigma, float lam, float* __restrict__ num, float* __restrict__ den,
                        const unsigned char* __restrict__ active)
{
    long r = ((long)blockIdx.x * blockDim.x + threadIdx.x) / 32; int lane = threadIdx.x & 31;
    if (r >= nref) return;                                               // whole warps exit together
    if (active && !active[r]) return;
    int off0 = ((lane >> 4) * Y + ((lane >> 2) & 3)) * X + (lane & 3);   // voxel u = lane: z = lane/16
    long zst = 2L * Y * X;                                               // slot s: z = lane/16 + 2 s
    int b[KK];
    #pragma unroll
    for (int k = 0; k < KK; k++) b[k] = pos[r * KK + k];
    float v[NS][KK], p[NS][KK];
    #pragma unroll
    for (int k = 0; k < KK; k++)
        #pragma unroll
        for (int s = 0; s < NS; s++) v[s][k] = x[(long)b[k] + off0 + s * zst];
    xform(v, lane, false);
    float acc = 0.f;
    if (pilot) {
        #pragma unroll
        for (int k = 0; k < KK; k++)
            #pragma unroll
            for (int s = 0; s < NS; s++) p[s][k] = pilot[(long)b[k] + off0 + s * zst];
        xform(p, lane, false);
        #pragma unroll
        for (int s = 0; s < NS; s++)
            #pragma unroll
            for (int k = 0; k < KK; k++) { float P2 = p[s][k] * p[s][k]; float W = P2 / (P2 + sigma * sigma); v[s][k] *= W; acc += W * W; }
    } else {
        #pragma unroll
        for (int s = 0; s < NS; s++)
            #pragma unroll
            for (int k = 0; k < KK; k++) {
                bool keep = fabsf(v[s][k]) > lam * sigma || (s == 0 && k == 0 && lane == 0);
                v[s][k] = keep ? v[s][k] : 0.f; acc += keep ? 1.f : 0.f; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    float w = 1.f / fmaxf(acc, 1e-3f);
    xform(v, lane, true);
    #pragma unroll
    for (int k = 0; k < KK; k++) {
        #pragma unroll
        for (int s = 0; s < NS; s++) atomicAdd(&num[(long)b[k] + off0 + s * zst], v[s][k] * w);
        if (lane == k) atomicAdd(&den[b[k]], w);                         // weight once per block start; divide_box spreads it
    }
}

// den holds each block's weight at its start voxel; a voxel's total weight is the sum over the 4^3 starts that cover it
__global__ void divide_box(const float* __restrict__ num, const float* __restrict__ den, float* __restrict__ out, int Z, int Y, int X) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long)Z * Y * X) return;
    int x = i % X, y = (i / X) % Y, z = i / ((long)X * Y); float d = 0.f;
    for (int a = 0; a < BZ; a++) { int zz = z - a; if (zz < 0) break;
        for (int b = 0; b < B; b++) { int yy = y - b; if (yy < 0) break;
            const float* r = den + ((long)zz * Y + yy) * X;
            #pragma unroll
            for (int c = 0; c < B; c++) { int xx = x - c; if (xx >= 0) d += r[xx]; } } }
    out[i] = d > 0.f ? num[i] / d : __int_as_float(0x7fc00000);          // NaN where no block covers the voxel (skipped)
}
}
"""

_mod = {}


def _dct(n):
    k, i = np.arange(n)[:, None], np.arange(n)[None]
    c = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2 / n); c[0] /= np.sqrt(2); return c.astype(np.float32)


MATS = {}          # optional overrides: {4: matrix for the in-block axes, "K": function K -> matrix across the group}; row 0 must be constant (DC)


def _module(K, R, BZ=4):
    key = (cp.cuda.Device().id, K, R, BZ, id(MATS.get(4)), id(MATS.get("K")))
    if key not in _mod:
        m = cp.RawModule(code=SRC, options=("--use_fast_math", f"-DKK={K}", f"-DRR={R}", f"-DBZ={BZ}"))
        c4 = np.asarray(MATS[4], np.float32) if 4 in MATS else _dct(4)
        ck = np.asarray(MATS["K"](K), np.float32) if "K" in MATS else _dct(K)
        for name, val in (("C4", c4.ravel()), ("CK", ck.ravel()), ("CZ8", _dct(BZ).ravel())):
            cp.ndarray((val.size,), cp.float32, m.get_global(name)).set(val)
        _mod[key] = m
    return _mod[key]


def _refs(n, step=3, b=4):
    r = list(range(0, n - b + 1, step))
    if r[-1] != n - b: r.append(n - b)
    return cp.asarray(r, cp.int32)


def ref_grid(shape, step=3, BZ=4, zstep=None):
    """reference corners along z, y, x. A spacing larger than the block leaves voxels between blocks that no block covers
    (NaN after the divide, or silently the low-resolution fill when flat-skipping), so it's refused."""
    if step > 4: raise ValueError(f"step {step} > the 4-voxel block in x/y: voxels between blocks would be left uncovered")
    if (zstep or step) > BZ:
        raise ValueError(f"zstep {zstep or step} > the {BZ}-plane block: planes between blocks would be left uncovered (use BZ=8 or zstep <= {BZ})")
    return (_refs(shape[0], zstep or step, BZ), _refs(shape[1], step), _refs(shape[2], step))


def active_refs_ref(flat, shape, step=3, tile=(16, 64, 64), BZ=4, zstep=None):
    """uint8 per reference: 0 if the reference block lies wholly inside flat tiles (flat: bool per tile)"""
    rz, ry, rx = ref_grid(shape, step, BZ, zstep); fl = cp.asarray(flat)
    def cover(r, t, n, b=4):   # the tile index of a block's first and last voxel
        return r // t, cp.minimum((r + b - 1) // t, n - 1)
    (z0, z1), (y0, y1), (x0, x1) = cover(rz, tile[0], fl.shape[0], BZ), cover(ry, tile[1], fl.shape[1]), cover(rx, tile[2], fl.shape[2])
    a = ~(fl[z0[:, None, None], y0[None, :, None], x0[None, None, :]] & fl[z1[:, None, None], y1[None, :, None], x1[None, None, :]]
          & fl[z0[:, None, None], y1[None, :, None], x1[None, None, :]] & fl[z1[:, None, None], y0[None, :, None], x0[None, None, :]])
    return a.astype(cp.uint8).ravel()


_act_k = cp.ElementwiseKernel(
    "raw int32 rz, raw int32 ry, raw int32 rx, int32 nry, int32 nrx, raw bool fl, int32 fz, int32 fy, int32 fx, int32 tz, int32 ty, int32 tx, int32 bz",
    "uint8 a",
    """
    int ix = i % nrx, iy = (i / nrx) % nry, iz = i / (nrx * nry);
    int z0 = rz[iz] / tz, z1 = min((rz[iz] + bz - 1) / tz, fz - 1), y0 = ry[iy] / ty, y1 = min((ry[iy] + 3) / ty, fy - 1), x0 = rx[ix] / tx, x1 = min((rx[ix] + 3) / tx, fx - 1);
    #define F(a, b, c) fl[((long)(a) * fy + (b)) * fx + (c)]
    a = (F(z0, y0, x0) && F(z1, y1, x1) && F(z0, y1, x1) && F(z1, y0, x0)) ? 0 : 1;
    #undef F
    """, "active_refs_k")


def active_refs_fast(flat, shape, step=3, tile=(16, 64, 64), BZ=4, zstep=None):
    """active_refs as one kernel (same result)"""
    rz, ry, rx = ref_grid(shape, step, BZ, zstep); fl = cp.ascontiguousarray(cp.asarray(flat, bool))
    a = cp.empty(len(rz) * len(ry) * len(rx), cp.uint8)
    _act_k(rz, ry, rx, np.int32(len(ry)), np.int32(len(rx)), fl, np.int32(fl.shape[0]), np.int32(fl.shape[1]), np.int32(fl.shape[2]),
           np.int32(tile[0]), np.int32(tile[1]), np.int32(tile[2]), np.int32(BZ), a)
    return a


active_refs = active_refs_fast                                            # same masks, 6-12x faster


def stage(x, sigma, R=3, Rz=1, K=8, lam=2.7, pilot=None, timings=None, step=3, pos=None, warps=4, match_on=None, active=None, BZ=4, zstep=None):
    """match_on: array to match on (default: the pilot if given, else x)"""
    assert x.dtype == cp.float32 and x.flags.c_contiguous and 1 <= K <= 16 and x.size < 2 ** 31
    m = _module(K, R, BZ); Z, Y, X = x.shape; rz, ry, rx = ref_grid(x.shape, step, BZ, zstep); nref = len(rz) * len(ry) * len(rx)
    ev = [cp.cuda.Event() for _ in range(4)]; ev[0].record()
    if pos is None:
        pos = cp.empty(nref * K, cp.int32)
        m.get_function("match2")(((nref + 127) // 128,), (128,), (match_on if match_on is not None else (pilot if pilot is not None else x), np.int32(Z), np.int32(Y), np.int32(X),
                                 rz, np.int32(len(rz)), ry, np.int32(len(ry)), rx, np.int32(len(rx)), np.int32(Rz), pos,
                                 active if active is not None else np.uint64(0)))
    ev[1].record()
    num = cp.zeros(x.size, cp.float32); den = cp.zeros(x.size, cp.float32)
    m.get_function("filter2")(((nref + warps - 1) // warps,), (32 * warps,), (x, pilot if pilot is not None else np.uint64(0), pos, np.int64(nref),
                              np.int32(Y), np.int32(X), np.float32(sigma), np.float32(lam), num, den, active if active is not None else np.uint64(0)))
    ev[2].record()
    out = cp.empty_like(x)
    m.get_function("divide_box")(((x.size + 255) // 256,), (256,), (num, den, out, np.int32(Z), np.int32(Y), np.int32(X)))
    ev[3].record(); ev[3].synchronize()
    if timings is not None:
        timings.append(dict(match=cp.cuda.get_elapsed_time(ev[0], ev[1]) / 1e3, filter=cp.cuda.get_elapsed_time(ev[1], ev[2]) / 1e3,
                            divide=cp.cuda.get_elapsed_time(ev[2], ev[3]) / 1e3))
    return out, pos


def denoise(x, sigma, R=3, Rz=1, K=8, lam=2.7, timings=None, step=3, rematch=True, passes=2, active=None, fill=None, BZ=4, zstep=None):
    """passes: 2 = hard threshold + Wiener, 3 = one more Wiener on the same matches. active: per-reference mask (active_refs);
    voxels no active block covers are taken from fill (an array, or a callable fill(x) evaluated only if needed)."""
    if active is not None and callable(fill): fill = _Once(fill)          # evaluate the fill once, and only if some voxel needs it
    basic, pos = stage(x, sigma, R, Rz, K, lam, timings=timings, step=step, active=active, BZ=BZ, zstep=zstep)
    if active is not None: basic = _fill(basic, x, fill)
    if passes == 1: return basic
    out, pos2 = stage(x, sigma, R, Rz, K, lam, pilot=basic, timings=timings, step=step, pos=None if rematch else pos, active=active, BZ=BZ, zstep=zstep)
    for _ in range(passes - 2):
        if active is not None: out = _fill(out, x, fill)
        out = stage(x, sigma, R, Rz, K, lam, pilot=out, timings=timings, step=step, pos=pos2, active=active, BZ=BZ, zstep=zstep)[0]
    return _fill(out, x, fill) if active is not None else out


class _Once:
    def __init__(self, f): self.f, self.v = f, None
    def __call__(self, x):
        if self.v is None: self.v = self.f(x)
        return self.v


def _fill(a, x, fill):
    bad = cp.isnan(a)
    if not bool(bad.any()): return a
    f = fill(x) if callable(fill) else fill
    return cp.where(bad, f, a)
