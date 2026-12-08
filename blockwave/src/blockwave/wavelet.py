"""The wavelet transform of the blockwave coder, per 64^3 chunk, on the GPU and in numpy (bit-identical).
After SPERR (github.com/NCAR/SPERR, Apache 2.0) in max-error mode: subtract the chunk mean; CDF 9/7 lifting (SPERR's
constants, symmetric ends), dyadic 3D, 5 levels (each level x, then y, then z on the approximation block); mid-tread
quantize every coefficient at q = 1.5 b; inverse; voxels off by more than b get an outlier correction rint(diff / b) * b
(so they end within b / 2). The quantized coefficients are coded by blockwave.wavelet_rc (context-adaptive range coder,
blockwave.rangecoder), which also defines the chunk blob.
All arithmetic is float32 without fused multiply-add on the GPU and in the same order in numpy, so the CPU decoder is
bit-identical to the GPU encoder's reconstruction, and the bound holds for both."""
import math, os
import numpy as np, cupy as cp

C = 64; C3 = C ** 3; LEV = int(os.environ.get("WAVELET_LEVELS", 5)); NB = (C >> LEV) ** 3   # approximation coefficients (8 at 5 levels)
CODEC = "blockwave.wavelet"

_h = [0.602949018236, 0.266864118443, -0.078223266529, -0.016864118443, 0.026748757411]
_r0 = _h[0] - 2.0 * _h[4] * _h[1] / _h[3]; _r1 = _h[2] - _h[4] - _h[4] * _h[1] / _h[3]; _s0 = _h[1] - _h[3] - _h[3] * _r0 / _r1; _t0 = _h[0] - 2.0 * (_h[2] - _h[4])
F = {k: np.float32(v) for k, v in dict(A=_h[4] / _h[3], B=_h[3] / _r1, G=_r1 / _s0, D=_s0 / _t0, EPS=math.sqrt(2.0) * _t0,
                                       NIE=-1.0 / (math.sqrt(2.0) * _t0), NE=-math.sqrt(2.0) * _t0, IE=1.0 / (math.sqrt(2.0) * _t0)).items()}


def _lit(x): return f"{float(x):.9e}f"


def _dev(M):
    Hh = M // 2; c = {k: _lit(v) for k, v in F.items()}
    return f'''
__device__ __forceinline__ void fwd{M}(float* v) {{
    float e[{Hh}], o[{Hh}];
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) {{ e[i] = v[2 * i]; o[i] = v[2 * i + 1]; }}
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) o[i] = o[i] + {c["A"]} * (e[i] + e[i + 1 < {Hh} ? i + 1 : {Hh} - 1]);
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) e[i] = e[i] + {c["B"]} * (o[i > 0 ? i - 1 : 0] + o[i]);
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) o[i] = o[i] + {c["G"]} * (e[i] + e[i + 1 < {Hh} ? i + 1 : {Hh} - 1]);
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) e[i] = {c["EPS"]} * (e[i] + {c["D"]} * (o[i > 0 ? i - 1 : 0] + o[i]));
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) {{ v[i] = e[i]; v[{Hh} + i] = o[i] * {c["NIE"]}; }}
}}
__device__ __forceinline__ void inv{M}(float* v) {{
    float e[{Hh}], o[{Hh}];
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) {{ e[i] = v[i]; o[i] = v[{Hh} + i] * {c["NE"]}; }}
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) e[i] = e[i] * {c["IE"]} - {c["D"]} * (o[i > 0 ? i - 1 : 0] + o[i]);
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) o[i] = o[i] - {c["G"]} * (e[i] + e[i + 1 < {Hh} ? i + 1 : {Hh} - 1]);
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) e[i] = e[i] - {c["B"]} * (o[i > 0 ? i - 1 : 0] + o[i]);
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) o[i] = o[i] - {c["A"]} * (e[i] + e[i + 1 < {Hh} ? i + 1 : {Hh} - 1]);
    #pragma unroll
    for (int i = 0; i < {Hh}; i++) {{ v[2 * i] = e[i]; v[2 * i + 1] = o[i]; }}
}}
extern "C" __global__ void lift{M}(float* d, long long nlines, int axis, int inv) {{
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (t >= nlines) return;
    long long c = t / ({M} * {M}); int r = (int)(t % ({M} * {M})); int u = r / {M}, w = r % {M};
    long long b; int st;
    if (axis == 0) {{ b = c * {C3}LL + (long long)u * {C * C} + w * {C}; st = 1; }}
    else if (axis == 1) {{ b = c * {C3}LL + (long long)u * {C * C} + w; st = {C}; }}
    else {{ b = c * {C3}LL + (long long)u * {C} + w; st = {C * C}; }}
    float v[{M}];
    #pragma unroll
    for (int k = 0; k < {M}; k++) v[k] = d[b + (long long)k * st];
    if (inv) inv{M}(v); else fwd{M}(v);
    #pragma unroll
    for (int k = 0; k < {M}; k++) d[b + (long long)k * st] = v[k];
}}
// x then y (forward) or y then x (inverse) on one z plane of the M x M x M block, in shared memory: one read, one write
extern "C" __global__ void liftxy{M}(float* d, int inv) {{
    __shared__ float s[{M}][{M} + 1];
    long long c = blockIdx.x / {M}; int z = blockIdx.x % {M}, t = threadIdx.x;
    float* base = d + c * {C3}LL + (long long)z * {C * C};
    for (int y = 0; y < {M}; y++) s[y][t] = base[y * {C} + t];
    __syncthreads();
    float v[{M}];
    if (!inv) {{
        #pragma unroll
        for (int k = 0; k < {M}; k++) v[k] = s[t][k];
        fwd{M}(v);
        #pragma unroll
        for (int k = 0; k < {M}; k++) s[t][k] = v[k];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < {M}; k++) v[k] = s[k][t];
        fwd{M}(v);
        #pragma unroll
        for (int k = 0; k < {M}; k++) s[k][t] = v[k];
    }} else {{
        #pragma unroll
        for (int k = 0; k < {M}; k++) v[k] = s[k][t];
        inv{M}(v);
        #pragma unroll
        for (int k = 0; k < {M}; k++) s[k][t] = v[k];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < {M}; k++) v[k] = s[t][k];
        inv{M}(v);
        #pragma unroll
        for (int k = 0; k < {M}; k++) s[t][k] = v[k];
    }}
    __syncthreads();
    for (int y = 0; y < {M}; y++) base[y * {C} + t] = s[y][t];
}}
''' + (f'''
// the first forward step with the chunk mean taken off on load: x (chunks) - mu[chunk] -> forward x then y lift -> d
extern "C" __global__ void liftxy{M}c(const float* __restrict__ x, const float* __restrict__ mu, float* d) {{
    __shared__ float s[{M}][{M} + 1];
    long long c = blockIdx.x / {M}; int z = blockIdx.x % {M}, t = threadIdx.x; float m = mu[c];
    const float* src = x + c * {C3}LL + (long long)z * {C * C}; float* base = d + c * {C3}LL + (long long)z * {C * C};
    for (int y = 0; y < {M}; y++) s[y][t] = src[y * {C} + t] - m;
    __syncthreads();
    float v[{M}];
    #pragma unroll
    for (int k = 0; k < {M}; k++) v[k] = s[t][k];
    fwd{M}(v);
    #pragma unroll
    for (int k = 0; k < {M}; k++) s[t][k] = v[k];
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < {M}; k++) v[k] = s[k][t];
    fwd{M}(v);
    #pragma unroll
    for (int k = 0; k < {M}; k++) s[k][t] = v[k];
    __syncthreads();
    for (int y = 0; y < {M}; y++) base[y * {C} + t] = s[y][t];
}}
''' if M == C else '')


_SRC = "".join(_dev(C >> l) for l in range(LEV)) + r'''
extern "C" __global__ void quant(const float* coef, const int* P, float q, int* K, long long n) {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (t >= n) return;
    long long c = t / %(C3)d; int j = (int)(t %% %(C3)d);
    K[t] = (int)rintf(coef[c * %(C3)dLL + P[j]] / q);
}
extern "C" __global__ void quantdq(float* coef, const int* P, float q, int* K, int* nzf, long long n, float dz) {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (t >= n) return;
    long long c = t / %(C3)d; int j = (int)(t %% %(C3)d); long long a = c * %(C3)dLL + P[j];
    float u = coef[a] / q; int k = dz == 0.0f ? (int)rintf(u) : (int)copysignf(floorf(fabsf(u) + (0.5f - dz)), u); K[t] = k; coef[a] = (float)k * q; if (k != 0) atomicOr(nzf + c, 1);
}
extern "C" __global__ void finish(const float* x, float* r, const float* mu, float e, int* cnt, long long* oidx, int* ocorr, int omax, long long n) {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (t >= n) return;
    float v = r[t] + mu[t / %(C3)d]; float df = x[t] - v;
    if (fabsf(df) > e) { int c = (int)rintf(df / e); v = v + (float)c * e; int k = atomicAdd(cnt, 1); if (k < omax) { oidx[k] = t; ocorr[k] = c; } }
    r[t] = v;
}
// per-chunk bound versions (q[c] = QF * e[c]); finishv also keeps max |correction| in cnt[1]
// (launched with 256-thread blocks over n = chunks * C3: a block never spans two chunks)
extern "C" __global__ void quantdqv(float* coef, const int* P, const float* qa, int* K, int* nzf, long long n, float dz) {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; int nz = 0;
    long long c = t / %(C3)d;
    if (t < n) {
        int j = (int)(t %% %(C3)d); long long a = c * %(C3)dLL + P[j]; float q = qa[c];
        float u = coef[a] / q; int k = dz == 0.0f ? (int)rintf(u) : (int)copysignf(floorf(fabsf(u) + (0.5f - dz)), u); K[t] = k; coef[a] = (float)k * q; nz = k != 0;
    }
    if (__syncthreads_or(nz) && threadIdx.x == 0) atomicOr(nzf + c, 1);
}
// also: nf[chunk] = 1 when some voxel is more than the bound from the chunk mean (a chunk with nf 0 is stored as its mean)
extern "C" __global__ void finishv(const float* x, float* r, const float* mu, const float* ea, int* cnt, long long* oidx, int* ocorr, int omax, long long n, int* nf) {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; int far = 0;
    long long ch = t / %(C3)d;
    if (t < n) {
        float e = ea[ch]; float m = mu[ch]; float xv = x[t]; float v = r[t] + m; float df = xv - v; far = fabsf(xv - m) > e;
        if (fabsf(df) > e) { int c = (int)rintf(df / e); v = v + (float)c * e; int k = atomicAdd(cnt, 1); atomicMax(cnt + 1, abs(c)); if (k < omax) { oidx[k] = t; ocorr[k] = c; } }
        r[t] = v;
    }
    if (__syncthreads_or(far) && threadIdx.x == 0) atomicOr(nf + ch, 1);
}
extern "C" __global__ void dequant(const int* K, const int* P, float q, float* coef, long long n) {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (t >= n) return;
    long long c = t / %(C3)d; int j = (int)(t %% %(C3)d);
    coef[c * %(C3)dLL + P[j]] = (float)K[t] * q;
}
''' % dict(C3=C3)
_MOD = {}


def _mod():
    d = cp.cuda.Device().id
    if d not in _MOD: _MOD[d] = cp.RawModule(code=_SRC, options=("--fmad=false",))
    return _MOD[d]


QF = float(os.environ.get("WAVELET_Q", 1.5))                   # quantizer step = QF x bound (SPERR: 1.5)
DZ = float(os.environ.get("WAVELET_DZ", 0.0))                   # dead zone: |c| / q rounded down when its fraction < 0.5 + DZ
ORDER = os.environ.get("WAVELET_ORDER", "morton")             # coefficient order within a band: raster or morton (2x2x2 blocks)


def _order(a):
    if ORDER == "raster": return a.ravel()
    m = a.shape[0]; b = int(round(math.log2(m))); g = np.arange(m); key = np.zeros((m, m, m), np.int64)
    for k in range(b):
        bit = lambda v: ((v >> k) & 1).astype(np.int64)
        key |= (bit(g)[:, None, None] << (3 * k + 2)) | (bit(g)[None, :, None] << (3 * k + 1)) | (bit(g)[None, None, :] << (3 * k))
    return a.ravel()[np.argsort(key.ravel(), kind="stable")]


def band_perm():
    """Mallat-layout index of each coefficient in band order: the approximation, then per level from coarsest the 7 detail
    bands (orientation bits x = 1, y = 2, z = 4), each in raster order"""
    idx = np.arange(C3).reshape(C, C, C); out = [_order(idx[:C >> LEV, :C >> LEV, :C >> LEV])]
    for l in reversed(range(LEV)):
        m, hm = C >> l, C >> (l + 1)
        for o in range(1, 8):
            sl = tuple(slice(hm, m) if (o >> a) & 1 else slice(0, hm) for a in (2, 1, 0))   # (z, y, x) slices; bit 0 = x
            out.append(_order(idx[sl]))
    p = np.concatenate(out).astype(np.int32); assert np.array_equal(np.sort(p), np.arange(C3)); return p


_P = {}
def _perm():
    d = cp.cuda.Device().id
    if d not in _P: _P[d] = cp.asarray(band_perm())
    return _P[d]


FUSE_XY = os.environ.get("WAVELET_FUSE_XY", "1") == "1"


def _lift(v, inv, lmin=0, src=None):
    """src = (x, mu): forward only, v = transform(x - mu per chunk), the centring done in the first x-y step (no extra pass)"""
    m = _mod(); n = v.shape[0] // C; levels = list(range(lmin, LEV)); axes = (0, 1, 2)
    assert src is None or (FUSE_XY and not inv and lmin == 0)
    for l in (reversed(levels) if inv else levels):
        M = C >> l; nl = n * M * M; f = m.get_function(f"lift{M}")
        if FUSE_XY:
            fz = lambda: f(((nl + 127) // 128,), (128,), (v, np.int64(nl), np.int32(2), np.int32(inv)))
            if src is not None and l == 0: fxy = lambda: m.get_function(f"liftxy{M}c")((n * M,), (M,), (src[0], src[1], v))
            else: fxy = lambda: m.get_function(f"liftxy{M}")((n * M,), (M,), (v, np.int32(inv)))
            if inv: fz(); fxy()
            else: fxy(); fz()
            continue
        for a in (tuple(reversed(axes)) if inv else axes):
            f(((nl + 127) // 128,), (128,), (v, np.int64(nl), np.int32(a), np.int32(inv)))


def coef_level():
    """(C, C, C) int: each Mallat-layout coefficient's level, 1 = finest detail .. LEV, LEV + 1 = the approximation"""
    g = np.arange(C); m = np.maximum.reduce(np.meshgrid(g, g, g, indexing="ij"))
    return np.where(m < C >> LEV, LEV + 1, np.floor(np.log2(C / (m + 1))).astype(int) + 1)


_QS = {}


def qscale(qs, gpu=True):
    """per-coefficient step factor, (C, C, C) float32 in Mallat layout, for a store's cfg["qscale"] = {"from_level": l,
    "factor": f}: the detail levels l and coarser and the approximation are quantized with step f x q. None if qs is empty.
    Finer steps on the coarse levels shrink each chunk's smooth error, which is what shows as a step at chunk faces."""
    if not qs: return None
    k = (int(qs["from_level"]), float(qs["factor"]), gpu, cp.cuda.Device().id if gpu else -1)
    if k not in _QS:
        s = np.where(coef_level() >= k[0], np.float32(k[1]), np.float32(1)).astype(np.float32)
        _QS[k] = cp.asarray(s) if gpu else s
    return _QS[k]


def transform(v):      # (n * 64, 64, 64) float32 chunks, in place: mean-free chunks -> Mallat coefficients
    _lift(v, 0)


CENTER_FUSED = [True]                                           # transform_centered: the mean subtraction inside the first lift


def transform_centered(x, mu):
    """x: (n * 64, 64, 64) float32 chunks, mu: (n,) chunk means -> new array of the Mallat coefficients of x - mu (x unchanged)"""
    n = x.shape[0] // C
    if not (CENTER_FUSED[0] and FUSE_XY):
        v = (x.reshape(n, C3) - mu[:, None]).reshape(x.shape); transform(v); return v
    v = cp.empty_like(x); _lift(v, 0, src=(x, mu)); return v


def inverse_to(v, lmin):
    """partial inverse: levels LEV-1 .. lmin; each chunk's [:C >> lmin]^3 corner then holds its level-lmin approximation
    (a CDF 9/7 low-pass, 2x decimated per level, gain 2^1.5 per level)"""
    _lift(v, 1, lmin)


def inverse(v):
    _lift(v, 1)


def encode_slab(d, e, order=None):
    """d: (64, Y, X) float32 on the GPU, Y, X multiples of 64 -> dict(blobs (host uint8), boff, perm, n, recon (chunks), n_const)"""
    from . import wavelet_rc as WR; return WR.encode_slab(d, e, order)


def decode_blobs_gpu(blobs, cfg):
    """chunk blobs -> (n * 64, 64, 64) float32 on the GPU, bit-identical to the encoder's reconstruction"""
    from . import wavelet_rc as WR; return WR.decode_blobs_gpu(blobs, cfg)


# ---------------------------------------------------------------- CPU (numpy), the same float32 arithmetic in the same order
def _nx(e): return np.concatenate([e[..., 1:], e[..., -1:]], -1)
def _pv(o): return np.concatenate([o[..., :1], o[..., :-1]], -1)


def _inv_line(v):           # last axis
    Hh = v.shape[-1] // 2; e = v[..., :Hh].copy(); o = v[..., Hh:] * F["NE"]
    e = e * F["IE"] - F["D"] * (_pv(o) + o); o = o - F["G"] * (e + _nx(e)); e = e - F["B"] * (_pv(o) + o); o = o - F["A"] * (e + _nx(e))
    out = np.empty_like(v); out[..., 0::2] = e; out[..., 1::2] = o; return out


def _fwd_line(v):
    e, o = v[..., 0::2].copy(), v[..., 1::2].copy()
    o = o + F["A"] * (e + _nx(e)); e = e + F["B"] * (_pv(o) + o); o = o + F["G"] * (e + _nx(e)); e = F["EPS"] * (e + F["D"] * (_pv(o) + o))
    return np.concatenate([e, o * F["NIE"]], -1)


def _along(v, ax, m, f):    # v: (z, y, x); axis 0 = x (last), 1 = y, 2 = z
    a = (2, 1, 0)[ax]; s = [slice(None)] * 3
    for k in range(3): s[k] = slice(0, m)
    sub = np.moveaxis(v[tuple(s)], a, -1); v[tuple(s)] = np.moveaxis(f(sub), -1, a)


def inverse_cpu(c, lmin=0):
    v = c.astype(np.float32).copy()
    for l in reversed(range(lmin, LEV)):
        for a in (2, 1, 0): _along(v, a, C >> l, _inv_line)
    return v


def transform_cpu(x):
    v = x.astype(np.float32).copy()
    for l in range(LEV):
        for a in (0, 1, 2): _along(v, a, C >> l, _fwd_line)
    return v


def decode_chunk_cpu(blob, cfg):
    """one chunk blob -> (64, 64, 64) float32 numpy, bit-identical to the GPU"""
    from . import wavelet_rc as WR; return WR.decode_chunk_cpu(blob, cfg)
