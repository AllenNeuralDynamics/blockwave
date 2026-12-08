"""Context-adaptive binary range coder for wavelet's quantized coefficients (band order, Morton order within a band).
LZMA's range coder (12-bit probabilities, adaptation shift 5, carry via cache; the always-zero first byte dropped).
Per chunk, 8 streams, one GPU thread each: stream 0 = the approximation and every detail level but the finest;
streams 1..7 = the 7 finest detail bands. Within a band: per 4^3 Morton block (64 consecutive codes) a zero-block flag
(context: level, any nonzero in the 8 parent coefficients, previous block's flag); in a nonzero block, per code a
significance bit (context: level, |parent| (0, 1, 2+), nonzero causal neighbours x-1, y-1, z-1 (0, 1, 2+)), a sign
(bypass), magnitude - 1 in unary to 14 (context: level, parent or neighbour nonzero, bin) and an adaptive Exp-Golomb
escape beyond. The approximation: adaptive Exp-Golomb of zigzag values. Parents of the finest bands are in stream 0,
so the decoder runs stream 0 first. CPU decoder (numba) does the same integer arithmetic: bit-identical.
Stream layouts (layout()): kind 4 = the 8 streams above. Kind 5 (default) splits further so no one thread carries most of a
chunk: stream 0 = the approximation and levels 2+, then each second-finest band in P1 parts, then each finest band in P0
parts (a part = a contiguous Morton range of whole 4^3 blocks; a neighbour before the part's start counts as zero, so parts
decode independently). Decode phases: stream 0, the second-finest parts (parents in stream 0), the finest parts.
GPU threads: consecutive threads take the same stream of consecutive chunks (similar work within a warp).
Initial probabilities (init): 0 = every context at 1/2; 1 = rc_tables.T1 (trained on real slabs: each context's
average P(0)), so short streams pay less for learning. A store records which one it used (cfg rc_init)."""
import numpy as np, cupy as cp

NS = 8; SLOT = 1 << 15                                       # bytes per stream slot (an overflowing call is recoded with larger slots)
import os
TPB = int(os.environ.get("RC_TPB", 8))
SHIFT = int(os.environ.get("RC_SHIFT", 5))
P1 = int(os.environ.get("RC_P1", 1)); P0 = int(os.environ.get("RC_P0", 2))   # kind 5: parts per second-finest / finest band
MODEL = int(os.environ.get("RC_MODEL", 0))
INIT = int(os.environ.get("RC_INIT", 1))                     # initial probabilities: 0 flat, 1 trained (rc_tables.T1)
NCTX = 448                                                   # probabilities per stream (MODEL 0): blk 32, sig 72, mag 224, sgn 72, ega 24, ege 24                    # context-model options (bits): 1 two-rate probabilities, 2 neighbour magnitudes, 4 per-orientation contexts, 8 sign contexts                    # probability adaptation shift                       # threads per block for the coder kernels


def bands(C, LEV):
    """(offset, side, level, parent band) per band, band_perm order"""
    out = [(0, C >> LEV, LEV, -1)]; off = (C >> LEV) ** 3
    for l in reversed(range(LEV)):
        m = C >> (l + 1)
        for o in range(1, 8):
            pb = 1 + (LEV - 2 - l) * 7 + (o - 1) if l + 1 < LEV else -1
            out.append((off, m, l, pb)); off += m ** 3
    assert off == C ** 3; return np.array(out, np.int32)


def layout(C, LEV, kind=5, p1=None, p0=None):
    """-> ST (NS, 4) int32 rows (first band, end band, lo, hi: a Morton range of a one-band part; hi 0 = whole bands), phases [(s0, s1)]"""
    p1 = P1 if p1 is None else p1; p0 = P0 if p0 is None else p0
    if kind == 4:
        s0 = 1 + 7 * (LEV - 1); return np.array([(0, s0, 0, 0)] + [(s0 + k, s0 + k + 1, 0, 0) for k in range(7)], np.int32), [(0, 1), (1, 8)]
    s0 = 1 + 7 * (LEV - 2); rows = [(0, s0, 0, 0)]
    for lvl, parts, b00 in ((1, p1, s0), (0, p0, s0 + 7)):
        N = (C >> (lvl + 1)) ** 3; assert N % (64 * parts) == 0
        for b in range(b00, b00 + 7):
            rows += [(b, b + 1, k * N // parts, (k + 1) * N // parts) for k in range(parts)] if parts > 1 else [(b, b + 1, 0, 0)]
    return np.array(rows, np.int32), [(0, 1), (1, 1 + 7 * p1), (1 + 7 * p1, 1 + 7 * (p1 + p0))]


def streams(LEV):
    nb = 1 + 7 * LEV; s0 = 1 + 7 * (LEV - 1)
    return np.array([0, s0] + [s0 + k for k in range(2, 8)] + [nb], np.int32)   # stream s: bands [SB[s], SB[s+1])


_SRC = r'''
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16;
#define NLV 8
#if MODEL & 1
struct PR { u16 a, b; };
__device__ __forceinline__ u32 pget(const PR& p) { return ((u32)p.a + p.b) >> 1; }
__device__ __forceinline__ void pup(PR& p, int b) { if (!b) { p.a += (4096 - p.a) >> 4; p.b += (4096 - p.b) >> 7; } else { p.a -= p.a >> 4; p.b -= p.b >> 7; } }
__device__ __forceinline__ void pinit(PR& p) { p.a = p.b = 2048; }
#else
struct PR { u16 a; };
__device__ __forceinline__ u32 pget(const PR& p) { return p.a; }
__device__ __forceinline__ void pup(PR& p, int b) { if (!b) p.a += (4096 - p.a) >> SHIFT; else p.a -= p.a >> SHIFT; }
__device__ __forceinline__ void pinit(PR& p) { p.a = 2048; }
#endif
#define NOR ((MODEL & 4) ? 3 : 1)
#define NNB ((MODEL & 2) ? 5 : 3)
#define NMC ((MODEL & 2) ? 3 : 2)
struct Enc {
    u64 low; u32 range, csize; unsigned char cache; unsigned char* out; int pos, cap, first;
#ifdef STATS
    const PR* base; unsigned* st;
#endif
    __device__ void init(unsigned char* o, int c) { low = 0; range = 0xFFFFFFFFu; csize = 1; cache = 0; out = o; pos = 0; cap = c; first = 1; }
    __device__ void emit(unsigned char b) { if (first) { first = 0; return; } if (pos < cap) out[pos] = b; pos++; }
    __device__ void shl() {
        if ((u32)low < 0xFF000000u || (low >> 32) != 0) {
            unsigned char carry = (unsigned char)(low >> 32), t = cache;
            do { emit((unsigned char)(t + carry)); t = 0xFF; } while (--csize != 0);
            cache = (unsigned char)((u32)low >> 24);
        }
        csize++; low = (u64)(((u32)low) << 8);
    }
    __device__ int bit(PR& p, int b) {
#ifdef STATS
        atomicAdd(st + 2 * (int)(&p - base) + b, 1u);
#endif
        u32 bound = (range >> 12) * pget(p); pup(p, b);
        if (!b) { range = bound; } else { low += bound; range -= bound; }
        while (range < (1u << 24)) { range <<= 8; shl(); }
        return b;
    }
    __device__ int byp(int b) { range >>= 1; if (b) low += range; while (range < (1u << 24)) { range <<= 8; shl(); } return b; }
    __device__ void flush() { for (int i = 0; i < 5; i++) shl(); }
};
struct Dec {
    u32 code, range; const unsigned char* in; int pos, len;
    __device__ unsigned char nx() { return pos < len ? in[pos++] : 0; }
    __device__ void init(const unsigned char* i, int l) { in = i; len = l; pos = 0; range = 0xFFFFFFFFu; code = 0; for (int k = 0; k < 4; k++) code = (code << 8) | nx(); }
    __device__ int bit(PR& p, int) {
        u32 bound = (range >> 12) * pget(p); int b;
        if (code < bound) { range = bound; b = 0; } else { code -= bound; range -= bound; b = 1; }
        pup(p, b);
        while (range < (1u << 24)) { range <<= 8; code = (code << 8) | nx(); }
        return b;
    }
    __device__ int byp(int) { range >>= 1; int b = 0; if (code >= range) { code -= range; b = 1; } while (range < (1u << 24)) { range <<= 8; code = (code << 8) | nx(); } return b; }
    __device__ void flush() {}
};
struct Ctx { PR blk[NOR * NLV * 4], sig[NOR * NLV * 3 * NNB], mag[NOR * NLV * NMC * 14], sgn[NLV * 9], ega[24], ege[24]; };
__device__ __forceinline__ int mort(int z, int y, int x) { int k = 0; for (int i = 0; i < 6; i++) k |= (((z >> i) & 1) << (3 * i + 2)) | (((y >> i) & 1) << (3 * i + 1)) | (((x >> i) & 1) << (3 * i)); return k; }
__device__ __forceinline__ void demort(int k, int& z, int& y, int& x) { z = y = x = 0; for (int i = 0; i < 6; i++) { z |= ((k >> (3 * i + 2)) & 1) << i; y |= ((k >> (3 * i + 1)) & 1) << i; x |= ((k >> (3 * i)) & 1) << i; } }
template <class R, bool E> __device__ u32 eg(R& rc, PR* c, u32 u) {
    u32 v = u + 1; int nb = 0;
    if (E) { int t = 31 - __clz(v); for (int i = 0; i < t; i++) rc.bit(c[min(i, 23)], 1); rc.bit(c[min(t, 23)], 0); nb = t; }
    else { while (nb < 31 && rc.bit(c[min(nb, 23)], 0)) nb++; }
    u32 r = 1; for (int i = nb - 1; i >= 0; i--) r = (r << 1) | (u32)rc.byp(E ? (int)((v >> i) & 1) : 0);
    return r - 1;
}
template <class R, bool E> __device__ void coef(R& rc, Ctx& c, int* K, const int* BI, int b, int i, int lo) {
    int off = BI[4 * b], m = BI[4 * b + 1], lv = BI[4 * b + 2], pb = BI[4 * b + 3];
    const int MX = 0x9249249 & (m * m * m - 1), MY = MX << 1, MZ = MX << 2; const int* Kb = K + off;   // Morton bit masks: decrement one coordinate
    int ix = (((i & MX) - 1) & MX) | (i & ~MX), iy = (((i & MY) - 1) & MY) | (i & ~MY), iz = (((i & MZ) - 1) & MZ) | (i & ~MZ);
    int vx = ((i & MX) && ix >= lo) ? Kb[ix] : 0, vy = ((i & MY) && iy >= lo) ? Kb[iy] : 0, vz = ((i & MZ) && iz >= lo) ? Kb[iz] : 0;
    int pv = pb >= 0 ? K[BI[4 * pb] + (i >> 3)] : 0; int par = min(abs(pv), 2);
#if MODEL & 2
    int nb = min(min(abs(vx), 2) + min(abs(vy), 2) + min(abs(vz), 2), 4); int c2 = (par + nb == 0) ? 0 : (par + nb <= 2 ? 1 : 2);
#else
    int nb = min((vx != 0) + (vy != 0) + (vz != 0), 2); int c2 = (par > 0 || nb > 0);
#endif
    int oc = (MODEL & 4) ? __popc((b - 1) % 7 + 1) - 1 : 0;
    int v = E ? K[off + i] : 0;
    int s = rc.bit(c.sig[((oc * NLV + lv) * 3 + par) * NNB + nb], v != 0);
    if (!s) return;
#if MODEL & 8
    int sc = (vx > 0) - (vx < 0) + 1, sp = (pv > 0) - (pv < 0) + 1; int neg = rc.bit(c.sgn[lv * 9 + sc * 3 + sp], v < 0);
#else
    int neg = rc.byp(v < 0);
#endif
    u32 u = E ? (u32)(abs(v) - 1) : 0;
    u32 uu = 0;
    while (uu < 14) { if (!rc.bit(c.mag[((oc * NLV + lv) * NMC + c2) * 14 + uu], E ? (u > uu) : 0)) break; uu++; }
    if (uu == 14) uu += eg<R, E>(rc, c.ege, E ? u - 14 : 0);
    if (!E) K[off + i] = neg ? -(int)(uu + 1) : (int)(uu + 1);
}
template <class R, bool E> __device__ void band(R& rc, Ctx& c, int* K, const int* BI, int b, int lo, int hi) {
    int off = BI[4 * b], m = BI[4 * b + 1], lv = BI[4 * b + 2], pb = BI[4 * b + 3], N = m * m * m; if (hi == 0) { lo = 0; hi = N; }
    if (b == 0) {
        for (int i = 0; i < N; i++) {
            int v = E ? K[off + i] : 0; u32 zz = E ? (v >= 0 ? 2u * (u32)v : 2u * (u32)(-v) - 1u) : 0;
            u32 r = eg<R, E>(rc, c.ega, zz); if (!E) K[off + i] = (r & 1) ? -(int)((r + 1) >> 1) : (int)(r >> 1);
        }
        return;
    }
    if (N < 64) { for (int i = 0; i < N; i++) coef<R, E>(rc, c, K, BI, b, i, 0); return; }
    int prev = 0;
    for (int j = lo / 64; j < hi / 64; j++) {
        int pany = 0;
        if (pb >= 0) { const int* P = K + BI[4 * pb] + j * 8; for (int t = 0; t < 8; t++) pany |= P[t] != 0; }
        int f = 0;
        if (E) { const int* Q = K + off + j * 64; for (int t = 0; t < 64; t++) f |= Q[t] != 0; }
        int oc = (MODEL & 4) ? __popc((b - 1) % 7 + 1) - 1 : 0;
        f = rc.bit(c.blk[(oc * NLV + lv) * 4 + pany * 2 + prev], f); prev = f;
        if (f) for (int t = 0; t < 64; t++) coef<R, E>(rc, c, K, BI, b, j * 64 + t, lo);
    }
}
#ifdef INITP
__constant__ u16 INITT[] = { INITP };
#endif
__device__ void cinit(Ctx& c) {
#ifdef INITP
    { PR* p = (PR*)&c; for (int i = 0; i < (int)(sizeof(Ctx) / sizeof(PR)); i++) p[i].a = INITT[i]; return; }
#endif
    for (int i = 0; i < NOR * NLV * 4; i++) pinit(c.blk[i]); for (int i = 0; i < NOR * NLV * 3 * NNB; i++) pinit(c.sig[i]);
    for (int i = 0; i < NOR * NLV * NMC * 14; i++) pinit(c.mag[i]); for (int i = 0; i < NLV * 9; i++) pinit(c.sgn[i]);
    for (int i = 0; i < 24; i++) { pinit(c.ega[i]); pinit(c.ege[i]); }
}
// stream s of chunk j: thread t = s * n + j; slot / length index q = j * NS + s
extern "C" __global__ void rc_enc(const int* Kall, int C3, int n, const int* BI, const int* ST, int NS, int NBD, unsigned char* out, int slot, int* len
#ifdef STATS
    , unsigned* st
#endif
    ) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n * NS) return;
    int j = t % n, s = t / n, q = j * NS + s; int* K = (int*)Kall + (long long)j * C3;
    int b0 = ST[4 * s], b1 = ST[4 * s + 1], lo = ST[4 * s + 2], hi = ST[4 * s + 3];
    int a0 = BI[4 * b0] + (hi ? lo : 0), a1 = hi ? BI[4 * b0] + hi : (b1 < NBD ? BI[4 * b1] : C3); int any = 0;     // an all-zero stream is stored empty
    for (int i = a0; i < a1 && !any; i++) any = K[i] != 0;
    if (!any) { len[q] = 0; return; }
    Ctx c; cinit(c); Enc rc; rc.init(out + (long long)q * slot, slot);
#ifdef STATS
    rc.base = (const PR*)&c; rc.st = st;
#endif
    for (int b = b0; b < b1; b++) band<Enc, true>(rc, c, K, BI, b, lo, hi);
    rc.flush(); len[q] = rc.pos;
}
// streams s0 <= s < s1 of every chunk; input stream (j, s) at in + ioff[j * NS + s], ilen[...] bytes
extern "C" __global__ void rc_dec(int* Kall, int C3, int n, const int* BI, const int* ST, int NS, const unsigned char* in, const long long* ioff, const int* ilen, int s0, int s1) {
    int ns = s1 - s0; int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n * ns) return;
    int j = t % n, s = s0 + t / n; int* K = Kall + (long long)j * C3; int q = j * NS + s;
    if (ilen[q] <= 0) return;                                            // constant chunk or empty stream: zeros
    Ctx c; cinit(c); Dec rc; rc.init(in + ioff[q], ilen[q]);
    for (int b = ST[4 * s]; b < ST[4 * s + 1]; b++) band<Dec, false>(rc, c, K, BI, b, ST[4 * s + 2], ST[4 * s + 3]);
}
'''
_MOD = {}


def init_table(init):
    if init == 0: return np.full(NCTX, 2048, np.int64)
    from . import rc_tables as RT; return np.asarray(getattr(RT, f"T{init}"), np.int64)


def _mod(init=None, stats=False):
    init = INIT if init is None else init; k = (cp.cuda.Device().id, init, stats)
    if k not in _MOD:
        dfs = "#define NLV 8\n#define SHIFT " + str(SHIFT) + "\n#define MODEL " + str(MODEL) + "\n"
        if init: assert MODEL == 0; dfs += "#define INITP " + ",".join(str(int(v)) for v in init_table(init)) + "\n"
        if stats: dfs += "#define STATS 1\n"
        _MOD[k] = cp.RawModule(code=_SRC.replace("#define NLV 8", dfs), options=("-std=c++14",))
    return _MOD[k]


def stats(K, C, LEV, kind=5, parts=None, init=None):
    """(NCTX, 2) counts of 0 / 1 decisions per context over K's chunks (for training init tables)"""
    n = K.shape[0]; ST, _ = layout(C, LEV, kind, *(parts or (None, None))); ns = ST.shape[0]; BI, STd = _tabs(C, LEV, kind, parts)
    st = cp.zeros(2 * NCTX, cp.uint32); out = cp.empty((n * ns, SLOT), cp.uint8); ln = cp.empty(n * ns, cp.int32)
    _mod(init, True).get_function("rc_enc")(((n * ns + TPB - 1) // TPB,), (TPB,), (K, np.int32(C ** 3), np.int32(n), BI, STd, np.int32(ns), np.int32(1 + 7 * LEV), out, np.int32(SLOT), ln, st))
    return cp.asnumpy(st).reshape(NCTX, 2).astype(np.int64)


_BUF = {}; _TAB = {}


def _tabs(C, LEV, kind, parts):
    k = (cp.cuda.Device().id, C, LEV, kind, tuple(parts or (P1, P0)))
    if k not in _TAB: _TAB[k] = (cp.asarray(bands(C, LEV).ravel()), cp.asarray(layout(C, LEV, kind, *(parts or (None, None)))[0].ravel()))
    return _TAB[k]


def encode(K, C, LEV, kind=5, parts=None, check=True, init=None):
    """K: (n, C^3) int32 on the GPU (band order, Morton within band) -> (slots (n*NS, slot) uint8, lens (n*NS,) int32 on the GPU,
    slot, NS). Stream (j, s) is row j * NS + s. One host sync (the overflow check)."""
    n = K.shape[0]; d = (cp.cuda.Device().id, cp.cuda.get_current_stream().ptr)            # one buffer per CUDA stream (workers share a GPU)
    ST, _ = layout(C, LEV, kind, *(parts or (None, None))); ns = ST.shape[0]; BI, STd = _tabs(C, LEV, kind, parts)
    slot = SLOT; ln = cp.empty(n * ns, cp.int32)
    while True:
        if d not in _BUF or _BUF[d].size < n * ns * slot: _BUF[d] = cp.empty(n * ns * slot, cp.uint8)
        out = _BUF[d][:n * ns * slot].reshape(n * ns, slot)
        _mod(init).get_function("rc_enc")(((n * ns + TPB - 1) // TPB,), (TPB,), (K, np.int32(C ** 3), np.int32(n), BI, STd, np.int32(ns), np.int32(1 + 7 * LEV), out, np.int32(slot), ln))
        if not check: return out, ln, slot, ns                                             # the caller checks max(ln) <= slot
        m = int(ln.max())
        if m <= slot: return out, ln, slot, ns
        slot = 1 << int(np.ceil(np.log2(m)))                                               # rare: recode with larger slots


def decode(inbuf, ioff, ilen, n, C, LEV, kind=5, parts=None, init=0):
    """inbuf: device uint8, ioff (n*NS,) int64, ilen (n*NS,) int32 (<= 0 = zeros) -> K (n, C^3) int32"""
    ST, ph = layout(C, LEV, kind, *(parts or (None, None))); ns = ST.shape[0]
    K = cp.zeros((n, C ** 3), cp.int32); BI = cp.asarray(bands(C, LEV).ravel()); STd = cp.asarray(ST.ravel()); f = _mod(init).get_function("rc_dec")
    for s0, s1 in ph:
        nt = n * (s1 - s0); f(((nt + TPB - 1) // TPB,), (TPB,), (K, np.int32(C ** 3), np.int32(n), BI, STd, np.int32(ns), inbuf, ioff, ilen, np.int32(s0), np.int32(s1)))
    return K


# ------------------------------------------------------------------ CPU decoder (numba), the same integer arithmetic
_cpu = None


def _build_cpu():
    import numba as nb
    M32 = 0xFFFFFFFF; SH = SHIFT

    @nb.njit(cache=False, inline="always")
    def mort(z, y, x):
        k = 0
        for i in range(6): k |= (((z >> i) & 1) << (3 * i + 2)) | (((y >> i) & 1) << (3 * i + 1)) | (((x >> i) & 1) << (3 * i))
        return k

    @nb.njit(cache=False)
    def dec_stream(K, BI, b0, b1, lo, hi, buf, T):
        # st: [code, range, pos, len]; probabilities
        blk = T[0:32].copy(); sig = T[32:104].copy(); mag = T[104:328].copy(); ega = T[400:424].copy(); ege = T[424:448].copy()
        code = 0; rng = M32; pos = 0; L = buf.size
        for _ in range(4):
            v = buf[pos] if pos < L else 0; pos += 1 if pos < L else 0; code = ((code << 8) | v) & M32
        # local closures are not supported in numba with mutation; inline the coder with small helpers via arrays
        S = np.empty(3, np.int64); S[0] = code; S[1] = rng; S[2] = pos
        for b in range(b0, b1):
            off = BI[4 * b]; m = BI[4 * b + 1]; lv = BI[4 * b + 2]; pb = BI[4 * b + 3]; N = m * m * m
            l0 = lo; h0 = hi
            if h0 == 0:
                l0 = 0; h0 = N
            if b == 0:
                for i in range(N):
                    r = _eg(S, buf, ega)
                    K[off + i] = -((r + 1) >> 1) if (r & 1) else (r >> 1)
                continue
            if N < 64:
                for i in range(N): _coef(S, buf, K, BI, b, i, 0, sig, mag, ege)
                continue
            prev = 0
            for j in range(l0 // 64, h0 // 64):
                pany = 0
                if pb >= 0:
                    pbo = BI[4 * pb] + j * 8
                    for t in range(8):
                        if K[pbo + t] != 0: pany = 1
                ci = lv * 4 + pany * 2 + prev
                f = _bit(S, buf, blk, ci); prev = f
                if f:
                    for t in range(64): _coef(S, buf, K, BI, b, j * 64 + t, l0, sig, mag, ege)

    @nb.njit(cache=False, inline="always")
    def _norm(S, buf):
        while S[1] < (1 << 24):
            S[1] = (S[1] << 8) & M32; p = S[2]; v = buf[p] if p < buf.size else 0
            if p < buf.size: S[2] = p + 1
            S[0] = ((S[0] << 8) | v) & M32

    @nb.njit(cache=False)
    def _bit(S, buf, P, ci):
        p = P[ci]; bound = ((S[1] >> 12) * p) & M32
        if S[0] < bound: S[1] = bound; P[ci] = p + ((4096 - p) >> SH); b = 0
        else: S[0] -= bound; S[1] -= bound; P[ci] = p - (p >> SH); b = 1
        _norm(S, buf); return b

    @nb.njit(cache=False)
    def _byp(S, buf):
        S[1] >>= 1; b = 0
        if S[0] >= S[1]: S[0] -= S[1]; b = 1
        _norm(S, buf); return b

    @nb.njit(cache=False)
    def _eg(S, buf, c):
        nbits = 0
        while nbits < 31 and _bit(S, buf, c, min(nbits, 23)): nbits += 1
        r = 1
        for _ in range(nbits): r = (r << 1) | _byp(S, buf)
        return r - 1

    @nb.njit(cache=False)
    def _coef(S, buf, K, BI, b, i, lo, sig, mag, ege):
        off = BI[4 * b]; lv = BI[4 * b + 2]; pb = BI[4 * b + 3]
        z = 0; y = 0; x = 0
        for k in range(6):
            z |= ((i >> (3 * k + 2)) & 1) << k; y |= ((i >> (3 * k + 1)) & 1) << k; x |= ((i >> (3 * k)) & 1) << k
        nbc = 0
        if x > 0:
            ni = mort(z, y, x - 1)
            if ni >= lo and K[off + ni] != 0: nbc += 1
        if y > 0:
            ni = mort(z, y - 1, x)
            if ni >= lo and K[off + ni] != 0: nbc += 1
        if z > 0:
            ni = mort(z - 1, y, x)
            if ni >= lo and K[off + ni] != 0: nbc += 1
        par = min(abs(K[BI[4 * pb] + (i >> 3)]), 2) if pb >= 0 else 0
        if not _bit(S, buf, sig, lv * 9 + par * 3 + min(nbc, 2)): return
        neg = _byp(S, buf); c2 = 1 if (par > 0 or nbc > 0) else 0; uu = 0
        while uu < 14:
            if not _bit(S, buf, mag, (lv * 2 + c2) * 14 + uu): break
            uu += 1
        if uu == 14: uu += _eg(S, buf, ege)
        K[off + i] = -(uu + 1) if neg else uu + 1

    return dec_stream


def decode_cpu(streams_bytes, C, LEV, kind=5, parts=None, init=0):
    """streams_bytes: the NS bytes objects of one chunk, in stream order -> K (C^3,) int32 (band order)"""
    global _cpu
    if _cpu is None: _cpu = _build_cpu()
    BI = bands(C, LEV).ravel().astype(np.int64); ST, _ = layout(C, LEV, kind, *(parts or (None, None))); K = np.zeros(C ** 3, np.int64); T = init_table(init)
    for s, (b0, b1, lo, hi) in enumerate(ST):
        if len(streams_bytes[s]): _cpu(K, BI, int(b0), int(b1), int(lo), int(hi), np.frombuffer(streams_bytes[s], np.uint8).astype(np.int64), T)
    return K.astype(np.int32)
