"""wavelet with the range coder (rangecoder) in place of bitmap + zstd.
kind 5 (written now) = [5][f32 mean][varint outliers][varint mask: stream s non-empty][varint bytes per non-empty stream]
                       [the non-empty streams][outliers: u32 (voxel index << 14 | correction & 0x3FFF)]
                       streams in rangecoder.layout(kind 5, cfg["rc_parts"]) order
kind 4 (read only)   = [4][f32 mean][varint outliers][8 varint stream bytes][8 streams][outliers], rangecoder's 8-stream layout
kind 3               = [3][f32 mean] (constant chunk: every voxel within the bound of the mean).
encode_groups codes several groups of chunks (e.g. a full-resolution slab and pending pyramid layers, each with its own
bound and shard order) in one pass: the range coder's time is set by its longest stream, not by the number of chunks."""
import struct
import numpy as np, cupy as cp
from . import wavelet as W; from . import store as ZH; from . import rangecoder as RC

KIND = 5


def _varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F; v >>= 7
        if v: out.append(b | 0x80)
        else: out.append(b); return bytes(out)


def _rd_varint(b, p):
    v = 0; s = 0
    while True:
        x = b[p]; p += 1; v |= (x & 0x7F) << s; s += 7
        if not x & 0x80: return v, p


_SIDE = {}


def _side():
    k = (cp.cuda.Device().id, cp.cuda.get_current_stream().ptr)
    if k not in _SIDE: _SIDE[k] = cp.cuda.Stream(non_blocking=True)
    return _SIDE[k]


def parts(): return [RC.P1, RC.P0]


def cfg_rc():
    """the range-coder settings a store records (decoders read them back from cfg)"""
    return dict(rc_parts=parts(), rc_init=RC.INIT)


def _varints(vals, keep):
    """vals (n, m) int64 >= 0, keep (n, m) bool -> (bytes (n, m, 5) uint8, byte mask (n, m, 5) bool)"""
    nbv = 1 + sum((vals >= 1 << (7 * k)).astype(np.int64) for k in range(1, 5))
    vb = np.stack([(vals >> (7 * k)) & 0x7F | np.where(nbv > k + 1, 0x80, 0) for k in range(5)], 2).astype(np.uint8)
    return vb, (np.arange(5)[None, None, :] < nbv[:, :, None]) & keep[:, :, None]


def encode_groups(groups, qscale=None):
    """groups: [(x chunks (n_g * C, C, C) float32 on the GPU, bound e_g, shard order or None)] -> [es per group]
    qscale: a store's cfg["qscale"] (finer steps on the coarse levels; wavelet.qscale), the same for every group
    (es: blobs, boff, perm, n, recon (chunks), n_const, outliers; as store.encode_slab)"""
    assert W.ORDER == "morton"
    C, C3 = W.C, W.C3; f32 = np.float32; P = W._perm(); mod = W._mod()
    ng = [g[0].shape[0] // C for g in groups]; n = sum(ng); N = n * C3
    x = groups[0][0] if len(groups) == 1 else cp.concatenate([g[0] for g in groups], 0)
    ea = cp.asarray(np.repeat(np.array([g[1] for g in groups], f32), ng)); qa = ea * f32(W.QF)
    mu = x.reshape(n, C3).mean(1, dtype=cp.float32)
    v = W.transform_centered(x, mu); s = W.qscale(qscale)
    if s is not None: v.reshape(n, C, C, C)[...] /= s
    K = cp.empty((n, C3), cp.int32); g = ((N + 255) // 256,), (256,); nzf = cp.zeros(n, cp.int32)
    mod.get_function("quantdqv")(*g, (v, P, qa, K, nzf, np.int64(N), f32(W.DZ)))
    if s is not None: v.reshape(n, C, C, C)[...] *= s                                  # (k q) s, as the decoders
    main = cp.cuda.get_current_stream(); ev = main.record(); side = _side()          # the coder runs beside the inverse + outlier check
    ST, _ = RC.layout(C, W.LEV, KIND); NS = ST.shape[0]
    import os; OV = os.environ.get("WRC_OV", "coder")
    if OV == "coder":
        with side:
            side.wait_event(ev); slots, ln, slot, _ = RC.encode(K, C, W.LEV, KIND, check=False, init=RC.INIT)
    if OV == "serial": slots, ln, slot, _ = RC.encode(K, C, W.LEV, KIND, check=False, init=RC.INIT)
    W.inverse(v)
    if OV == "inv":
        with side:
            side.wait_event(ev); slots, ln, slot, _ = RC.encode(K, C, W.LEV, KIND, check=False, init=RC.INIT)
    OM = 1 << 22; cnt = cp.zeros(2, cp.int32); oidx = cp.empty(OM, cp.int64); ocorr = cp.empty(OM, cp.int32)
    nf = cp.zeros(n, cp.int32)
    mod.get_function("finishv")(*g, (x, v, mu, ea, cnt, oidx, ocorr, np.int32(OM), np.int64(N), nf)); recon = v
    flat = nf == 0                                                                      # every voxel within the bound of the mean: store the mean
    main.wait_event(side.record())
    st = cp.asnumpy(cp.concatenate([cnt, ln.max(keepdims=True), flat.sum(keepdims=True).astype(cp.int32)]))   # the one sync before the lengths
    no_, cmax, lmax, nflat = (int(t) for t in st)
    assert no_ <= OM, "too many outliers"; assert cmax < 8192, "outlier correction out of range"
    if lmax > slot:                                                                     # rare: recode with larger slots
        with side: slots, ln, slot, _ = RC.encode(K, C, W.LEV, KIND, check=True, init=RC.INIT)          # (loops until every stream fits)
        main.wait_event(side.record())
    srt = cp.argsort(oidx[:no_]); oi = oidx[:no_][srt]; corr = ocorr[:no_][srt]
    if nflat:
        fi = cp.nonzero(flat)[0]; rv = recon.reshape(n, C3); rv[fi] = mu[fi][:, None]; kp = ~flat[oi // C3]; oi, corr = oi[kp], corr[kp]
    no = cp.diff(cp.searchsorted(oi, cp.arange(n + 1, dtype=cp.int64) * C3)).astype(cp.int64)   # outliers per chunk (oi sorted)
    op = (((oi % C3).astype(cp.uint32) << 14) | (corr.astype(cp.uint32) & cp.uint32(0x3FFF))).astype(cp.uint32)
    const_g = flat | ((nzf == 0) & (no == 0))
    lns = ln.reshape(n, NS).astype(cp.int64)
    hv = cp.asnumpy(cp.concatenate([lns, no[:, None], const_g[:, None].astype(cp.int64), mu.view(cp.int32).astype(cp.int64)[:, None]], 1))
    lns, nos, const, mus = hv[:, :NS], hv[:, NS], hv[:, NS + 1].astype(bool), hv[:, NS + 2].astype(np.int32).view(np.float32)
    # headers: kind, mean, varint outliers, varint mask, varint lengths of the non-empty streams
    mask = ((lns > 0).astype(np.int64) << np.arange(NS, dtype=np.int64)[None, :]).sum(1)
    vals = np.concatenate([nos[:, None], mask[:, None], lns], 1); keep = np.concatenate([np.ones((n, 2), bool), lns > 0], 1)
    vb, km_v = _varints(vals, keep)
    km_v[const] = False
    head = np.zeros((n, 5), np.uint8); head[:, 0] = KIND; head[const, 0] = 3; head[:, 1:] = mus.view(np.uint8).reshape(n, 4)
    full_h = np.concatenate([head, vb.reshape(n, -1)], 1); km = np.concatenate([np.ones((n, 5), bool), km_v.reshape(n, -1)], 1)
    hl = km.sum(1).astype(np.int64); hflat = full_h[km]
    body = np.where(const, 0, lns.sum(1) + 4 * nos)
    # placement: groups one after another, each group's chunks in its shard order
    c0 = np.concatenate([[0], np.cumsum(ng)]).astype(np.int64); start = np.empty(n, np.int64); base = 0; boffs = []
    for gi, (gx, ge, order) in enumerate(groups):
        a, b = c0[gi], c0[gi + 1]; perm = np.arange(b - a, dtype=np.int32) if order is None else np.asarray(order, np.int32)
        bl = (hl[a:b] + body[a:b])[perm]; boff = np.concatenate([[0], np.cumsum(bl)]).astype(np.int64)
        s_ = np.empty(b - a, np.int64); s_[perm] = boff[:-1]; start[a:b] = base + s_; boffs.append((perm, boff, base)); base += int(boff[-1])
    dense = cp.empty(max(1, base), cp.uint8)
    so = (start + hl)[:, None] + np.concatenate([np.zeros((n, 1), np.int64), np.cumsum(lns, 1)[:, :-1]], 1)
    use = (lns > 0) & ~const[:, None]
    if use.any():
        idx = np.nonzero(use.ravel())[0]
        ZH._K.get_function("place2")((idx.size,), (256,), (slots, np.int64(slot), cp.asarray(idx.astype(np.int32)), cp.asarray(lns.ravel()[idx]),
                                                          cp.asarray(so.ravel()[idx]), dense))
    if oi.size:
        ZH._K.get_function("scatter_var")((n,), (256,), (op.view(cp.uint8), ZH._rows_off(4 * no), dense, np.int64(0), cp.asarray(start + hl + lns.sum(1))))
    hb = cp.asnumpy(dense)
    hb[np.repeat(start, hl) + (np.arange(int(hl.sum())) - np.repeat(np.cumsum(hl) - hl, hl))] = hflat
    rc = recon.reshape(n * C, C, C); res = []
    for gi, (perm, boff, b0) in enumerate(boffs):
        a, b = c0[gi], c0[gi + 1]
        res.append(dict(blobs=hb[b0:b0 + int(boff[-1])], boff=boff, perm=perm, n=int(b - a), recon=rc[a * C:b * C], n_const=int(const[a:b].sum()),
                        outliers=int(nos[a:b].sum()), escapes=0))
    return res


def encode_slab(d, e, order=None, qscale=None):
    return encode_groups([(ZH.to_chunks(d), e, order)], qscale)[0]


def _parse(b):
    """-> mean, outliers, stream lengths (NS), payload start, kind"""
    k = b[0]; mu = struct.unpack_from("<f", b, 1)[0]; nout, p = _rd_varint(b, 5); lens = []
    if k == 4:
        for _ in range(8): l, p = _rd_varint(b, p); lens.append(l)
        return mu, nout, lens, p, 4
    mask, p = _rd_varint(b, p); ns = _ns()
    for s in range(ns):
        if mask >> s & 1: l, p = _rd_varint(b, p); lens.append(l)
        else: lens.append(0)
    return mu, nout, lens, p, 5


_PARTS = [[1, 2]]; _NS = {}


def _ns():
    k = (W.LEV, tuple(_PARTS[0]))
    if k not in _NS: _NS[k] = RC.layout(W.C, W.LEV, 5, *_PARTS[0])[0].shape[0]
    return _NS[k]


def _setparts(cfg): _PARTS[0] = list(cfg.get("rc_parts", [1, 2]))


def decode_blobs_gpu(blobs, cfg):
    _setparts(cfg)
    C, C3 = W.C, W.C3; n = len(blobs); f32 = np.float32; e = f32(cfg["e"]); q = f32(W.QF * cfg["e"])
    kinds = {b[0] for b in blobs if b[0] != 3}; assert len(kinds) <= 1, "mixed chunk kinds"; kind = kinds.pop() if kinds else 5
    ns = RC.layout(C, W.LEV, kind, *_PARTS[0])[0].shape[0]
    al = np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.int64); hb = np.frombuffer(b"".join(blobs), np.uint8)
    ioff = np.zeros((n, ns), np.int64); ilen = np.full((n, ns), -1, np.int32); mu = np.zeros(n, np.float32); oo, oc = [], []
    for j, b in enumerate(blobs):
        if b[0] == 3: mu[j] = struct.unpack_from("<f", b, 1)[0]; continue
        m_, nout, lens, p, _ = _parse(b); mu[j] = m_
        ioff[j] = al[j] + p + np.concatenate([[0], np.cumsum(lens)[:-1]]); ilen[j] = lens
        if nout: a = al[j] + p + sum(lens); oo.append(hb[a:a + 4 * nout].view(np.uint32)); oc.append(np.full(nout, j, np.int64))
    K = RC.decode(cp.asarray(hb), cp.asarray(ioff.ravel()), cp.asarray(ilen.ravel()), n, C, W.LEV, kind, _PARTS[0], cfg.get("rc_init", 0) if kind == 5 else 0)
    v = cp.empty((n * C, C, C), cp.float32); N = n * C3
    W._mod().get_function("dequant")(((N + 255) // 256,), (256,), (K, W._perm(), q, v, np.int64(N)))
    s = W.qscale(cfg.get("qscale"))
    if s is not None: v.reshape(n, C, C, C)[...] *= s
    W.inverse(v); r = v.reshape(n, C3) + cp.asarray(mu)[:, None]
    if oo:
        w = cp.asarray(np.concatenate(oo)); ch = cp.asarray(np.concatenate(oc)); ix = (w >> 14).astype(cp.int64)
        cr = (w & 0x3FFF).astype(cp.int32); cr = cp.where(cr >= 8192, cr - 16384, cr)
        r[ch, ix] = r[ch, ix] + cr.astype(cp.float32) * e
    cj = [j for j, b in enumerate(blobs) if b[0] == 3]
    if cj: r[cp.asarray(cj)] = cp.asarray(mu)[cp.asarray(cj)][:, None]
    return r.reshape(n * C, C, C)


def coarse_streams(cfg, n, kind=5):
    """streams a level-n approximation needs (n >= 1: every stream but the finest level's; n >= 2: stream 0 only for kind 5)"""
    _setparts(cfg); ST, ph = RC.layout(W.C, W.LEV, kind, *_PARTS[0])
    if kind == 4: return 1 if n >= 1 else 8
    return ph[1][0] if n >= 2 else (ph[2][0] if n >= 1 else ST.shape[0])


def prefix_bytes(b, cfg, n):
    """bytes of chunk blob b that a level-n approximation reads (header + the coarse streams)"""
    if b[0] == 3: return 5
    _setparts(cfg); mu, nout, lens, p, kind = _parse(b); return p + sum(lens[:coarse_streams(cfg, n, kind)])


def decode_lowpass_gpu(blobs, cfg, n):
    """chunk blobs -> (len * M, M, M) float32 on the GPU, M = 64 >> n: each chunk's level-n wavelet approximation in data
    units (CDF 9/7 low-pass, sample k centred on voxel 2^n k), decoded from the coarse streams only; outlier corrections are
    full-resolution and not applied. Blobs may be prefixes (prefix_bytes) of the stored chunks."""
    _setparts(cfg)
    C, C3 = W.C, W.C3; m_ = len(blobs); f32 = np.float32; q = f32(W.QF * cfg["e"]); M = C >> n
    kinds = {b[0] for b in blobs if b[0] != 3}; assert len(kinds) <= 1, "mixed chunk kinds"; kind = kinds.pop() if kinds else 5
    ns = RC.layout(C, W.LEV, kind, *_PARTS[0])[0].shape[0]; nc = coarse_streams(cfg, n, kind)
    al = np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.int64); hb = np.frombuffer(b"".join(blobs), np.uint8)
    ioff = np.zeros((m_, ns), np.int64); ilen = np.zeros((m_, ns), np.int32); mu = np.zeros(m_, np.float32)
    for j, b in enumerate(blobs):
        if b[0] == 3: mu[j] = struct.unpack_from("<f", b, 1)[0]; continue
        m0, nout, lens, p, _ = _parse(b); mu[j] = m0
        ioff[j] = al[j] + p + np.concatenate([[0], np.cumsum(lens)[:-1]]); ilen[j, :nc] = lens[:nc]
    K = RC.decode(cp.asarray(hb), cp.asarray(ioff.ravel()), cp.asarray(ilen.ravel()), m_, C, W.LEV, kind, _PARTS[0], cfg.get("rc_init", 0) if kind == 5 else 0)
    v = cp.empty((m_ * C, C, C), cp.float32); N = m_ * C3
    W._mod().get_function("dequant")(((N + 255) // 256,), (256,), (K, W._perm(), q, v, np.int64(N)))
    s = W.qscale(cfg.get("qscale"))
    if s is not None: v.reshape(m_, C, C, C)[...] *= s
    W.inverse_to(v, n)
    a = v.reshape(m_, C, C, C)[:, :M, :M, :M] * f32(2.0 ** (-1.5 * n)) + cp.asarray(mu)[:, None, None, None]
    return cp.ascontiguousarray(a).reshape(m_ * M, M, M)


_PN = None


def decode_chunk_cpu(b, cfg):
    global _PN
    _setparts(cfg)
    C, C3 = W.C, W.C3
    if _PN is None: _PN = W.band_perm()
    f32 = np.float32; e = f32(cfg["e"]); q = f32(W.QF * cfg["e"])
    if b[0] == 3: return np.full((C, C, C), f32(struct.unpack_from("<f", b, 1)[0]), np.float32)
    mu, nout, lens, p, kind = _parse(b); ss = []
    for l in lens: ss.append(b[p:p + l]); p += l
    K = RC.decode_cpu(ss, C, W.LEV, kind, _PARTS[0], cfg.get("rc_init", 0) if kind == 5 else 0); coef = np.zeros(C3, np.float32); coef[_PN] = K.astype(np.float32) * q
    s = W.qscale(cfg.get("qscale"), gpu=False)
    if s is not None: coef = (coef.reshape(C, C, C) * s).reshape(C3)
    r = (W.inverse_cpu(coef.reshape(C, C, C)).reshape(C3) + f32(mu)).astype(np.float32)
    if nout:
        w = np.frombuffer(b[p:p + 4 * nout], np.uint32); ix = (w >> 14).astype(np.int64); cr = (w & 0x3FFF).astype(np.int32); cr = np.where(cr >= 8192, cr - 16384, cr)
        r[ix] = r[ix] + cr.astype(np.float32) * e
    return r.reshape(C, C, C)
