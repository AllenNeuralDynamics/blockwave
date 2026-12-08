"""Numbers and arrays behind the README's worked example ("How it works", Sections 2-7): one 64^3 chunk of the structured
test ROI (fetch_crops.py) traced through the pipeline, with one 5 x 5 patch and one voxel followed through every step.

    python docs/how_it_works/run_trace.py --crops <cache dir> --maps <dark maps dir> --gain <e-/DN> [--gpu 1]

Writes data/trace.json (every number quoted in the README) and data/trace.npz (the arrays make_figs.py draws).

The pipeline runs as in run_crops.py: camera model with the offset map, the noisy-pixel step, the blockwave denoiser
("balanced", the default tensor-core filter) on the whole ROI, and the wavelet coder at bound 1 on the chunk. The
denoiser's steps for the traced voxel are recomputed independently in numpy, from the matches of the FP32 kernel
(_bm_fp32, the same matching), and checked against both kernels' output. The range coder's bits per decision are its
information content, -log2 of the probability the coder assigned (the same context model and adaptation, in Python);
their sum per stream is checked against the stream lengths actually written."""
import argparse, json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--maps", required=True); ap.add_argument("--gain", type=float, required=True)
ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--pool-gb", type=float, default=3.0)
ap.add_argument("--chunk", type=int, nargs=3, default=[0, 320, 192], help="chunk origin in the ROI (z, y, x), multiples of 64")
ap.add_argument("--plane", type=int, default=32, help="z plane of the chunk that holds the traced patch")
ap.add_argument("--voxel", type=int, nargs=2, default=None, help="traced voxel (y, x) in the chunk; default: chosen at a neurite edge")
A = ap.parse_args()

import cupy as cp
cp.cuda.Device(A.gpu).use(); cp.get_default_memory_pool().set_limit(size=int(A.pool_gb * 2 ** 30))
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))  # noqa: E401, E702
import compare_pipelines as C  # noqa: E402
from blockwave import denoiser as DN, noisy_pixels as NP, flat as FS, _bm_fp32 as L
from blockwave import wavelet as W, wavelet_rc as WR, rangecoder as RC

OUT = os.path.join(HERE, "data"); os.makedirs(OUT, exist_ok=True)
INFO = json.load(open(os.path.join(A.crops, "crops.json"))); cr = INFO["crops"]["structured"]; y0r, x0r = cr["origin_yx"]
stack = np.load(os.path.join(A.crops, "crop_structured.npy")); Z, Y, X = stack.shape
sl = (slice(y0r, y0r + Y), slice(x0r, x0r + X))
if os.path.exists(os.path.join(A.maps, "offset.npy")):
    off = np.ascontiguousarray(np.load(os.path.join(A.maps, "offset.npy"), mmap_mode="r")[sl], np.float32)
    rn = np.ascontiguousarray(np.load(os.path.join(A.maps, "read_noise.npy"), mmap_mode="r")[sl], np.float32)
else:
    off = np.ascontiguousarray(np.load(os.path.join(A.maps, "r_mean.npy"), mmap_mode="r")[sl], np.float32)
    rn = np.ascontiguousarray(np.sqrt(np.load(os.path.join(A.maps, "r_var_nodrift.npy"), mmap_mode="r")[sl]) * A.gain, np.float32)
rn0 = float(np.median(rn)); M = C.Model(A.gain, off, rn0); c = M.c
R = {}; NPZ = {}
cz, cy, cx = A.chunk; zc = A.plane; CH = (slice(cz, cz + 64), slice(cy, cy + 64), slice(cx, cx + 64))

# ============================================================================== Section 1-2: camera model, the chunk
T = M.forward(stack).astype(np.float32)
tg = cp.asarray(T); t1 = NP.run(tg, cp.asarray(rn), c, rn0); t1n = cp.asnumpy(t1)
den = cp.asnumpy(DN.denoise(t1, config="balanced"))                   # the pipeline's output (tensor-core filter)
kw, cskip = DN.settings("balanced")
fl = FS.flat_tiles(t1, 1.0, cskip); act = L.active_refs(fl, t1.shape, kw["step"])
fill = L._Once(FS.fill_lowres)
basic, pos = L.stage(t1, DN.SIGMA, R=kw["R"], Rz=kw["Rz"], K=kw["K"], lam=kw["lam"], step=kw["step"], active=act)
basic = L._fill(basic, t1, fill)
p2, _ = L.stage(t1, DN.SIGMA, R=kw["R"], Rz=kw["Rz"], K=kw["K"], lam=kw["lam"], pilot=basic, step=kw["step"], pos=pos, active=act)
p2 = cp.asnumpy(L._fill(p2, t1, fill)); basic = cp.asnumpy(basic); pos = cp.asnumpy(pos).reshape(-1, kw["K"])
flat = cp.asnumpy(fl); actn = cp.asnumpy(act)
rz, ry, rx = (cp.asnumpy(a) for a in L.ref_grid(T.shape, kw["step"]))

d_ch = den[CH]; T_ch = T[CH]; raw_ch = stack[CH]
if A.voxel is None:                                                    # a neurite edge in the plane: half-way up a strong gradient
    p = d_ch[zc]; gy, gx = np.gradient(p); gm = np.hypot(gy, gx); bg = np.median(p); pk = np.percentile(p, 99.5)
    cand = (np.abs(p - (bg + 0.5 * (pk - bg))) < 0.1 * (pk - bg)) & (gm > np.percentile(gm, 90))
    cand[:12] = cand[-12:] = False; cand[:, :12] = cand[:, -12:] = False
    ys, xs = np.nonzero(cand); k = np.argmax(gm[ys, xs]); vy, vx = int(ys[k]), int(xs[k])
else:
    vy, vx = A.voxel
V = (cz + zc, cy + vy, cx + vx)                                       # traced voxel in ROI coordinates
PA = (slice(vy - 2, vy + 3), slice(vx - 2, vx + 3))                    # the 5 x 5 patch (chunk plane coordinates)
xr = int(stack[V]); o = float(off[V[1:]]); r_e = float(rn[V[1:]]); e = (xr - o) * A.gain
R["roi"] = dict(origin_yx=[y0r, x0r], shape=[Z, Y, X], z_range=INFO["z_range"], source=INFO["source"])
R["camera"] = dict(gain=A.gain, offset_median=M.level, read_noise_median=rn0, c=c)
R["chunk"] = dict(origin=[cz, cy, cx], plane=zc, raw_bytes=int(raw_ch.nbytes), raw_mean_dn=float(raw_ch.mean()),
                  raw_max_dn=int(raw_ch.max()), T_min=float(T_ch.min()), T_max=float(T_ch.max()))
R["voxel"] = dict(chunk_zyx=[zc, vy, vx], roi_zyx=list(V), raw_dn=xr, offset_dn=o, read_noise_e=r_e, e=e, T=float(T[V]),
                  sigma_dn=float(math.sqrt(max(e, 0) + r_e ** 2) / A.gain), T_check=float(2 * math.sqrt(e + c)) if e >= 0 else None)
NPZ.update(roi_mip=stack.max(0).astype(np.float32), chunk_raw_plane=raw_ch[zc].astype(np.float32), chunk_T_plane=T_ch[zc],
           chunk_den_plane=d_ch[zc], chunk_den_mip=d_ch.max(0), patch_raw=raw_ch[zc][PA].astype(np.float32), patch_T=T_ch[zc][PA],
           patch_off=off[cy:cy + 64, cx:cx + 64][PA], patch_rn=rn[cy:cy + 64, cx:cx + 64][PA], voxel=np.array([zc, vy, vx]))
# zarr layout of the ROI: chunks, shards
R["layout"] = dict(chunks_roi=[Z // 64, Y // 64, X // 64], chunk=64)

# ============================================================================== Section 3.1: the noisy-pixel step
pl_rn = rn[cy:cy + 64, cx:cx + 64]; pl_T = T_ch[zc]; pl_t1 = t1n[CH][zc]
e_loc = np.maximum(d_ch[zc] ** 2 / 4 - c, 0)                           # local brightness (e-) from the denoised value
w = np.minimum((e_loc + rn0 ** 2) / (e_loc + pl_rn ** 2), 1.0)
ny_, nx_ = np.unravel_index(np.argmax(pl_rn[4:-4, 4:-4]), (56, 56)); ny_ += 4; nx_ += 4    # noisiest pixel of the plane
R["noisy"] = dict(frac_2x=float((rn > 2 * rn0).mean()), frac_5x=float((rn > 5 * rn0).mean()),
                  patch_change_max=float(np.abs(pl_t1[PA] - pl_T[PA]).max()), voxel_before=float(pl_T[vy, vx]), voxel_after=float(pl_t1[vy, vx]),
                  voxel_w=float(w[vy, vx]),
                  noisiest=dict(yx=[int(ny_), int(nx_)], read_noise_e=float(pl_rn[ny_, nx_]), w=float(w[ny_, nx_]), before=float(pl_T[ny_, nx_]),
                                after=float(pl_t1[ny_, nx_]), local_mean_est=float(d_ch[zc][ny_, nx_])),
                  plane_frac_2x=float((pl_rn > 2 * rn0).mean()))
NPZ.update(plane_rn=pl_rn, plane_w=w.astype(np.float32), plane_t1=pl_t1)

# ============================================================================== Section 3.2-3.5: the denoiser, traced
K_ = kw["K"]; S = DN.SIGMA; lam = kw["lam"]; D4 = L._dct(4).astype(np.float64); DK = L._dct(K_).astype(np.float64)


def ref_index(iz, iy, ix): return (iz * len(ry) + iy) * len(rx) + ix


def zyx(p): return (p // (Y * X), (p // X) % Y, p % X)


def group(arr, ps):
    return np.stack([arr[z:z + 4, y:y + 4, x:x + 4] for z, y, x in (zyx(p) for p in ps)]).astype(np.float64)


def fwd(g):            # across the group first, then the 3-D DCT in each block (the kernel's order)
    g = np.tensordot(DK, g, axes=(1, 0))
    return np.einsum("ai,bj,ck,nijk->nabc", D4, D4, D4, g)


def inv(G):
    g = np.einsum("ai,bj,ck,nabc->nijk", D4, D4, D4, G)
    return np.tensordot(DK.T, g, axes=(1, 0))


def pass1(ps):
    G = fwd(group(t1n, ps)); keep = np.abs(G) > lam * S; keep[0, 0, 0, 0] = True
    return inv(np.where(keep, G, 0)), 1.0 / max(keep.sum(), 1e-3), G, keep


def pass2(ps):
    G = fwd(group(t1n, ps)); P = fwd(group(basic, ps)); Wn = P ** 2 / (P ** 2 + S ** 2)
    return inv(G * Wn), 1.0 / max((Wn ** 2).sum(), 1e-3), G, P, Wn


# the reference whose block holds the traced voxel nearest its centre
iz = int(np.argmin(np.abs(rz + 1.5 - V[0]))); iy = int(np.argmin(np.abs(ry + 1.5 - V[1]))); ix = int(np.argmin(np.abs(rx + 1.5 - V[2])))
ri = ref_index(iz, iy, ix); ref = (int(rz[iz]), int(ry[iy]), int(rx[ix])); ps = pos[ri]
assert actn[ri], "the traced reference is skipped (flat tile)"
# every candidate of the search window, its distance; the kernel's 8 must be the 8 smallest
blk = t1n[ref[0]:ref[0] + 4, ref[1]:ref[1] + 4, ref[2]:ref[2] + 4].astype(np.float64); cands = []
for dz in range(-kw["Rz"], kw["Rz"] + 1):
    for dy in range(-kw["R"], kw["R"] + 1):
        for dx in range(-kw["R"], kw["R"] + 1):
            z, y, x = ref[0] + dz, ref[1] + dy, ref[2] + dx
            if 0 <= z <= Z - 4 and 0 <= y <= Y - 4 and 0 <= x <= X - 4:
                cands.append((float(((t1n[z:z + 4, y:y + 4, x:x + 4] - blk) ** 2).sum()), dz, dy, dx))
cands.sort(); mine = [(ref[0] + dz, ref[1] + dy, ref[2] + dx) for _, dz, dy, dx in cands[:K_]]
theirs = [tuple(int(v) for v in zyx(p)) for p in ps]
assert sorted(mine) == sorted(theirs), (mine, theirs)
dist = {(dz, dy, dx): s for s, dz, dy, dx in cands}
sel = [(z - ref[0], y - ref[1], x - ref[2]) for z, y, x in theirs]
g1, w1, G1, keep1 = pass1(ps); g2, w2, G2, P2, W2 = pass2(ps)
R["match"] = dict(ref=list(ref), ref_index=ri, n_refs=int(len(rz) * len(ry) * len(rx)), grid=[len(rz), len(ry), len(rx)],
                  candidates=len(cands), matches=[dict(offset=list(map(int, s)), ssd=float(dist[s])) for s in sel],
                  ssd_11th=float(cands[K_][0]) if len(cands) > K_ else None, ssd_median=float(np.median([c_[0] for c_ in cands])),
                  ssd_noise=float(2 * 64 * 1.0))            # two independent blocks of noise 1: E[SSD] = 2 x 64
Gs = np.abs(G1).ravel()
R["pass1"] = dict(threshold=lam * S, kept=int(keep1.sum()), of=int(keep1.size), weight=w1, dc=float(G1[0, 0, 0, 0]),
                  frac_below=float((Gs <= lam * S).mean()), largest=[float(v) for v in np.sort(Gs)[::-1][:5]])
R["pass2"] = dict(sum_w2=float((W2 ** 2).sum()), weight=w2, gain_median=float(np.median(W2)), gain_frac_above_half=float((W2 > 0.5).mean()))
lv = (V[0] - ref[0], V[1] - ref[1], V[2] - ref[2])
R["group_voxel"] = dict(in_block=list(map(int, lv)), noisy=float(t1n[V]), pass1_group=float(g1[0][lv]), pass2_group=float(g2[0][lv]))
# the 3 x 3 x 3 neighbourhood of every matched block's origin for the figure: the reference block and its matches (centre plane)
NPZ.update(group_noisy=group(t1n, ps).astype(np.float32), group_basic=group(basic, ps).astype(np.float32), group_p1=g1.astype(np.float32),
           group_p2=g2.astype(np.float32), coef1=G1.astype(np.float32), keep1=keep1, coef2=G2.astype(np.float32), pilot2=P2.astype(np.float32),
           wien2=W2.astype(np.float32), match_offsets=np.array(sel), search_ssd=np.array([[dz, dy, dx, s] for s, dz, dy, dx in cands]),
           window=t1n[ref[0] - kw["Rz"]:ref[0] + kw["Rz"] + 1, ref[1] - kw["R"]:ref[1] + 4 + kw["R"], ref[2] - kw["R"]:ref[2] + 4 + kw["R"]],
           ref_in_chunk=np.array([ref[0] - cz, ref[1] - cy, ref[2] - cx]))

# aggregation at the traced voxel: every block, of every group, that covers it
cov1, cov2 = [], []
AZ, AY, AX = zyx(np.where(actn[:, None] == 1, pos, -10 ** 9).astype(np.int64))
HIT = (actn[:, None] == 1) & (AZ <= V[0]) & (AZ + 4 > V[0]) & (AY <= V[1]) & (AY + 4 > V[1]) & (AX <= V[2]) & (AX + 4 > V[2])
for r_ in np.nonzero(HIT.any(1))[0]:
    pr = pos[r_]; zz, yy, xx = zyx(pr); hit = HIT[r_]
    a1, b1, _, _ = pass1(pr); a2, b2, _, _, _ = pass2(pr)
    for k in np.nonzero(hit)[0]:
        lz, ly, lx = V[0] - zz[k], V[1] - yy[k], V[2] - xx[k]
        cov1.append((a1[k][lz, ly, lx], b1)); cov2.append((a2[k][lz, ly, lx], b2, int(r_)))
v1 = sum(a * b for a, b in cov1) / sum(b for _, b in cov1); v2 = sum(a * b for a, b, _ in cov2) / sum(b for _, b, _ in cov2)
R["aggregate"] = dict(blocks=len(cov2), groups=len({r_ for _, _, r_ in cov2}), pass1_numpy=float(v1), pass1_kernel=float(basic[V]),
                      pass2_numpy=float(v2), pass2_fp32_kernel=float(p2[V]), pass2_pipeline=float(den[V]),
                      fp32_vs_pipeline_rms_chunk=float(np.sqrt(((p2[CH] - den[CH]) ** 2).mean())))
assert abs(v1 - basic[V]) < 1e-3 and abs(v2 - p2[V]) < 1e-3, R["aggregate"]
NPZ.update(agg_vals=np.array([a for a, _, _ in cov2], np.float32), agg_w=np.array([b for _, b, _ in cov2], np.float32))
tz = 16; fz = flat[cz // tz:(cz + 64) // tz, cy // 64, cx // 64]
R["flat"] = dict(tiles_roi=int(flat.size), flat_roi=int(flat.sum()), tiles_chunk=int(fz.size), flat_chunk=int(fz.sum()),
                 refs_active_frac=float(actn.mean()))
NPZ.update(patch_t1=pl_t1[PA], patch_basic=basic[CH][zc][PA], patch_den=d_ch[zc][PA], plane_basic=basic[CH][zc], plane_den=d_ch[zc])

# ============================================================================== Section 4: the coder, traced
C3 = W.C3; NB = W.NB; LEV = W.LEV; q = np.float32(W.QF * 1.0); perm = W.band_perm(); BI = RC.bands(64, LEV)
x = cp.asarray(np.ascontiguousarray(d_ch))
es = WR.encode_groups([(x, 1.0, None)])[0]; blob = bytes(es["blobs"]); recon = cp.asnumpy(es["recon"]).reshape(64, 64, 64)
cfg = dict(e=1.0, **WR.cfg_rc()); dec = WR.decode_chunk_cpu(blob, cfg).reshape(64, 64, 64)
assert np.array_equal(dec, recon), "CPU decoder differs from the encoder's reconstruction"
mu = float(x.mean(dtype=cp.float32)); v = x - cp.float32(mu); W.transform(v); coefM = cp.asnumpy(v)    # Mallat layout
Kb = np.rint(coefM.ravel()[perm] / q).astype(np.int32)                  # band order, Morton within a band
mu_b, nout, lens, p0, kind = WR._parse(blob); ss = []; pp = p0
for l in lens: ss.append(blob[pp:pp + l]); pp += l
Kd = RC.decode_cpu(ss, 64, LEV, kind, WR._PARTS[0], cfg["rc_init"])
assert np.array_equal(Kd, Kb), "decoded coefficients differ from the quantized transform"
assert mu_b == np.float32(mu)
# reconstruction before the outlier correction
cq = np.zeros(C3, np.float32); cq[perm] = Kb.astype(np.float32) * q
pre = W.inverse_cpu(cq.reshape(64, 64, 64)).reshape(64, 64, 64) + np.float32(mu); err_pre = pre - d_ch
lev = W.coef_level()                                                   # Mallat layout: 1 finest .. LEV, LEV + 1 approximation
band_names = ["approx"] + [f"L{l + 1} {''.join(a for a, b in zip('zyx', (o >> 2 & 1, o >> 1 & 1, o & 1)) if b) or '-'}"
                            for l in reversed(range(LEV)) for o in range(1, 8)]
bands = []
for bi_, (off_, side, lvl, pb) in enumerate(BI):
    k = Kb[off_:off_ + side ** 3]
    bands.append(dict(name=band_names[bi_], side=int(side), level=int(lvl) + 1 if bi_ else LEV + 1, n=int(k.size), nonzero=int((k != 0).sum()),
                      absmax=int(np.abs(k).max()), coef_rms=float(np.sqrt((coefM.ravel()[perm][off_:off_ + side ** 3] ** 2).mean()))))
# the traced voxel's coefficients: one per band and level, at (z, y, x) >> level, in each detail band
vz, vy_, vx_ = zc, vy, vx; tree = []
for l in range(LEV):
    m = 64 >> (l + 1)
    for o in range(1, 8):
        zz = (vz >> (l + 1)) + (m if o >> 2 & 1 else 0); yy = (vy_ >> (l + 1)) + (m if o >> 1 & 1 else 0); xx = (vx_ >> (l + 1)) + (m if o & 1 else 0)
        cv = float(coefM[zz, yy, xx]); tree.append(dict(level=l + 1, band="".join(a for a, b in zip("zyx", (o >> 2 & 1, o >> 1 & 1, o & 1)) if b),
                                                        mallat=[int(zz), int(yy), int(xx)], coef=cv, k=int(np.rint(cv / q)), recon=float(np.rint(cv / q) * q)))
am = 64 >> LEV
R["wavelet"] = dict(levels=LEV, mean=mu, q=float(q), coef_total=C3, nonzero=int((Kb != 0).sum()), approx=[int(v_) for v_ in Kb[:NB]],
                    bands=bands, tree=tree, energy_approx_frac=float((coefM[:am, :am, :am] ** 2).sum() / (coefM ** 2).sum()))
outl = np.abs(err_pre) > 1.0
R["quant"] = dict(max_err_pre=float(np.abs(err_pre).max()), rms_err_pre=float(np.sqrt((err_pre ** 2).mean())), outliers=int(outl.sum()),
                  outlier_frac=float(outl.mean()), max_err=float(np.abs(recon - d_ch).max()), rms_err=float(np.sqrt(((recon - d_ch) ** 2).mean())),
                  bias=float((recon - d_ch).mean()), voxel_pre=float(pre[zc, vy, vx]), voxel_recon=float(recon[zc, vy, vx]),
                  voxel_den=float(d_ch[zc, vy, vx]), nout_blob=int(nout))
NPZ.update(err_pre_plane=err_pre[zc], err_plane=(recon - d_ch)[zc], recon_plane=recon[zc], outlier_mask_plane=outl[zc],
           err_pre_all=err_pre.ravel().astype(np.float32), err_all=(recon - d_ch).ravel().astype(np.float32), k_band=Kb)


# range coder: information content of every decision (the coder's model, in Python)
def rc_cost():
    T1 = RC.init_table(cfg["rc_init"]).astype(np.int64); SH = RC.SHIFT; ST, _ = RC.layout(64, LEV, 5, *WR._PARTS[0])
    out = []; per = []

    def mort(z, y, x):
        k_ = 0
        for i in range(6): k_ |= (((z >> i) & 1) << (3 * i + 2)) | (((y >> i) & 1) << (3 * i + 1)) | (((x >> i) & 1) << (3 * i))
        return k_

    def demort(k_):
        z = y = x = 0
        for i in range(6): z |= ((k_ >> (3 * i + 2)) & 1) << i; y |= ((k_ >> (3 * i + 1)) & 1) << i; x |= ((k_ >> (3 * i)) & 1) << i
        return z, y, x
    for s, (b0, b1, lo, hi) in enumerate(ST):
        P = T1.copy(); bits = 0.0; log = []
        a0 = BI[b0][0] + (lo if hi else 0); a1 = BI[b0][0] + hi if hi else (BI[b1][0] if b1 < len(BI) else C3)
        if not (Kb[a0:a1] != 0).any(): per.append(0.0); out.append(log); continue

        def bit(ci, b, tag):
            nonlocal bits
            p = P[ci]; pr = p / 4096 if b == 0 else 1 - p / 4096; c_ = -math.log2(pr); bits += c_
            P[ci] = p + ((4096 - p) >> SH) if b == 0 else p - (p >> SH); log.append((tag, b, c_)); return b

        def byp(b, tag):
            nonlocal bits
            bits += 1; log.append((tag, b, 1.0)); return b

        def eg(base, u, tag):
            v_ = u + 1; t_ = v_.bit_length() - 1
            for i in range(t_): bit(base + min(i, 23), 1, tag)
            bit(base + min(t_, 23), 0, tag)
            for i in range(t_ - 1, -1, -1): byp((v_ >> i) & 1, tag)

        for b in range(b0, b1):
            off_, m, lv_, pb = (int(v_) for v_ in BI[b]); N = m ** 3; l0, h0 = (lo, hi) if hi else (0, N)
            if b == 0:
                for i in range(N):
                    vv = int(Kb[off_ + i]); zz_ = 2 * vv if vv >= 0 else -2 * vv - 1; eg(400, zz_, ("approx", b, i))
                continue

            def coef(i, lo_):
                zz_, yy_, xx_ = demort(i); nbc = 0
                for dz_, dy_, dx_ in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
                    if (xx_ if dx_ else yy_ if dy_ else zz_) > 0:
                        ni = mort(zz_ - dz_, yy_ - dy_, xx_ - dx_)
                        if ni >= lo_ and Kb[off_ + ni] != 0: nbc += 1
                par = min(abs(int(Kb[BI[pb][0] + (i >> 3)])), 2) if pb >= 0 else 0; vv = int(Kb[off_ + i])
                if not bit(32 + lv_ * 9 + par * 3 + min(nbc, 2), int(vv != 0), ("sig", b, i)): return
                byp(int(vv < 0), ("sign", b, i)); c2 = 1 if (par > 0 or nbc > 0) else 0; u = abs(vv) - 1; uu = 0
                while uu < 14:
                    if not bit(104 + (lv_ * 2 + c2) * 14 + uu, int(u > uu), ("mag", b, i)): break
                    uu += 1
                if uu == 14: eg(424, u - 14, ("esc", b, i))
            if N < 64:
                for i in range(N): coef(i, 0)
                continue
            prev = 0
            for j in range(l0 // 64, h0 // 64):
                pany = int(pb >= 0 and (Kb[BI[pb][0] + j * 8:BI[pb][0] + j * 8 + 8] != 0).any())
                f = int((Kb[off_ + j * 64:off_ + j * 64 + 64] != 0).any())
                bit(lv_ * 4 + pany * 2 + prev, f, ("blk", b, j)); prev = f
                if f:
                    for t_ in range(64): coef(j * 64 + t_, l0)
        per.append(bits); out.append(log)
    return per, out, ST


per, logs, ST = rc_cost()
stream_bytes = [len(s_) for s_ in ss]
assert all(abs(pb_ / 8 - sb) <= 6 for pb_, sb in zip(per, stream_bytes)), (per, stream_bytes)
# decisions of the traced voxel's finest-level coefficients (level 1: Morton index in its band) and their 4^3 block flag
trace_dec = []
for o_, tnode in enumerate(tree[:7]):
    b = 1 + 7 * (LEV - 1) + o_
    zz, yy, xx = tnode["mallat"]; m = 32; i = W._order(np.arange(m ** 3).reshape(m, m, m)).tolist().index(((zz % m) * m + (yy % m)) * m + (xx % m))
    s_ = [k_ for k_, (b0, b1, lo, hi) in enumerate(ST) if b0 <= b < b1 and (hi == 0 or lo <= i < hi)][0]
    dl = [(tg[0], bb, round(cc, 3)) for tg, bb, cc in logs[s_] if (tg[1] == b and ((tg[0] != "blk" and tg[2] == i) or (tg[0] == "blk" and tg[2] == i // 64)))]
    trace_dec.append(dict(band=tnode["band"], k=tnode["k"], stream=s_, morton=i, decisions=dl, bits=float(sum(d_[2] for d_ in dl))))
kinds = {}
for lg in logs:
    for tg, bb, cc in lg: kinds[tg[0]] = kinds.get(tg[0], 0.0) + cc
R["rc"] = dict(streams=len(ST), stream_bytes=stream_bytes, stream_bits_model=[float(v_) for v_ in per],
               stream_bands=[[int(a) for a in r_] for r_ in ST], bits_by_kind={k_: float(v_) for k_, v_ in kinds.items()},
               decisions=int(sum(len(lg) for lg in logs)), traced=trace_dec)

# ============================================================================== Section 5: the chunk's bytes
p = 5; _, p = WR._rd_varint(blob, p); hv_out = p - 5; _, p2_ = WR._rd_varint(blob, p); hv_mask = p2_ - p; hv_len = p0 - p2_
R["container"] = dict(total=len(blob), kind=blob[0], mean_bytes=4, varint_outliers=hv_out, varint_mask=hv_mask, varint_lengths=hv_len,
                      header=p0, streams=sum(stream_bytes), outliers=4 * nout, ratio=raw_ch.nbytes / len(blob),
                      bits_per_voxel=8 * len(blob) / C3, first_bytes=blob[:24].hex(" "),
                      first_stream_bytes=ss[0][:16].hex(" ") if ss[0] else "")
# raw data through the same coder at bound 1, and the empty-chunk case
esr = WR.encode_groups([(cp.asarray(np.ascontiguousarray(T_ch)), 1.0, None)])[0]
R["container"]["raw_T_bytes"] = int(len(bytes(esr["blobs"]))); R["container"]["raw_T_ratio"] = raw_ch.nbytes / len(bytes(esr["blobs"]))

# ============================================================================== Section 6: decoding, inverse transform
dn_den = M.inverse(d_ch[zc]); dn_rec = M.inverse(recon[zc]); dn_plain = M.plain_inverse(recon[zc])
R["decode"] = dict(voxel_T=float(recon[zc, vy, vx]), voxel_dn=float(dn_rec[vy, vx]), voxel_dn_denoised=float(dn_den[vy, vx]),
                   voxel_dn_plain=float(dn_plain[vy, vx]), voxel_dn_raw_offset_corrected=float(raw_ch[zc, vy, vx] - off[V[1:]] + M.level),
                   max_err_T=float(np.abs(recon - d_ch).max()), rms_err_T=float(np.sqrt(((recon - d_ch) ** 2).mean())),
                   rms_err_dn=float(np.sqrt(((M.inverse(recon) - M.inverse(d_ch)) ** 2).mean())),
                   bias_dn=float((M.inverse(recon) - M.inverse(d_ch)).mean()),
                   plain_bias_dn_dim=float((M.plain_inverse(d_ch) - M.inverse(d_ch))[d_ch < np.percentile(d_ch, 50)].mean()))
NPZ.update(patch_recon=recon[zc][PA], patch_err=(recon - d_ch)[zc][PA], patch_dn_rec=dn_rec[PA], patch_dn_den=dn_den[PA])

# ============================================================================== Section 7: the bound
sweep = []
for b in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
    e_ = WR.encode_groups([(x, b, None)])[0]; rc_ = cp.asnumpy(e_["recon"]).reshape(64, 64, 64); n_ = len(bytes(e_["blobs"]))
    sweep.append(dict(bound=b, bytes=n_, ratio=raw_ch.nbytes / n_, max_err=float(np.abs(rc_ - d_ch).max()),
                      rms_err=float(np.sqrt(((rc_ - d_ch) ** 2).mean())), outliers=int(e_["outliers"]),
                      rms_dn=float(np.sqrt(((M.inverse(rc_) - M.inverse(d_ch)) ** 2).mean()))))
    if b in (1.0, 2.0, 4.0): NPZ[f"sweep_plane_{int(b)}"] = rc_[zc]; NPZ[f"sweep_err_{int(b)}"] = (rc_ - d_ch)[zc]
R["sweep"] = sweep

json.dump(R, open(os.path.join(OUT, "trace.json"), "w"), indent=1)
Km = np.zeros(C3, np.int32); Km[perm] = Kb; Km = Km.reshape(64, 64, 64)
np.savez_compressed(os.path.join(OUT, "trace.npz"), **{k: np.asarray(v) for k, v in NPZ.items()},
                    coef_z0=coefM[0].astype(np.float32), k_z0=Km[0], k_zc=Km[zc >> 1], coef_zc=coefM[zc >> 1].astype(np.float32))
print(json.dumps({k: R[k] for k in ("voxel", "match", "pass1", "pass2", "aggregate", "flat", "quant", "container")}, indent=1))
print("rc", R["rc"]["stream_bytes"], [round(v_ / 8, 1) for v_ in per], R["rc"]["bits_by_kind"])
print("tree", [(t_["level"], t_["band"], round(t_["coef"], 2), t_["k"]) for t_ in tree[:7]])
print("traced", json.dumps(trace_dec[:3]))
print("sweep", json.dumps(sweep))
