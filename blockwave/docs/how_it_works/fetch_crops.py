"""Fetch the two test crops (128 x 512 x 512, uint16 DN, sensor-aligned) from a public light-sheet recording on the
AIND open-data bucket, by anonymous HTTPS range reads of only the inner chunks they need.

    python docs/how_it_works/fetch_crops.py --out <cache dir>        # writes crop_structured.npy, crop_empty.npy, crops.json

The array is the recording's full-resolution level, (t, c, z, y = sensor row, x = sensor column), so a crop's (y, x) is its
position on the sensor and the per-pixel calibration maps line up with it directly."""
import argparse, json, os, time, urllib.request
import numpy as np
import zstandard

BASE = "https://aind-open-data.s3.amazonaws.com/853730_2026-10-14_12-28-48/SPIM/tile_000010_ch_488.ome.zarr/0"
Z0, NZ, NY, NX = 4567, 128, 512, 512
CROPS = {"structured": (3328, 8544), "diffuse": (1024, 6144), "empty": (7200, 148)}


def get(url, rng=None):
    rq = urllib.request.Request(url, headers={"Range": f"bytes={rng}"} if rng else {})
    for k in range(4):
        try:
            with urllib.request.urlopen(rq, timeout=60) as r:
                return r.read()
        except Exception:
            if k == 3:
                raise
            time.sleep(2 * (k + 1))


def crop(meta, y0, x0):
    shard = meta["chunk_grid"]["configuration"]["chunk_shape"][2:]
    inner = meta["codecs"][0]["configuration"]["chunk_shape"][2:]
    nin = [s // i for s, i in zip(shard, inner)]; nidx = int(np.prod(nin)); dz = zstandard.ZstdDecompressor()
    out = np.zeros((NZ, NY, NX), np.uint16); idx = {}
    lo, hi = (Z0, y0, x0), (Z0 + NZ, y0 + NY, x0 + NX)
    for cz in range(lo[0] // inner[0] * inner[0], hi[0], inner[0]):
        for cy in range(lo[1] // inner[1] * inner[1], hi[1], inner[1]):
            for cx in range(lo[2] // inner[2] * inner[2], hi[2], inner[2]):
                s = (cz // shard[0], cy // shard[1], cx // shard[2]); url = f"{BASE}/c/0/0/{s[0]}/{s[1]}/{s[2]}"
                if s not in idx:
                    raw = get(url, f"-{nidx * 16 + 4}"); idx[s] = np.frombuffer(raw[:-4], "<u8").reshape(nidx, 2)
                i = (cz % shard[0] // inner[0], cy % shard[1] // inner[1], cx % shard[2] // inner[2])
                off, n = idx[s][np.ravel_multi_index(i, nin)]
                assert off != 2 ** 64 - 1, f"missing chunk {url} {i}"
                c = np.frombuffer(dz.decompress(get(url, f"{off}-{off + n - 1}"), max_output_size=2 * int(np.prod(inner))),
                                  "<u2").reshape(inner)
                a = [max(l, c0) for l, c0 in zip(lo, (cz, cy, cx))]; b = [min(h, c0 + w) for h, c0, w in zip(hi, (cz, cy, cx), inner)]
                out[a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1], a[2] - lo[2]:b[2] - lo[2]] = \
                    c[a[0] - cz:b[0] - cz, a[1] - cy:b[1] - cy, a[2] - cx:b[2] - cx]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    meta = json.loads(get(BASE + "/zarr.json")); info = {"source": BASE, "z_range": [Z0, Z0 + NZ], "crops": {}}
    for name, (y0, x0) in CROPS.items():
        v = crop(meta, y0, x0); np.save(os.path.join(a.out, f"crop_{name}.npy"), v)
        info["crops"][name] = dict(origin_yx=[y0, x0], shape=list(v.shape), mean=float(v.mean()), p999=float(np.percentile(v, 99.9)))
        print(name, v.shape, info["crops"][name], flush=True)
    json.dump(info, open(os.path.join(a.out, "crops.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
