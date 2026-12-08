"""Checks the coder against the frozen bitstreams: python validation/verify.py  (exit 0 = every case matches)

Each case codes a fixed volume (validation/golden.py) and compares the chunk bytes and the encoder's reconstruction with
golden_bitstreams.json, then decodes the frozen bytes on the GPU and the CPU and checks both against the reconstruction
and the bound. A mismatch means the stored format changed: stores written before the change may no longer decode."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402

from blockwave import store as S, wavelet_rc as WR  # noqa: E402
from golden import CASES, sha, volume  # noqa: E402


def check():
    gold = json.load(open(os.path.join(HERE, "golden_bitstreams.json"))); bad = []
    for name, (seed, kind, b) in CASES.items():
        v = volume(seed, kind); es = WR.encode_slab(cp.asarray(v), b); blobs = S.chunk_blobs(es); g = gold[name]
        rec = cp.asnumpy(es["recon"]); cfg = S.codec_config(b)
        ok = dict(bytes=sha(b"".join(blobs)) == g["sha256"], recon=sha(rec.tobytes()) == g["recon_sha256"],
                  gpu=bool((S.decode_blobs_gpu(blobs, cfg) == es["recon"]).all()),
                  cpu=all(np.array_equal(S.decode_chunk_cpu(x, cfg), rec[k * 64:(k + 1) * 64]) for k, x in enumerate(blobs)),
                  bound=float(cp.abs(S.from_chunks(es["recon"], 2, 3) - cp.asarray(v)).max()) <= b)
        print(f"{name:12s} {g['bytes']:6d} B  " + "  ".join(f"{k} {'ok' if x else 'FAIL'}" for k, x in ok.items()))
        if not all(ok.values()): bad.append(name)
    return bad


if __name__ == "__main__":
    bad = check(); print("all match" if not bad else f"MISMATCH: {bad}"); sys.exit(1 if bad else 0)
