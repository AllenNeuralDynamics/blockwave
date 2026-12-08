"""Records the golden bitstream hashes (run once, after a deliberate format change): python validation/make_golden.py"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cupy as cp  # noqa: E402

from blockwave import store as S, wavelet_rc as WR  # noqa: E402
from golden import CASES, sha, volume  # noqa: E402

out = {}
for name, (seed, kind, b) in CASES.items():
    es = WR.encode_slab(cp.asarray(volume(seed, kind)), b)
    blobs = S.chunk_blobs(es)
    out[name] = dict(bound=b, chunks=len(blobs), bytes=int(sum(len(x) for x in blobs)), sha256=sha(b"".join(blobs)),
                     recon_sha256=sha(cp.asnumpy(es["recon"]).tobytes()))
    print(name, out[name])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_bitstreams.json"), "w"), indent=1)
