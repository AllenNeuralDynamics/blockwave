# Validation: frozen bitstreams

`golden_bitstreams.json` pins the wavelet coder's output on five fixed volumes (`golden.py`, built with seeded numpy
only): smooth data at bounds 1 and 0.25, sparse spots, a mostly constant volume, and pure noise. For each it stores the
SHA-256 of the coded chunk bytes and of the encoder's reconstruction.

```bash
python validation/verify.py          # exit 0 when every case matches
```

`verify.py` codes each volume, compares both hashes, decodes the frozen bytes on the GPU and on the CPU (both must equal
the reconstruction bit for bit) and checks the error bound. `tests/test_golden.py` runs the same check in the test suite.

A mismatch means the stored format changed, so stores written before the change may no longer decode. Only after a
deliberate format change (with a new codec `version` in the store's metadata) re-record the hashes with
`python validation/make_golden.py`.

The coder is deterministic: the hashes matched over repeated runs and on two GPUs (both the same model, so other GPU
architectures have not been checked). The denoiser is not
bit-deterministic (floating-point reductions on the GPU), so it is not part of this check.
