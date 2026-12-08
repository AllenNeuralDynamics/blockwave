"""The GPU wavelet coder (blockwave.wavelet + wavelet_rc): transform round trip, CPU == GPU, error within the bound,
GPU and CPU decoders bit-identical to the encoder's reconstruction."""
import numpy as np
import pytest

from conftest import smooth_volume

pytest.importorskip("cupy")


@pytest.fixture(scope="module")
def mods(gpu):
    from blockwave import store, wavelet, wavelet_rc
    return wavelet, store, wavelet_rc


@pytest.fixture(scope="module")
def slab(gpu):
    import cupy as cp
    return cp.asarray(smooth_volume((64, 256, 320)))


def test_transform_round_trip_and_cpu(mods, slab):
    import cupy as cp
    W, ZH, _ = mods
    v = ZH.to_chunks(slab); w = v - v.reshape(-1, W.C3).mean(1)[:, None].repeat(W.C3, 1).reshape(v.shape); w0 = w.copy()
    W.transform(w); W.inverse(w)
    assert float(cp.abs(w - w0).max()) < 1e-3
    c = cp.asnumpy(w0[:64]); t_cpu = W.transform_cpu(c); W.transform(w0)
    assert np.array_equal(t_cpu, cp.asnumpy(w0[:64]))


@pytest.mark.parametrize("bound", [0.75, 1.5])
def test_encode_decode(mods, slab, bound):
    import cupy as cp
    W, ZH, WR = mods
    es = W.encode_slab(slab, bound); cfg = dict(e=bound, **WR.cfg_rc())
    blobs = [es["blobs"][es["boff"][i]:es["boff"][i + 1]].tobytes() for i in range(es["n"])]
    rec = es["recon"]
    assert bool((W.decode_blobs_gpu(blobs, cfg) == rec).all()), "GPU decode != encoder reconstruction"
    for k in (0, 1, 7, es["n"] - 1):
        assert np.array_equal(W.decode_chunk_cpu(blobs[k], cfg), cp.asnumpy(rec[k * 64:(k + 1) * 64])), f"CPU decode, chunk {k}"
    assert float(cp.abs(ZH.from_chunks(rec, 4, 5) - slab).max()) <= bound
    assert es["n_const"] >= 1                    # the flat corner codes as a constant chunk
