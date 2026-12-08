"""tools/neuroglancer_visualization.py: a small wavelet store served on the GPU and on CPU threads; every chunk of both levels fetched over
HTTP by 16 clients and compared with read_slab (DN); rewritten metadata; 404 / 501 / plain-file paths."""
import concurrent.futures as cf, json, os, shutil, socket, subprocess, sys, urllib.error, urllib.request

import numpy as np
import pytest

from conftest import GPU, TOOLS, TRANSFORM

pytest.importorskip("cupy")
SRC = os.path.join(os.path.dirname(__file__), "..", "src")


def _port():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=60) as r: return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()


@pytest.fixture(scope="module")
def root(gpu, tmp_path_factory, volume):
    import cupy as cp
    from blockwave import store as ZH
    root = tmp_path_factory.mktemp("serve"); p = root / "wv"; a = cp.asarray(volume)
    w = ZH.Writer(str(p), a.shape, 1.0, shard=(64, 128, 128), levels=1, transform=TRANSFORM, pyramid_from="input")
    for z0 in (0, 64): w.encode(z0, cp.ascontiguousarray(a[z0:z0 + 64]))
    w.close(); (root / "plain.txt").write_text("hello")
    ref = {}
    for lev in (0, 1):
        m, _, _ = ZH.open_meta(str(p / str(lev))); nz = -(-m["shape"][0] // 64)
        ref[lev] = (m["shape"], np.concatenate([cp.asnumpy(ZH.read_slab(str(p / str(lev)), k, gpu=True, units="DN")) for k in range(nz)]))
    vp = root / "virt"; shutil.copytree(p, vp); mv = json.loads((vp / "1" / "zarr.json").read_text())
    mv["attributes"].setdefault("blockwave", {})["virtual"] = {"source": "0"}; (vp / "1" / "zarr.json").write_text(json.dumps(mv))
    return root, ref


def _serve(root, args):
    port = _port(); env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    srv = subprocess.Popen([sys.executable, os.path.join(TOOLS, "neuroglancer_visualization.py"), str(root), str(port), "--units", "DN", *args],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    try:
        while not (lines and lines[-1].startswith("serving")):             # warnings (stderr) may come first
            lines.append(srv.stdout.readline()); assert lines[-1] and len(lines) < 50, "".join(lines)
    except BaseException:
        srv.kill(); srv.wait(10); raise                                    # never leave a server behind
    return srv, f"http://127.0.0.1:{port}"


@pytest.mark.parametrize("mode", ["gpu", "cpu"])
def test_serve(root, mode):
    root, ref = root
    srv, url = _serve(root, ["--gpu", str(GPU), "--pool-gb", "2"] if mode == "gpu" else ["--cpu", "4"])
    try:
        base = url + "/wv"; st, body = _get(base + "/0/zarr.json"); m = json.loads(body)
        assert st == 200 and m["chunk_grid"]["configuration"]["chunk_shape"] == [64, 64, 64]
        assert m["codecs"] == [{"name": "bytes", "configuration": {"endian": "little"}}] and m["data_type"] == "float32" and m["shape"] == ref[0][0]
        st, body = _get(base + "/zarr.json"); assert st == 200 and "multiscales" in json.loads(body)["attributes"]["ome"]
        assert _get(url + "/plain.txt") == (200, b"hello")
        assert _get(base + "/0/c/9/0/0")[0] == 404
        assert _get(url + "/virt/1/zarr.json")[0] == 501
        for lev in (0, 1):
            shp, r = ref[lev]; n = [-(-s // 64) for s in shp]
            keys = [(z, y, x) for z in range(n[0]) for y in range(n[1]) for x in range(n[2])]
            with cf.ThreadPoolExecutor(16) as ex: res = list(ex.map(lambda k: _get(f"{base}/{lev}/c/{k[0]}/{k[1]}/{k[2]}"), keys))
            out = np.zeros([q * 64 for q in n], np.float32)
            for (z, y, x), (st, body) in zip(keys, res):
                assert st == 200
                out[z * 64:(z + 1) * 64, y * 64:(y + 1) * 64, x * 64:(x + 1) * 64] = np.frombuffer(body, np.float32).reshape(64, 64, 64)
            Zs, Ys, Xs = shp
            assert np.array_equal(out[:Zs, :Ys, :Xs], r[:Zs, :Ys, :Xs]), f"level {lev}"
    finally:
        srv.terminate(); srv.wait(10)
