"""tools/stream_sim.py end to end on one GPU: a synthetic camera ROI (uint16 DN), camera maps from a directory, the store
with a pyramid, or coded in memory; the run's own checks (decoded slabs bit-exact, read back from disk) must pass.
About 15-30 s per case."""
import json, os, subprocess, sys

import numpy as np
import pytest

from conftest import GPU, TOOLS

pytest.importorskip("cupy")
SRC = os.path.join(os.path.dirname(__file__), "..", "src")
GAIN, OFFSET, RN = 0.73, 34.0, 2.6


@pytest.mark.parametrize("maps,out", [(False, True), (True, True), (False, False)])
def test_stream_sim(gpu, tmp_path, maps, out):
    from conftest import smooth_volume
    rs = np.random.RandomState(0); e = np.maximum(smooth_volume((64, 256, 256)) - 5, 0) ** 2 / 8      # electrons
    raw = np.rint(OFFSET + (rs.poisson(e) + rs.randn(*e.shape) * RN) / GAIN).clip(0, 65535).astype(np.uint16)
    np.save(tmp_path / "roi.npy", raw)
    args = ["--source", str(tmp_path / "roi.npy"), "--gain", str(GAIN), "--offset", str(OFFSET), "--read-noise", str(RN),
            "--planes", "128", "--frame", "512", "512", "--gpus", "0", "--workers-per-gpu", "1", "--levels", "1",
            "--bound", "1", "--pool-gb", "3", "--results", str(tmp_path / "r.json")]
    if out: args += ["--out", str(tmp_path / "out.ome.zarr")]
    if maps:
        os.makedirs(tmp_path / "maps"); np.save(tmp_path / "maps" / "offset.npy", np.full((512, 512), OFFSET, np.float32) + rs.randn(512, 512).astype(np.float32))
        np.save(tmp_path / "maps" / "read_noise.npy", np.full((512, 512), RN / GAIN, np.float32)); args += ["--maps-dir", str(tmp_path / "maps")]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(GPU), PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(TOOLS, "stream_sim.py"), *args], env=env, capture_output=True,
                       text=True, timeout=600, cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.load(open(tmp_path / "r.json"))[-1]
    assert res["errors"] == [] and res["verified"] and all(res["verified"])
    assert res["maps"] == ("offset+flatten" if maps else "none") and res["ratio"] > 5
    if out:
        assert res["disk_verified"] and all(res["disk_verified"])
        meta = json.load(open(tmp_path / "out.ome.zarr" / "0" / "zarr.json"))
        assert meta["shape"] == [128, 512, 512] and os.path.exists(tmp_path / "out.ome.zarr" / "1" / "zarr.json")
