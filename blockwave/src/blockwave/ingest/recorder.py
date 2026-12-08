"""BlockRecorder: records any BlockSource (a camera driver, or the simulator) into a blockwave store, through
blockwave.pipeline.Stream: frames -> camera model -> noisy-pixel step -> denoiser -> wavelet coder -> zarr v3 shards with
an OME-Zarr pyramid.

    from blockwave.ingest import BlockRecorder, RecorderConfig, SimulatedCameraSource
    src = SimulatedCameraSource(shape=(2048, 2048), fps=100, frames_per_block=64, nblocks=3)
    with BlockRecorder(src, RecorderConfig(path="run.ome.zarr", bound=1.0)) as rec:
        rec.start(seconds=30)
        print(rec.report(rec.run()))

Each completed block is copied into the stream (one host copy) and handed back to the source at once, so the camera's pool is held only for the copy; the stream denoises and codes on its own thread, a slab
of 64 planes as soon as the frames it needs (and the denoiser's halo) have arrived. When the GPU falls behind, the stream's
queue fills, the copy waits, the source's pool fills and the source counts lost frames: a recording is sustained when
SourceStats.lost and .incomplete stay zero.

The camera model is, in order of precedence: RecorderConfig.calibration (tools/calibrate_camera.py's .npz: offset and
read-noise maps cut at RecorderConfig.origin, the gain map's median), RecorderConfig.camera = (gain e-/DN, offset DN,
read noise e-), or the source's SourceInfo.camera_model = (conversion DN/e-, offset DN, read noise e-)."""
from __future__ import annotations

import importlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np

from .protocol import validate_source


@dataclass
class RecorderConfig:
    path: str = "recording.ome.zarr"          # the store
    bound: float = 1.0                        # error bound in noise units (every voxel within it of the denoised data)
    levels: int = 3                           # OME-Zarr pyramid levels above full resolution (2 x 2 x 2 means)
    config: str = "balanced"                  # denoiser preset (blockwave.denoiser.CONFIGS)
    level: Optional[int] = None               # the denoiser's speed / ratio dial, 1-6
    calibration: Optional[str] = None         # .npz from tools/calibrate_camera.py
    origin: tuple = (0, 0)                    # (y, x) of the frame's first pixel on the calibration maps
    camera: Optional[tuple] = None            # (gain e-/DN, offset DN, read noise e-), when there is no calibration
    gpu: int = 0
    pool_gb: Optional[float] = None           # CuPy memory pool cap (GiB)
    shard: tuple = (64, 1024, 1024)
    max_queued: int = 2                       # slabs waiting for the GPU before the copy blocks
    verify: bool = True                       # after the run: the first slab, decoded from disk, within the bound
    attrs: dict = field(default_factory=dict)  # extra attributes stored in the group's zarr.json


def load_source(spec: str, **kwargs):
    """Instantiate a BlockSource from "module.path:ClassName" (or "simulated") with keyword arguments."""
    if spec in ("simulated", "sim"):
        from .simulated import SimulatedCameraSource
        return SimulatedCameraSource(**kwargs)
    mod, _, cls = spec.partition(":")
    if not cls:
        raise ValueError("source spec must be 'module:Class' or 'simulated'")
    return getattr(importlib.import_module(mod), cls)(**kwargs)


def camera_for(info, cfg: RecorderConfig):
    """the blockwave Camera for a source's frames (see the module docstring for the precedence)"""
    from ..pipeline import Camera
    if cfg.calibration:
        return Camera.from_calibration(cfg.calibration, origin=tuple(cfg.origin), frame_shape=tuple(info.shape))
    if cfg.camera is not None:
        g, o, r = cfg.camera; return Camera(g, o, r)
    if info.camera_model is None:
        raise ValueError("the source gives no camera model: set RecorderConfig.calibration or RecorderConfig.camera")
    conv, o, r = info.camera_model
    return Camera(1.0 / conv, o, r)


class BlockRecorder:
    def __init__(self, source, cfg: RecorderConfig):
        self.source, self.cfg = source, cfg
        self.info = validate_source(source)
        self.camera = camera_for(self.info, cfg)
        self.stream = None; self._planes = None; self._t0 = None; self._first = []; self._res = None

    # ---------------------------------------------------------------- run
    def start(self, seconds: Optional[float] = None, frames: Optional[int] = None):
        """open the store and start the source; it stops after `frames` (or seconds x fps) frames, or at stop()"""
        from ..pipeline import Stream
        self._planes = int(frames) if frames else (int(round(seconds * self.info.fps)) if seconds else None)
        c = self.cfg
        self.stream = Stream(c.path, tuple(self.info.shape), self.camera, planes=None, bound=c.bound, levels=c.levels,
                             config=c.config, level=c.level, gpu=c.gpu, pool_gb=c.pool_gb, background=True,
                             max_queued=c.max_queued, shard=c.shard,
                             attrs=dict(c.attrs, source=self.info.asdict() if hasattr(self.info, "asdict") else str(self.info),
                                        made_by="blockwave.ingest.BlockRecorder"))
        self._need_first = 64 + self.stream.H                                       # frames kept for verify()
        self._t0 = time.perf_counter(); self.source.start(self._planes)

    def run(self, status_every: float = 5.0, status_cb: Optional[Callable[[str], None]] = print) -> dict:
        """take blocks until the source is drained, then finish the store; returns result()"""
        n = 0; t_last = time.perf_counter()
        while True:
            try:
                blk = self.source.wait_block(500)
            except StopIteration:
                break
            if blk is None: continue
            try:
                a = blk.array
                if self.cfg.verify and len(self._first) < self._need_first:
                    self._first.extend(np.array(f, copy=True) for f in a[:self._need_first - len(self._first)])
                self.stream.push(a); n += blk.nframes
            finally:
                self.source.release(blk)
            if status_cb and time.perf_counter() - t_last >= status_every:
                status_cb(self.status_line(n)); t_last = time.perf_counter()
        self._t1 = time.perf_counter(); self._stats = self.stream.close(); self._t2 = time.perf_counter()
        self._res = self.result(); return self._res

    def stop(self):
        self.source.stop()

    def close(self):
        self.source.close()

    def __enter__(self): return self

    def __exit__(self, *exc): self.close()

    # ---------------------------------------------------------------- results
    def status_line(self, frames: int) -> str:
        st = self.source.stats(); dt = time.perf_counter() - self._t0
        return (f"{frames} frames in {dt:.1f} s ({frames / max(dt, 1e-9):.1f} fps), lost {st.lost}, "
                f"free blocks {st.free_blocks}, ready {st.ready_blocks}")

    def result(self) -> dict:
        st = self.source.stats(); Y, X = self.info.shape; n = self.stream.n
        raw = n * Y * X * np.dtype(self.info.dtype).itemsize; coded = self._stats["bytes"]
        res = dict(source=self.info.name, serial=self.info.serial, shape=[int(Y), int(X)], fps=self.info.fps,
                   frames=int(n), lost=int(st.lost), incomplete=int(st.incomplete), sustained=st.lost == 0 and st.incomplete == 0,
                   fps_measured=round(float(st.fps_measured), 2), seconds_acquire=round(self._t1 - self._t0, 3),
                   seconds_finish=round(self._t2 - self._t1, 3), raw_bytes=int(raw), coded_bytes=int(coded),
                   ratio=raw / max(coded, 1), chunks=int(self._stats["chunks"]), const_chunks=int(self._stats["const"]),
                   camera=dict(gain=self.camera.gain, offset=self.camera.offset, read_noise=self.camera.read_noise,
                               offset_map=self.camera.offset_map is not None, read_noise_map=self.camera.read_noise_map is not None),
                   config={k: v for k, v in asdict(self.cfg).items() if k != "attrs"})
        if self.cfg.verify: res["verify"] = self.verify()
        return res

    def verify(self) -> dict:
        """the first slab, decoded from the store, against the same frames denoised again: within the bound, up to the
        denoiser's run-to-run float differences (~1e-4 noise units)"""
        from .. import denoiser as DN, store as S
        from ..pipeline import _Core
        if not self._first: return dict(ok=None, note="no frames")
        c = self.cfg; core = _Core(tuple(self.info.shape), self.camera, c.config, c.level, DN.SIGMA, c.gpu, None)
        raw = np.stack(self._first); n = min(64, len(raw)); d = core.run(raw, 0, n)
        with core.dev:
            got = S.read_slab(f"{c.path}/0", 0, gpu=True)[:n, :d.shape[1], :d.shape[2]]
            err = float(abs(got - d).max())
        return dict(ok=err <= c.bound + 1e-3, max_error=err, bound=c.bound, planes=n)

    def report(self, res: Optional[dict] = None) -> str:
        r = res or self._res
        v = r.get("verify") or {}
        lines = [f"{r['source']} ({r['serial']}): {r['shape'][1]} x {r['shape'][0]} @ {r['fps']:g} fps -> {self.cfg.path}",
                 f"  frames {r['frames']}, lost {r['lost']}, incomplete {r['incomplete']}: "
                 + ("sustained" if r["sustained"] else "NOT sustained") + f" (measured {r['fps_measured']} fps)",
                 f"  ratio {r['ratio']:.1f} ({r['raw_bytes'] / 1e9:.2f} GB raw -> {r['coded_bytes'] / 1e6:.1f} MB with the pyramid), "
                 f"{100 * r['const_chunks'] / max(r['chunks'], 1):.0f}% constant chunks",
                 f"  acquisition {r['seconds_acquire']:.1f} s, finishing the store {r['seconds_finish']:.1f} s"]
        if v: lines.append(f"  verify: max error {v.get('max_error', float('nan')):.3f} vs bound {v.get('bound')} -> " + ("ok" if v.get("ok") else "FAILED"))
        lines.append("RESULT " + json.dumps(r))
        return "\n".join(lines)
