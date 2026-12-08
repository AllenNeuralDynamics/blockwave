"""blockwave.ingest - camera frames straight into a blockwave store, through b4d's BlockSource contract.

    from blockwave.ingest import BlockSource, FrameBlock, SourceInfo, SourceStats, validate_source   # the contract
    from blockwave.ingest import SimulatedCameraSource                                             # a source without hardware
    from blockwave.ingest import BlockRecorder, RecorderConfig                                     # the recorder

A camera vendor package implements BlockSource (structurally, no import of blockwave or b4d needed), so the drivers written
for b4d (eGrabber, DCAM, PVCAM, TUCam) record into blockwave unchanged. BlockRecorder denoises and codes the frames on the
GPU into a zarr v3 store with an OME-Zarr pyramid. See protocol.py for the contract and examples/ for minimal sources.
"""
from .protocol import FRAME_DTYPE, BlockSource, FrameBlock, SourceInfo, SourceStats, validate_source
from .recorder import BlockRecorder, RecorderConfig, camera_for, load_source
from .simulated import SimulatedCameraSource, synthetic_frames

__all__ = ["FRAME_DTYPE", "BlockSource", "FrameBlock", "SourceInfo", "SourceStats", "validate_source", "SimulatedCameraSource",
           "synthetic_frames", "BlockRecorder", "RecorderConfig", "camera_for", "load_source"]
