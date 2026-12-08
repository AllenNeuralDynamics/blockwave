"""blockwave: GPU denoising and error-bounded compression of low-signal microscopy volumes.

    import blockwave
    cam = blockwave.Camera(gain=0.72, offset=34.9, read_noise=2.6)     # e-/DN, DN, e- (or Camera.from_calibration)
    d = blockwave.denoise(volume, cam)                                  # (Z, Y, X) raw DN -> denoised float32 DN
    c = blockwave.compress(volume, cam, bound=1.0)                      # denoised and coded, in memory (c.to_bytes())
    out = blockwave.decompress(c)                                       # within the bound (noise units) of the denoised volume

Camera frames (DN) -> per-pixel offset + generalized Anscombe transform (noise ~1) -> noisy-pixel step
(blockwave.noisy_pixels) -> block-matching denoiser (blockwave.denoiser) -> error-bounded wavelet coder (blockwave.wavelet,
blockwave.wavelet_rc) -> zarr v3 store with an OME-Zarr pyramid (blockwave.store). blockwave.pipeline runs the chain from
arrays, files or a stream of frames; blockwave.ingest records from any camera driver with b4d's BlockSource contract.

The GPU parts need CuPy and a CUDA GPU; the top-level names below import nothing heavy until they are called."""
__version__ = "0.1.0"

from .pipeline import Camera, Compressed, compress, decompress, denoise, load, save  # noqa: E402

__all__ = ["Camera", "Compressed", "compress", "decompress", "denoise", "load", "save", "__version__"]
