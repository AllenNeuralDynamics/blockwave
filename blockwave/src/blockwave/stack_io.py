"""Read part of a (planes, rows, cols) stack without loading the rest: .tif/.tiff, .zarr / OME-Zarr, .ims, .npy, .h5/.hdf5"""
import os
import numpy as np

GB = 1e9


class Volume:
    """shape and dtype, chunk (planes stored together, so reading fewer still decodes them all), decode_bytes (what the reader itself
    may hold while decoding) and read(z0, z1, y0, y1, x0, x1), or read(z0, z1) for whole planes. read_into(out, z0, z1), where a format
    has it, decodes whole planes into any array, a chunk at a time, without holding them all in memory first."""

    def __init__(self, path, shape, dtype, block, chunk=1, decode_bytes=0, read_into=None):
        self.path = str(path); self.shape = tuple(int(s) for s in shape); self.dtype = np.dtype(dtype); self.block = block
        self.chunk = int(chunk); self.decode_bytes = int(decode_bytes); self.read_into = read_into
        if len(self.shape) != 3:
            raise ValueError(f"{path}: expected (planes, rows, cols), got shape {self.shape}")

    def read(self, z0, z1, y0=0, y1=None, x0=0, x1=None):
        return self.block(z0, z1, y0, self.shape[1] if y1 is None else y1, x0, self.shape[2] if x1 is None else x1)


class _ImsH5:
    """an Imaris .ims dataset read without imaris-io: HDF5 chunk positions from h5py, then the chunks' bytes read with
    plain file reads and decoded (LZ4 / shuffle / deflate filters) on a thread pool, so decoding runs in parallel (h5py
    itself decodes one chunk at a time). Cropped to the image size in the file's attributes (the datasets are padded)."""

    def __init__(self, path, channel, timepoint, threads):
        import h5py, threading
        self.path = str(path); self.f = h5py.File(path, "r")
        g = self.f[f"DataSet/ResolutionLevel 0/TimePoint {timepoint}/Channel {channel}"]; self.ds = g["Data"]
        size = [int(b"".join(g.attrs[k]).decode()) for k in ("ImageSizeZ", "ImageSizeY", "ImageSizeX")]
        self.shape = tuple(min(s, d) for s, d in zip(size, self.ds.shape)); self.dtype = self.ds.dtype; self.chunks = self.ds.chunks
        pl = self.ds.id.get_create_plist(); self.filters = [pl.get_filter(i)[0] for i in range(pl.get_nfilters())]
        assert set(self.filters) <= {1, 2, 32004}, f"{path}: HDF5 filters {self.filters} not supported (deflate, shuffle, LZ4 are)"
        self.threads = max(1, int(threads)); self.lock = threading.Lock(); self.local = threading.local(); self.index = None
        from concurrent.futures import ThreadPoolExecutor
        self.ex = ThreadPoolExecutor(self.threads)

    def _index(self):
        """every chunk's (file offset, size, filter mask), from one pass over HDF5's chunk index (fast; per-chunk lookups
        on a network drive took minutes per layer)"""
        with self.lock:
            if self.index is None:
                g = [-(-s // c) for s, c in zip(self.ds.shape, self.chunks)]
                off = np.full(g, -1, np.int64); size = np.zeros(g, np.int64); mask = np.zeros(g, np.int32)
                def cb(c):
                    k = tuple(o // n for o, n in zip(c.chunk_offset, self.chunks)); off[k] = c.byte_offset; size[k] = c.size; mask[k] = c.filter_mask
                self.ds.id.chunk_iter(cb); self.index = off, size, mask
        return self.index

    def _buf(self, name, n, dtype=np.uint8):
        """a per-thread buffer, reused from chunk to chunk: a fresh 1 MB array per chunk costs a page fault per page on
        Windows, which used more CPU than the decoding itself"""
        a = getattr(self.local, name, None)
        if a is None or a.size < n: a = np.empty(max(n, 1), dtype); setattr(self.local, name, a)
        return a[:n]

    def _lz4(self, b):
        """the HDF5 LZ4 filter's format: total size (u64 BE), block size (u32 BE), then per block its compressed size (u32
        BE) and data (stored as is when it didn't compress). Decoded with numcodecs, which releases the GIL and writes into
        the output (python-lz4 holds the GIL for part of each call: 1.5 GB/s at most, from any number of threads)."""
        from numcodecs import lz4 as NL
        mv = memoryview(b)
        total, blk = int.from_bytes(b[:8], "big"), int.from_bytes(b[8:12], "big")
        out = self._buf("lz", total); p, got = 12, 0
        while got < total:
            n = int.from_bytes(b[p:p + 4], "big"); want = min(blk, total - got)
            if n == want:
                out[got:got + want] = np.frombuffer(mv[p + 4:p + 4 + n], np.uint8)
            else:                                                              # numcodecs' frame: u32 LE uncompressed size, then the block
                mv[p:p + 4] = want.to_bytes(4, "little"); NL.decompress(mv[p:p + 4 + n], out[got:got + want])
            p += 4 + n; got += want
        return out

    def _decode(self, raw, mask):
        b = raw
        for i, fid in reversed(list(enumerate(self.filters))):
            if mask & (1 << i): continue
            if fid == 32004:
                b = self._lz4(b)
            elif fid == 1:
                import zlib; b = zlib.decompress(b)
            elif fid == 2:                                                      # byte shuffle: all first bytes, then all second bytes, ...
                k = self.dtype.itemsize; a = np.frombuffer(b, np.uint8); n = a.size // k
                o = self._buf("sh", a.size); o2 = o.reshape(n, k)
                for j in range(k): o2[:, j] = a[j * n:(j + 1) * n]
                b = o
        return np.frombuffer(b, self.dtype).reshape(self.chunks)

    def _chunk(self, cz, iy, ix):
        off, size, mask = self._index(); k = (cz, iy, ix)
        if off[k] < 0: return np.zeros(self.chunks, self.dtype)                  # never written: HDF5's fill value
        f = getattr(self.local, "f", None)
        if f is None: f = self.local.f = open(self.path, "rb", buffering=0)
        b = self._buf("raw", int(size[k])); mv = memoryview(b); f.seek(int(off[k])); got = 0
        while got < len(b):
            n = f.readinto(mv[got:])
            if not n: raise OSError(f"{self.path}: short read of chunk {k}")
            got += n
        return self._decode(b, int(mask[k]))

    def block(self, z0, z1, y0, y1, x0, x1, out=None):
        out = np.empty((z1 - z0, y1 - y0, x1 - x0), self.dtype) if out is None else out
        CZ, CY, CX = self.chunks; jobs = []
        def put(cz, iy, ix):
            c = self._chunk(cz, iy, ix); a = (max(z0, cz * CZ), max(y0, iy * CY), max(x0, ix * CX))
            b = (min(z1, (cz + 1) * CZ), min(y1, (iy + 1) * CY), min(x1, (ix + 1) * CX))
            out[a[0] - z0:b[0] - z0, a[1] - y0:b[1] - y0, a[2] - x0:b[2] - x0] = c[a[0] - cz * CZ:b[0] - cz * CZ, a[1] - iy * CY:b[1] - iy * CY, a[2] - ix * CX:b[2] - ix * CX]
        for cz in range(z0 // CZ, -(-z1 // CZ)):
            for iy in range(y0 // CY, -(-y1 // CY)):
                for ix in range(x0 // CX, -(-x1 // CX)): jobs.append(self.ex.submit(put, cz, iy, ix))
        for j in jobs: j.result()
        return out


READ_THREADS = 16             # parallel chunk reads of an .ims without imaris-io; network shares slow down with many more


def _ims_h5(path, channel, timepoint, max_ram, threads=None):
    import h5py  # noqa: F401
    try:
        import hdf5plugin  # noqa: F401  (h5py needs it only for the chunk table here; harmless if absent)
    except ImportError:
        pass
    with h5py.File(path, "r") as f:
        c = f[f"DataSet/ResolutionLevel 0/TimePoint {timepoint}/Channel {channel}/Data"].chunks
    each = 3 * int(np.prod(c)) * 2                                              # a chunk's raw bytes, decoded copy and shuffle buffer
    n = threads or READ_THREADS
    v = _ImsH5(path, channel, timepoint, max(1, min(n, int(.25 * max_ram * GB // each) if max_ram else n)))
    return Volume(path, v.shape, v.dtype, lambda z0, z1, y0, y1, x0, x1: v.block(z0, z1, y0, y1, x0, x1), v.chunks[0], v.threads * each,
                  lambda out, z0, z1: v.block(z0, z1, 0, v.shape[1], 0, v.shape[2], out=out))


def _ims(path, channel, timepoint, max_ram, threads=None):
    try:
        import imaris_io
    except ImportError:
        return _ims_h5(path, channel, timepoint, max_ram, threads)
    v = imaris_io.ImsVolume(path, channel=channel, timepoint=timepoint, resolution_level=0, threads=1)
    # each decoding thread keeps up to two chunks, which adds up at this chunk size: give them a quarter of the limit
    each = 2 * int(np.prod(v.chunks)) * v.dtype.itemsize
    threads = max(1, min(os.cpu_count() or 1, 64, int(.25 * max_ram * GB // each) if max_ram else 64))
    if threads > 1:
        v.close(); v = imaris_io.ImsVolume(path, channel=channel, timepoint=timepoint, resolution_level=0, threads=threads)
    return Volume(path, v.shape, v.dtype, lambda z0, z1, y0, y1, x0, x1: v[z0:z1, y0:y1, x0:x1], v.chunks[0], threads * each,
                  lambda out, z0, z1: v.read_into(out, z0, z1, 0, v.shape[1], 0, v.shape[2]))


def _tiff(path):
    import tifffile
    t = tifffile.TiffFile(path)
    series = t.series[0] if len(t.series) else None
    pages = series.pages if series is not None else t.pages
    first = pages[0]; shape = (len(pages), *first.shape)
    if len(shape) != 3:                                                 # e.g. colour pages, or one page holding the stack
        squeezed = tuple(s for s in (series.shape if series is not None else shape) if s > 1)
        if len(squeezed) != 3:
            raise ValueError(f"{path}: expected (planes, rows, cols), got shape {shape}")
        a = np.squeeze(t.asarray())
        return Volume(path, a.shape, a.dtype, lambda z0, z1, y0, y1, x0, x1: a[z0:z1, y0:y1, x0:x1])
    try:
        m = tifffile.memmap(path, mode="r")                             # uncompressed and contiguous: only what is touched gets read
        if m.shape != shape:
            raise ValueError
        return Volume(path, shape, m.dtype, lambda z0, z1, y0, y1, x0, x1: np.array(m[z0:z1, y0:y1, x0:x1]))
    except (ValueError, OSError):
        pass
    return Volume(path, shape, first.dtype, lambda z0, z1, y0, y1, x0, x1: np.stack([pages[k].asarray()[y0:y1, x0:x1] for k in range(z0, z1)]))


class _Index:
    """a (t, c, z, y, x) or (c, z, y, x) array seen as (z, y, x) at one timepoint and channel"""

    def __init__(self, a, lead):
        self.a, self.lead = a, tuple(lead); self.shape = a.shape[len(lead):]; self.dtype = a.dtype

    def __getitem__(self, k):
        return self.a[self.lead + (k if isinstance(k, tuple) else (k,))]


def _zarr(path, channel, timepoint):
    """a zarr array, or an OME-Zarr image (NGFF 0.4 or 0.5): its full-resolution level, at one timepoint and channel
    when it has those axes. Returns (array as (z, y, x), planes per chunk)."""
    import zarr
    a = zarr.open(path, mode="r")
    if not hasattr(a, "shape"):                                         # a group: an OME-Zarr image
        at = dict(a.attrs); ms = at.get("ome", at).get("multiscales")
        if ms:
            a, axes = a[ms[0]["datasets"][0]["path"]], [x["name"] if isinstance(x, dict) else x for x in ms[0].get("axes", [])]
        else:
            a, axes = a["0"], []
        if len(axes) != a.ndim:
            axes = ["t", "c", "z", "y", "x"][5 - a.ndim:] if a.ndim <= 5 else []
        pick = {"t": timepoint, "c": channel}; lead = []
        for name, n in zip(axes[:a.ndim - 3], a.shape[:a.ndim - 3]):
            k = pick.get(name, 0)
            if not 0 <= k < n:
                raise ValueError(f"{path}: {name} = {k} is outside 0..{n - 1}")
            lead.append(k)
        if lead:
            chunk = a.chunks[len(lead)]; return _Index(a, lead), chunk
    return a, a.chunks[0]


def open_volume(path, h5_dataset="data", channel=0, timepoint=0, max_ram=None, read_threads=None):
    """a (planes, rows, cols) stack: .tif/.tiff (incl. OME-TIFF), .zarr (an array or an OME-Zarr image), .ims, .npy,
    .h5/.hdf5. channel and timepoint pick one of an .ims file's or an OME-Zarr image's channels and timepoints."""
    low = str(path).lower().rstrip("/\\")
    if low.endswith(".ims"):
        return _ims(path, channel, timepoint, max_ram, read_threads)
    if low.endswith((".tif", ".tiff")):
        return _tiff(path)
    if low.endswith(".npy"):
        a = np.load(path, mmap_mode="r"); chunk = 1
    elif low.endswith((".h5", ".hdf5")):
        import h5py
        a = h5py.File(path, "r")[h5_dataset]; chunk = a.chunks[0] if a.chunks else 1
    elif low.endswith(".zarr"):
        a, chunk = _zarr(path, channel, timepoint)
    else:
        raise ValueError(f"unknown stack format: {path}")
    return Volume(path, a.shape, a.dtype, lambda z0, z1, y0, y1, x0, x1: np.asarray(a[z0:z1, y0:y1, x0:x1]), chunk)
