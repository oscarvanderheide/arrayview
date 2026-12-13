"""Data loading, tensor conversion, and file-type utilities."""

from __future__ import annotations

import fnmatch
import functools
import gzip
import glob
import os
import re
import sys
import threading
import time
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from collections import OrderedDict

import numpy as np

# ---------------------------------------------------------------------------
# Lazy nibabel import  (only needed for .nii / .nii.gz files)
# ---------------------------------------------------------------------------
_nib_mod = None


class MissingOverlayCasesError(ValueError):
    """A required collection overlay has no file for some image cases."""

    def __init__(self, overlay_name, missing_cases, total_cases):
        self.overlay_name = str(overlay_name)
        self.missing_cases = tuple(str(case) for case in missing_cases)
        self.total_cases = int(total_cases)
        missing = ", ".join(repr(case) for case in self.missing_cases)
        super().__init__(
            f"Overlay {self.overlay_name!r} is missing case(s): {missing}."
        )


def _nib():
    """Lazy nibabel import."""
    global _nib_mod
    if _nib_mod is None:
        import nibabel

        _nib_mod = nibabel
    return _nib_mod


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _fix_mat_complex(arr):
    """Convert structured complex dtype from scipy.io.loadmat to native complex64.

    scipy.io.loadmat sometimes returns complex arrays as structured arrays with
    'real' and 'imag' fields instead of numpy's native complex dtype.
    """
    if arr.dtype.names and "real" in arr.dtype.names and "imag" in arr.dtype.names:
        return (arr["real"] + 1j * arr["imag"]).astype(np.complex64)
    return arr


def _is_viewable_mat_array(value):
    """True for MATLAB arrays ArrayView can display directly."""
    return (
        isinstance(value, np.ndarray)
        and value.ndim >= 1
        and value.dtype.kind in ("b", "i", "u", "f", "c")
    )


def _is_viewable_h5_dataset(ds):
    """True for HDF5 datasets in a v7.3 .mat file ArrayView can display.

    MATLAB v7.3 stores complex arrays as a compound dtype with 'real' and
    'imag' fields, which has dtype kind 'V' rather than 'c'.
    """
    import h5py

    if not isinstance(ds, h5py.Dataset) or len(ds.shape) < 1:
        return False
    names = ds.dtype.names
    if names:
        return "real" in names and "imag" in names
    return ds.dtype.kind in ("b", "i", "u", "f", "c")


def _h5_display_dtype(ds):
    """Dtype string to show for a v7.3 .mat dataset (compound complex → complex)."""
    if ds.dtype.names:
        return "complex128" if ds.dtype["real"].itemsize == 8 else "complex64"
    return str(ds.dtype)


def array_choice_placeholder():
    """Stand-in data for a multi-array file whose array is not chosen yet.

    The session exists so the viewer can open and ask which array to load;
    nothing from the file is read until the user picks one.
    """
    return np.zeros((2, 2), dtype=np.float32)


def list_npz_keys(filepath):
    """Return [{key, shape, dtype}] for each ndarray in an .npz file.

    Filters out 0-d arrays (scalars) and non-ndarray entries.
    """
    npz = np.load(filepath)
    keys = []
    for k in npz.files:
        arr = npz[k]
        if isinstance(arr, np.ndarray) and arr.ndim >= 1:
            keys.append({"key": k, "shape": list(arr.shape), "dtype": str(arr.dtype)})
    npz.close()
    return keys


# MATLAB class -> dtype scipy.io.loadmat returns for it (complex is not
# visible in the header; the picker only shows this when several arrays exist).
_MAT_CLASS_DTYPES = {
    "double": "float64",
    "single": "float32",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
    "logical": "uint8",
}


def list_mat_keys(filepath):
    """Return [{key, shape, dtype}] for each array in a .mat file.

    Handles both scipy-loadable .mat files and v7.3 HDF5-based files.
    Filters out metadata keys (starting with '_') and non-array entries.
    """
    try:
        import scipy.io

        # The headers alone settle the common single-array file, whose array
        # is loaded right after this anyway; reading it here too doubled the
        # wait on network shares.
        numeric = [
            (name, shape, cls)
            for name, shape, cls in scipy.io.whosmat(filepath)
            if cls in _MAT_CLASS_DTYPES
        ]
        if len(numeric) == 1:
            name, shape, cls = numeric[0]
            return [{"key": name, "shape": list(shape), "dtype": _MAT_CLASS_DTYPES[cls]}]
        mat = scipy.io.loadmat(filepath)
        keys = []
        for k, v in mat.items():
            if k.startswith("_"):
                continue
            if _is_viewable_mat_array(v):
                keys.append({"key": k, "shape": list(v.shape), "dtype": str(v.dtype)})
        return keys
    except NotImplementedError:
        import h5py

        f = h5py.File(filepath, "r")
        keys = []
        for k in f.keys():
            ds = f[k]
            if _is_viewable_h5_dataset(ds):
                keys.append({"key": k, "shape": list(ds.shape), "dtype": _h5_display_dtype(ds)})
        f.close()
        return keys


def list_array_keys(filepath):
    """Return [{key, shape, dtype}] for each array in a multi-array file.

    Dispatches by extension: .npz or .mat.
    """
    if filepath.endswith(".npz"):
        return list_npz_keys(filepath)
    if filepath.endswith(".mat"):
        return list_mat_keys(filepath)
    return []


def default_array_key(filepath):
    """Return the first selectable array key for multi-array formats, if any."""
    keys = list_array_keys(filepath)
    return keys[0]["key"] if keys else None


def _select_npz_array(npz, filepath):
    """Load the first array from a multi-array .npz file.

    The in-viewer array picker handles array selection — no terminal prompt.
    """
    keys = list(npz.keys())
    return npz[keys[0]]


class _NiftiHeaderOnly:
    """What a collection scan reads from a NIfTI image, without the image."""

    __slots__ = ("shape", "affine", "header", "_dtype")

    def __init__(self, header):
        self.shape = tuple(int(v) for v in header.get_data_shape())
        self.affine = header.get_best_affine()
        self.header = header
        self._dtype = header.get_data_dtype()

    def get_data_dtype(self):
        return self._dtype


_GZ_HEADER_READ_BYTES = 16384

# A CLI --match launch scans the collection in the terminal process (to report
# errors and the summary), then the server process loads the same collection
# and scanned it all again: 2026-12-04, 2420 BraTS files on SMB, ~6 s twice.
# The first scan leaves its raw NIfTI headers and folder listings in a private
# runtime file; a scan within _RECENT_SCAN_MAX_AGE_S reuses them. Headers are
# the bytes nibabel parses, so the result is what a fresh read would give.
_RECENT_SCAN_MAX_AGE_S = 120.0
_RECENT_SCAN_FILE = "recent-collection-scan.json"
_HEADERS_READ = {}
_PRESCANNED_HEADERS = {}


def _recent_scan_path():
    from arrayview._instance_registry import runtime_directory

    return runtime_directory() / _RECENT_SCAN_FILE


def _seed_recent_scan():
    _HEADERS_READ.clear()
    try:
        path = _recent_scan_path()
        st = os.lstat(path)
        import stat as _stat

        if not _stat.S_ISREG(st.st_mode):
            return
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            return
        if time.time() - st.st_mtime > _RECENT_SCAN_MAX_AGE_S:
            return
        import json

        with open(path, encoding="utf-8") as fh:
            saved = json.load(fh)
        headers = {k: bytes.fromhex(v) for k, v in saved.get("headers", {}).items()}
        listings = {
            k: [(str(n), bool(d), bool(e)) for n, d, e in v]
            for k, v in saved.get("listings", {}).items()
        }
    except Exception:
        return
    now = time.monotonic()
    _PRESCANNED_HEADERS.update(headers)
    with _DIR_LISTING_LOCK:
        for dirpath, entries in listings.items():
            _DIR_LISTING_CACHE.setdefault(dirpath, (now, entries))


def _save_recent_scan():
    headers = dict(_HEADERS_READ)
    _HEADERS_READ.clear()
    _PRESCANNED_HEADERS.clear()
    if not headers:
        return
    now = time.monotonic()
    with _DIR_LISTING_LOCK:
        listings = {
            k: v[1] for k, v in _DIR_LISTING_CACHE.items()
            if now - v[0] < _DIR_LISTING_TTL_S
        }
    try:
        import json

        path = _recent_scan_path()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(
                {"headers": {k: v.hex() for k, v in headers.items()}, "listings": listings},
                fh,
            )
        os.replace(tmp, path)
    except Exception:
        pass


def _read_plain_nifti1_header(filepath):
    """Header of a single-file NIfTI-1 (.nii or .nii.gz) in one read, else None.

    ``nibabel.load`` costs a stat, two opens and three reads per file, and on
    a network mount each one is a round trip. Measured 2026-11-09 on SMB, 53
    files, 8 threads: 0.9-1.4 s through ``nibabel.load`` against 0.12 s here.
    For .nii.gz the first block is read once and only its start inflated;
    2026-12-04, SMB, 2420 BraTS files: ~50 s scan through ``nibabel.load``.
    The header goes through nibabel's own parser and checks, so shape, affine
    and dtype are what ``nibabel.load`` reports. Anything else — NIfTI-2, a
    header/image pair, a short or unreadable file — returns None and takes
    the ordinary path, which also owns the error message.
    """
    name = str(filepath)
    gz = name.endswith(".nii.gz")
    if not (gz or name.endswith(".nii")):
        return None
    raw = _PRESCANNED_HEADERS.pop(name, None)
    if raw is not None:
        try:
            import io

            return _NiftiHeaderOnly(_nib().Nifti1Header.from_fileobj(io.BytesIO(raw)))
        except Exception:
            pass
    try:
        with open(filepath, "rb", buffering=0) as fileobj:
            raw = fileobj.read(_GZ_HEADER_READ_BYTES if gz else 348)
    except OSError:
        return None
    if gz:
        try:
            raw = zlib.decompressobj(wbits=31).decompress(raw, 348)
        except zlib.error:
            return None
    if len(raw) != 348 or raw[344:348] != b"n+1\x00":
        return None
    if 348 not in (int.from_bytes(raw[:4], "little"), int.from_bytes(raw[:4], "big")):
        return None
    try:
        import io

        img = _NiftiHeaderOnly(_nib().Nifti1Header.from_fileobj(io.BytesIO(raw)))
    except Exception:
        return None
    _HEADERS_READ[name] = bytes(raw[:348])
    return img


def _header_names_orientation(header):
    """False only for a NIfTI header with neither sform nor qform set."""
    try:
        return int(header["sform_code"]) > 0 or int(header["qform_code"]) > 0
    except Exception:
        return True


def _nifti_header_with_meta(filepath, *, native=False, header_only=False):
    """Return a NIfTI image and spatial metadata without reading voxels.

    Directory collections use canonical metadata because their lazy series
    objects expose canonical axes. A single volume uses native metadata so an
    uncompressed NIfTI can keep its proxy and storage-friendly axis order.

    With *header_only* the first return value only promises ``shape``,
    ``affine`` and ``get_data_dtype()``, which lets a plain ``.nii`` be read
    in a single round trip (see ``_read_plain_nifti1_header``).
    """
    nib = _nib()
    img = _read_plain_nifti1_header(filepath) if header_only else None
    if img is None:
        img = nib.load(filepath)
    original_affine = np.asarray(img.affine, dtype=np.float64)
    meta = _spatial_meta_cached(
        original_affine.tobytes(),
        tuple(int(v) for v in img.shape),
        bool(native),
        bool(_header_names_orientation(getattr(img, "header", None))),
    )
    return img, {
        key: value.copy() if isinstance(value, np.ndarray) else value
        for key, value in meta.items()
    }


# Collection members nearly always share one affine and shape. The orientation
# math is ~3 ms per call and holds the GIL; 2026-12-04, 2420 BraTS headers took
# ~6 s of CPU in the server process after the scan itself was reused.
@functools.lru_cache(maxsize=256)
def _spatial_meta_cached(affine_bytes, shape, native, names_orientation):
    nib = _nib()
    original_affine = np.frombuffer(affine_bytes, dtype=np.float64).reshape(4, 4).copy()
    source_ornt = nib.orientations.io_orientation(original_affine)
    canonical_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    transform = nib.orientations.ornt_transform(source_ornt, canonical_ornt)
    affine_canonical = original_affine @ nib.orientations.inv_ornt_aff(
        transform, shape[:3]
    )

    data_affine = original_affine if native else affine_canonical
    rot = data_affine[:3, :3]
    voxel_sizes = tuple(float(np.linalg.norm(rot[:, i])) for i in range(3))
    canonical_rot = affine_canonical[:3, :3]
    canonical_voxel_sizes = tuple(
        float(np.linalg.norm(canonical_rot[:, i])) for i in range(3)
    )
    norm_rot = np.zeros((3, 3))
    for i in range(3):
        if canonical_voxel_sizes[i] > 0:
            norm_rot[:, i] = canonical_rot[:, i] / canonical_voxel_sizes[i]
    # Without an sform or qform the affine is nibabel's placeholder; naming
    # anatomy from it would turn views on a guess.
    axis_labels = (
        tuple(str(v) for v in nib.aff2axcodes(data_affine))
        if names_orientation
        else ()
    )
    off_diag_max = max(
        (abs(norm_rot[i, j]) for i in range(3) for j in range(3) if i != j),
        default=0.0,
    )
    canonical_shape = tuple(
        int(shape[int(axis)]) for axis in transform[:, 0]
    ) + tuple(int(size) for size in shape[3:])
    meta = {
        "affine": original_affine,
        "affine_canonical": affine_canonical,
        "data_affine": data_affine,
        "voxel_sizes": voxel_sizes,
        "axis_labels": axis_labels,
        "is_oblique": bool(off_diag_max > 1e-3),
        "is_canonical": bool(
            np.array_equal(transform, np.asarray([[0, 1], [1, 1], [2, 1]]))
        ),
        "to_canonical": transform,
    }
    if native:
        meta["spatial_shape"] = tuple(int(v) for v in shape[:3])
    else:
        meta["canonical_shape"] = canonical_shape
    return meta


def _nifti_display_array(proxy):
    """Materialize a NIfTI proxy without carrying float64 into display caches."""
    dtype = np.dtype(proxy.dtype)
    display_dtype = np.float32 if np.issubdtype(dtype, np.floating) and dtype.itemsize > 4 else dtype
    return np.asarray(proxy, dtype=display_dtype)


class _ProgressiveLoadCancelled(Exception):
    """Internal signal used when newer navigation supersedes a cold load."""


def _read_exact(stream, size):
    """Read exactly *size* bytes, or raise when a gzip stream ends early."""
    chunks = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(f"NIfTI voxel data ended {remaining} bytes early.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _progressive_nifti_spec(filepath):
    """Describe a gzip volume that can be decoded one canonical Z plane at a time."""
    if not filepath.endswith(".nii.gz"):
        return None

    nib = _nib()
    img = nib.load(filepath)
    proxy = img.dataobj
    if len(img.shape) != 3 or getattr(proxy, "order", None) != "F":
        return None

    source_ornt = nib.orientations.io_orientation(img.affine)
    canonical_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    transform = nib.orientations.ornt_transform(source_ornt, canonical_ornt)
    # A source Z plane must remain a canonical Z plane. X/Y may be swapped or
    # flipped inside the plane without requiring any later voxel data.
    if int(transform[2, 0]) != 2:
        return None

    raw_dtype = np.dtype(proxy.dtype)
    if raw_dtype.kind not in "biufc" or raw_dtype.itemsize <= 0:
        return None
    display_dtype = (
        np.dtype(np.float32)
        if np.issubdtype(raw_dtype, np.floating) and raw_dtype.itemsize > 4
        else raw_dtype
    )
    canonical_shape = tuple(int(img.shape[int(axis)]) for axis in transform[:, 0])
    return {
        "source_shape": tuple(int(size) for size in img.shape),
        "canonical_shape": canonical_shape,
        "transform": transform,
        "raw_dtype": raw_dtype,
        "display_dtype": display_dtype,
        "offset": int(proxy.offset),
        "slope": proxy.slope,
        "inter": proxy.inter,
    }


class _ProgressiveNiftiJob:
    """Decode one gzip stream once, releasing requested planes as they arrive."""

    def __init__(self, filepath, spec, on_complete, on_finished):
        self.filepath = filepath
        self.spec = spec
        self._on_complete = on_complete
        self._on_finished = on_finished
        self._condition = threading.Condition()
        self._decoded = np.zeros(spec["canonical_shape"][2], dtype=bool)
        # Allocate the large destination only once a worker actually starts.
        # Superseded jobs can otherwise reserve hundreds of MiB while queued.
        self._volume = None
        self._done = False
        self._cancelled = False
        self._error = None
        self.future = None
        # Requests blocked on this job right now; guarded by the series'
        # _progressive_lock. A job somebody waits on is never cancelled.
        self.waiters = 0

    def cancel(self):
        with self._condition:
            self._cancelled = True
            self._condition.notify_all()
        if self.future is not None and self.future.cancel():
            self._finish(cancelled=True)

    def has_plane(self, z_index) -> bool:
        """True if *z_index* is already decoded (a non-blocking peek)."""
        with self._condition:
            return bool(self._decoded[z_index]) or self._done

    def plane(self, z_index):
        with self._condition:
            while not self._decoded[z_index] and not self._done:
                self._condition.wait()
            if self._decoded[z_index]:
                return self._volume[:, :, z_index]
            if self._cancelled:
                raise _ProgressiveLoadCancelled()
            if self._error is not None:
                raise self._error
            raise RuntimeError("Progressive NIfTI loading stopped before the requested plane.")

    def volume(self):
        with self._condition:
            while not self._done:
                self._condition.wait()
            if self._cancelled:
                raise _ProgressiveLoadCancelled()
            if self._error is not None:
                raise self._error
            return self._volume

    def _finish(self, *, error=None, cancelled=False):
        should_notify = False
        with self._condition:
            if self._done:
                return
            self._error = error
            self._cancelled = self._cancelled or cancelled
            self._done = True
            self._condition.notify_all()
            should_notify = True
        if should_notify:
            self._on_finished(self)

    def run(self):
        spec = self.spec
        source_shape = spec["source_shape"]
        plane_bytes = source_shape[0] * source_shape[1] * spec["raw_dtype"].itemsize
        z_reversed = int(spec["transform"][2, 1]) < 0
        try:
            from nibabel.volumeutils import apply_read_scaling

            self._volume = np.empty(
                spec["canonical_shape"], dtype=spec["display_dtype"]
            )
            with gzip.open(self.filepath, "rb") as stream:
                stream.seek(spec["offset"])
                for source_z in range(source_shape[2]):
                    raw = _read_exact(stream, plane_bytes)
                    plane = np.ndarray(
                        source_shape[:2],
                        dtype=spec["raw_dtype"],
                        buffer=raw,
                        order="F",
                    )
                    plane = apply_read_scaling(plane, spec["slope"], spec["inter"])
                    plane = np.asarray(plane, dtype=spec["display_dtype"])
                    plane = _nib().orientations.apply_orientation(
                        plane[:, :, None], spec["transform"]
                    )[:, :, 0]
                    canonical_z = source_shape[2] - 1 - source_z if z_reversed else source_z
                    with self._condition:
                        self._volume[:, :, canonical_z] = plane
                        self._decoded[canonical_z] = True
                        self._condition.notify_all()
                        cancelled = self._cancelled
                    if cancelled:
                        self._finish(cancelled=True)
                        return
            with self._condition:
                cancelled = self._cancelled
            if cancelled:
                self._finish(cancelled=True)
                return
            self._on_complete(self._volume)
            self._finish()
        except Exception as exc:
            self._finish(error=exc)


_PROGRESSIVE_NIFTI_POOL = None
_PROGRESSIVE_NIFTI_OVERLAY_POOL = None
# Unfinished gzip decodes per series before idle ones are cancelled, and the
# base decode workers. Side by side shows up to 6 cases at once; with 2 workers
# they queued three deep behind each other.
_PROGRESSIVE_JOB_LIMIT = 4
_PROGRESSIVE_NIFTI_WORKERS = 4
_PROGRESSIVE_NIFTI_POOL_LOCK = threading.Lock()


def _get_progressive_nifti_pool(*, overlay_prefetch=False):
    """Return a bounded gzip pool without mixing base and overlay prefetch."""
    global _PROGRESSIVE_NIFTI_POOL, _PROGRESSIVE_NIFTI_OVERLAY_POOL
    with _PROGRESSIVE_NIFTI_POOL_LOCK:
        if overlay_prefetch:
            if (
                _PROGRESSIVE_NIFTI_OVERLAY_POOL is None
                or _PROGRESSIVE_NIFTI_OVERLAY_POOL._shutdown
            ):
                _PROGRESSIVE_NIFTI_OVERLAY_POOL = ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="arrayview-nifti-overlay"
                )
            return _PROGRESSIVE_NIFTI_OVERLAY_POOL
        if _PROGRESSIVE_NIFTI_POOL is None or _PROGRESSIVE_NIFTI_POOL._shutdown:
            _PROGRESSIVE_NIFTI_POOL = ThreadPoolExecutor(
                max_workers=_PROGRESSIVE_NIFTI_WORKERS,
                thread_name_prefix="arrayview-nifti",
            )
        return _PROGRESSIVE_NIFTI_POOL


def _load_nifti_with_meta(filepath):
    """Load a NIfTI file in native voxel order and return (array, meta).

    Uncompressed .nii stays proxy-backed. This preserves cheap native-plane
    reads even when the affine describes permuted or flipped anatomical axes.
    Compressed .nii.gz still has to be decoded eagerly because gzip is not
    random-access, but it is no longer silently reordered.
    """
    img, meta = _nifti_header_with_meta(filepath, native=True)
    if filepath.endswith(".nii"):
        return img.dataobj, meta
    source = img
    if _nifti_voxel_bytes(img) <= npy_eager_limit():
        raw = read_gzip_file_parallel(filepath)
        if raw is not None:
            try:
                source = type(img).from_bytes(raw)
            except Exception:
                source = img
    return _nifti_display_array(source.dataobj), meta


def _nifti_voxel_bytes(img) -> int:
    try:
        return int(np.prod(img.shape)) * np.dtype(img.get_data_dtype()).itemsize
    except Exception:
        return 1 << 62


_GZIP_READ_CHUNK_BYTES = 8 << 20
_GZIP_READ_THREADS = 8


def read_gzip_file_parallel(filepath):
    """Decompress a whole .gz file, reading it with several reads in flight.

    A gzip stream can only be decoded front to back, so the decode is one
    thread; but the bytes can arrive out of order. Reading 8 MB chunks in
    parallel and decoding each as soon as its turn comes overlaps the two, so
    on an SMB share the wait is close to the parallel read alone (~1.3 s for a
    110 MB file) instead of a single slow reader followed by the decode.
    Handles multi-member files. Returns None on any read or decode error so
    the caller can fall back to its ordinary reader.
    """
    try:
        size = os.path.getsize(filepath)
        fd = os.open(filepath, _O_RDONLY_BINARY)
    except OSError:
        return None
    buf = bytearray(size)
    view = memoryview(buf)
    starts = list(range(0, size, _GZIP_READ_CHUNK_BYTES))
    ready = [threading.Event() for _ in starts]
    failed = []

    def _read(i):
        start = starts[i]
        stop = min(start + _GZIP_READ_CHUNK_BYTES, size)
        pos = start
        try:
            while pos < stop:
                n = _pread_into(fd, view[pos:stop], pos)
                if n <= 0:
                    raise OSError("unexpected end of file")
                pos += n
        except Exception as exc:  # noqa: BLE001 - reported to the decoder
            failed.append(exc)
        finally:
            ready[i].set()

    out = []
    try:
        with ThreadPoolExecutor(
            max_workers=max(1, min(_GZIP_READ_THREADS, len(starts))),
            thread_name_prefix="arrayview-gzip-read",
        ) as pool:
            for i in range(len(starts)):
                pool.submit(_read, i)
            decoder = zlib.decompressobj(wbits=31)
            fed = False
            for i, start in enumerate(starts):
                ready[i].wait()
                if failed:
                    return None
                chunk = view[start:min(start + _GZIP_READ_CHUNK_BYTES, size)]
                while chunk:
                    fed = True
                    out.append(decoder.decompress(chunk))
                    if not decoder.eof:
                        break
                    # End of one gzip member: any rest starts the next one.
                    chunk = decoder.unused_data
                    decoder = zlib.decompressobj(wbits=31)
                    fed = False
            if fed and not decoder.eof:
                return None  # truncated: let the ordinary reader report it
            if not out:
                return None
    except (zlib.error, OSError):
        return None
    finally:
        os.close(fd)
    return b"".join(out)


# ---------------------------------------------------------------------------
# Scattered slices of mapped files — read the whole region instead
# ---------------------------------------------------------------------------

# A slice that cuts across a file's storage order touches every page of the
# volume it lives in. Faulted in through the map that is a long chain of small
# waits: one map of a (224,240,204,6) float32 file took 2.1 s off an SMB share,
# where 4 MB reads, several in flight, fetched the same 42 MB in 0.45 s (the
# link's ~100 MB/s). Small targeted reads lost too: 204 single-row reads took
# 0.46 s even 64 at a time, because each one is a ~13 ms round trip.
_REGION_READ_CHUNK_BYTES = 4 * 1024 * 1024
_REGION_READ_THREADS = 8
_REGION_READ_POOL = None
_REGION_WARM_POOL = None
_REGION_POOL_LOCK = threading.Lock()


def _region_pools():
    global _REGION_READ_POOL, _REGION_WARM_POOL
    with _REGION_POOL_LOCK:
        if _REGION_READ_POOL is None:
            _REGION_READ_POOL = ThreadPoolExecutor(
                max_workers=_REGION_READ_THREADS, thread_name_prefix="arrayview-region-read"
            )
            # One background lane, so warming never competes with itself for
            # the link the visible frame is waiting on.
            _REGION_WARM_POOL = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="arrayview-region-warm"
            )
    return _REGION_READ_POOL, _REGION_WARM_POOL


def _mapped_file_span(view):
    """Where the bytes behind a view of an ``np.memmap`` sit in its file.

    Returns ``(filename, file_offset, nbytes, first_element_offset)``, or None
    when *view* is not backed by a file map.
    """
    if not isinstance(view, np.ndarray) or view.size == 0:
        return None
    root = view
    while isinstance(root.base, np.ndarray):
        root = root.base
    if not isinstance(root, np.memmap) or not getattr(root, "filename", None):
        return None
    ptr = view.__array_interface__["data"][0]
    lo = ptr + sum(min(0, (n - 1) * s) for n, s in zip(view.shape, view.strides))
    hi = ptr + sum(max(0, (n - 1) * s) for n, s in zip(view.shape, view.strides))
    hi += view.itemsize
    root_ptr = root.__array_interface__["data"][0]
    return root.filename, int(root.offset) + (lo - root_ptr), hi - lo, ptr - lo


def _mapped_slice_is_scattered(view) -> bool:
    """Whether reading *view* through its map drags in far more than it holds."""
    span = _mapped_file_span(view)
    if span is None:
        return False
    nbytes = span[2]
    return nbytes > 4 * view.nbytes and nbytes > _REGION_READ_CHUNK_BYTES


# Windows has neither pread nor preadv: reads there seek and read under one
# lock, so they are correct but no longer run in parallel.
_SEEK_READ_LOCK = threading.Lock()
_O_RDONLY_BINARY = os.O_RDONLY | getattr(os, "O_BINARY", 0)


def _pread_into(fd, buf, offset):
    if hasattr(os, "preadv"):
        return os.preadv(fd, [buf], offset)
    if hasattr(os, "pread"):
        data = os.pread(fd, len(buf), offset)
    else:
        with _SEEK_READ_LOCK:
            os.lseek(fd, offset, os.SEEK_SET)
            data = os.read(fd, len(buf))
    buf[: len(data)] = data
    return len(data)


def read_mapped_region(view, progress=None):
    """Read the file bytes behind memmap view *view* into RAM with large parallel reads.

    Returns an in-memory array equal to *view*. *progress*, if given, is called
    with ``(bytes_done, bytes_total)`` as chunks land.
    """
    span = _mapped_file_span(view)
    if span is None:
        return np.array(view)
    filename, file_lo, nbytes, first = span
    buf = np.empty(nbytes, dtype=np.uint8)
    mv = memoryview(buf)
    lock = threading.Lock()
    done = [0]
    fd = os.open(filename, _O_RDONLY_BINARY)
    try:

        def _read(start):
            stop = min(start + _REGION_READ_CHUNK_BYTES, nbytes)
            pos = start
            while pos < stop:
                n = _pread_into(fd, mv[pos:stop], file_lo + pos)
                if n <= 0:
                    raise OSError(f"short read from {filename}")
                pos += n
            if progress is not None:
                with lock:
                    done[0] += stop - start
                    finished = done[0]
                try:
                    progress(finished, nbytes)
                except Exception:
                    pass

        pool, _warm = _region_pools()
        for _ in pool.map(_read, range(0, nbytes, _REGION_READ_CHUNK_BYTES)):
            pass
    finally:
        os.close(fd)
    return np.ndarray(view.shape, view.dtype, buffer=buf, offset=first, strides=view.strides)


class _ScatteredRegionMixin:
    """Serve scattered slices of mapped NIfTI files from regions held in RAM.

    A region is one whole spatial volume of a file: all of a 3D file, or one
    map of a 4D one. When a requested slice would be scattered across its
    region, the region is read in one go (see ``read_mapped_region``) and kept;
    every later slice of it, in any direction, is then served from memory.
    Whichever way the case is first viewed, its regions and the neighbouring
    case's are then read in the background, so the next step — scrolling,
    another map, a crossing view, the next patient — is usually already there.
    """

    def _init_region_cache(self):
        self._region_cache: OrderedDict = OrderedDict()
        self._region_cache_bytes = 0
        self._region_cache_max_bytes = int(
            os.environ.get("ARRAYVIEW_NIFTI_REGION_CACHE_BYTES", 2 * 1024**3)
        )
        self._region_lock = threading.Lock()
        self._region_jobs = {}
        self._region_generation = 0
        self._region_last_case = None
        self._mapped_vols = {}

    def _mapped_volume(self, p_idx, m_idx, vol):
        """*vol* as a memmap-backed array, or None if it is not one."""
        if isinstance(vol, np.ndarray):
            return vol if _mapped_file_span(vol) is not None else None
        key = (p_idx, m_idx)
        with self._region_lock:
            if key in self._mapped_vols:
                return self._mapped_vols[key]
        mapped = None
        # An uncompressed, unscaled proxy maps without reading anything.
        slope = getattr(vol, "slope", None)
        inter = getattr(vol, "inter", None)
        if (
            getattr(vol, "is_proxy", False)
            and slope == 1
            and inter == 0
            and str(getattr(vol, "file_like", "")).endswith(".nii")
        ):
            try:
                arr = np.asanyarray(vol)
                if _mapped_file_span(arr) is not None:
                    mapped = arr
            except Exception:
                mapped = None
        with self._region_lock:
            self._mapped_vols[key] = mapped
        return mapped

    @staticmethod
    def _region_split(mapped, spatial_key):
        """Split *spatial_key* into the region's key and the key within it."""
        n_sp = min(3, mapped.ndim)
        rest = tuple(spatial_key[n_sp:])
        if not all(isinstance(r, (int, np.integer)) for r in rest):
            return None
        return tuple(int(r) for r in rest), tuple(spatial_key[:n_sp])

    def _region_view(self, mapped, rest):
        n_sp = min(3, mapped.ndim)
        return mapped[(slice(None),) * n_sp + rest]

    def _cached_region(self, key):
        with self._region_lock:
            arr = self._region_cache.get(key)
            if arr is not None:
                self._region_cache.move_to_end(key)
            return arr

    def _load_region(self, key, view, progress=None):
        with self._region_lock:
            arr = self._region_cache.get(key)
            if arr is not None:
                self._region_cache.move_to_end(key)
                return arr
            fut = self._region_jobs.get(key)
            owner = fut is None
            if owner:
                fut = Future()
                self._region_jobs[key] = fut
        if not owner:
            return fut.result()
        try:
            arr = read_mapped_region(view, progress)
        except BaseException as exc:
            fut.set_exception(exc)
            raise
        finally:
            with self._region_lock:
                self._region_jobs.pop(key, None)
        with self._region_lock:
            self._region_cache[key] = arr
            self._region_cache_bytes += arr.nbytes
            while (
                self._region_cache_bytes > self._region_cache_max_bytes
                and len(self._region_cache) > 1
            ):
                _old, evicted = self._region_cache.popitem(last=False)
                self._region_cache_bytes -= evicted.nbytes
        fut.set_result(arr)
        return arr

    def _scattered_region_slice(self, p_idx, m_idx, vol, spatial_key, progress=None):
        """``vol[spatial_key]`` from a region in RAM, or None to read it as usual."""
        mapped = self._mapped_volume(p_idx, m_idx, vol)
        if mapped is None:
            return None
        split = self._region_split(mapped, spatial_key)
        if split is None:
            return None
        rest, inner = split
        key = (p_idx, m_idx, rest)
        region = self._cached_region(key)
        if region is None:
            try:
                if not _mapped_slice_is_scattered(mapped[tuple(spatial_key)]):
                    # Cheap to read now, but the next scroll steps and any
                    # switch to a crossing view are not: load the case anyway.
                    self._schedule_region_warm(p_idx, m_idx, rest, spatial_key)
                    return None
                view = self._region_view(mapped, rest)
                if view.nbytes > self._region_cache_max_bytes // 2:
                    return None
                region = self._load_region(key, view, progress)
            except Exception:
                return None
        self._schedule_region_warm(p_idx, m_idx, rest, spatial_key)
        return region[inner]

    def _schedule_region_warm(self, p_idx, m_idx, rest, spatial_key):
        case = (p_idx, m_idx)
        with self._region_lock:
            last = self._region_last_case
            if last == case:
                return
            self._region_last_case = case
            self._region_generation += 1
            generation = self._region_generation
        n_p = len(self._file_matrix)
        n_m = len(self._file_matrix[0]) if self._file_matrix else 0
        # Neighbours along whichever stack axis was stepped: patients, or
        # channels when separate files were stacked that way.
        along_m = (n_p == 1 and n_m > 1) or (
            last is not None and last[0] == p_idx and last[1] != m_idx
        )
        if along_m:
            step = -1 if last is not None and last[1] > m_idx else 1
            neighbours = [(p_idx, m_idx + step), (p_idx, m_idx - step)]
        else:
            step = -1 if last is not None and last[0] > p_idx else 1
            neighbours = [(p_idx + step, m_idx), (p_idx - step, m_idx)]
        plan = [(p_idx, m_idx)] + [
            (p, m) for p, m in neighbours if 0 <= p < n_p and 0 <= m < n_m
        ]
        first_rest = rest

        def _warm():
            budget = self._region_cache_max_bytes // 2
            for p, m in plan:
                with self._region_lock:
                    if generation != self._region_generation:
                        return
                try:
                    if self._file_matrix[p][m] is None:
                        continue
                    mapped = self._mapped_volume(p, m, self._get_volume(p, m))
                    if mapped is None:
                        continue
                    n_sp = min(3, mapped.ndim)
                    rests = list(np.ndindex(*mapped.shape[n_sp:])) or [()]
                    # The visible map first, then the case's others.
                    rests.sort(key=lambda r: r != first_rest)
                    for r in rests:
                        with self._region_lock:
                            if generation != self._region_generation:
                                return
                        view = self._region_view(mapped, tuple(int(i) for i in r))
                        budget -= view.nbytes
                        if budget < 0:
                            return
                        self._load_region((p, m, tuple(int(i) for i in r)), view)
                except Exception:
                    continue

        _region_pools()[1].submit(_warm)


# ---------------------------------------------------------------------------
# File series — lazy 4D/5D view over a directory of same-shape volumes
# ---------------------------------------------------------------------------


class _ProgressiveNiftiSeriesMixin:
    """Progressive gzip support shared by dense and ragged NIfTI stacks."""

    def _init_progressive_loading(self):
        self._progressive_jobs = {}
        self._progressive_lock = threading.RLock()

    def _cache_volume(self, cache_key, vol):
        with self._cache_lock:
            old = self._vol_cache.get(cache_key)
            if old is not None:
                self._vol_cache_bytes -= int(getattr(old, "nbytes", 0))
            self._vol_cache[cache_key] = vol
            self._vol_cache.move_to_end(cache_key)
            self._vol_cache_bytes += int(getattr(vol, "nbytes", 0))
            while self._vol_cache_bytes > self._vol_cache_max_bytes and len(self._vol_cache) > 1:
                _key, evicted = self._vol_cache.popitem(last=False)
                self._vol_cache_bytes -= int(getattr(evicted, "nbytes", 0))

    def _get_progressive_plane(self, p_idx, m_idx, z_index):
        cache_key = (p_idx, m_idx)
        with self._cache_lock:
            if cache_key in self._vol_cache:
                self._vol_cache.move_to_end(cache_key)
                return self._vol_cache[cache_key][:, :, z_index]

        filepath = self._file_matrix[p_idx][m_idx]
        if filepath is None:
            return None
        with self._progressive_lock:
            job = self._progressive_jobs.get(cache_key)
            is_new_job = job is None
            if is_new_job:
                spec = _progressive_nifti_spec(filepath)
                if spec is None:
                    return None
                # Bound the decode queue by cancelling the oldest decode that
                # nobody is waiting on (a scrolled-past patient still finishing
                # its volume). Never cancel one a request is blocked on: side
                # by side panes each wait on their own case, and cancelling
                # them closed those panes' sockets (2026-12-04, 6 BraTS panes,
                # 3 stayed empty).
                idle = [
                    (k, j) for k, j in self._progressive_jobs.items() if j.waiters == 0
                ]
                while idle and len(self._progressive_jobs) >= _PROGRESSIVE_JOB_LIMIT:
                    old_key, old_job = idle.pop(0)
                    old_job.cancel()
                    self._progressive_jobs.pop(old_key, None)

                def _complete(volume):
                    self._cache_volume(cache_key, volume)

                def _finished(finished_job):
                    with self._progressive_lock:
                        if self._progressive_jobs.get(cache_key) is finished_job:
                            self._progressive_jobs.pop(cache_key, None)

                job = _ProgressiveNiftiJob(filepath, spec, _complete, _finished)
                self._progressive_jobs[cache_key] = job
                overlay_prefetch = threading.current_thread().name.startswith(
                    "arrayview-overlay-prefetch"
                )
                job.future = _get_progressive_nifti_pool(
                    overlay_prefetch=overlay_prefetch
                ).submit(job.run)
            job.waiters += 1
        try:
            # The request that starts the job waits on just the one plane, so
            # the first frame of a fresh file shows up as soon as the decoder
            # reaches it rather than waiting for the whole thing. Every later
            # request for this same file instead waits for the whole volume
            # (unless its plane is already decoded): scrolling through every
            # plane that way finishes in less total time than paying a small
            # wait on each individual plane (~200ms vs ~315ms measured on a
            # 75-plane volume), so it also keeps later frames from feeling
            # slower than the ones on the other two axes.
            if is_new_job or job.has_plane(z_index):
                return job.plane(z_index)
            return job.volume()[:, :, z_index]
        except _ProgressiveLoadCancelled:
            raise
        except Exception:
            return None
        finally:
            with self._progressive_lock:
                job.waiters -= 1


class _NiftiSeries(_ProgressiveNiftiSeriesMixin, _ScatteredRegionMixin):
    """Lazy 4D/5D view over a directory of same-shape NIfTI files.

    ``file_matrix`` is a P x M list-of-lists of filepaths (P patients,
    M modalities).  With M == 1 the shape is ``(*vol_shape, P)``; with
    M > 1 it is ``(*vol_shape, P, M)``.  ``__getitem__`` maps the trailing
    stack axis/axes to the source file, opens it (canonical reorient,
    LRU-cached), and forwards the spatial key so only the requested slice
    is materialised.
    """

    _av_lazy = True

    def __init__(self, file_matrix, vol_shape, dtype, spatial_meta=None, spacing_matrix=None):
        self._file_matrix = file_matrix
        self._vol_shape = tuple(vol_shape)
        self._dtype = np.dtype(dtype)
        self._spatial_meta = spatial_meta
        self._spacing_matrix = spacing_matrix
        n_patients = len(file_matrix)
        n_modalities = len(file_matrix[0]) if file_matrix else 0
        if n_modalities <= 1:
            self.shape = (*self._vol_shape, n_patients)
            self._stack_axes = (len(self.shape) - 1,)
        else:
            self.shape = (*self._vol_shape, n_patients, n_modalities)
            self._stack_axes = (len(self.shape) - 2, len(self.shape) - 1)
        self.ndim = len(self.shape)
        self._vol_cache: OrderedDict = OrderedDict()
        self._vol_cache_bytes = 0
        self._vol_cache_max_bytes = int(
            os.environ.get("ARRAYVIEW_NIFTI_CACHE_BYTES", 2 * 1024**3)
        )
        self._cache_lock = threading.Lock()
        self._load_locks = {}
        self._init_progressive_loading()
        self._init_region_cache()

    @property
    def dtype(self):
        return self._dtype

    @property
    def case_voxel_spacings(self):
        return self._spacing_matrix

    def _get_volume(self, p_idx, m_idx):
        cache_key = (p_idx, m_idx)
        with self._cache_lock:
            if cache_key in self._vol_cache:
                self._vol_cache.move_to_end(cache_key)
                return self._vol_cache[cache_key]
            load_lock = self._load_locks.setdefault(cache_key, threading.Lock())
        with load_lock:
            with self._cache_lock:
                if cache_key in self._vol_cache:
                    self._vol_cache.move_to_end(cache_key)
                    return self._vol_cache[cache_key]
            with self._progressive_lock:
                job = self._progressive_jobs.get(cache_key)
            if job is not None:
                try:
                    return job.volume()
                except Exception:
                    pass
            filepath = self._file_matrix[p_idx][m_idx]
            if filepath is None:
                return np.zeros(self._vol_shape, dtype=self._dtype)
            nib = _nib()
            img = nib.load(filepath)
            canon = nib.as_closest_canonical(img)
            # Keep uncompressed NIfTI proxy-backed so nibabel/OS paging can read
            # only the requested slice. Gzip files must be decompressed once and
            # are therefore materialized into the byte-bounded cache.
            vol = canon.dataobj if filepath.endswith(".nii") else _nifti_display_array(canon.dataobj)
            self._cache_volume(cache_key, vol)
            return vol

    def __getitem__(self, key):
        return self.read_slice(key)

    def read_slice(self, key, progress=None):
        """``self[key]``; *progress* follows any whole-region read it needs."""
        if not isinstance(key, tuple):
            key = (key,)
        has_special = any(k is None or k is Ellipsis for k in key)
        if not has_special and len(key) <= self.ndim:
            padded = list(key) + [slice(None)] * (self.ndim - len(key))
            stack_vals = [padded[i] for i in self._stack_axes]
            if all(isinstance(s, (int, np.integer)) for s in stack_vals):
                spatial_positions = [
                    i for i in range(self.ndim) if i not in self._stack_axes
                ]
                spatial_key = tuple(padded[i] for i in spatial_positions)
                n_p = len(self._file_matrix)
                n_m = len(self._file_matrix[0]) if self._file_matrix else 0
                p_idx = int(stack_vals[0])
                if p_idx < 0:
                    p_idx += n_p
                if len(self._stack_axes) == 1:
                    m_idx = 0
                else:
                    m_idx = int(stack_vals[1])
                    if m_idx < 0:
                        m_idx += n_m
                if (
                    len(self._vol_shape) == 3
                    and all(
                        isinstance(item, slice)
                        and item.start is None
                        and item.stop is None
                        and item.step is None
                        for item in spatial_key[:2]
                    )
                    and isinstance(spatial_key[2], (int, np.integer))
                ):
                    z_index = int(spatial_key[2])
                    if z_index < 0:
                        z_index += self._vol_shape[2]
                    if 0 <= z_index < self._vol_shape[2]:
                        plane = self._get_progressive_plane(p_idx, m_idx, z_index)
                        if plane is not None:
                            return plane
                vol = self._get_volume(p_idx, m_idx)
                region = self._scattered_region_slice(
                    p_idx, m_idx, vol, spatial_key, progress
                )
                if region is not None:
                    return region
                return vol[spatial_key]
        return np.asarray(self)[key]

    def __array__(self, dtype=None):
        result = np.empty(self.shape, dtype=self._dtype)
        for p, row in enumerate(self._file_matrix):
            for m, fpath in enumerate(row):
                vol = self._get_volume(p, m)
                if len(self._stack_axes) == 1:
                    result[..., p] = vol
                else:
                    result[..., p, m] = vol
        if dtype is not None:
            result = result.astype(dtype)
        return result


class _FileSeries:
    """Lazy 4D/5D view over a directory of same-shape array files.

    Like ``_NiftiSeries`` but works with any supported file format
    (.npy, .npz, .zarr, .pt/.pth, .h5/.hdf5, .tif/.tiff, .mat, .gipl).
    Uses ``load_data`` for each volume — no nibabel reorientation.
    """

    _av_lazy = True

    def __init__(self, file_matrix, vol_shape, dtype, spatial_meta=None, spacing_matrix=None):
        self._file_matrix = file_matrix
        self._vol_shape = tuple(vol_shape)
        self._dtype = np.dtype(dtype)
        self._spatial_meta = spatial_meta
        self._spacing_matrix = spacing_matrix
        n_patients = len(file_matrix)
        n_modalities = len(file_matrix[0]) if file_matrix else 0
        if n_modalities <= 1:
            self.shape = (*self._vol_shape, n_patients)
            self._stack_axes = (len(self.shape) - 1,)
        else:
            self.shape = (*self._vol_shape, n_patients, n_modalities)
            self._stack_axes = (len(self.shape) - 2, len(self.shape) - 1)
        self.ndim = len(self.shape)
        self._vol_cache: OrderedDict = OrderedDict()
        self._vol_cache_cap = int(
            os.environ.get("ARRAYVIEW_FILE_SERIES_VOL_CACHE", 3)
        )
        self._cache_lock = threading.Lock()

    @property
    def case_voxel_spacings(self):
        return self._spacing_matrix

    @property
    def dtype(self):
        return self._dtype

    def _get_volume(self, p_idx, m_idx):
        cache_key = (p_idx, m_idx)
        with self._cache_lock:
            if cache_key in self._vol_cache:
                self._vol_cache.move_to_end(cache_key)
                return self._vol_cache[cache_key]
        filepath = self._file_matrix[p_idx][m_idx]
        if filepath is None:
            return np.zeros(self._vol_shape, dtype=self._dtype)
        vol = load_data(filepath)
        with self._cache_lock:
            self._vol_cache[cache_key] = vol
            while len(self._vol_cache) > self._vol_cache_cap:
                self._vol_cache.popitem(last=False)
        return vol

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        has_special = any(k is None or k is Ellipsis for k in key)
        if not has_special and len(key) <= self.ndim:
            padded = list(key) + [slice(None)] * (self.ndim - len(key))
            stack_vals = [padded[i] for i in self._stack_axes]
            if all(isinstance(s, (int, np.integer)) for s in stack_vals):
                spatial_positions = [
                    i for i in range(self.ndim) if i not in self._stack_axes
                ]
                spatial_key = tuple(padded[i] for i in spatial_positions)
                n_p = len(self._file_matrix)
                n_m = len(self._file_matrix[0]) if self._file_matrix else 0
                p_idx = int(stack_vals[0])
                if p_idx < 0:
                    p_idx += n_p
                if len(self._stack_axes) == 1:
                    m_idx = 0
                else:
                    m_idx = int(stack_vals[1])
                    if m_idx < 0:
                        m_idx += n_m
                vol = self._get_volume(p_idx, m_idx)
                return vol[spatial_key]
        return np.asarray(self)[key]

    def __array__(self, dtype=None):
        result = np.empty(self.shape, dtype=self._dtype)
        for p, row in enumerate(self._file_matrix):
            for m, fpath in enumerate(row):
                vol = self._get_volume(p, m)
                if len(self._stack_axes) == 1:
                    result[..., p] = vol
                else:
                    result[..., p, m] = vol
        if dtype is not None:
            result = result.astype(dtype)
        return result


def forget_cached_volumes(series) -> None:
    """Drop the volumes a file series has read, so its files are read again."""
    lock = getattr(series, "_cache_lock", None)
    if lock is None:
        return
    jobs_lock = getattr(series, "_progressive_lock", None)
    if jobs_lock is not None:
        with jobs_lock:
            series._progressive_jobs.clear()
    with lock:
        series._vol_cache.clear()
        if hasattr(series, "_vol_cache_bytes"):
            series._vol_cache_bytes = 0
    region_lock = getattr(series, "_region_lock", None)
    if region_lock is not None:
        with region_lock:
            series._region_cache.clear()
            series._region_cache_bytes = 0
            series._region_generation += 1


class _ArrayStack:
    """In-memory arrays seen as one array, cases along a new last dim.

    What ``view(a, b, ...)`` shows, like several files on the command line.
    No copy: a slice reads straight from its array. ``replace(i, arr)`` swaps
    one case (``handle.update`` of that array's handle).

    Arrays of the same rank but different sizes form a ragged stack, read the
    way ``_RaggedFileSeries`` is: ``shape`` is the largest size per dim, and a
    slice comes back in its own array's size.
    """

    _av_lazy = True

    def __init__(self, arrays, case_names=None):
        arrays = list(arrays)
        if len(arrays) < 2:
            raise ValueError("a stack needs at least two arrays")
        shapes = [tuple(int(s) for s in a.shape) for a in arrays]
        if len({len(shape) for shape in shapes}) != 1:
            raise ValueError(
                "arrays shown side by side must have the same number of "
                f"dimensions, got shapes {shapes}"
            )
        self._arrays = arrays
        self._set_shapes(shapes)
        self._dtype = np.result_type(*[np.dtype(a.dtype) for a in arrays])
        self.ndim = len(self.shape)
        self._stack_axes = (self.ndim - 1,)
        self.case_names = [str(n) for n in case_names] if case_names else None

    def _set_shapes(self, shapes):
        self._shapes = shapes
        self._vol_shape = tuple(max(sizes) for sizes in zip(*shapes))
        self.shape = (*self._vol_shape, len(shapes))
        # Only a stack whose arrays differ in size takes the ragged path.
        self._av_ragged = len(set(shapes)) > 1

    @classmethod
    def from_stacked(cls, data, case_names=None):
        """Split an array already stacked along its last dim (no copy)."""
        return cls([data[..., i] for i in range(int(data.shape[-1]))], case_names)

    @property
    def dtype(self):
        return self._dtype

    @property
    def nbytes(self):
        return int(sum(np.prod(shape) for shape in self._shapes)) * self._dtype.itemsize

    @property
    def ragged_spatial_shapes(self):
        return [[shape] for shape in self._shapes]

    def _case(self, idx_list):
        n = len(self._arrays)
        case = int(idx_list[-1]) if len(idx_list) >= self.ndim else 0
        if case < 0:
            case += n
        return max(0, min(n - 1, case))

    def spatial_shape_for_indices(self, idx_list):
        return self._shapes[self._case(idx_list)]

    def clamp_indices(self, idx_list):
        out = list(idx_list)
        for dim, size in enumerate(self.spatial_shape_for_indices(out)):
            if dim < len(out):
                out[dim] = max(0, min(int(size) - 1, int(out[dim])))
        if len(out) >= self.ndim:
            out[self.ndim - 1] = self._case(out)
        return out

    def replace(self, i, arr):
        shape = tuple(int(s) for s in arr.shape)
        if shape != self._shapes[i]:
            raise ValueError(
                f"array {i + 1} must keep its shape {self._shapes[i]}, got {shape}"
            )
        self._arrays[i] = arr
        self._dtype = np.result_type(*[np.dtype(a.dtype) for a in self._arrays])

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        if not any(k is None or k is Ellipsis for k in key) and len(key) == self.ndim:
            case = key[-1]
            if isinstance(case, (int, np.integer)):
                case = self._case(key)
                spatial_key = key[:-1]
                if self._av_ragged:
                    shape = self._shapes[case]
                    spatial_key = tuple(
                        max(0, min(shape[d] - 1, int(k) + (shape[d] if int(k) < 0 else 0)))
                        if isinstance(k, (int, np.integer))
                        else k
                        for d, k in enumerate(spatial_key)
                    )
                return np.asarray(self._arrays[case][spatial_key], dtype=self._dtype)
        if self._av_ragged:
            raise TypeError("Arrays of different sizes are read one array at a time.")
        return np.asarray(self)[key]

    def __array__(self, dtype=None, copy=None):
        if self._av_ragged:
            raise TypeError("Arrays of different sizes cannot be joined into one array.")
        result = np.empty(self.shape, dtype=self._dtype)
        for i, a in enumerate(self._arrays):
            result[..., i] = np.asarray(a)
        if dtype is not None:
            result = result.astype(dtype)
        return result


def save_array_stack(stack, filepath):
    """Write a stack where another process can ``load_array_stack`` it.

    Same-size arrays go into one ``.npy`` along the last dim; arrays of
    different sizes into an ``.npz``, one entry each. Returns the path written.
    """
    if getattr(stack, "_av_ragged", False):
        filepath = filepath + ".npz"
        np.savez(filepath, **{f"a{i}": np.asarray(a) for i, a in enumerate(stack._arrays)})
    else:
        filepath = filepath + ".npy"
        np.save(filepath, np.asarray(stack))
    return filepath


def load_array_stack(filepath, case_names):
    """Read what ``save_array_stack`` wrote back into an ``_ArrayStack``."""
    if filepath.endswith(".npz"):
        with np.load(filepath) as bundle:
            arrays = [bundle[f"a{i}"] for i in range(len(bundle.files))]
        return _ArrayStack(arrays, case_names)
    return _ArrayStack.from_stacked(np.load(filepath), case_names)


class _RaggedFileSeries(_ProgressiveNiftiSeriesMixin, _ScatteredRegionMixin):
    """Lazy collection view over same-rank, same-dtype files with varying shapes.

    The public ``shape`` is a max-spatial-shape facade so existing viewer
    metadata and indexing code can keep a stable ndim.  Rendering code should
    use ``spatial_shape_for_indices`` / ``clamp_indices`` before slicing.
    """

    _av_lazy = True
    _av_ragged = True

    def __init__(
        self, file_matrix, spatial_shapes, dtype, spatial_meta=None, all_nifti=False,
        spacing_matrix=None,
    ):
        self._file_matrix = file_matrix
        self._spatial_shapes = [
            [tuple(int(s) for s in shape) for shape in row]
            for row in spatial_shapes
        ]
        self._dtype = np.dtype(dtype)
        self._spatial_meta = spatial_meta
        self._spacing_matrix = spacing_matrix
        self._all_nifti = bool(all_nifti)
        self._spatial_ndim = len(self._spatial_shapes[0][0])
        self._vol_shape = tuple(
            max(row[m][d] for row in self._spatial_shapes for m in range(len(row)))
            for d in range(self._spatial_ndim)
        )
        n_patients = len(file_matrix)
        n_modalities = len(file_matrix[0]) if file_matrix else 0
        if n_modalities <= 1:
            self.shape = (*self._vol_shape, n_patients)
            self._stack_axes = (len(self.shape) - 1,)
        else:
            self.shape = (*self._vol_shape, n_patients, n_modalities)
            self._stack_axes = (len(self.shape) - 2, len(self.shape) - 1)
        self.ndim = len(self.shape)
        self.nbytes = int(
            sum(np.prod(shape) for row in self._spatial_shapes for shape in row)
            * self._dtype.itemsize
        )
        self._vol_cache: OrderedDict = OrderedDict()
        self._vol_cache_bytes = 0
        self._vol_cache_max_bytes = int(
            os.environ.get("ARRAYVIEW_NIFTI_CACHE_BYTES", 2 * 1024**3)
        )
        self._cache_lock = threading.Lock()
        self._load_locks = {}
        self._init_progressive_loading()
        self._init_region_cache()

    @property
    def dtype(self):
        return self._dtype

    @property
    def ragged_spatial_shapes(self):
        return self._spatial_shapes

    @property
    def case_voxel_spacings(self):
        return self._spacing_matrix

    def _normalize_collection_indices(self, idx_list):
        n_p = len(self._file_matrix)
        n_m = len(self._file_matrix[0]) if self._file_matrix else 0
        p_idx = int(idx_list[self._stack_axes[0]]) if len(idx_list) > self._stack_axes[0] else 0
        if p_idx < 0:
            p_idx += n_p
        p_idx = max(0, min(n_p - 1, p_idx))
        if len(self._stack_axes) == 1:
            m_idx = 0
        else:
            m_idx = int(idx_list[self._stack_axes[1]]) if len(idx_list) > self._stack_axes[1] else 0
            if m_idx < 0:
                m_idx += n_m
            m_idx = max(0, min(n_m - 1, m_idx))
        return p_idx, m_idx

    def spatial_shape_for_indices(self, idx_list):
        p_idx, m_idx = self._normalize_collection_indices(idx_list)
        return self._spatial_shapes[p_idx][m_idx]

    def clamp_indices(self, idx_list):
        out = list(idx_list)
        spatial_shape = self.spatial_shape_for_indices(out)
        for dim, size in enumerate(spatial_shape):
            if dim < len(out):
                out[dim] = max(0, min(int(size) - 1, int(out[dim])))
        for axis in self._stack_axes:
            if axis < len(out):
                out[axis] = self._normalize_collection_indices(out)[0 if axis == self._stack_axes[0] else 1]
        return out

    def _get_volume(self, p_idx, m_idx):
        cache_key = (p_idx, m_idx)
        with self._cache_lock:
            if cache_key in self._vol_cache:
                self._vol_cache.move_to_end(cache_key)
                return self._vol_cache[cache_key]
            load_lock = self._load_locks.setdefault(cache_key, threading.Lock())
        with load_lock:
            with self._cache_lock:
                if cache_key in self._vol_cache:
                    self._vol_cache.move_to_end(cache_key)
                    return self._vol_cache[cache_key]
            with self._progressive_lock:
                job = self._progressive_jobs.get(cache_key)
            if job is not None:
                try:
                    return job.volume()
                except Exception:
                    pass
            filepath = self._file_matrix[p_idx][m_idx]
            if filepath is None:
                return np.zeros(self._spatial_shapes[p_idx][m_idx], dtype=self._dtype)
            if self._all_nifti:
                nib = _nib()
                img = nib.load(filepath)
                proxy = nib.as_closest_canonical(img).dataobj
                vol = proxy if filepath.endswith(".nii") else _nifti_display_array(proxy)
            else:
                vol = load_data(filepath)
            self._cache_volume(cache_key, vol)
            return vol

    def __getitem__(self, key):
        return self.read_slice(key)

    def read_slice(self, key, progress=None):
        """``self[key]``; *progress* follows any whole-region read it needs."""
        if not isinstance(key, tuple):
            key = (key,)
        has_special = any(k is None or k is Ellipsis for k in key)
        if not has_special and len(key) <= self.ndim:
            padded = list(key) + [slice(None)] * (self.ndim - len(key))
            stack_vals = [padded[i] for i in self._stack_axes]
            if all(isinstance(s, (int, np.integer)) for s in stack_vals):
                p_idx, m_idx = self._normalize_collection_indices(padded)
                spatial_shape = self._spatial_shapes[p_idx][m_idx]
                spatial_positions = [
                    i for i in range(self.ndim) if i not in self._stack_axes
                ]
                spatial_key = []
                for src_i, dim in enumerate(spatial_positions):
                    val = padded[dim]
                    if isinstance(val, (int, np.integer)):
                        idx = int(val)
                        if idx < 0:
                            idx += spatial_shape[src_i]
                        idx = max(0, min(spatial_shape[src_i] - 1, idx))
                        spatial_key.append(idx)
                    else:
                        spatial_key.append(val)
                if (
                    self._all_nifti
                    and len(spatial_shape) == 3
                    and all(
                        isinstance(item, slice)
                        and item.start is None
                        and item.stop is None
                        and item.step is None
                        for item in spatial_key[:2]
                    )
                    and isinstance(spatial_key[2], (int, np.integer))
                ):
                    z_index = int(spatial_key[2])
                    if 0 <= z_index < spatial_shape[2]:
                        plane = self._get_progressive_plane(p_idx, m_idx, z_index)
                        if plane is not None:
                            return plane
                vol = self._get_volume(p_idx, m_idx)
                if self._all_nifti:
                    region = self._scattered_region_slice(
                        p_idx, m_idx, vol, tuple(spatial_key), progress
                    )
                    if region is not None:
                        return region
                return vol[tuple(spatial_key)]
        raise TypeError("Ragged collections require concrete collection indices.")

    def __array__(self, dtype=None):
        raise TypeError("Ragged collections cannot be materialized as one ndarray.")


def _is_nifti_path(filepath):
    """True if *filepath* ends with .nii or .nii.gz."""
    return filepath.endswith(".nii") or filepath.endswith(".nii.gz")


def _is_gipl_path(filepath):
    """True if *filepath* ends with .gipl or .gipl.gz."""
    return filepath.lower().endswith((".gipl", ".gipl.gz"))


def _get_ext(filepath):
    """Return the extension of *filepath*, normalising .nii.gz and .zarr.zip."""
    lower = filepath.lower()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    if lower.endswith(".zarr.zip"):
        return ".zarr.zip"
    if lower.endswith(".gipl.gz"):
        return ".gipl.gz"
    return os.path.splitext(lower)[1]


def _is_supported_collection_path(filepath):
    return _get_ext(filepath) in _SUPPORTED_EXTS and os.path.exists(filepath)


def _strip_array_ext(filepath):
    base = os.path.basename(filepath)
    lower = base.lower()
    for suffix in (".nii.gz", ".zarr.zip", ".gipl.gz"):
        if lower.endswith(suffix):
            return base[: -len(suffix)]
    return os.path.splitext(base)[0]


def _default_collection_case_key(filepath):
    stem = _strip_array_ext(filepath)
    return re.sub(r"_[0-9]{4}$", "", stem)


def _collection_case_key(filepath, case_regex=None):
    if not case_regex:
        return _default_collection_case_key(filepath)
    match = re.search(case_regex, filepath)
    if match is None:
        raise ValueError(
            f"{filepath!r} does not match --case-regex {case_regex!r}."
        )
    groups = match.groupdict()
    if "case" not in groups:
        raise ValueError("--case-regex must define a named (?P<case>...) group.")
    return groups["case"]


# One --match launch expands several patterns over the same case folders
# (flair/t1/t1ce/t2/seg). glob.glob lists every folder again per pattern and the
# caller then stat()ed every hit; on SMB each is a round trip. 2026-12-04, 484
# BraTS cases x 5 patterns: ~8 s of a 20 s scan. Listings are shared for a short
# window, long enough for one launch, short enough not to hide new files.
_DIR_LISTING_TTL_S = 60.0
_DIR_LISTING_CACHE = {}
_DIR_LISTING_LOCK = threading.Lock()


def _list_dir_cached(dirpath):
    """[(name, is_dir, exists)] for *dirpath*, from one scandir per TTL window."""
    now = time.monotonic()
    with _DIR_LISTING_LOCK:
        hit = _DIR_LISTING_CACHE.get(dirpath)
        if hit is not None and now - hit[0] < _DIR_LISTING_TTL_S:
            return hit[1]
    entries = []
    try:
        with os.scandir(dirpath) as it:
            for entry in it:
                try:
                    is_dir = entry.is_dir()
                    exists = is_dir or entry.is_file()
                except OSError:
                    is_dir = exists = False
                entries.append((entry.name, is_dir, exists))
    except OSError:
        entries = []
    with _DIR_LISTING_LOCK:
        _DIR_LISTING_CACHE[dirpath] = (now, entries)
    return entries


def _glob_existing(pattern):
    """glob.glob for collection patterns, sharing folder listings; only existing hits.

    Matches glob's rules for the cases --match uses: shell wildcards per path
    component, hidden names only when the component starts with '.'. Patterns
    with '**' go through glob.glob unchanged.
    """
    if "**" in pattern or not glob.has_magic(pattern):
        return [p for p in glob.glob(pattern, recursive=True) if os.path.exists(p)]
    parts = pattern.split(os.sep)
    first = next(i for i, part in enumerate(parts) if glob.has_magic(part))
    base = os.sep.join(parts[:first])
    if not base and pattern.startswith(os.sep):
        base = os.sep
    current = [(base, True)]
    rest = parts[first:]
    for idx, comp in enumerate(rest):
        last = idx == len(rest) - 1
        found = []
        if glob.has_magic(comp):
            show_hidden = comp.startswith(".")
            dirs = [dirpath or os.curdir for dirpath, _ in current]
            if len(dirs) >= 8:
                # One listing is one SMB round trip; 484 in a row took ~1.3 s.
                with ThreadPoolExecutor(max_workers=_collection_scan_workers()) as pool:
                    listings = list(pool.map(_list_dir_cached, dirs))
            else:
                listings = [_list_dir_cached(d) for d in dirs]
            for (dirpath, _), listing in zip(current, listings):
                for name, is_dir, exists in listing:
                    if name.startswith(".") and not show_hidden:
                        continue
                    if not exists or (not last and not is_dir):
                        continue
                    if fnmatch.fnmatchcase(name, comp):
                        found.append((os.path.join(dirpath, name), True))
        elif comp:
            for dirpath, _ in current:
                found.append((os.path.join(dirpath, comp), False))
        else:
            found = current
        current = found
    return [
        path for path, seen in current if seen or os.path.exists(path)
    ]


def _collection_pattern_paths(pattern):
    paths = sorted(
        os.path.abspath(p)
        for p in _glob_existing(pattern)
        if _get_ext(p) in _SUPPORTED_EXTS
    )
    if not paths:
        raise ValueError(f"No supported array files match pattern {pattern!r}.")
    return paths


def _explicit_case_files(patterns, keep_order=False):
    """Plain file paths given as several patterns, or None.

    An unquoted ``--match dir/*/maps.nii`` reaches us already expanded by the
    shell: one literal path per case. Read as separate image patterns, that
    became one case with a channel per file — every patient on the channel
    axis, where patient navigation and prefetch never see them.
    """
    if len(patterns) < 2:
        return None
    if any(_GLOB_MAGIC.search(str(p)) or not os.path.isfile(p) for p in patterns):
        return None
    paths = [os.path.abspath(p) for p in patterns if _is_supported_collection_path(p)]
    if len(paths) != len(patterns) or len(set(paths)) != len(paths):
        return None
    return paths if keep_order else sorted(paths)


def _distinguishing_path_parts(paths):
    """Short unique names for paths that may share a file name.

    Works back from the file name: the file name (no extension) when those
    differ, else the nearest folder that differs, adding further differing
    folders until every name is unique (p1/pre, p2/pre, p2/post). Parts that
    every path shares are left out. Same rule as the viewer's compare titles.
    """
    split = [os.path.normpath(os.path.abspath(p)).split(os.sep) for p in paths]
    split = [[*parts[:-1], _strip_array_ext(p)] for parts, p in zip(split, paths)]
    depth = max(len(parts) for parts in split)
    rev = [parts[::-1] + [""] * (depth - len(parts)) for parts in split]
    keep = []
    for i in range(depth):
        if len({r[i] for r in rev}) < 2:
            continue
        keep.append(i)
        names = ["/".join(r[j] for j in reversed(keep) if r[j]) for r in rev]
        if all(names) and len(set(names)) == len(names):
            return names
    return [_default_collection_case_key(p) for p in paths]


_GLOB_MAGIC = re.compile(r"[*?[]")


def _collection_pattern_map(pattern, case_regex):
    paths = _collection_pattern_paths(pattern)
    by_case = {}
    for path in paths:
        case = _collection_case_key(path, case_regex=case_regex)
        if case in by_case:
            raise ValueError(
                f"Pattern {pattern!r} matched multiple files for case {case!r}: "
                f"{os.path.basename(by_case[case])!r} and {os.path.basename(path)!r}."
            )
        by_case[case] = path
    return by_case


def _collection_ancestor_case_key(filepath, depth):
    parent = os.path.abspath(filepath)
    for _ in range(depth):
        parent = os.path.dirname(parent)
    return os.path.basename(parent)


def _collection_paths_map(paths, pattern, *, ancestor_depth):
    by_case = {}
    for path in paths:
        case = _collection_ancestor_case_key(path, ancestor_depth)
        if not case or case in by_case:
            return None
        by_case[case] = path
    return by_case


def _infer_collection_layout_maps(path_lists, patterns):
    """Infer a shared per-case directory depth for collection patterns."""
    if not path_lists or len(path_lists[0]) < 2:
        return None, None
    for depth in (1, 2, 3):
        maps = [
            _collection_paths_map(paths, pattern, ancestor_depth=depth)
            for paths, pattern in zip(path_lists, patterns)
        ]
        if any(by_case is None for by_case in maps):
            continue
        case_ids = set(maps[0])
        if case_ids and all(set(by_case) == case_ids for by_case in maps[1:]):
            return maps, depth
    return None, None


def _series_from_file_matrix(
    file_matrix, *, load="lazy", stack="auto", scan_progress=None, scan_label=None
):
    if load not in {"lazy", "eager"}:
        raise ValueError("load must be 'lazy' or 'eager'.")
    if stack not in {"auto", "dense", "ragged"}:
        raise ValueError("stack must be 'auto', 'dense', or 'ragged'.")
    if not file_matrix or not file_matrix[0]:
        raise ValueError("Cannot build an empty file series.")

    all_paths = [path for row in file_matrix for path in row if path is not None]
    if not all_paths:
        raise ValueError("Cannot build a file series without any files.")
    all_nifti = all(_is_nifti_path(path) for path in all_paths)
    ref_shape = None
    ref_dtype = None
    spatial_meta = None

    if all_nifti:
        spatial_shapes = []
        voxel_sizes_list = []
        for fpath, img, item_meta in _iter_nifti_headers(
            all_paths, scan_progress=scan_progress, scan_label=scan_label
        ):
            shape = tuple(item_meta["canonical_shape"])
            dtype = img.get_data_dtype()
            spatial_shapes.append(shape)
            voxel_sizes_list.append(tuple(item_meta["voxel_sizes"]))
            if ref_shape is None:
                ref_shape = shape
                ref_dtype = dtype
                spatial_meta = item_meta
            elif len(shape) != len(ref_shape):
                raise ValueError(
                    f"Rank mismatch: {os.path.basename(fpath)!r} has shape "
                    f"{shape}, expected rank {len(ref_shape)}."
                )
            elif dtype != ref_dtype:
                raise ValueError(
                    f"Dtype mismatch: {os.path.basename(fpath)!r} has dtype "
                    f"{dtype}, expected {ref_dtype}."
                )
        shape_matrix = []
        spacing_matrix = []
        pos = 0
        for row in file_matrix:
            row_shapes = []
            row_spacings = []
            for path in row:
                if path is None:
                    row_shapes.append(ref_shape)
                    row_spacings.append(voxel_sizes_list[0] if voxel_sizes_list else (1.0, 1.0, 1.0))
                else:
                    row_shapes.append(spatial_shapes[pos])
                    row_spacings.append(voxel_sizes_list[pos])
                    pos += 1
            shape_matrix.append(row_shapes)
            spacing_matrix.append(row_spacings)
        shapes_differ = any(shape != ref_shape for shape in spatial_shapes)
        if stack == "dense" and shapes_differ:
            raise ValueError("Dense stacking requires every file to have the same shape.")
        if stack == "ragged" or shapes_differ:
            series = _RaggedFileSeries(
                    file_matrix,
                    shape_matrix,
                    ref_dtype,
                    spatial_meta=spatial_meta,
                    all_nifti=True,
                    spacing_matrix=spacing_matrix,
            )
        else:
            series = _NiftiSeries(
                file_matrix, ref_shape, ref_dtype, spatial_meta,
                spacing_matrix=spacing_matrix,
            )
        if load == "eager":
            for p, row in enumerate(file_matrix):
                for m, path in enumerate(row):
                    if path is not None:
                        series._get_volume(p, m)
        return series, spatial_meta

    spatial_shapes = []
    # GIPL headers carry a voxel size; use it when every file has one.
    gipl_metas = [] if all(_is_gipl_path(path) for path in all_paths) else None
    for fpath in all_paths:
        arr = load_data(fpath)
        shape = arr.shape
        dtype = arr.dtype
        spatial_shapes.append(shape)
        if gipl_metas is not None:
            gipl_metas.append(_gipl_spatial_meta(fpath, arr))
        if ref_shape is None:
            ref_shape = shape
            ref_dtype = dtype
        elif len(shape) != len(ref_shape):
            raise ValueError(
                f"Rank mismatch: {os.path.basename(fpath)!r} has shape "
                f"{shape}, expected rank {len(ref_shape)}."
            )
        elif dtype != ref_dtype:
            raise ValueError(
                f"Dtype mismatch: {os.path.basename(fpath)!r} has dtype "
                f"{dtype}, expected {ref_dtype}."
            )
        if scan_progress is not None:
            scan_progress(scan_label, fpath)
    spacing_matrix = None
    if gipl_metas and all(meta is not None for meta in gipl_metas):
        spatial_meta = gipl_metas[0]
        spacing_matrix = []
    shape_matrix = []
    pos = 0
    for row in file_matrix:
        row_shapes = []
        row_spacings = []
        for path in row:
            if path is None:
                row_shapes.append(ref_shape)
                if spacing_matrix is not None:
                    row_spacings.append(gipl_metas[0]["voxel_sizes"])
            else:
                row_shapes.append(spatial_shapes[pos])
                if spacing_matrix is not None:
                    row_spacings.append(gipl_metas[pos]["voxel_sizes"])
                pos += 1
        shape_matrix.append(row_shapes)
        if spacing_matrix is not None:
            spacing_matrix.append(row_spacings)
    shapes_differ = any(shape != ref_shape for shape in spatial_shapes)
    if stack == "dense" and shapes_differ:
        raise ValueError("Dense stacking requires every file to have the same shape.")
    if stack == "ragged" or shapes_differ:
        series = _RaggedFileSeries(
            file_matrix, shape_matrix, ref_dtype,
            spatial_meta=spatial_meta, spacing_matrix=spacing_matrix,
        )
    else:
        series = _FileSeries(
            file_matrix, ref_shape, ref_dtype,
            spatial_meta=spatial_meta, spacing_matrix=spacing_matrix,
        )
    if load == "eager":
        for p, row in enumerate(file_matrix):
            for m, path in enumerate(row):
                if path is not None:
                    series._get_volume(p, m)
    return series, spatial_meta


def _collection_scan_workers():
    raw = os.environ.get("ARRAYVIEW_COLLECTION_SCAN_WORKERS")
    if raw is not None:
        try:
            return max(1, int(raw))
        except ValueError:
            return 1
    cpu = os.cpu_count() or 4
    return max(1, min(8, cpu))


def _iter_nifti_headers(paths, *, scan_progress=None, scan_label=None):
    # Only shape, affine and dtype are read from each image below.
    read_header = functools.partial(_nifti_header_with_meta, header_only=True)
    workers = _collection_scan_workers()
    if workers <= 1 or len(paths) < 8:
        for path in paths:
            img, item_meta = read_header(path)
            if scan_progress is not None:
                scan_progress(scan_label, path)
            yield path, img, item_meta
        return

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for path, result in zip(paths, executor.map(read_header, paths)):
            img, item_meta = result
            if scan_progress is not None:
                scan_progress(scan_label, path)
            yield path, img, item_meta


def load_dir_collection(
    base_patterns,
    overlays=None,
    case_regex=None,
    *,
    load="lazy",
    stack="auto",
    scan_progress=None,
    exclude_cases=None,
    keep_order=False,
):
    """Load recursive collection patterns as aligned lazy image/overlay stacks.

    *base_patterns* are image channel/modality patterns.  *overlays* is an
    ordered list of ``(name, pattern)`` pairs. A third true value marks a
    sparse overlay whose missing cases should render as empty masks. By
    default, each pattern's sorted matches are paired by position. With
    *case_regex*, files are paired by the regex's named ``case`` group instead.
    *exclude_cases* removes known case ids before any image or overlay data is
    opened. It is used by the interactive CLI after the user accepts a partial
    overlay match. *keep_order* stacks an explicit file list in the order
    given instead of sorted.
    """
    if not base_patterns:
        raise ValueError("--match requires at least one positional image pattern.")
    _seed_recent_scan()
    try:
        result = _load_dir_collection_scanned(
            base_patterns,
            overlays,
            case_regex,
            load=load,
            stack=stack,
            scan_progress=scan_progress,
            exclude_cases=exclude_cases,
            keep_order=keep_order,
        )
    except BaseException:
        _HEADERS_READ.clear()
        _PRESCANNED_HEADERS.clear()
        raise
    _save_recent_scan()
    return result


def _load_dir_collection_scanned(
    base_patterns,
    overlays,
    case_regex,
    *,
    load,
    stack,
    scan_progress,
    exclude_cases,
    keep_order,
):
    overlays = overlays or []

    inferred_case_depth = None
    explicit_cases = None
    if case_regex:
        base_maps = [
            _collection_pattern_map(pattern, case_regex=case_regex)
            for pattern in base_patterns
        ]
        case_ids = sorted(base_maps[0].keys())
        missing = []
        for idx, by_case in enumerate(base_maps[1:], start=2):
            for case in case_ids:
                if case not in by_case:
                    missing.append(f"image pattern {idx} missing case {case!r}")
        if missing:
            raise ValueError("; ".join(missing))
        base_matrix = [[by_case[case] for by_case in base_maps] for case in case_ids]
    else:
        explicit_cases = _explicit_case_files(base_patterns, keep_order=keep_order)
        base_lists = (
            [explicit_cases]
            if explicit_cases is not None
            else [_collection_pattern_paths(pattern) for pattern in base_patterns]
        )
        inferred_maps, inferred_case_depth = (
            (None, None)
            if explicit_cases is not None
            else _infer_collection_layout_maps(base_lists, base_patterns)
        )
        if explicit_cases is not None:
            case_ids = _distinguishing_path_parts(explicit_cases)
            base_matrix = [[path] for path in explicit_cases]
        elif inferred_maps is not None:
            case_ids = sorted(inferred_maps[0])
            base_matrix = [
                [by_case[case] for by_case in inferred_maps] for case in case_ids
            ]
        else:
            n_cases = len(base_lists[0])
            for idx, paths in enumerate(base_lists[1:], start=2):
                if len(paths) != n_cases:
                    raise ValueError(
                        f"Image pattern {idx} matched {len(paths)} file(s), "
                        f"expected {n_cases} to match image pattern 1."
                    )
            case_ids = [
                _default_collection_case_key(path)
                for path in base_lists[0]
            ]
            if len(set(case_ids)) != len(case_ids):
                case_ids = [
                    os.path.basename(os.path.dirname(path))
                    or _default_collection_case_key(path)
                    for path in base_lists[0]
                ]
            base_matrix = [list(row) for row in zip(*base_lists)]

    excluded = {str(case) for case in (exclude_cases or ())}
    if excluded:
        kept = [
            (case, row)
            for case, row in zip(case_ids, base_matrix)
            if case not in excluded
        ]
        if not kept:
            raise ValueError("No image cases remain after excluding missing overlays.")
        case_ids = [case for case, _row in kept]
        base_matrix = [row for _case, row in kept]

    data, spatial_meta = _series_from_file_matrix(
        base_matrix,
        load=load,
        stack=stack,
        scan_progress=scan_progress,
        scan_label="images",
    )
    # Lets the viewer label each case by its id (e.g. the patient folder)
    # instead of its position in the stack.
    data.case_names = [str(case) for case in case_ids]
    spatial_shape = data._vol_shape

    overlay_items = []
    overlay_reports = []
    for overlay_spec in overlays:
        name, pattern = overlay_spec[:2]
        allow_missing = len(overlay_spec) > 2 and bool(overlay_spec[2])
        report_pattern = overlay_spec[3] if len(overlay_spec) > 3 else pattern
        if isinstance(pattern, dict):
            by_case = pattern
            missing_cases = [case for case in case_ids if case not in by_case]
            if missing_cases and not allow_missing:
                raise MissingOverlayCasesError(
                    name, missing_cases, total_cases=len(case_ids)
                )
            matrix = [[by_case.get(case)] for case in case_ids]
            extras = sorted(set(by_case.keys()) - set(case_ids))
        elif case_regex:
            by_case = _collection_pattern_map(pattern, case_regex=case_regex)
            missing_cases = [case for case in case_ids if case not in by_case]
            if missing_cases and not allow_missing:
                raise MissingOverlayCasesError(
                    name, missing_cases, total_cases=len(case_ids)
                )
            matrix = [[by_case.get(case)] for case in case_ids]
            extras = sorted(set(by_case.keys()) - set(case_ids))
        elif inferred_case_depth is not None:
            paths = _collection_pattern_paths(pattern)
            by_case = _collection_paths_map(
                paths, pattern, ancestor_depth=inferred_case_depth
            )
            if by_case is None:
                raise ValueError(
                    f"Overlay {name!r} has multiple files for an inferred case. "
                    "Use --case-regex to describe this layout explicitly."
                )
            missing_cases = [case for case in case_ids if case not in by_case]
            if missing_cases and not allow_missing:
                raise MissingOverlayCasesError(
                    name, missing_cases, total_cases=len(case_ids)
                )
            matrix = [[by_case.get(case)] for case in case_ids]
            extras = sorted(set(by_case) - set(case_ids))
        else:
            paths = _collection_pattern_paths(pattern)
            if len(paths) != len(case_ids) and not allow_missing:
                raise ValueError(
                    f"Overlay {name!r} matched {len(paths)} file(s), "
                    f"expected {len(case_ids)} to match image pattern 1."
                )
            if allow_missing:
                raise ValueError(
                    "Could not infer case directories for sparse overlays. "
                    "Use a per-case directory layout or pass --case-regex."
                )
            matrix = [[path] for path in paths]
            extras = []
        ov_data, _ov_meta = _series_from_file_matrix(
            matrix,
            load=load,
            stack=stack,
            scan_progress=scan_progress,
            scan_label=name,
        )
        if not getattr(data, "_av_ragged", False) and ov_data._vol_shape != spatial_shape:
            raise ValueError(
                f"Overlay {name!r} has spatial shape {ov_data._vol_shape}, "
                f"expected {spatial_shape}."
            )
        overlay_items.append({"name": name, "data": ov_data, "pattern": report_pattern})
        overlay_reports.append(
            {
                "name": name,
                "pattern": report_pattern,
                "ignored_cases": extras,
                "missing_cases": (
                    missing_cases
                    if case_regex or inferred_case_depth is not None
                    else []
                ),
            }
        )

    summary = {
        "cases": case_ids,
        "base_patterns": (
            [f"{len(explicit_cases)} files, one per case"]
            if not case_regex and explicit_cases is not None
            else list(base_patterns)
        ),
        "overlays": overlay_reports,
        "shape": tuple(int(s) for s in data.shape),
        "spatial_shape": tuple(int(s) for s in spatial_shape),
    }
    return data, spatial_meta, overlay_items, summary


def _dicom_series_collection(path, *, load="lazy", stack="auto"):
    """Stack a directory holding several DICOM series, one case per series.

    Right-clicking a study folder in the VS Code Explorer hands over the parent
    of a set of per-case DICOM folders. There is no single series to show, and
    ``--series`` is unreachable from that gesture, so the load failed with
    "Multiple DICOM series found ... Select one with --series INDEX". Build the
    collection instead: one stack element per series, which is what "open this
    folder" means for that layout.

    Grouping by series rather than by subfolder is what the DICOM headers
    actually say. It gives the same answer for the usual one-series-per-folder
    layout and a better one when a folder holds two series or a series is split
    across folders.

    Returns ``None`` when the directory holds a single series: the ordinary
    one-series load handles that and keeps its spatial metadata, which a
    stacked collection cannot carry.
    """
    from ._dicom import discover_dicom_series

    series = discover_dicom_series(path)
    if len(series) < 2:
        return None
    # One member per series is enough to name it: loading any slice of a DICOM
    # series loads the whole series it belongs to.
    return _series_from_file_matrix(
        [[item["headers"][0].path] for item in series], load=load, stack=stack
    )


def _load_file_series(path, *, load="lazy", stack="auto"):
    """Build a lazy series from a directory of supported array files.

    Walks *path* recursively and groups files of any supported format by
    immediate parent folder (= patient).

    One file per patient folder → 4D ``(*vol, P)``.  When a folder holds
    several arrays side by side there is no per-folder case to key on, so every
    file becomes its own case — the same collection ``--match`` builds for that
    directory.

    If every file is NIfTI (.nii/.nii.gz), delegates to
    ``_load_nifti_series`` for canonical reorientation.  Otherwise builds
    a ``_FileSeries`` using ``load_data`` per volume.

    Returns ``(series, spatial_meta)``.
    """
    # ── collect files by parent directory ──────────────────────────
    from ._dicom import is_dicom_source

    patients: dict[str, list[str]] = {}
    all_nifti = True

    for root, dirs, files in os.walk(path):
        supported = sorted(
            os.path.join(root, f)
            for f in files
            if _get_ext(f) in _SUPPORTED_EXTS
            # ".dcm" is necessary but not sufficient — every other .dcm
            # consumer (load_data, load_data_with_meta, _peek_file_shape's
            # directory branch) validates via is_dicom_source before
            # treating a file as real DICOM. Do the same here, otherwise a
            # stray file that merely has a .dcm extension gets counted as a
            # patient's series member and blows up load_data() downstream
            # instead of being silently ignored like any other unsupported file.
            if _get_ext(f) != ".dcm" or is_dicom_source(os.path.join(root, f))
        )
        if supported:
            patients[root] = supported
            if all_nifti:
                all_nifti = all(_is_nifti_path(p) for p in supported)
            # A directory with supported files is the series unit.  Do not
            # treat nested sub-folders as additional patients.
            dirs[:] = []

    if not patients:
        raise ValueError(
            f"No supported array files found under {path!r}. "
            f"Supported: {', '.join(sorted(_SUPPORTED_EXTS))}"
        )

    # A folder holding several arrays side by side is a flat collection: one
    # case per file. This used to raise and tell the user to retype the command
    # with --match, which made "open this folder" unreachable from any caller
    # that can only hand over a path (VS Code Explorer, drag-and-drop, the
    # /load route). Route it through the same builder --match uses so both
    # spellings produce the same session instead of one of them failing.
    if any(len(files) != 1 for files in patients.values()):
        flat = sorted(fpath for files in patients.values() for fpath in files)
        series, meta = _series_from_file_matrix(
            [[fpath] for fpath in flat], load=load, stack=stack
        )
        series.case_names = _distinguishing_path_parts(flat)
        return series, meta

    # NIfTI-only → preserve canonical reorientation + lazy dataobj slicing
    # Label each case like --match does, so the viewer shows names, not 1..N.
    first_files = [patients[pdir][0] for pdir in sorted(patients)]
    if all_nifti:
        series, meta = _load_nifti_series(path, load=load, stack=stack)
    else:
        # ── build file matrix ──────────────────────────────────────────
        series, meta = _series_from_file_matrix(
            [[f] for f in first_files], load=load, stack=stack
        )
    series.case_names = _distinguishing_path_parts(first_files)
    return series, meta


def _load_nifti_series(path, *, load="lazy", stack="auto"):
    """Build a lazy ``_NiftiSeries`` from a directory of NIfTI files.

    Walks *path* recursively, groups ``.nii``/``.nii.gz`` by immediate parent
    folder (= patient).  Requires exactly one NIfTI per patient → 4D
    ``(*vol, P)``.

    Returns ``(series, spatial_meta)``.
    """
    nib = _nib()

    patients: dict[str, list[str]] = {}
    for root, dirs, files in os.walk(path):
        nii_files = sorted(
            os.path.join(root, f)
            for f in files
            if f.endswith(".nii") or f.endswith(".nii.gz")
        )
        if nii_files:
            patients[root] = nii_files
            # A directory with NIfTI files is the series unit.  Do not treat
            # nested mask/derived-output folders as additional patients.
            dirs[:] = []

    if not patients:
        raise ValueError(
            f"No NIfTI files (.nii/.nii.gz) found under {path!r}. "
            "If the folder contains DICOM (.dcm) files, convert them to NIfTI "
            "first (e.g. `dcm2niix -o <out> <dicom_dir>`)."
        )

    patient_dirs = sorted(patients.keys())
    file_matrix: list[list[str]] = []

    for pdir in patient_dirs:
        nii_files = patients[pdir]
        if len(nii_files) == 1:
            file_matrix.append([nii_files[0]])
        else:
            raise ValueError(
                f"Patient folder {pdir!r} contains {len(nii_files)} NIfTI "
                f"files: {[os.path.basename(f) for f in nii_files]}. "
                "Use --match with explicit file patterns for multi-file folders."
            )

    return _series_from_file_matrix(file_matrix, load=load, stack=stack)


_MMAP_PAGE_BYTES = 4096


def npy_eager_limit() -> int:
    """Largest .npy that may be read fully into RAM."""
    return int(os.environ.get("AV_NPY_EAGER_BYTES", 2 * 1024**3))


def first_frame_fault_cost(shape, itemsize, strides, dims, total_bytes):
    """Estimate what a memmap must fetch to render one 2D slice.

    Returns ``(runs, bytes)``.  Both matter, and on network storage the run
    count matters more: a frame of 210 single-page runs measured 1.34 s off an
    SMB share while transferring under a megabyte, because the cost was 210
    round-trips rather than the bytes.

    Only the layout is consulted, so this touches no data.  The displayed axes
    are ordered by stride; the inner one decides whether the frame arrives as a
    few long runs or as one page per element.
    """
    dx, dy = dims
    inner, outer = sorted(
        ((abs(int(strides[d])), int(shape[d])) for d in (dx, dy)),
        key=lambda pair: pair[0],
    )
    inner_stride, inner_len = inner
    outer_stride, outer_len = outer

    row_span = inner_len * inner_stride
    if inner_stride == itemsize and outer_stride == row_span:
        # The displayed pair is itself one contiguous block (e.g. axes (0, 1) of
        # a Fortran-order array, or the trailing pair of a C-order one).
        return 1, min(row_span * outer_len, int(total_bytes))
    if inner_stride >= _MMAP_PAGE_BYTES:
        # Nothing shares a page: one fetch per element, the pathological case.
        runs = inner_len * outer_len
        return runs, min(runs * _MMAP_PAGE_BYTES, int(total_bytes))
    # Each row is one near-contiguous span; rows are scattered across the file.
    row_bytes = max(row_span, _MMAP_PAGE_BYTES)
    return outer_len, min(outer_len * row_bytes, int(total_bytes))


def mmap_first_frame_is_cheap(arr, total_bytes) -> bool:
    """Whether serving the viewer's first frame off *arr* beats reading it whole.

    A memmap wins when the axes the viewer starts on are the fastest-varying
    ones in the file layout, and loses badly when they are the slowest: the same
    4D array costs a single contiguous block in Fortran order and roughly one
    page per element in C order.  Both regimes are common, so decide per array
    rather than assuming either.
    """
    if os.environ.get("AV_MMAP_FIRST_FRAME", "1") == "0":
        return False
    from ._session import _viewer_start_dims_for_shape

    shape = tuple(int(s) for s in getattr(arr, "shape", ()))
    strides = tuple(int(s) for s in getattr(arr, "strides", ()))
    if len(shape) < 2 or len(strides) != len(shape) or not total_bytes:
        return False
    dims = _viewer_start_dims_for_shape(shape)
    if dims is None:
        return False
    runs, faulted = first_frame_fault_cost(
        shape, arr.dtype.itemsize, strides, dims, total_bytes
    )
    max_runs = int(os.environ.get("AV_MMAP_FIRST_FRAME_MAX_RUNS", "1024"))
    fraction = float(os.environ.get("AV_MMAP_FIRST_FRAME_FRACTION", "0.25"))
    return runs <= max_runs and faulted <= fraction * total_bytes


# Fetching the first frame's pages one by one beats reading the whole file
# only on a local disk: on an SMB share the same 65k small reads of a 1.6 GB
# file took 11 s against 0.7 s locally.
_FIRST_FRAME_PREFETCH_MAX_PAGES = 1 << 17
_FIRST_FRAME_PREFETCH_THREADS = 16


def _on_known_local_disk(filepath) -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        from ._source_safety import _KNOWN_LOCAL_STAGE_FILESYSTEMS, mount_for_path

        mount = mount_for_path(os.path.realpath(filepath))
    except Exception:
        return False
    return mount is not None and mount.filesystem in _KNOWN_LOCAL_STAGE_FILESYSTEMS


def _viewer_start_index(shape, dims):
    """The slice the viewer opens on; mirrors its ``_initialIndices``."""
    ref = max(shape[dims[0]], shape[dims[1]])
    return tuple(
        size // 2 if (i in dims or size >= 0.25 * ref) else 0
        for i, size in enumerate(shape)
    )


def prefetch_first_frame_pages(mapped, filepath, progress=None) -> bool:
    """Pull just the pages of the viewer's first frame into memory, in parallel.

    When the first frame is one element per page across the whole file (a
    C-order array viewed along its leading axes), reading the file first made
    a 1.6 GB array wait 3-4 s cold for its picture. Fetching only the pages the
    frame touches, many at a time, takes ~0.7 s; the memmap then renders the
    frame from memory while the full read continues in the background.

    Returns False, having read nothing, when this would not pay off: not a
    known local disk, the viewer would start elsewhere, or too many pages.
    """
    from ._session import _default_start_dims_for_data, _viewer_start_dims_for_shape

    shape = tuple(int(s) for s in mapped.shape)
    if len(shape) < 3 or _default_start_dims_for_data(mapped) is not None:
        return False
    dims = _viewer_start_dims_for_shape(shape)
    if dims is None:
        return False
    return prefetch_slice_pages(
        mapped, filepath, dims, _viewer_start_index(shape, dims), progress=progress
    )


@functools.lru_cache(maxsize=64)
def _on_known_local_disk_cached(filepath) -> bool:
    return _on_known_local_disk(filepath)


_DIRECT_SLICE_THREADS = 48


@functools.lru_cache(maxsize=64)
def _on_network_mount_cached(filepath) -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        from ._source_safety import _NETWORK_FILESYSTEMS, mount_for_path

        mount = mount_for_path(os.path.realpath(filepath))
    except Exception:
        return False
    return mount is not None and mount.filesystem in _NETWORK_FILESYSTEMS


def read_slice_direct(mapped, filepath, dims, index, progress=None):
    """Read one scattered 2-D slice of a memmap on a network mount, or None.

    Through the map or buffered reads, a slice with one element per page pulls
    in most of the file: (224,240,204,6,9) float32 on SMB took ~30 s for its
    first frame, and parallel buffered preads ~69 s (the client caches far more
    than asked). O_DIRECT preads of just the needed pages, 48 in flight, take
    ~4 s and leave the page cache alone. Returns the slice with axes in
    ``sorted(dims)`` order, or None (nothing read) when this does not apply.
    """
    if not hasattr(os, "O_DIRECT") or not _on_network_mount_cached(str(filepath)):
        return None
    shape = tuple(int(s) for s in mapped.shape)
    strides = tuple(int(s) for s in mapped.strides)
    itemsize = int(mapped.dtype.itemsize)
    runs, _faulted = first_frame_fault_cost(shape, itemsize, strides, dims, mapped.nbytes)
    if runs <= 1024:
        return None
    d0, d1 = sorted(dims)
    base = int(mapped.offset) + sum(
        int(index[i]) * strides[i] for i in range(len(shape)) if i not in (d0, d1)
    )
    pos = (
        base
        + np.arange(shape[d0], dtype=np.int64)[:, None] * strides[d0]
        + np.arange(shape[d1], dtype=np.int64)[None, :] * strides[d1]
    ).ravel()
    if np.unique(pos // _MMAP_PAGE_BYTES).size > _FIRST_FRAME_PREFETCH_MAX_PAGES:
        return None
    order = np.argsort(pos, kind="stable")
    sorted_pos = pos[order]
    out = np.empty(pos.size, dtype=mapped.dtype)
    try:
        fd = os.open(filepath, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        return None
    import mmap as _mmap

    total = int(pos.size)
    lock = threading.Lock()
    done = [0]
    span = 2 * _MMAP_PAGE_BYTES  # an element may cross a page boundary

    def _work(bounds):
        lo, hi = bounds
        buf = _mmap.mmap(-1, span)
        view = memoryview(buf)
        k = lo
        while k < hi:
            page = int(sorted_pos[k]) // _MMAP_PAGE_BYTES * _MMAP_PAGE_BYTES
            got = os.preadv(fd, [view], page)
            raw = np.frombuffer(buf, dtype=np.uint8, count=got)
            # Every element whose bytes lie in this read.
            j = k
            while j < hi and int(sorted_pos[j]) + itemsize <= page + got:
                o = int(sorted_pos[j]) - page
                out[order[j]] = raw[o:o + itemsize].view(mapped.dtype)[0]
                j += 1
            if j == k:
                raise OSError("short direct read")
            k = j
        if progress is not None:
            with lock:
                done[0] += hi - lo
                finished = done[0]
            try:
                progress(finished, total)
            except Exception:
                pass

    edges = np.linspace(0, total, _DIRECT_SLICE_THREADS * 4 + 1).astype(int)
    try:
        with ThreadPoolExecutor(
            max_workers=_DIRECT_SLICE_THREADS, thread_name_prefix="arrayview-direct-slice"
        ) as pool:
            list(pool.map(_work, zip(edges[:-1], edges[1:])))
    except (OSError, ValueError):
        return None
    finally:
        os.close(fd)
    return out.reshape(shape[d0], shape[d1])


def prefetch_slice_pages(mapped, filepath, dims, index, progress=None) -> bool:
    """Fetch the pages of one 2-D slice of a memmap with parallel reads.

    Faulting such a slice in through the map is the slow way: readahead drags
    in the pages between the wanted elements (6 s for one slice of a 1.6 GB
    C-order file), and without readahead each page is its own wait (7.7 s).
    Many small reads in flight take ~0.7 s on a local disk. Only worth it when
    the slice is scattered one element per page; returns False otherwise, or
    off a known local disk, having read nothing. *progress*, if given, is
    called with ``(pages_done, pages_total)`` as batches of pages land — this
    fetch is the whole wait, so it is what a progress line should follow.
    """
    shape = tuple(int(s) for s in mapped.shape)
    strides = tuple(int(s) for s in mapped.strides)
    runs, _faulted = first_frame_fault_cost(
        shape, mapped.dtype.itemsize, strides, dims, mapped.nbytes
    )
    if runs <= 1024 or not _on_known_local_disk_cached(str(filepath)):
        return False
    base = int(mapped.offset) + sum(
        int(index[i]) * strides[i] for i in range(len(shape)) if i not in dims
    )
    rows = np.arange(shape[dims[0]], dtype=np.int64) * strides[dims[0]]
    cols = np.arange(shape[dims[1]], dtype=np.int64) * strides[dims[1]]
    starts = (base + rows[:, None] + cols[None, :]).ravel()
    ends = starts + (mapped.dtype.itemsize - 1)
    pages = np.unique(np.concatenate((starts, ends)) // _MMAP_PAGE_BYTES)
    if pages.size > _FIRST_FRAME_PREFETCH_MAX_PAGES:
        return False

    try:
        fd = os.open(filepath, _O_RDONLY_BINARY)
    except OSError:
        return False
    try:
        # Only the pages asked for: readahead around each would multiply the I/O.
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        except (AttributeError, OSError):
            pass
        offsets = (pages * _MMAP_PAGE_BYTES).tolist()
        total = len(offsets)
        n = _FIRST_FRAME_PREFETCH_THREADS
        # Interleaved batches: each one spans the file, so batches finish at
        # a steady rate and the progress they report moves evenly.
        batches = max(n, 64)
        lock = threading.Lock()
        done = [0]

        def _warm(part):
            for offset in part:
                os.pread(fd, _MMAP_PAGE_BYTES, offset)
            if progress is not None:
                with lock:
                    done[0] += len(part)
                    finished = done[0]
                try:
                    progress(finished, total)
                except Exception:
                    pass

        with ThreadPoolExecutor(max_workers=n, thread_name_prefix="arrayview-slice-prefetch") as pool:
            for _ in pool.map(_warm, [offsets[k::batches] for k in range(batches)]):
                pass
    except OSError:
        return False
    finally:
        os.close(fd)
    return True


def _h5_contiguous_memmap(filepath, ds):
    """Map an HDF5 dataset straight from the file, or None if it can't be.

    MATLAB v7.3 writes large arrays as one uncompressed contiguous block, so
    the same first-frame shortcut as .npy applies: the viewer can draw a slice
    without reading the whole file first. Chunked, compressed or filtered
    datasets are not one block and return None.
    """
    try:
        if ds.chunks is not None or ds.compression is not None:
            return None
        offset = ds.id.get_offset()
        if offset is None:
            return None
        dtype = ds.dtype
        if dtype.names:
            # MATLAB complex: {real, imag} of one float type, packed, which is
            # byte-for-byte numpy's complex layout.
            if set(dtype.names) != {"real", "imag"}:
                return None
            real_t, real_off = dtype.fields["real"][:2]
            imag_t, imag_off = dtype.fields["imag"][:2]
            # Only single precision: the eager path downcasts complex to
            # complex64, and the mapped array must come out the same.
            if (
                real_t != imag_t
                or real_t.kind != "f"
                or real_t.itemsize != 4
                or real_off != 0
                or imag_off != real_t.itemsize
                or dtype.itemsize != 2 * real_t.itemsize
            ):
                return None
            dtype = np.dtype(f"{real_t.byteorder}c{2 * real_t.itemsize}")
        elif dtype.kind not in "biuf":
            return None
        if offset + int(np.prod(ds.shape)) * dtype.itemsize > os.path.getsize(filepath):
            return None
        return np.memmap(filepath, dtype=dtype, mode="r", offset=offset, shape=ds.shape)
    except Exception:
        return None


_NPY_READ_CHUNK_BYTES = 8 << 20
_NPY_READ_THREADS = 8


def read_npy_into_ram(mapped, progress=None):
    """Read a memmapped .npy into RAM with several reads in flight.

    For a large array this read is the whole wait between a click and the
    first frame. One sequential reader leaves a network share mostly idle:
    on SMB a 220 MB file took 5.5 s that way and ~3 s with eight readers.
    Local disks are not slowed by it.

    The reads land directly in the result's memory, in the file's own byte
    order: a .npy body is contiguous in either C or Fortran order, so the
    result is allocated in that order and filled byte for byte.  *progress*,
    if given, is called with ``(done_bytes, total_bytes)`` as chunks land.
    """
    order = "F" if mapped.flags.f_contiguous and not mapped.flags.c_contiguous else "C"
    out = np.empty(mapped.shape, dtype=mapped.dtype, order=order)
    total = int(out.nbytes)
    if total == 0:
        return out
    dst = memoryview(out.reshape(-1, order="A").view(np.uint8))
    offset = int(mapped.offset)
    lock = threading.Lock()
    done = [0]

    fd = os.open(mapped.filename, _O_RDONLY_BINARY)
    try:
        def _read(start):
            stop = min(start + _NPY_READ_CHUNK_BYTES, total)
            pos = start
            while pos < stop:
                n = _pread_into(fd, dst[pos:stop], offset + pos)
                if n <= 0:
                    raise OSError(f"unexpected end of file reading {mapped.filename!r}")
                pos += n
            if progress is not None:
                with lock:
                    done[0] += stop - start
                    finished = done[0]
                try:
                    progress(finished, total)
                except Exception:
                    pass

        starts = range(0, total, _NPY_READ_CHUNK_BYTES)
        with ThreadPoolExecutor(
            max_workers=min(_NPY_READ_THREADS, len(starts)),
            thread_name_prefix="arrayview-npy-read",
        ) as pool:
            for _ in pool.map(_read, starts):
                pass
    finally:
        os.close(fd)
    return out


def load_data_with_meta(filepath, key=None, *, load="lazy", stack="auto", select=None,
                        progress=None, fast_first_frame=False):
    """Like load_data but also returns spatial metadata for NIfTI files.

    Returns (array, meta_or_None). meta is None for non-NIfTI formats.
    When *filepath* is a directory, loads it as a file series (see
    ``_load_file_series``).
    """
    from ._dicom import is_dicom_source, load_dicom_series

    # A ".zarr" store is itself a directory on disk. It must be excluded from
    # the generic "directory of files to stack" path below, or the walk finds
    # nothing matching a supported single-file extension inside it (zarr's own
    # chunk/metadata files don't) and raises instead of opening the store.
    is_zarr_dir = os.path.isdir(filepath) and _get_ext(filepath) == ".zarr"
    if (
        (os.path.isdir(filepath) and not is_zarr_dir) or filepath.lower().endswith(".dcm")
    ) and is_dicom_source(filepath):
        if os.path.isdir(filepath) and select is None:
            collection = _dicom_series_collection(filepath, load=load, stack=stack)
            if collection is not None:
                return collection
        return load_dicom_series(filepath, select=select)
    if os.path.isdir(filepath) and not is_zarr_dir:
        return _load_file_series(filepath, load=load, stack=stack)
    if filepath.endswith(".nii") or filepath.endswith(".nii.gz"):
        return _load_nifti_with_meta(filepath)
    if filepath.lower().endswith((".gipl", ".gipl.gz")):
        arr = _load_gipl(filepath)
        return arr, _gipl_spatial_meta(filepath, arr)
    return load_data(
        filepath, key=key, progress=progress, fast_first_frame=fast_first_frame
    ), None


def load_data(filepath, key=None, *, progress=None, fast_first_frame=False):
    if filepath.lower().endswith(".dcm"):
        from ._dicom import load_dicom_series

        data, _meta = load_dicom_series(filepath)
        return data
    if os.path.isdir(filepath) and _get_ext(filepath) != ".zarr":
        from ._dicom import is_dicom_source, load_dicom_series

        if is_dicom_source(filepath):
            data, _meta = load_dicom_series(filepath)
            return data
        series, _meta = _load_file_series(filepath)
        return series
    if filepath.endswith(".npy"):
        # Files that do not fit in RAM must be mapped whatever the access cost.
        # Below that limit the array ends up in RAM either way; the only question
        # is whether the first frame is served from the map while the sequential
        # read runs behind it (see mmap_first_frame_is_cheap) or the viewer shows
        # a spinner until the read completes.
        size = os.path.getsize(filepath)
        mapped = np.load(filepath, mmap_mode="r")
        if size >= npy_eager_limit():
            if fast_first_frame:
                prefetch_first_frame_pages(mapped, filepath, progress)
            return mapped
        if mmap_first_frame_is_cheap(mapped, size):
            # Session creation upgrades this to an in-RAM array in the background.
            return mapped
        if fast_first_frame and prefetch_first_frame_pages(mapped, filepath, progress):
            # Same as above: the first frame's pages are already in memory, and
            # the full read runs behind the viewer.
            return mapped
        return read_npy_into_ram(mapped, progress)
    elif filepath.endswith(".npz"):
        npz = np.load(filepath)
        try:
            if key is not None:
                return npz[key]
            keys = list(npz.keys())
            if len(keys) == 1:
                return npz[keys[0]]
            return _select_npz_array(npz, filepath)
        finally:
            npz.close()
    elif filepath.endswith(".nii.gz"):
        # Gzip streams aren't seekable, so nibabel's lazy dataobj decompresses
        # large portions of the file on every arbitrary slice access. Materialize
        # the volume up front so subsequent slicing is cheap.
        return np.asarray(_nib().load(filepath).dataobj)
    elif filepath.endswith(".nii"):
        # Uncompressed NIfTI is memory-mapped via dataobj — slicing is cheap.
        return _nib().load(filepath).dataobj
    elif filepath.endswith(".zarr") or filepath.endswith(".zarr.zip"):
        import zarr

        return zarr.open(filepath, mode="r")
    elif filepath.endswith(".pt") or filepath.endswith(".pth"):
        try:
            import torch
        except ImportError:
            raise ImportError("Install torch to load .pt/.pth files.")
        obj = torch.load(filepath, map_location="cpu", weights_only=True)
        return _tensor_to_numpy(obj, filepath)
    elif filepath.endswith(".h5") or filepath.endswith(".hdf5"):
        import h5py

        f = h5py.File(filepath, "r")
        keys = list(f.keys())
        if len(keys) == 1:
            return f[keys[0]][()]
        raise ValueError(
            f".h5 file contains multiple datasets: {keys}. "
            "Load it manually and pass the array to view()."
        )
    elif filepath.endswith(".tif") or filepath.endswith(".tiff"):
        import tifffile

        return tifffile.imread(filepath)
    elif filepath.lower().endswith((".gipl", ".gipl.gz")):
        return _load_gipl(filepath)
    elif filepath.endswith(".mat"):
        try:
            import scipy.io

            mat = scipy.io.loadmat(filepath)
            arrays = {
                k: v
                for k, v in mat.items()
                if not k.startswith("_") and _is_viewable_mat_array(v)
            }
            if key is not None:
                return _fix_mat_complex(arrays[key])
            if len(arrays) == 1:
                return _fix_mat_complex(next(iter(arrays.values())))
            raise ValueError(
                f".mat file contains multiple arrays: {list(arrays.keys())}. "
                "Select one in the viewer or pass a key."
            )
        except NotImplementedError:
            # MATLAB v7.3 files use HDF5 — scipy cannot load them; fall back to h5py.
            import h5py

            f = h5py.File(filepath, "r")
            arrays = {k: f[k] for k in f.keys() if _is_viewable_h5_dataset(f[k])}
            if key is not None or len(arrays) == 1:
                ds = arrays[key] if key is not None else next(iter(arrays.values()))
                mapped = _h5_contiguous_memmap(filepath, ds)
                if mapped is not None and mmap_first_frame_is_cheap(mapped, mapped.nbytes):
                    # Session creation upgrades this to an in-RAM array in the background.
                    return mapped
                return _fix_mat_complex(np.array(ds))
            raise ValueError(
                f".mat (v7.3) file contains multiple datasets: {list(arrays.keys())}. "
                "Select one in the viewer or pass a key."
            )
    else:
        # DICOM files routinely carry no extension at all. Every path that
        # reaches here by extension has already been ruled out, so a header
        # read is cheap and is the only thing that can still recognise one —
        # this is how a per-series representative path from
        # `_dicom_series_collection` resolves back to its series.
        from ._dicom import is_dicom_source, load_dicom_series

        if os.path.isfile(filepath) and is_dicom_source(filepath):
            data, _meta = load_dicom_series(filepath)
            return data
        raise ValueError(
            "Unsupported format. Supported: .npy, .npz, .nii/.nii.gz, .zarr, "
            ".pt/.pth, .h5/.hdf5, .tif/.tiff, .mat, .gipl/.gipl.gz"
        )


# GIPL (Guys Image Processing Lab) image types -> numpy dtypes. Data is
# big-endian; complex types store interleaved real/imaginary components.
_GIPL_DTYPES = {
    1: ">u1",  # binary, one value per byte
    7: ">i1",
    8: ">u1",
    15: ">i2",
    16: ">u2",
    31: ">u4",
    32: ">i4",
    64: ">f4",
    65: ">f8",
    144: ">i2",  # complex short
    160: ">i4",  # complex int
    192: ">f4",  # complex float
    193: ">f8",  # complex double
}
_GIPL_COMPLEX = frozenset([144, 160, 192, 193])
_GIPL_MAGIC = (4026526128, 719555000)
_GIPL_HEADER_SIZE = 256


def _load_gipl(filepath):
    """Read a .gipl/.gipl.gz file into an array indexed (x, y, z, t).

    Trailing singleton dimensions are dropped, matching how a NIfTI volume
    of the same data is shown.
    """
    import gzip

    opener = gzip.open if filepath.lower().endswith(".gz") else open
    with opener(filepath, "rb") as f:
        raw = f.read()
    if len(raw) < _GIPL_HEADER_SIZE:
        raise ValueError(f"{filepath!r} is too short to be a GIPL file.")
    header = raw[:_GIPL_HEADER_SIZE]
    magic = int(np.frombuffer(header, ">u4", count=1, offset=252)[0])
    if magic not in _GIPL_MAGIC:
        raise ValueError(f"{filepath!r} is not a GIPL file (bad magic number).")
    dims = [int(d) for d in np.frombuffer(header, ">u2", count=4, offset=0)]
    image_type = int(np.frombuffer(header, ">u2", count=1, offset=8)[0])
    if image_type not in _GIPL_DTYPES:
        raise ValueError(f"{filepath!r} has unsupported GIPL image type {image_type}.")
    dims = [max(d, 1) for d in dims]
    is_complex = image_type in _GIPL_COMPLEX
    count = int(np.prod(dims)) * (2 if is_complex else 1)
    data = np.frombuffer(raw, _GIPL_DTYPES[image_type], count=count, offset=_GIPL_HEADER_SIZE)
    data = data.astype(data.dtype.newbyteorder("="))
    if is_complex:
        data = data.astype(np.float64 if data.itemsize == 8 else np.float32)
        data = data[0::2] + 1j * data[1::2]
    # x varies fastest on disk.
    arr = data.reshape(dims[::-1]).transpose(3, 2, 1, 0)
    while arr.ndim > 2 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return np.ascontiguousarray(arr)


def _gipl_spatial_meta(filepath, arr):
    """Voxel sizes from a GIPL header, so the viewer shows true proportions.

    GIPL stores no orientation, so axis labels stay empty. Returns None when
    the header has no usable voxel sizes.
    """
    import gzip

    opener = gzip.open if filepath.lower().endswith(".gz") else open
    with opener(filepath, "rb") as f:
        header = f.read(_GIPL_HEADER_SIZE)
    pixdim = np.frombuffer(header, ">f4", count=4, offset=10).astype(float)
    n = min(arr.ndim, 3)
    voxel_sizes = tuple(float(v) for v in pixdim[:n])
    if not all(np.isfinite(v) and v > 0 for v in voxel_sizes):
        return None
    return {
        "voxel_sizes": voxel_sizes,
        "axis_labels": (),
        "is_oblique": False,
        "is_canonical": True,
        "spatial_shape": tuple(int(v) for v in arr.shape[:n]),
    }


def _tensor_to_numpy(obj, source="object"):
    """Convert a tensor-like object (PyTorch, etc.) to a numpy array."""
    if isinstance(obj, np.ndarray):
        return obj
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "numpy"):
        return obj.numpy()
    if hasattr(obj, "__array__"):
        return np.array(
            obj
        )  # copy — ensures external GC (e.g. Julia) can't free the backing memory
    raise ValueError(f"Cannot convert {type(obj)} from {source} to a numpy array.")


# ---------------------------------------------------------------------------
# File-type utilities
# ---------------------------------------------------------------------------

_SUPPORTED_EXTS = frozenset(
    [
        ".npy",
        ".npz",
        ".nii",
        ".nii.gz",
        ".zarr",
        ".zarr.zip",
        ".pt",
        ".pth",
        ".h5",
        ".hdf5",
        ".tif",
        ".tiff",
        ".mat",
        ".gipl",
        ".gipl.gz",
        ".dcm",
    ]
)

# Formats that load the entire array into RAM (no mmap/lazy access).
# RAM guard only applies to these.
FULL_LOAD_EXTS = frozenset([".pt", ".pth", ".tif", ".tiff", ".mat", ".gipl", ".gipl.gz"])


def _peek_file_shape(fpath: str, ext: str):
    """Try to return shape quickly without loading the full array. Returns None on failure."""
    try:
        # ".zarr" stores are directories, but they're a single array, not a
        # collection to walk and stack — read metadata via zarr, not the
        # directory-of-files branch below.
        if ext in (".zarr", ".zarr.zip"):
            import zarr

            return list(zarr.open(fpath, mode="r").shape)
        if os.path.isdir(fpath):
            from ._dicom import is_dicom_source, load_dicom_series

            if is_dicom_source(fpath):
                data, _ = load_dicom_series(fpath)
                return list(data.shape)
            series, _ = _load_file_series(fpath)
            return list(series.shape)
        if ext == ".dcm":
            from ._dicom import load_dicom_series

            data, _ = load_dicom_series(fpath)
            return list(data.shape)
        if ext == ".npy":
            arr = np.load(fpath, mmap_mode="r", allow_pickle=False)
            return list(arr.shape)
        if ext in (".nii", ".nii.gz"):
            return list(_nib().load(fpath).shape)
    except Exception:
        pass
    return None


def nifti_grid_meta(filepath):
    """Return a NIfTI file's native-order spatial metadata (header only), or None."""
    if not (filepath.endswith(".nii") or filepath.endswith(".nii.gz")):
        return None
    return _nifti_header_with_meta(filepath, native=True)[1]


def align_overlay_to_base(ov_path, ov_data, base_meta):
    """Resample a NIfTI overlay onto the base volume's voxel grid.

    Only used when the overlay's spatial shape differs from the base, which
    otherwise leaves the overlay undisplayable. Both files' affines place the
    voxels in world space; label data uses nearest-neighbour so mask values
    stay exact. Returns ``ov_data`` unchanged when alignment does not apply.
    """
    if not base_meta or not (ov_path.endswith(".nii") or ov_path.endswith(".nii.gz")):
        return ov_data
    base_shape = base_meta.get("spatial_shape")
    base_affine = base_meta.get("data_affine")
    if base_shape is None or base_affine is None:
        return ov_data
    ov_shape = tuple(int(v) for v in ov_data.shape)
    if len(ov_shape) != 3 or ov_shape == tuple(base_shape):
        return ov_data
    from scipy.ndimage import affine_transform

    ov_affine = np.asarray(_nib().load(ov_path).affine, dtype=np.float64)
    base_to_ov = np.linalg.inv(ov_affine) @ np.asarray(base_affine, dtype=np.float64)
    src = np.asarray(ov_data)
    is_label = np.issubdtype(src.dtype, np.integer) or src.dtype == bool
    return affine_transform(
        src.astype(np.float32) if not is_label else src,
        base_to_ov[:3, :3],
        offset=base_to_ov[:3, 3],
        output_shape=tuple(base_shape),
        order=0 if is_label else 1,
        mode="constant",
        cval=0,
    )
