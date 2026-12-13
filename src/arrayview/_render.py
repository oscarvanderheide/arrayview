"""Rendering pipeline: colormaps, LUTs, slice extraction, RGBA, mosaic, RGB, preload."""

import itertools
import threading
import time
from pathlib import Path

import numpy as np

from arrayview._session import (
    COLORMAPS,
    SESSIONS,
)

# ---------------------------------------------------------------------------
# Cache eviction
# ---------------------------------------------------------------------------


def _evict_lru(session, bytes_attr, cache_attr, budget_attr):
    """Evict oldest LRU entries until the byte budget is satisfied."""
    cache = getattr(session, cache_attr)
    budget = getattr(session, budget_attr)
    while getattr(session, bytes_attr) > budget and cache:
        _, v = cache.popitem(last=False)
        setattr(session, bytes_attr, getattr(session, bytes_attr) - v.nbytes)


# ---------------------------------------------------------------------------
# Colormap LUTs (deferred initialisation)
# ---------------------------------------------------------------------------
LUTS: dict = {}

_mpl_colormaps = None
_luts_lock = threading.Lock()


_ICEFIRE_STOPS = [
    (0.7394, 0.9044, 0.8576),
    (0.6645, 0.8497, 0.8387),
    (0.5749, 0.7908, 0.8202),
    (0.4818, 0.734, 0.8084),
    (0.3863, 0.6778, 0.8043),
    (0.3052, 0.6184, 0.8053),
    (0.2418, 0.5555, 0.8106),
    (0.2141, 0.4873, 0.8157),
    (0.2487, 0.4134, 0.7887),
    (0.2831, 0.3444, 0.715),
    (0.2846, 0.2908, 0.6028),
    (0.2577, 0.2497, 0.4821),
    (0.2205, 0.2121, 0.3737),
    (0.182, 0.1769, 0.2809),
    (0.1492, 0.1465, 0.2053),
    (0.1276, 0.1254, 0.1501),
    (0.1213, 0.1183, 0.1188),
    (0.1538, 0.1167, 0.1227),
    (0.2063, 0.1255, 0.1416),
    (0.2734, 0.1407, 0.1703),
    (0.3514, 0.157, 0.2039),
    (0.4375, 0.1703, 0.2357),
    (0.5298, 0.1784, 0.2601),
    (0.6251, 0.1832, 0.2686),
    (0.7138, 0.2028, 0.2533),
    (0.7898, 0.2469, 0.2268),
    (0.85, 0.3142, 0.2058),
    (0.8971, 0.3932, 0.2012),
    (0.9279, 0.482, 0.2415),
    (0.9479, 0.5722, 0.3318),
    (0.9659, 0.659, 0.4438),
    (0.9829, 0.7447, 0.5597),
    (0.9992, 0.831, 0.6764),
]


# qMRI maps: the lowest entry (at or below vmin — masked-out background at 0) is
# pure black instead of the map's own dark navy. Every other entry is untouched.
_BLACK_AT_VMIN = ("lipari", "navia")


def _register_qmri_colormaps(colormaps, LinearSegmentedColormap):
    """Register lipari and navia (Fuderer et al. 2024) with matplotlib.

    The colour tables are bundled (copied from qmricolors) rather than imported
    from that package, which also loads VisPy and fails on headless machines
    without OpenGL libraries.
    """
    data_dir = Path(__file__).parent / "_qmri_colormaps"
    for name in ("lipari", "navia"):
        if name in colormaps:
            continue
        colors = np.loadtxt(data_dir / f"{name}.csv", ndmin=2)
        colormaps.register(
            LinearSegmentedColormap.from_list(name, colors.tolist(), N=256), name=name
        )


def _init_luts():
    """Build colourmap LUTs on first use (defers matplotlib + qmricolors import)."""
    global _mpl_colormaps
    if LUTS:
        return  # already initialised
    with _luts_lock:
        if LUTS:
            return  # double-checked locking
        from matplotlib import colormaps
        from matplotlib.colors import LinearSegmentedColormap

        _register_qmri_colormaps(colormaps, LinearSegmentedColormap)

        if "icefire" not in colormaps:
            # seaborn's icefire (blue → near-black → red), sampled at 33 stops so
            # we don't depend on seaborn. Default for the A−B compare center.
            colormaps.register(
                LinearSegmentedColormap.from_list("icefire", _ICEFIRE_STOPS)
            )
        _mpl_colormaps = colormaps
        for name in COLORMAPS:
            lut = np.concatenate(
                [
                    (colormaps[name](np.arange(256) / 255.0) * 255).astype(np.uint8)[:, :3],
                    np.full((256, 1), 255, dtype=np.uint8),
                ],
                axis=1,
            )
            if name in _BLACK_AT_VMIN:
                lut[0, :3] = 0
            LUTS[name] = lut
        for name in COLORMAPS:
            COLORMAP_GRADIENT_STOPS[name] = _lut_to_gradient_stops(LUTS[name])

        # Black-center diverging colormap (blue → black → red) for diff A−B
        _bkdiv = LinearSegmentedColormap.from_list(
            "RdBu_r_black",
            [(0.0, (0.0, 0.3, 1.0)), (0.5, (0.0, 0.0, 0.0)), (1.0, (1.0, 0.2, 0.0))],
        )
        _bkdiv_lut = np.concatenate(
            [
                (_bkdiv(np.arange(256) / 255.0) * 255).astype(np.uint8)[:, :3],
                np.full((256, 1), 255, dtype=np.uint8),
            ],
            axis=1,
        )
        LUTS["RdBu_r_black"] = _bkdiv_lut
        COLORMAP_GRADIENT_STOPS["RdBu_r_black"] = _lut_to_gradient_stops(_bkdiv_lut)


def _lut_to_gradient_stops(lut, n=32):
    indices = np.linspace(0, 255, n, dtype=int)
    return [[int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2])] for i in indices]


COLORMAP_GRADIENT_STOPS: dict = {}
COMPLEX_MODES = ["mag", "phase", "real", "imag"]
REAL_MODES = ["real", "mag"]
OVERLAY_COLOR = np.array([255, 80, 80], dtype=np.float32)
OVERLAY_ALPHA = np.float32(0.45)

# Categorical colors for integer segmentation labels (label 1..N → index 0..N-1)
LABEL_COLORS = np.array(
    [
        [255,  80,  80],  # 1  red
        [ 80, 160, 255],  # 2  blue
        [ 80, 210,  80],  # 3  green
        [255, 175,  50],  # 4  orange
        [185,  80, 255],  # 5  purple
        [255, 100, 190],  # 6  pink
        [ 60, 210, 195],  # 7  teal
        [240, 220,  50],  # 8  yellow
        [160, 110,  60],  # 9  brown
        [180, 180, 180],  # 10 gray
    ],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def mosaic_shape(batch):
    mshape = [int(batch**0.5), batch // int(batch**0.5)]
    while mshape[0] * mshape[1] < batch:
        mshape[1] += 1
    if (mshape[0] - 1) * (mshape[1] + 1) == batch:
        mshape[0] -= 1
        mshape[1] += 1
    return tuple(mshape)


def parse_mosaic_sel(value, n):
    """``"start:stop:step"`` -> (start, stop, step) slices of a mosaic dim of size n.

    None for every slice (also for empty or bad input), so a thinned and a
    full request never share a cache key and a full one keys as before.
    """
    if value is None or value == "":
        return None
    try:
        start, stop, step = (int(v) for v in str(value).split(":"))
    except ValueError:
        return None
    n = int(n)
    step = max(1, step)
    start = min(max(0, start), max(0, n - 1))
    stop = min(max(start + 1, stop), n)
    if start == 0 and stop == n and step == 1:
        return None
    return (start, stop, step)


def mosaic_range(shape, dim, sel=None):
    """Slices of *dim* a mosaic shows: all of them, or ``sel`` (start, stop, step).

    A whole dim taken every few slices (start < step, stop = the end) always
    has ceil(n / step) tiles, whichever slice it starts on, so the grid keeps
    its shape while scrolling cycles the start; a last slot past the end is
    left blank (see mosaic_tile_in_bounds).
    """
    if not sel:
        return range(int(shape[dim]))
    start, stop, step = sel
    n = int(shape[dim])
    if step > 1 and start < step and stop == n:
        return range(start, start + -(-n // step) * step, step)
    return range(*sel)


def mosaic_tile_in_bounds(shape, tile):
    """False for a blank padding tile (an index past the end of its dim)."""
    return all(0 <= int(v) < int(s) for v, s in zip(tile, shape))


def mosaic_tile_indices(shape, dim_z, dim_z2, idx, z_sel=None, z2_sel=None):
    """Index list of every mosaic tile, row by row.

    *dim_z* runs across the grid; *dim_z2* (``-1`` for none) runs down it.
    ``z_sel`` / ``z2_sel`` (start, stop, step) thin either dim; tile ``k`` is
    the ``k % cols``-th shown slice of dim_z and the ``k // cols``-th of dim_z2.
    """
    base = list(idx)
    rows = mosaic_range(shape, dim_z2, z2_sel) if dim_z2 >= 0 else (None,)
    cols = mosaic_range(shape, dim_z, z_sel)
    tiles = []
    for r in rows:
        for c in cols:
            t = list(base)
            t[dim_z] = c
            if r is not None:
                t[dim_z2] = r
            tiles.append(t)
    return tiles


def mosaic_grid_cols(shape, dim_z, dim_z2, mosaic_cols=None, z_sel=None):
    """Column count a mosaic is laid out with (None = near-square)."""
    return len(mosaic_range(shape, dim_z, z_sel)) if dim_z2 >= 0 else mosaic_cols


def _build_mosaic_grid(all_data, n, gap=2, cols=None):
    """Place n frames into a NaN-padded mosaic grid. Returns (grid, rows, cols)."""
    if cols is not None:
        rows = -(-n // cols)
    else:
        rows, cols = mosaic_shape(n)
    H, W = all_data[0].shape
    total_h = rows * H + (rows - 1) * gap
    total_w = cols * W + (cols - 1) * gap
    grid = np.full((total_h, total_w), np.nan, dtype=np.float32)
    for k in range(n):
        r, c = divmod(k, cols)
        r0, c0 = r * (H + gap), c * (W + gap)
        grid[r0 : r0 + H, c0 : c0 + W] = all_data[k]
    return grid, rows, cols


# ---------------------------------------------------------------------------
# Slice extraction & display preparation
# ---------------------------------------------------------------------------


def _compute_vmin_vmax(session, data, dr=0, complex_mode=0):
    if complex_mode == 1 and np.iscomplexobj(session.data):
        return (-float(np.pi), float(np.pi))
    return float(np.percentile(data, 1)), float(np.percentile(data, 99))


def _extract_with_progress(data, slicer, progress, target_updates=32):
    """Materialize ``data[slicer]``, reporting progress along the outer axis.

    A single displayed image can be enormously expensive to read even though it
    is tiny once materialized. For a (224,240,204,6,9) memmap on a network
    mount, one 215 KB slice takes ~29 s and faults in 2.2 GB: the wanted values
    are 4 bytes out of every 216-byte block, so the pages between them — the
    whole file — come along too. Measured, not estimated; see plans/tunnel/LOG.md.

    There is no loop in ``np.array(data[slicer])`` to report from, so slice the
    outer display axis into blocks and report between them. The blocks touch
    exactly the same pages in the same order as the single read, so this reports
    the wait rather than adding to it. MADV_RANDOM was tried as a way to make
    the read itself cheaper and is far worse — it defeats readahead, turning
    each page into its own round trip (110 s versus 13 s on a 1 GB file).
    """
    if progress is None:
        return np.array(data[tuple(slicer)])

    axes = [i for i, s in enumerate(slicer) if isinstance(s, slice)]
    if not axes:
        return np.array(data[tuple(slicer)])

    axis = axes[0]
    n = int(data.shape[axis])
    step = max(1, n // target_updates)
    blocks = []
    for start in range(0, n, step):
        stop = min(start + step, n)
        sub = list(slicer)
        sub[axis] = slice(start, stop)
        blocks.append(np.array(data[tuple(sub)]))
        progress(stop, n)
    return np.concatenate(blocks, axis=0)


def extract_slice(session, dim_x, dim_y, idx_list, progress=None):
    if hasattr(session.data, "clamp_indices"):
        idx_list = session.data.clamp_indices(idx_list)
    # Mask out indices along the displayed dims — they're slice(None) in the
    # slicer below, so the extracted data doesn't depend on them.
    key_idx = tuple(None if i in (dim_x, dim_y) else idx_list[i] for i in range(len(idx_list)))
    key = (dim_x, dim_y, key_idx)
    return _cache_once(
        session, session._raw_lock, "raw_cache", "_raw_bytes", "RAW_CACHE_BYTES",
        key, lambda: _read_slice(session, dim_x, dim_y, idx_list, progress),
    )


def _read_slice(session, dim_x, dim_y, idx_list, progress):
    slicer = [
        slice(None) if i in (dim_x, dim_y) else idx_list[i]
        for i in range(len(session.shape))
    ]
    # Fall back to the session's sink so the read reports no matter which
    # caller got there first. Threading a callback through every caller
    # does not work: at startup the first read of a slice comes from a
    # different path than the websocket render that is being waited on,
    # so the expensive read was silent and the render that reported was
    # already served from cache.
    if progress is None:
        progress = getattr(session, 'progress_sink', None)
    data = session.data
    if not getattr(session, "_ram_upgrade_started", False):
        # Not every loading route asks for this (compare arrays, for one), and
        # without it a scattered plane is re-read from the file on every step.
        from ._session import upgrade_memmap_in_background

        upgrade_memmap_in_background(session)
    extracted = None
    if isinstance(data, np.memmap) and data.filename:
        # A slice scattered one element per page reads far faster as many
        # parallel small reads than by faulting through the map: direct reads
        # on network mounts, page prefetch on local disks.
        from ._io import prefetch_slice_pages, read_slice_direct

        try:
            extracted = read_slice_direct(
                data, data.filename, (dim_x, dim_y), idx_list, progress=progress
            )
        except Exception:
            extracted = None
        if extracted is None:
            try:
                prefetch_slice_pages(
                    data, data.filename, (dim_x, dim_y), idx_list, progress=progress
                )
            except Exception:
                pass
    if extracted is not None:
        pass
    elif hasattr(data, "read_slice"):
        # NIfTI collections read scattered slices as whole regions and report
        # that read themselves; blocking it here would hide the wait.
        extracted = np.array(data.read_slice(tuple(slicer), progress))
    else:
        extracted = _extract_with_progress(data, slicer, progress)
    if dim_x < dim_y:
        extracted = extracted.T
    # scipy.io.loadmat returns complex arrays as structured dtypes; convert here.
    if extracted.dtype.names and "real" in extracted.dtype.names and "imag" in extracted.dtype.names:
        extracted = (extracted["real"] + 1j * extracted["imag"]).astype(np.complex64)
    if np.iscomplexobj(extracted):
        result = np.nan_to_num(extracted).astype(np.complex64)
    else:
        result = np.nan_to_num(extracted).astype(np.float32)

    if result.ndim == 1:
        # A 1-D array has only one display axis, so the slice comes back 1-D.
        # Every consumer downstream treats the colormapped result as
        # (height, width, 4) and reads `h, w = rgba.shape[:2]`, which on a 1-D
        # slice silently reads the 4 RGBA channels as the image width: the
        # frame header then advertises a 4-pixel-wide image and PIL rejects the
        # buffer as too small. Present the single axis as one row so that
        # invariant holds everywhere instead of at each call site.
        result = result.reshape(1, -1)
    return result


PROJECTION_OPS = {
    1: ("max", np.max),
    2: ("min", np.min),
    3: ("mean", np.mean),
    4: ("std", np.std),
    5: ("sos", None),  # sum of squares — custom implementation
    6: ("sum", np.sum),
}


def extract_projection(session, dim_x, dim_y, idx_list, proj_dim, proj_mode):
    """Extract a 2D projection by collapsing proj_dim with the given operation.

    proj_mode: 1=max, 2=min, 3=mean, 4=std, 5=sos (sum of squares)
    """
    # Mask out indices along the displayed/projected dims — they're slice(None).
    key_idx = tuple(
        None if i in (dim_x, dim_y, proj_dim) else idx_list[i]
        for i in range(len(idx_list))
    )
    key = ("proj", dim_x, dim_y, key_idx, proj_dim, proj_mode)
    return _cache_once(
        session, session._raw_lock, "raw_cache", "_raw_bytes", "RAW_CACHE_BYTES",
        key, lambda: _compute_projection(session, dim_x, dim_y, idx_list, proj_dim, proj_mode),
    )


def _compute_projection(session, dim_x, dim_y, idx_list, proj_dim, proj_mode):
    # Build slicer: display dims + projection dim get slice(None), rest use idx
    slicer = []
    for i in range(len(session.shape)):
        if i in (dim_x, dim_y, proj_dim):
            slicer.append(slice(None))
        else:
            slicer.append(idx_list[i])
    vol = np.array(session.data[tuple(slicer)])

    # Determine the axis of proj_dim in the extracted sub-array
    kept_dims = sorted([dim_x, dim_y, proj_dim])
    proj_axis = kept_dims.index(proj_dim)

    if proj_mode == 5:  # SOS — sum of magnitude-squared
        if np.iscomplexobj(vol):
            result = np.sum((vol * np.conj(vol)).real, axis=proj_axis).astype(np.float32)
        else:
            result = np.sum(vol.astype(np.float64) ** 2, axis=proj_axis).astype(np.float32)
    elif proj_mode == 1 and np.iscomplexobj(vol):  # max by magnitude
        mag = np.abs(vol)
        idx = np.expand_dims(np.argmax(mag, axis=proj_axis), axis=proj_axis)
        result = np.take_along_axis(vol, idx, axis=proj_axis).squeeze(axis=proj_axis)
    elif proj_mode == 2 and np.iscomplexobj(vol):  # min by magnitude
        mag = np.abs(vol)
        idx = np.expand_dims(np.argmin(mag, axis=proj_axis), axis=proj_axis)
        result = np.take_along_axis(vol, idx, axis=proj_axis).squeeze(axis=proj_axis)
    else:
        _, op = PROJECTION_OPS[proj_mode]
        result = op(vol, axis=proj_axis)

    # Transpose to match extract_slice convention (dim_x < dim_y → transpose)
    if dim_x < dim_y:
        result = result.T

    if np.iscomplexobj(result):
        result = np.nan_to_num(result).astype(np.complex64)
    else:
        result = np.nan_to_num(result).astype(np.float32)
    return result


def apply_complex_mode(raw, complex_mode):
    if np.iscomplexobj(raw):
        if complex_mode == 1:
            result = np.angle(raw)
        elif complex_mode == 2:
            result = raw.real.copy()
        elif complex_mode == 3:
            result = raw.imag.copy()
        else:
            result = np.abs(raw)
    else:
        result = np.abs(raw) if complex_mode == 1 else raw
    return np.nan_to_num(result).astype(np.float32)



def _prepare_display(
    session, raw, complex_mode, dr, log_scale, vmin_override=None, vmax_override=None
):
    data = apply_complex_mode(raw, complex_mode)
    if vmin_override is not None and vmax_override is not None:
        if log_scale:
            data = np.log1p(np.abs(data)).astype(np.float32)
        return data, vmin_override, vmax_override
    if log_scale:
        data = np.log1p(np.abs(data)).astype(np.float32)
        vmin = float(np.percentile(data, 1))
        vmax = float(np.percentile(data, 99))
    else:
        vmin, vmax = _compute_vmin_vmax(session, data, dr, complex_mode)
    return data, vmin, vmax


def lut_rgba(lut: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Return ``lut[indices]`` as (..., 4) uint8, gathering whole pixels.

    Indexing the (256, 4) table copies four bytes one channel at a time; the
    same table viewed as 256 uint32 gathers each pixel in one step, ~4x
    faster on a large mosaic and byte-for-byte identical. The gather keeps
    the index array's memory order, so a transposed slice is made C-order
    first or the uint8 view cannot be taken.
    """
    table = np.ascontiguousarray(lut, dtype=np.uint8).view(np.uint32).reshape(-1)
    indices = np.ascontiguousarray(indices)
    return table[indices].view(np.uint8).reshape(*indices.shape, 4)


def _ensure_lut(name: str) -> bool:
    """Ensure name is in LUTS. Returns True if valid."""
    _init_luts()
    if name in LUTS:
        return True
    try:
        cmap = _mpl_colormaps[name]
    except (KeyError, TypeError):
        return False
    rgba = (cmap(np.arange(256) / 255.0) * 255).astype(np.uint8)
    lut = np.concatenate([rgba[:, :3], np.full((256, 1), 255, dtype=np.uint8)], axis=1)
    LUTS[name] = lut
    COLORMAP_GRADIENT_STOPS[name] = _lut_to_gradient_stops(lut)
    return True


# ---------------------------------------------------------------------------
# RGBA rendering
# ---------------------------------------------------------------------------


def apply_colormap_rgba(
    session,
    raw,
    colormap,
    dr,
    complex_mode=0,
    log_scale=False,
    vmin_override=None,
    vmax_override=None,
):
    data, vmin, vmax = _prepare_display(
        session,
        raw,
        complex_mode,
        dr,
        log_scale,
        vmin_override=vmin_override,
        vmax_override=vmax_override,
    )
    if vmax > vmin:
        normalized = np.clip((data - vmin) / (vmax - vmin), 0, 1)
    else:
        normalized = np.zeros_like(data)
    _ensure_lut(colormap)
    lut = LUTS.get(colormap, LUTS["gray"])
    rgba = lut_rgba(lut, (normalized * 255).astype(np.uint8))
    alpha_on = getattr(session, "alpha_level", 0) > 0
    if alpha_on:
        if vmax > vmin:
            transparent = data < vmin
        else:
            transparent = data == np.float32(0)
        if transparent.any():
            rgba = rgba.copy()
            rgba[transparent, 3] = 0
    return rgba


# ---------------------------------------------------------------------------
# RGB mode
# ---------------------------------------------------------------------------


def _detect_rgb_axis(shape: tuple) -> int:
    """Return the axis index for the RGB/RGBA channel dimension."""
    if len(shape) < 2:
        raise ValueError(
            f"Array must have at least 2 dimensions for RGB mode, got shape {shape}"
        )
    last = shape[-1]
    first = shape[0]
    if last in (3, 4):
        return len(shape) - 1
    if first in (3, 4):
        return 0
    raise ValueError(
        f"RGB mode requires the first or last dimension to have size 3 or 4 "
        f"(for RGB or RGBA). Got shape {shape} — first={first}, last={last}."
    )


def _setup_rgb(session) -> None:
    """Detect and store the RGB channel axis on a session."""
    axis = _detect_rgb_axis(session.shape)
    session.rgb_axis = axis
    session.spatial_shape = tuple(s for i, s in enumerate(session.shape) if i != axis)


def render_rgb_rgba(session, dim_x: int, dim_y: int, idx_list: list) -> np.ndarray:
    """Render an RGB/RGBA session slice to a H*W*4 uint8 RGBA array."""
    rgb_axis = session.rgb_axis
    ndim_actual = len(session.shape)

    cache_key = ("rgb", dim_x, dim_y, tuple(idx_list))
    with session._rgba_lock:
        if cache_key in session.rgba_cache:
            session.rgba_cache.move_to_end(cache_key)
            return session.rgba_cache[cache_key]

    if rgb_axis == 0:
        actual_dim_x = dim_x + 1
        actual_dim_y = dim_y + 1
    else:
        actual_dim_x = dim_x
        actual_dim_y = dim_y

    slicer: list = []
    spatial_i = 0
    for actual_i in range(ndim_actual):
        if actual_i == rgb_axis:
            slicer.append(slice(None))
        else:
            if actual_i in (actual_dim_x, actual_dim_y):
                slicer.append(slice(None))
            else:
                slicer.append(int(idx_list[spatial_i]))
            spatial_i += 1

    arr = np.array(session.data[tuple(slicer)])

    free_actual = sorted([actual_dim_x, actual_dim_y, rgb_axis])
    pos_dx = free_actual.index(actual_dim_x)
    pos_dy = free_actual.index(actual_dim_y)
    pos_rgb = free_actual.index(rgb_axis)

    arr = arr.transpose(pos_dy, pos_dx, pos_rgb)  # (H, W, C)
    arr = np.nan_to_num(arr)

    if arr.dtype.kind == "f":
        if arr.max() > 1.5:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    h, w, c = arr.shape
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = arr[:, :, :3]
    rgba[:, :, 3] = arr[:, :, 3] if c == 4 else np.uint8(255)

    with session._rgba_lock:
        if cache_key not in session.rgba_cache:
            session.rgba_cache[cache_key] = rgba
            session._rgba_bytes += rgba.nbytes
            _evict_lru(session, "_rgba_bytes", "rgba_cache", "RGBA_CACHE_BYTES")

    return rgba


def render_rgba(
    session,
    dim_x,
    dim_y,
    idx_tuple,
    colormap,
    dr,
    complex_mode=0,
    log_scale=False,
    vmin_override=None,
    vmax_override=None,
    progress=None,
):
    has_override = vmin_override is not None and vmax_override is not None
    if not has_override:
        key = (
            dim_x,
            dim_y,
            idx_tuple,
            colormap,
            dr,
            complex_mode,
            log_scale,
            getattr(session, "alpha_level", 0),
        )
        with session._rgba_lock:
            if key in session.rgba_cache:
                session.rgba_cache.move_to_end(key)
                return session.rgba_cache[key]
    raw = extract_slice(session, dim_x, dim_y, list(idx_tuple), progress=progress)
    rgba = apply_colormap_rgba(
        session,
        raw,
        colormap,
        dr,
        complex_mode,
        log_scale,
        vmin_override=vmin_override,
        vmax_override=vmax_override,
    )
    if not has_override:
        with session._rgba_lock:
            if key not in session.rgba_cache:
                session.rgba_cache[key] = rgba
                session._rgba_bytes += rgba.nbytes
                _evict_lru(session, "_rgba_bytes", "rgba_cache", "RGBA_CACHE_BYTES")
    return rgba


def render_projection_rgba(
    session,
    dim_x,
    dim_y,
    idx_tuple,
    proj_dim,
    proj_mode,
    colormap,
    dr,
    complex_mode=0,
    log_scale=False,
    vmin_override=None,
    vmax_override=None,
):
    """Render a statistical projection (max/min/mean/std/sos) to RGBA."""
    raw = extract_projection(
        session, dim_x, dim_y, list(idx_tuple), proj_dim, proj_mode
    )
    rgba = apply_colormap_rgba(
        session,
        raw,
        colormap,
        dr,
        complex_mode,
        log_scale,
        vmin_override=vmin_override,
        vmax_override=vmax_override,
    )
    return rgba


# ---------------------------------------------------------------------------
# Overlay compositing
# ---------------------------------------------------------------------------


def _overlay_base_axes(
    ov_session, main_shape: tuple[int, ...], dim_x: int, dim_y: int
) -> tuple[int, ...] | None:
    """Return the base-array axes an overlay's axes line up with, or None."""
    ov_shape = tuple(int(size) for size in ov_session.shape)
    if len(ov_shape) > len(main_shape):
        return None
    map_key = (main_shape, dim_x, dim_y)
    axis_maps = getattr(ov_session, "_overlay_axis_maps", None)
    if axis_maps is None:
        axis_maps = {}
        ov_session._overlay_axis_maps = axis_maps
    if map_key not in axis_maps:
        axis_maps[map_key] = next(
            (
                base_axes
                for base_axes in itertools.combinations(range(len(main_shape)), len(ov_shape))
                if dim_x in base_axes
                and dim_y in base_axes
                and tuple(main_shape[axis] for axis in base_axes) == ov_shape
            ),
            None,
        )
    return axis_maps[map_key]


def _extract_overlay_mask(
    overlay_sid: str | None,
    dim_x: int,
    dim_y: int,
    idx_tuple: tuple[int, ...],
    expected_shape: tuple[int, int],
    base_shape: tuple[int, ...] | None = None,
) -> np.ndarray | None:
    """Return the raw overlay slice (float32 H×W) for compositing, or None.

    Caller should inspect the overlay session dtype to decide label vs heatmap mode.
    """
    if not overlay_sid:
        return None
    ov_session = SESSIONS.get(str(overlay_sid))
    if ov_session is None:
        return None

    ov_shape = tuple(int(size) for size in ov_session.shape)
    main_shape = tuple(int(size) for size in (base_shape or ov_shape))
    if len(ov_shape) > len(main_shape):
        return None

    # An overlay may omit one or more non-spatial dimensions from the base.
    # Match its axes to equal-sized base axes, then index only those axes. This
    # broadcasts the overlay over every omitted axis without allocating a tiled
    # copy (important for masks next to multi-echo or multi-channel data).
    base_axes = _overlay_base_axes(ov_session, main_shape, dim_x, dim_y)
    if base_axes is None:
        return None
    ov_dim_x = base_axes.index(dim_x)
    ov_dim_y = base_axes.index(dim_y)
    ov_idx = [int(idx_tuple[axis]) for axis in base_axes]
    try:
        ov_raw = extract_slice(ov_session, ov_dim_x, ov_dim_y, ov_idx)
    except Exception:
        return None
    if ov_raw.shape == expected_shape:
        return ov_raw.astype(np.float32)
    return None


def _overlay_is_label_map(overlay_sid: str | None, ov_raw: np.ndarray | None = None) -> bool:
    """Return True if the overlay should be rendered as discrete integer labels.

    Returns False (heatmap) for float arrays or integer arrays with more than
    16 unique non-zero values in the current slice (continuous segmentation scores).
    """
    if not overlay_sid:
        return False
    ov_session = SESSIONS.get(str(overlay_sid))
    if ov_session is None:
        return False
    if not np.issubdtype(ov_session.data.dtype, np.integer):
        return False  # float → heatmap
    if ov_raw is not None:
        unique_vals = np.unique(ov_raw[np.isfinite(ov_raw)])
        n_nonzero = int(np.sum(unique_vals != 0))
        if n_nonzero > 16:
            return False  # too many labels → treat as heatmap
    return True


def _composite_overlay_mask(
    rgba: np.ndarray,
    ov_raw: np.ndarray | None,
    alpha: float = float(OVERLAY_ALPHA),
    is_label: bool = False,
    override_color: np.ndarray | None = None,
    outline_only: bool = False,
    hidden_labels: frozenset[int] = frozenset(),
) -> np.ndarray:
    """Alpha-composite an overlay on top of an RGBA frame.

    - is_label=True  → treat ov_raw as integer labels (1..N), each label gets a
                        distinct categorical colour from LABEL_COLORS.  If
                        override_color is supplied AND the mask is binary (exactly
                        one unique non-zero value), that colour is used instead of
                        LABEL_COLORS — for palette-assigned overlay lists.
    - is_label=False → treat ov_raw as a float heatmap in [0,∞); normalise to
                       [0,1] and map through a desaturated jet-like palette.
      In both cases pixels where ov_raw == 0 are transparent (no overlay).
    """
    if ov_raw is None:
        return rgba

    out = rgba.copy()
    ov_a = np.float32(alpha)

    if is_label:
        # Label map: each integer value 1..N gets a distinct colour.
        labels = np.round(ov_raw).astype(np.int32)
        unique_labels = np.unique(labels)
        nonzero_labels = unique_labels[unique_labels > 0]
        # Binary mask with a palette override colour
        use_override = override_color is not None and len(nonzero_labels) == 1
        for lbl in nonzero_labels:
            if int(lbl) in hidden_labels:
                continue
            mask = labels == lbl
            if outline_only:
                mask = _mask_outline(mask)
            if use_override:
                color = override_color
            else:
                color = LABEL_COLORS[(lbl - 1) % len(LABEL_COLORS)]
            _blend_color(out, mask, color, ov_a)
    else:
        # Float heatmap: normalise to [0,1], apply a desaturated warm-cool LUT.
        valid = np.isfinite(ov_raw) & (ov_raw > 0)
        if not valid.any():
            return rgba
        vmax_ov = float(np.max(ov_raw[valid]))
        if vmax_ov == 0:
            return rgba
        norm = np.clip(ov_raw / vmax_ov, 0.0, 1.0)
        # Desaturated jet: blend blue→cyan→yellow→red with reduced saturation
        # We apply the colormap only where the overlay is non-zero.
        ov_colors = _desaturated_jet(norm[valid])
        mask = _mask_outline(valid) if outline_only else valid
        if outline_only:
            ov_colors = _desaturated_jet(norm[mask])
        _blend_pixels(out, mask, ov_colors, ov_a)

    return out


def _mask_outline(mask: np.ndarray) -> np.ndarray:
    """Return 4-connected boundary pixels for a 2D boolean mask."""
    if mask.ndim != 2 or not mask.any():
        return mask
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = padded[1:-1, 1:-1]
    surrounded = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return interior & ~surrounded


def _blend_color(
    out: np.ndarray, mask: np.ndarray, color: np.ndarray, ov_a: float
) -> None:
    """In-place Porter-Duff 'over' blend of a single colour onto out[mask]."""
    base_rgb = out[mask, :3].astype(np.float32) / 255.0
    base_a = out[mask, 3].astype(np.float32) / 255.0
    out_a = ov_a + base_a * (1.0 - ov_a)
    denom = np.maximum(out_a, 1e-6)
    ov_rgb = color / 255.0
    out_rgb = (ov_a * ov_rgb + (1.0 - ov_a) * base_a[:, None] * base_rgb) / denom[:, None]
    out[mask, :3] = np.clip(out_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    out[mask, 3] = np.clip(out_a * 255.0, 0.0, 255.0).astype(np.uint8)


def _blend_pixels(
    out: np.ndarray, mask: np.ndarray, colors: np.ndarray, ov_a: float
) -> None:
    """In-place Porter-Duff 'over' blend of per-pixel colours onto out[mask]."""
    base_rgb = out[mask, :3].astype(np.float32) / 255.0
    base_a = out[mask, 3].astype(np.float32) / 255.0
    out_a = ov_a + base_a * (1.0 - ov_a)
    denom = np.maximum(out_a, 1e-6)
    ov_rgb = colors / 255.0
    out_rgb = (ov_a * ov_rgb + (1.0 - ov_a) * base_a[:, None] * base_rgb) / denom[:, None]
    out[mask, :3] = np.clip(out_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    out[mask, 3] = np.clip(out_a * 255.0, 0.0, 255.0).astype(np.uint8)


# Pre-built desaturated-jet LUT (256 × 3, float32, values in [0, 255])
def _build_desaturated_jet() -> np.ndarray:
    """Build a 256-entry RGB LUT resembling jet but with ~60% saturation."""
    t = np.linspace(0.0, 1.0, 256)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    # Desaturate: lerp toward luminance (60% colour, 40% gray)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = 0.6
    r = sat * r + (1.0 - sat) * lum
    g = sat * g + (1.0 - sat) * lum
    b = sat * b + (1.0 - sat) * lum
    lut = np.stack([r, g, b], axis=1) * 255.0
    return lut.astype(np.float32)


_DESATURATED_JET_LUT = _build_desaturated_jet()


def _desaturated_jet(t: np.ndarray) -> np.ndarray:
    """Map t ∈ [0,1] array to RGB colours using the desaturated-jet LUT."""
    idx = np.clip((t * 255.0).astype(np.int32), 0, 255)
    return _DESATURATED_JET_LUT[idx]


# ---------------------------------------------------------------------------
# Mosaic rendering
# ---------------------------------------------------------------------------


def render_mosaic(
    session,
    dim_x,
    dim_y,
    dim_z,
    idx_tuple,
    colormap,
    dr,
    complex_mode=0,
    log_scale=False,
    mosaic_cols=None,
    vmin_override=None,
    vmax_override=None,
    progress=None,
    fit=None,
    dim_z2=-1,
    window_out=None,
    z_sel=None,
    z2_sel=None,
):
    """Render the mosaic grid of every slice along *dim_z* (and *dim_z2*, down).

    ``z_sel`` / ``z2_sel`` (start, stop, step, from parse_mosaic_sel) show
    only those slices of dim_z / dim_z2.

    ``fit=(w, h)`` returns the grid already shrunk to the viewer's canvas
    (as the live socket would before sending) and caches it that way, so a
    grid warmed ahead of time is ready to send: the shrink of a 240-slice
    grid costs as much as rendering it.

    ``window_out``, a list, receives the (vmin, vmax) the tiles were coloured
    with — the whole stack's, not the current slice's.
    """
    idx_norm = list(idx_tuple)
    idx_norm[dim_z] = 0
    if dim_z2 >= 0:
        idx_norm[dim_z2] = 0
    key = (dim_x, dim_y, dim_z, tuple(idx_norm), colormap, dr, complex_mode, log_scale, mosaic_cols, vmin_override, vmax_override, dim_z2, z_sel, z2_sel)

    windows = session.__dict__.setdefault("_mosaic_windows", {})

    def build_full():
        win = []
        rgba = _build_mosaic_rgba(
            session, dim_x, dim_y, dim_z, idx_tuple, colormap, dr, complex_mode,
            log_scale, mosaic_cols, vmin_override, vmax_override, progress,
            dim_z2=dim_z2, window_out=win, z_sel=z_sel, z2_sel=z2_sel,
        )
        if win:
            if len(windows) > 256:
                windows.clear()
            windows[key] = win[0]
        return rgba

    full = lambda: _mosaic_once(session, key, build_full)
    if not fit:
        out = full()
    else:
        fit_w, fit_h = int(fit[0]), int(fit[1])
        out = _mosaic_once(session, key + (("fit", fit_w, fit_h),), lambda: fit_rgba(full(), fit_w, fit_h))
    if window_out is not None and key in windows:
        window_out.append(windows[key])
    return out


def _mosaic_once(session, key, build):
    return _cache_once(
        session, session._mosaic_lock, "mosaic_cache", "_mosaic_bytes",
        "MOSAIC_CACHE_BYTES", key, build,
    )


def _cache_once(session, lock, cache_attr, bytes_attr, budget_attr, key, build):
    """Return session.<cache_attr>[key], building it once under concurrent asks.

    Lookahead and the request it anticipated, a hedged duplicate request, or
    several panes can ask for the same entry at the same moment; without this
    each rebuilt (re-read from disk) what another was half-way through,
    doubling the wait it was meant to hide. Later askers wait for the builder
    and take its result; if the builder fails, the next one builds it itself.
    """
    cache = getattr(session, cache_attr)
    while True:
        with lock:
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
            inflight_attr = f"_{cache_attr}_inflight"
            inflight = getattr(session, inflight_attr, None)
            if inflight is None:
                inflight = {}
                setattr(session, inflight_attr, inflight)
            event = inflight.get(key)
            owner = event is None
            if owner:
                event = inflight[key] = threading.Event()
        if not owner:
            event.wait()
            if hasattr(event, "value"):
                return event.value  # even if too big to have stayed cached
            continue  # builder failed: build it here
        try:
            value = build()
            event.value = value
            with lock:
                if key not in cache:
                    cache[key] = value
                    setattr(session, bytes_attr, getattr(session, bytes_attr) + value.nbytes)
                    _evict_lru(session, bytes_attr, cache_attr, budget_attr)
            return value
        finally:
            with lock:
                inflight.pop(key, None)
            event.set()


def fit_rgba(rgba, canvas_w, canvas_h):
    """Shrink an RGBA frame to fit the viewer's canvas; unchanged if it fits."""
    h, w = rgba.shape[:2]
    if not (canvas_w and canvas_h and (w > canvas_w or h > canvas_h)):
        return rgba
    from ._imaging import ensure_image

    image_cls = ensure_image()
    pil = image_cls.fromarray(
        rgba.astype(np.uint8) if rgba.dtype != np.uint8 else rgba, mode="RGBA"
    )
    pil.thumbnail((canvas_w, canvas_h), image_cls.LANCZOS)
    return np.array(pil)


def _build_mosaic_rgba(
    session, dim_x, dim_y, dim_z, idx_tuple, colormap, dr, complex_mode,
    log_scale, mosaic_cols, vmin_override, vmax_override, progress,
    dim_z2=-1, window_out=None, z_sel=None, z2_sel=None,
):
    tiles = mosaic_tile_indices(session.shape, dim_z, dim_z2, idx_tuple, z_sel, z2_sel)
    n = len(tiles)
    mosaic_cols = mosaic_grid_cols(session.shape, dim_z, dim_z2, mosaic_cols, z_sel)
    # Reported per slice rather than estimated: each slice faults in roughly the
    # same number of pages, so slice i of n is an honest fraction of the wait.
    # On an array whose display axes are the outer ones this loop is the whole
    # cost — a (224,240,204,6,9) file on a network mount spends 31s here, because
    # every 4 bytes wanted costs a 4096-byte page and the slices between them
    # cover the entire file.
    frames_raw = []
    for i, tile in enumerate(tiles):
        inside = mosaic_tile_in_bounds(session.shape, tile)
        frames_raw.append(extract_slice(session, dim_x, dim_y, tile) if inside else None)
        if progress is not None:
            progress(i + 1, n)
    frames = [None if f is None else apply_complex_mode(f, complex_mode) for f in frames_raw]
    if log_scale:
        frames = [None if f is None else np.log1p(np.abs(f)).astype(np.float32) for f in frames]
    # Blank padding tiles: NaN, so they draw as empty grid and stay out of the window.
    shown = [f for f in frames if f is not None]
    blank = np.full(shown[0].shape, np.nan, dtype=np.float32)
    all_data = np.stack([blank if f is None else f for f in frames])
    window_data = np.stack(shown) if len(shown) < len(frames) else all_data

    if vmin_override is not None and vmax_override is not None:
        vmin, vmax = float(vmin_override), float(vmax_override)
    elif complex_mode == 1 and np.iscomplexobj(session.data):
        vmin, vmax = -float(np.pi), float(np.pi)
    else:
        # One call partitions once for both ends; two calls sorted the whole
        # stack twice (~0.14 s of a 240-slice mosaic step).
        vmin, vmax = (float(v) for v in np.percentile(window_data, [1, 99]))
    if window_out is not None:
        window_out.append((vmin, vmax))

    if mosaic_cols is not None:
        grid, rows, cols = _build_mosaic_grid(all_data, n, cols=mosaic_cols)
    else:
        grid, rows, cols = _build_mosaic_grid(all_data, n)

    # Map to LUT indices in place: a mosaic is tens of millions of pixels, and
    # each full-size temporary of the where/clip/divide chain cost ~50 ms.
    nan_mask = np.isnan(grid)
    if vmax > vmin:
        grid -= vmin
        grid *= 255.0 / (vmax - vmin)
        np.clip(grid, 0, 255, out=grid)
        grid[nan_mask] = 0
    else:
        grid[:] = 0

    _ensure_lut(colormap)
    lut = LUTS.get(colormap, LUTS["gray"])
    rgba = lut_rgba(lut, grid.astype(np.uint8))
    rgba[nan_mask] = [22, 22, 22, 255]
    return rgba


# ---------------------------------------------------------------------------
# Preload (background cache warming)
# ---------------------------------------------------------------------------


def _run_preload(
    session,
    gen,
    dim_x,
    dim_y,
    idx_list,
    colormap,
    dr,
    slice_dim,
    dim_z=-1,
    complex_mode=0,
    log_scale=False,
    dim_z2=-1,
    mosaic_cols=None,
    z_sel=None,
    z2_sel=None,
):
    shape = session.spatial_shape if session.rgb_axis is not None else session.shape
    n = shape[slice_dim]
    H = shape[dim_y]
    W = shape[dim_x]
    if dim_z >= 0:
        nz = len(mosaic_range(shape, dim_z, z_sel))
        mrows, mcols = (
            (len(mosaic_range(shape, dim_z2, z2_sel)), nz) if dim_z2 >= 0
            else (-(-nz // mosaic_cols), mosaic_cols) if mosaic_cols
            else mosaic_shape(nz)
        )
        size_bytes = n * (mrows * H) * (mcols * W) * 4
    else:
        size_bytes = n * H * W * 4

    with session.preload_lock:
        session.preload_total = n
        session.preload_done = 0
        if size_bytes > 500 * 1024 * 1024:
            session.preload_skipped = True
            return
        session.preload_skipped = False

    for i in range(n):
        if session.preload_gen != gen:
            return
        idx = list(idx_list)
        idx[slice_dim] = i
        if dim_z >= 0:
            render_mosaic(
                session,
                dim_x,
                dim_y,
                dim_z,
                tuple(idx),
                colormap,
                dr,
                complex_mode,
                log_scale,
                mosaic_cols=mosaic_cols,
                dim_z2=dim_z2,
                z_sel=z_sel,
                z2_sel=z2_sel,
            )
        else:
            if session.rgb_axis is not None:
                render_rgb_rgba(session, dim_x, dim_y, list(idx))
            else:
                render_rgba(
                    session,
                    dim_x,
                    dim_y,
                    tuple(idx),
                    colormap,
                    dr,
                    complex_mode,
                    log_scale,
                )
        with session.preload_lock:
            session.preload_done = i + 1
        time.sleep(0.005)


__all__ = [
    # LUTs / colormaps
    "LUTS",
    "_mpl_colormaps",
    "_init_luts",
    "_lut_to_gradient_stops",
    "COLORMAP_GRADIENT_STOPS",
    "_ensure_lut",
    "_mpl_colormaps",
    "apply_colormap_rgba",
    # Constants
    "COMPLEX_MODES",
    "REAL_MODES",
    "OVERLAY_COLOR",
    "OVERLAY_ALPHA",
    # Utility
    "mosaic_shape",
    "mosaic_tile_indices",
    "mosaic_grid_cols",
    # Slice extraction
    "_compute_vmin_vmax",
    "extract_slice",
    "apply_complex_mode",
    "_prepare_display",
    # RGB
    "_detect_rgb_axis",
    "_setup_rgb",
    "render_rgb_rgba",
    # Core render
    "render_rgba",
    # Overlay
    "_extract_overlay_mask",
    "_composite_overlay_mask",
    "_overlay_is_label_map",
    "_overlay_base_axes",
    "LABEL_COLORS",
    # Mosaic
    "render_mosaic",
    "parse_mosaic_sel",
    "mosaic_range",
    "mosaic_tile_in_bounds",
    # Preload
    "_run_preload",
]
