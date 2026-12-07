"""Names for overlay masks and the labels inside them.

Order, first hit wins:
  1. names the user typed in the viewer (saved per mask file in
     ~/.arrayview/mask_names.json; in-memory arrays keep them on the session)
  2. names given from Python (view(overlay={"tumour": seg}, overlay_labels=...))
  3. label names from a dataset.json (Medical Segmentation Decathlon / nnU-Net)
     in the mask's folder or up to three folders above, or in a subfolder of
     one of those (only when it is the sole one there)
  4. the mask's file name, minus extension and the part it shares with the
     base image's file name (BRATS_001_seg on BRATS_001_flair -> "seg")
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from functools import lru_cache

MASK_NAMES_PATH = os.path.expanduser("~/.arrayview/mask_names.json")
_MAX_ENTRIES = 500
_DATASET_JSON_LEVELS = 3
_BESIDE_MAX_SUBDIRS = 16
_LOCK = threading.Lock()

_EXTENSIONS = (
    ".nii.gz", ".nii", ".npy", ".npz", ".mat", ".h5", ".hdf5", ".mha", ".mhd",
    ".nrrd", ".gipl", ".dcm", ".tif", ".tiff", ".png", ".zarr", ".pt", ".pth",
)
_SEPARATORS = "_-. "


def _collection_files(session) -> list[str]:
    """Case files behind a --match / directory collection mask (no single filepath)."""
    matrix = getattr(getattr(session, "data", None), "_file_matrix", None)
    if not isinstance(matrix, (list, tuple)):
        return []
    out = []
    for row in matrix:
        for path in row if isinstance(row, (list, tuple)) else [row]:
            if isinstance(path, str) and path:
                out.append(path)
    return out


def _store_key(session) -> str | None:
    """Real path of the mask's file; None for arrays with no file to remember.

    A collection mask is remembered by the folder holding all its cases plus
    its role name, so a rename carries over every case.
    """
    filepath = getattr(session, "filepath", None)
    if not filepath:
        files = _collection_files(session)
        if not files:
            return None
        try:
            root = os.path.realpath(os.path.commonpath([os.path.dirname(f) for f in files]))
        except (OSError, ValueError):
            return None
        return f"{root}#collection:{getattr(session, 'name', '')}"
    try:
        path = os.path.realpath(str(filepath))
    except (OSError, ValueError):
        return None
    # view(overlay=array) goes through a temp file that is gone by now.
    if not os.path.exists(path):
        return None
    array_key = getattr(session, "array_key", None)
    return f"{path}#{array_key}" if array_key else path


def _load_store() -> dict:
    try:
        with open(MASK_NAMES_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_store(entries: dict) -> None:
    folder = os.path.dirname(MASK_NAMES_PATH)
    os.makedirs(folder, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".mask_names.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=1)
        os.replace(temp_path, MASK_NAMES_PATH)
    except Exception:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
        raise


def _clean_labels(labels) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(labels, dict):
        return out
    for value, name in labels.items():
        try:
            key = str(int(float(value)))
        except (TypeError, ValueError):
            continue
        if isinstance(name, str):
            out[key] = name.strip()
    return out


def _strip_extension(name: str) -> str:
    low = name.lower()
    for ext in _EXTENSIONS:
        if low.endswith(ext) and len(name) > len(ext):
            return name[: -len(ext)]
    return name


def _trim_shared(name: str, other: str) -> str:
    """Drop the leading/trailing part ``name`` shares with ``other``, cut at separators."""
    if not name or not other or name == other:
        return name
    n = 0
    while n < min(len(name), len(other)) and name[n] == other[n]:
        n += 1
    # Back off to just after a separator so "case12_seg" vs "case1_t1" keeps "case12_seg".
    cut = n
    if n == len(other) and n < len(name) and name[n] in _SEPARATORS:
        cut = n + 1
    while cut > 0 and name[cut - 1] not in _SEPARATORS:
        cut -= 1
    trimmed = name[cut:]
    m = 0
    while m < min(len(trimmed), len(other)) and trimmed[-1 - m] == other[-1 - m]:
        m += 1
    end = len(trimmed) - m
    while end < len(trimmed) and trimmed[end] not in _SEPARATORS:
        end += 1
    trimmed = trimmed[:end].strip(_SEPARATORS)
    return trimmed or name


def _file_derived(session) -> bool:
    """True when the session's name is just its file name (no name was given)."""
    filepath = getattr(session, "filepath", None)
    name = getattr(session, "name", None)
    if not (filepath and name):
        return False
    base = os.path.basename(str(filepath).rstrip(os.sep))
    return name in (base, _strip_extension(base))


def _base_stem(base) -> str:
    if base is None:
        return ""
    if _file_derived(base):
        return _strip_extension(str(base.name))
    return ""


def _parse_dataset_labels(labels) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(labels, dict):
        return out
    for k, v in labels.items():
        # MSD: {"1": "edema"}; nnU-Net v2: {"edema": 1} (lists are region unions: skip).
        if isinstance(v, str):
            value, name = k, v
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            value, name = v, k
        else:
            continue
        try:
            value = int(float(value))
        except (TypeError, ValueError):
            continue
        if value == 0 or not str(name).strip():
            continue
        out[str(value)] = str(name).strip()
    return out


@lru_cache(maxsize=256)
def _dataset_json_labels_in(folder: str) -> dict[str, str] | None:
    path = os.path.join(folder, "dataset.json")
    try:
        if os.path.getsize(path) > 64 * 1024 * 1024:
            return None
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    labels = _parse_dataset_labels(data.get("labels") if isinstance(data, dict) else None)
    return labels or None


@lru_cache(maxsize=256)
def _dataset_json_labels_beside(folder: str) -> dict[str, str] | None:
    """A dataset.json one folder down, e.g. cases/ next to Task01_BrainTumour/.

    Only in small folders (no listing of a folder of hundreds of cases) and
    only when exactly one subfolder has one, so the match is not a guess.
    """
    try:
        with os.scandir(folder) as it:
            subdirs = []
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    subdirs.append(entry.path)
                    if len(subdirs) > _BESIDE_MAX_SUBDIRS:
                        return None
    except OSError:
        return None
    hits = [found for sub in subdirs if (found := _dataset_json_labels_in(sub))]
    return hits[0] if len(hits) == 1 else None


def dataset_json_labels(filepath: str | None) -> dict[str, str]:
    if not filepath:
        return {}
    try:
        path = os.path.realpath(str(filepath))
    except (OSError, ValueError):
        return {}
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    for _ in range(_DATASET_JSON_LEVELS + 1):
        found = _dataset_json_labels_in(folder) or _dataset_json_labels_beside(folder)
        if found:
            return dict(found)
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    return {}


def resolve(session, base=None) -> dict:
    """{"name": mask name, "labels": {"1": "edema", ...}} for an overlay session."""
    if _file_derived(session):
        stem = _strip_extension(str(session.name))
        name = _trim_shared(stem, _base_stem(base))
    else:
        name = str(getattr(session, "name", "") or "")

    source = getattr(session, "filepath", None) or next(iter(_collection_files(session)), None)
    labels = dataset_json_labels(source)
    labels.update(_clean_labels(getattr(session, "mask_label_names", None)))

    given = getattr(session, "mask_given_name", None)
    if isinstance(given, str) and given.strip():
        name = given.strip()

    saved = getattr(session, "mask_user_names", None)
    key = _store_key(session)
    if key is not None:
        with _LOCK:
            entry = _load_store().get(key)
        if isinstance(entry, dict):
            saved = entry
    if isinstance(saved, dict):
        if isinstance(saved.get("name"), str) and saved["name"].strip():
            name = saved["name"].strip()
        for value, label_name in _clean_labels(saved.get("labels")).items():
            if label_name:
                labels[value] = label_name
            else:
                labels.pop(value, None)
    return {"name": name, "labels": labels}


def set_names(session, name=None, labels=None, *, persist: bool = True, base=None) -> dict:
    """Store names typed in the viewer (or given from Python with persist=False).

    ``name`` None leaves the mask name alone; "" resets it. A label mapped to ""
    resets that label to its automatic name.
    """
    labels = _clean_labels(labels or {})
    if not persist:
        if isinstance(name, str) and name.strip():
            session.mask_given_name = name.strip()
        if labels:
            current = dict(getattr(session, "mask_label_names", None) or {})
            current.update(labels)
            session.mask_label_names = current
        return resolve(session, base)

    key = _store_key(session)
    if key is None:
        entry = dict(getattr(session, "mask_user_names", None) or {})
        _merge_entry(entry, name, labels)
        session.mask_user_names = entry
        return resolve(session, base)

    with _LOCK:
        entries = _load_store()
        entry = entries.get(key) if isinstance(entries.get(key), dict) else {}
        _merge_entry(entry, name, labels)
        entry["updated"] = time.time()
        if entry.get("name") or entry.get("labels"):
            entries[key] = entry
        else:
            entries.pop(key, None)
        if len(entries) > _MAX_ENTRIES:
            oldest = sorted(
                entries,
                key=lambda k: entries[k].get("updated", 0) if isinstance(entries[k], dict) else 0,
            )
            for stale in oldest[: len(entries) - _MAX_ENTRIES]:
                entries.pop(stale, None)
        _save_store(entries)
    return resolve(session, base)


def _merge_entry(entry: dict, name, labels: dict[str, str]) -> None:
    if isinstance(name, str):
        if name.strip():
            entry["name"] = name.strip()
        else:
            entry.pop("name", None)
    if labels:
        stored = dict(entry.get("labels") or {})
        for value, label_name in labels.items():
            if label_name:
                stored[value] = label_name
            else:
                stored.pop(value, None)
        if stored:
            entry["labels"] = stored
        else:
            entry.pop("labels", None)

