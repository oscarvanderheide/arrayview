"""Read/write ~/.arrayview/config.toml for persistent user preferences."""

from __future__ import annotations

import datetime as _datetime
import math
import os
import tempfile
import threading
from copy import deepcopy

CONFIG_PATH = os.path.expanduser("~/.arrayview/config.toml")

_VALID_WINDOW_MODES = {"browser", "vscode", "native", "inline", "none"}
_VALID_ENV_KEYS = {"default", "terminal", "vscode", "jupyter", "ssh", "julia"}
_VALID_THEMES = {"dark", "light"}
_VALID_ORTHO_LAYOUTS = {"horizontal", "big-left"}
_VALID_DIMBAR_MODES = {"compact", "extended"}
_VALID_DIM_MARKERS = {"underline", "slash"}
_VALID_DIM_SIZES = {"inline", "raised", "small"}
_VALID_TURN_ANIMATIONS = {"rotate", "fade"}
_VALID_QMRI_STARTS = {"picker", "straight"}
_VALID_ROI_SHAPES = {"circle", "rect", "freehand", "floodfill"}
# What q opens in qMRI: parameter maps by role, synthetic contrasts by name.
QMRI_START_NAMES = (
    "t1", "t2", "pd", "b1", "db0", "phase",
    "t1w", "t2w", "pdw", "t2flair", "stir", "psir",
)
_CONFIG_LOCK = threading.Lock()

WINDOW_PREFERENCE_OPTIONS = {
    "default": ["native", "browser", "none"],
    "terminal": ["native", "browser", "none"],
    "vscode": ["vscode", "browser", "native", "none"],
    "jupyter": ["inline", "browser", "native", "none"],
    "ssh": ["browser", "none"],
    "julia": ["browser", "native", "none"],
}
BUILTIN_PREFERENCES = {
    "window": {
        "default": "native",
        "terminal": "native",
        "vscode": "vscode",
        "jupyter": "inline",
        "ssh": "browser",
        "julia": "browser",
    },
    "viewer": {
        "theme": "dark",
        "rounded_panes": True,
        "qmri_gapless": False,
        "compare_gapless": False,
        "remember_view": False,
        "ortho_layout": None,
        "ortho_plane_guide": True,
        "dimbar_mode": "compact",
        "dim_marker": "underline",
        "dim_size": "inline",
        "turn_animation": "rotate",
        "qmri_start": "picker",
        "roi_shape": "circle",
    },
}
PREFERENCE_SCHEMA = {
    "window": WINDOW_PREFERENCE_OPTIONS,
    "viewer": {
        "theme": sorted(_VALID_THEMES),
        "rounded_panes": "boolean",
        "qmri_gapless": "boolean",
        "compare_gapless": "boolean",
        "remember_view": "boolean",
        "colormaps": "non-empty list of names",
        "ortho_layout": sorted(_VALID_ORTHO_LAYOUTS),
        "ortho_plane_guide": "boolean",
        "dimbar_mode": sorted(_VALID_DIMBAR_MODES),
        "dim_marker": ["underline", "slash"],
        "dim_size": ["inline", "raised", "small"],
        "turn_animation": sorted(_VALID_TURN_ANIMATIONS),
        "qmri_start": sorted(_VALID_QMRI_STARTS),
        "qmri_maps": "non-empty list of names",
        "roi_shape": ["circle", "rect", "freehand", "floodfill"],
    },
    "nninteractive": {"url": "string"},
}


class MalformedConfigError(ValueError):
    """Raised when an update would overwrite an unreadable config file."""


class InvalidPreferenceError(ValueError):
    """Raised when an update contains an unknown or invalid preference."""


def _load_config_strict() -> dict:
    if not os.path.isfile(CONFIG_PATH):
        return {}
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            parsed = _parse_toml(f.read())
    except Exception as exc:
        raise MalformedConfigError("The existing config.toml is malformed") from exc
    if not isinstance(parsed, dict):
        raise MalformedConfigError("The existing config.toml is not a TOML table")
    return parsed


def load_config() -> dict:
    """Load config from TOML file. Returns {} on missing/malformed file."""
    try:
        return _load_config_strict()
    except MalformedConfigError:
        return {}


def save_config(config: dict) -> None:
    """Atomically write a config dict to its TOML file."""
    folder = os.path.dirname(CONFIG_PATH)
    if folder:
        os.makedirs(folder, exist_ok=True)
    payload = _dump_toml(config)
    fd, temp_path = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=folder or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, CONFIG_PATH)
    except Exception:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
        raise


def _normalized_string(value, allowed: set[str], label: str) -> str:
    if not isinstance(value, str) or value.strip().lower() not in allowed:
        raise InvalidPreferenceError(f"{label} must be one of: {', '.join(sorted(allowed))}")
    return value.strip().lower()


def _validate_preference(section: str, key: str, value):
    if section == "window" and key in _VALID_ENV_KEYS:
        return _normalized_string(
            value, set(WINDOW_PREFERENCE_OPTIONS[key]), f"window.{key}"
        )
    if section == "viewer" and key == "theme":
        return _normalized_string(value, _VALID_THEMES, "viewer.theme")
    if section == "viewer" and key in (
        "rounded_panes", "qmri_gapless", "compare_gapless", "remember_view", "ortho_plane_guide",
    ):
        if not isinstance(value, bool):
            raise InvalidPreferenceError(f"viewer.{key} must be a boolean")
        return value
    if section == "viewer" and key == "colormaps":
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(item, str) and item.strip() for item in value)
        ):
            raise InvalidPreferenceError("viewer.colormaps must be a non-empty list of names")
        normalized = [item.strip() for item in value]
        if len(set(normalized)) != len(normalized):
            raise InvalidPreferenceError("viewer.colormaps must not contain duplicates")
        return normalized
    if section == "viewer" and key == "ortho_layout":
        return _normalized_string(value, _VALID_ORTHO_LAYOUTS, "viewer.ortho_layout")
    if section == "viewer" and key == "dimbar_mode":
        return _normalized_string(value, _VALID_DIMBAR_MODES, "viewer.dimbar_mode")
    if section == "viewer" and key == "dim_marker":
        return _normalized_string(value, _VALID_DIM_MARKERS, "viewer.dim_marker")
    if section == "viewer" and key == "dim_size":
        return _normalized_string(value, _VALID_DIM_SIZES, "viewer.dim_size")
    if section == "viewer" and key == "turn_animation":
        return _normalized_string(value, _VALID_TURN_ANIMATIONS, "viewer.turn_animation")
    if section == "viewer" and key == "qmri_start":
        return _normalized_string(value, _VALID_QMRI_STARTS, "viewer.qmri_start")
    if section == "viewer" and key == "roi_shape":
        return _normalized_string(value, _VALID_ROI_SHAPES, "viewer.roi_shape")
    if section == "viewer" and key == "qmri_maps":
        if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
            raise InvalidPreferenceError("viewer.qmri_maps must be a non-empty list of names")
        normalized = list(dict.fromkeys(v.strip().lower() for v in value))
        unknown = [v for v in normalized if v not in QMRI_START_NAMES]
        if unknown:
            raise InvalidPreferenceError(
                f"viewer.qmri_maps: unknown {', '.join(unknown)}; use {', '.join(QMRI_START_NAMES)}"
            )
        return normalized
    if section == "nninteractive" and key == "url":
        if not isinstance(value, str) or not value.strip():
            raise InvalidPreferenceError("nninteractive.url must be a non-empty string")
        return value.strip()
    raise InvalidPreferenceError(f"Unknown preference: {section}.{key}")


def update_preferences(changes: dict) -> dict:
    """Validate and merge preferences into the latest config on disk.

    ``None`` removes a known preference, restoring its built-in default.
    Unknown config sections and keys already on disk are preserved.
    """
    if not isinstance(changes, dict) or not changes:
        raise InvalidPreferenceError("Preference changes must be a non-empty object")
    validated: dict[str, dict] = {}
    for section, values in changes.items():
        if section not in PREFERENCE_SCHEMA or not isinstance(values, dict):
            raise InvalidPreferenceError(f"Unknown preference section: {section}")
        if not values:
            raise InvalidPreferenceError(f"Preference section is empty: {section}")
        validated[section] = {}
        for key, value in values.items():
            if key not in PREFERENCE_SCHEMA[section]:
                raise InvalidPreferenceError(f"Unknown preference: {section}.{key}")
            validated[section][key] = None if value is None else _validate_preference(section, key, value)

    with _CONFIG_LOCK:
        config = _load_config_strict()
        merged = deepcopy(config)
        for section, values in validated.items():
            target = merged.get(section)
            if target is None:
                target = {}
                merged[section] = target
            if not isinstance(target, dict):
                raise MalformedConfigError(f"Config section [{section}] is not a table")
            for key, value in values.items():
                if value is None:
                    target.pop(key, None)
                else:
                    target[key] = value
            if not target:
                merged.pop(section, None)
        save_config(merged)
        return merged


def get_preferences() -> dict:
    """Return only supported preferences currently present in the config."""
    config = load_config()
    result: dict[str, dict] = {}
    for section, keys in PREFERENCE_SCHEMA.items():
        source = config.get(section)
        if not isinstance(source, dict):
            continue
        selected = {key: source[key] for key in keys if key in source}
        if selected:
            result[section] = selected
    return result


def get_viewer_colormaps() -> list[str] | None:
    """Return user-configured colormap cycle list, or None if not configured."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    colormaps = viewer_cfg.get("colormaps")
    if isinstance(colormaps, list) and all(isinstance(c, str) for c in colormaps) and colormaps:
        return colormaps
    return None


def get_viewer_theme() -> str | None:
    """Return user-configured default theme name, or None if not configured."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    theme = viewer_cfg.get("theme")
    if isinstance(theme, str) and theme.strip().lower() in _VALID_THEMES:
        return theme.strip().lower()
    return None


def get_viewer_rounded_panes() -> bool | None:
    """Return user-configured default for rounded panes, or None if not configured."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    val = viewer_cfg.get("rounded_panes")
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
    return None


def get_viewer_qmri_gapless() -> bool:
    """Whether qMRI maps are laid out touching, with no space between them."""
    viewer_cfg = load_config().get("viewer", {})
    return isinstance(viewer_cfg, dict) and viewer_cfg.get("qmri_gapless") is True


def get_viewer_compare_gapless() -> bool:
    """Whether arrays compared side by side touch, with no space between them."""
    viewer_cfg = load_config().get("viewer", {})
    return isinstance(viewer_cfg, dict) and viewer_cfg.get("compare_gapless") is True


def get_viewer_ortho_plane_guide() -> bool:
    """Whether ortho view shows the small box with the three slice planes."""
    viewer_cfg = load_config().get("viewer", {})
    val = viewer_cfg.get("ortho_plane_guide") if isinstance(viewer_cfg, dict) else None
    if isinstance(val, str):
        return val.strip().lower() not in ("false", "0", "no", "off")
    return val is not False


def get_viewer_remember_view() -> bool:
    """Whether reopening a file brings back the view it was last left in."""
    viewer_cfg = load_config().get("viewer", {})
    val = viewer_cfg.get("remember_view") if isinstance(viewer_cfg, dict) else None
    # `arrayview config set` stores the word "true"; the Preferences menu a boolean.
    return val is True or (isinstance(val, str) and val.strip().lower() in ("true", "1", "yes", "on"))


def get_viewer_ortho_layout() -> str | None:
    """Return the preferred initial ortho-view layout."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    value = viewer_cfg.get("ortho_layout")
    return value.strip().lower() if isinstance(value, str) and value.strip().lower() in _VALID_ORTHO_LAYOUTS else None


def get_viewer_dimbar_mode() -> str | None:
    """Return the preferred initial dimbar mode."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    value = viewer_cfg.get("dimbar_mode")
    return value.strip().lower() if isinstance(value, str) and value.strip().lower() in _VALID_DIMBAR_MODES else None


def get_viewer_dim_marker() -> str | None:
    """Return how the extended dimbar marks the slice: underline or filling slash."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    value = viewer_cfg.get("dim_marker")
    return value.strip().lower() if isinstance(value, str) and value.strip().lower() in _VALID_DIM_MARKERS else None


def get_viewer_dim_size() -> str | None:
    """Return how the extended dimbar writes each dim's size: inline, raised or small."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    value = viewer_cfg.get("dim_size")
    return value.strip().lower() if isinstance(value, str) and value.strip().lower() in _VALID_DIM_SIZES else None


def get_viewer_turn_animation() -> str | None:
    """Return the preferred animation for r / t / o (rotate or fade)."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    value = viewer_cfg.get("turn_animation")
    return value.strip().lower() if isinstance(value, str) and value.strip().lower() in _VALID_TURN_ANIMATIONS else None


def get_viewer_qmri_start() -> str | None:
    """Return what q does outside qMRI: "picker" (ask first) or "straight"."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    value = viewer_cfg.get("qmri_start")
    return value.strip().lower() if isinstance(value, str) and value.strip().lower() in _VALID_QMRI_STARTS else None


def get_viewer_roi_shape() -> str | None:
    """Return the shape ROI mode starts with (circle, rect, freehand, floodfill)."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    value = viewer_cfg.get("roi_shape")
    return value.strip().lower() if isinstance(value, str) and value.strip().lower() in _VALID_ROI_SHAPES else None


def get_viewer_qmri_maps() -> list[str] | None:
    """Return the maps / contrasts q starts qMRI with (known names only), or None."""
    viewer_cfg = load_config().get("viewer", {})
    if not isinstance(viewer_cfg, dict):
        return None
    value = viewer_cfg.get("qmri_maps")
    if isinstance(value, str):  # `arrayview config set viewer.qmri_maps t1,t2,pd`
        value = value.split(",")
    if not isinstance(value, list):
        return None
    names = [v.strip().lower() for v in value if isinstance(v, str) and v.strip().lower() in QMRI_START_NAMES]
    return list(dict.fromkeys(names)) or None


def get_nninteractive_url() -> str | None:
    """Return configured nnInteractive server URL, or None."""
    env_val = os.environ.get("ARRAYVIEW_NNINTERACTIVE_URL", "").strip()
    if env_val:
        return env_val
    nn_cfg = load_config().get("nninteractive", {})
    if isinstance(nn_cfg, dict):
        url = nn_cfg.get("url")
        if isinstance(url, str) and url.strip():
            return url.strip()
    return None


def get_window_default(environment: str) -> str | None:
    """Return the user's preferred window mode for the given environment."""
    env_val = os.environ.get("ARRAYVIEW_WINDOW", "").strip().lower()
    if env_val:
        return env_val if env_val in _VALID_WINDOW_MODES else None
    window_cfg = load_config().get("window", {})
    if not isinstance(window_cfg, dict):
        return None
    val = window_cfg.get(environment) or window_cfg.get("default")
    if isinstance(val, str) and val.strip().lower() in _VALID_WINDOW_MODES:
        return val.strip().lower()
    return None


def _parse_toml(text: str) -> dict:
    import tomllib

    return tomllib.loads(text)


def _toml_key(value: str) -> str:
    if value and all(
        char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for char in value
    ):
        return value
    return _toml_string(value)


def _toml_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    escaped = escaped.replace("\b", "\\b").replace("\t", "\\t").replace("\n", "\\n")
    escaped = escaped.replace("\f", "\\f").replace("\r", "\\r")
    return f'"{escaped}"'


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value).lower()
        return repr(value)
    if isinstance(value, (_datetime.datetime, _datetime.date, _datetime.time)):
        return value.isoformat()
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _dump_toml(config: dict) -> str:
    """Serialize nested dictionaries and scalar/list TOML values."""
    lines: list[str] = []

    def emit_table(path: tuple[str, ...], table: dict) -> None:
        scalar_items = [(key, value) for key, value in table.items() if not isinstance(value, dict)]
        child_items = [(key, value) for key, value in table.items() if isinstance(value, dict)]
        if path:
            lines.append("[" + ".".join(_toml_key(part) for part in path) + "]")
        for key, value in scalar_items:
            lines.append(f"{_toml_key(str(key))} = {_toml_value(value)}")
        if path and (scalar_items or not child_items):
            lines.append("")
        for key, value in child_items:
            emit_table((*path, str(key)), value)

    if not isinstance(config, dict):
        raise TypeError("Config must be a dictionary")
    root_scalars = {key: value for key, value in config.items() if not isinstance(value, dict)}
    root_tables = {key: value for key, value in config.items() if isinstance(value, dict)}
    for key, value in root_scalars.items():
        lines.append(f"{_toml_key(str(key))} = {_toml_value(value)}")
    if root_scalars and root_tables:
        lines.append("")
    for key, value in root_tables.items():
        emit_table((str(key),), value)
    return "\n".join(lines).rstrip() + ("\n" if lines else "")
