"""File-manager "Open With" integration (``arrayview --install-desktop``).

Everything is per-user: no admin rights, nothing outside the home folder.
ArrayView is only *offered* for array files; it never takes over double-click
from an application that already had it.

Stdlib only -- this runs before any heavy import.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

APP_NAME = "ArrayView"

# Single-suffix extensions every OS can match directly.
_EXTENSIONS = (
    "npy", "npz", "nii", "mat", "h5", "hdf5", "tif", "tiff",
    "pt", "pth", "gipl", "dcm",
)
# Windows and Finder only see the last suffix, so .nii.gz / .gipl.gz can only
# be reached by registering plain .gz there.
_LAST_SUFFIX_ONLY = (*_EXTENSIONS, "gz")

_ICON = Path(__file__).with_name("_icon.png")


def _say(msg: str) -> None:
    print(f"[ArrayView] {msg}")


def _python() -> str:
    return os.path.abspath(sys.executable)


def _warn_if_ephemeral() -> None:
    prefix = sys.prefix.replace("\\", "/")
    if "/archive-v" in prefix or "/.cache/" in prefix or "/Caches/" in prefix:
        _say(
            "Warning: this ArrayView runs from a temporary environment "
            f"({sys.prefix}). The menu entry will break when that is cleaned "
            "up. Install ArrayView permanently (e.g. 'uv tool install "
            "arrayview') and run --install-desktop from there."
        )


def _run(cmd: list[str]) -> str | None:
    """Run *cmd*; return stdout, or None if missing/failed."""
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


# ── Linux / freedesktop ──────────────────────────────────────────────────────

_DESKTOP_ID = "arrayview.desktop"
_MIME_PREFIX = "application/x-arrayview-"

# (mime type, comment, globs, parent type or None)
_OWN_TYPES = (
    (_MIME_PREFIX + "npy", "NumPy array", ("*.npy",), None),
    (_MIME_PREFIX + "npz", "NumPy array archive", ("*.npz",), "application/zip"),
    (_MIME_PREFIX + "nifti", "NIfTI image", ("*.nii",), None),
    (
        _MIME_PREFIX + "gz",
        "Compressed medical image",
        ("*.nii.gz", "*.gipl.gz"),
        "application/gzip",
    ),
    (_MIME_PREFIX + "gipl", "GIPL image", ("*.gipl",), None),
    (_MIME_PREFIX + "torch", "PyTorch tensor file", ("*.pt", "*.pth"), None),
    (_MIME_PREFIX + "mat", "MATLAB data file", ("*.mat",), None),
)
# Types the desktop already knows; ArrayView is added as one more option.
_SYSTEM_TYPES = (
    "application/x-hdf",
    "application/x-hdf5",
    "image/tiff",
    "application/dicom",
    "application/x-matlab-data",
    "application/x-numpy-data",
)


def _xdg_data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def _xdg_config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


def _linux_paths() -> dict[str, Path]:
    data = _xdg_data_home()
    return {
        "desktop": data / "applications" / _DESKTOP_ID,
        "mime": data / "mime" / "packages" / "arrayview.xml",
        "icon": data / "icons" / "hicolor" / "512x512" / "apps" / "arrayview.png",
    }


def _desktop_exec_quote(arg: str) -> str:
    for ch in ("\\", '"', "`", "$"):
        arg = arg.replace(ch, "\\" + ch)
    return f'"{arg}"'.replace("%", "%%")


def _current_default(mime: str) -> str:
    out = _run(["xdg-mime", "query", "default", mime])
    return (out or "").strip()


def _mime_xml() -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">',
    ]
    for mime, comment, globs, parent in _OWN_TYPES:
        lines.append(f'  <mime-type type="{mime}">')
        lines.append(f"    <comment>{comment}</comment>")
        if parent:
            lines.append(f'    <sub-class-of type="{parent}"/>')
        # weight 60 beats the default 50 of any generic system glob
        lines.extend(f'    <glob pattern="{g}" weight="60"/>' for g in globs)
        lines.append("  </mime-type>")
    lines.append("</mime-info>")
    return "\n".join(lines) + "\n"


def _install_linux() -> None:
    paths = _linux_paths()
    data = _xdg_data_home()

    # Remember who opens these on double-click today, before we register.
    keep: dict[str, str] = {}
    for mime in _SYSTEM_TYPES:
        cur = _current_default(mime)
        if cur and cur != _DESKTOP_ID:
            keep[mime] = cur
    for mime, _c, _g, parent in _OWN_TYPES:
        cur = _current_default(mime) or (parent and _current_default(parent)) or ""
        if cur and cur != _DESKTOP_ID:
            keep[mime] = cur

    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    paths["mime"].write_text(_mime_xml(), encoding="utf-8")
    if _ICON.is_file():
        shutil.copyfile(_ICON, paths["icon"])

    mimes = [t[0] for t in _OWN_TYPES] + list(_SYSTEM_TYPES)
    paths["desktop"].write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={APP_NAME}\n"
        "GenericName=Array Viewer\n"
        "Comment=View multi-dimensional arrays\n"
        f"Exec={_desktop_exec_quote(_python())} -m arrayview %F\n"
        "Icon=arrayview\n"
        "Terminal=false\n"
        # Right-click only: no entry in the application menu.
        "NoDisplay=true\n"
        "Categories=Science;Viewer;\n"
        f"MimeType={';'.join(mimes)};\n",
        encoding="utf-8",
    )

    if _run(["update-mime-database", str(data / "mime")]) is None:
        _say(
            "Could not refresh the file-type list (update-mime-database not "
            "found). .npy/.nii files may only show ArrayView under "
            "'Open With -> Other Application'."
        )
    _run(["update-desktop-database", str(data / "applications")])

    # Pin the previous double-click application so we do not take it over.
    for mime, app in keep.items():
        _run(["xdg-mime", "default", app, mime])

    _say(f"Added '{APP_NAME}' to the right-click 'Open With' menu.")
    _say("If it does not show up yet, close and reopen the file manager.")


def _strip_mimeapps_pins() -> None:
    f = _xdg_config_home() / "mimeapps.list"
    try:
        lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    except OSError:
        return
    kept = [ln for ln in lines if not ln.startswith(_MIME_PREFIX)]
    if len(kept) != len(lines):
        f.write_text("".join(kept), encoding="utf-8")


def _uninstall_linux() -> None:
    data = _xdg_data_home()
    removed = False
    for p in _linux_paths().values():
        if p.exists():
            p.unlink()
            removed = True
    _strip_mimeapps_pins()
    _run(["update-mime-database", str(data / "mime")])
    _run(["update-desktop-database", str(data / "applications")])
    _say(
        f"Removed '{APP_NAME}' from the right-click menu."
        if removed
        else "Nothing to remove."
    )


# ── Windows ──────────────────────────────────────────────────────────────────

_WIN_PROGID = "ArrayView.Array"
_WIN_CLASSES = r"Software\Classes"


def _win_command() -> tuple[str, str | None]:
    """Return (command line, exe basename for the Applications key or None)."""
    bindir = Path(_python()).parent
    for cand in (bindir / "arrayview-gui.exe", bindir / "Scripts" / "arrayview-gui.exe"):
        if cand.is_file():
            return f'"{cand}" "%1"', cand.name
    pyw = bindir / "pythonw.exe"
    exe = pyw if pyw.is_file() else Path(_python())
    return f'"{exe}" -m arrayview "%1"', None


def _win_delete_tree(winreg, root, path: str) -> bool:
    try:
        with winreg.OpenKey(root, path, 0, winreg.KEY_ALL_ACCESS) as key:
            while True:
                try:
                    sub = winreg.EnumKey(key, 0)
                except OSError:
                    break
                _win_delete_tree(winreg, root, path + "\\" + sub)
        winreg.DeleteKey(root, path)
        return True
    except OSError:
        return False


def _win_notify() -> None:
    try:
        import ctypes

        # SHCNE_ASSOCCHANGED, SHCNF_IDLIST
        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
    except Exception:
        pass


def _install_windows() -> None:
    import winreg

    root = winreg.HKEY_CURRENT_USER
    command, app_exe = _win_command()

    def set_default(path: str, value: str) -> None:
        with winreg.CreateKey(root, path) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, value)

    progid = f"{_WIN_CLASSES}\\{_WIN_PROGID}"
    set_default(progid, "Array file")
    set_default(progid + r"\shell\open\command", command)
    with winreg.CreateKey(root, progid + r"\Application") as key:
        winreg.SetValueEx(key, "ApplicationName", 0, winreg.REG_SZ, APP_NAME)

    if app_exe:
        app = f"{_WIN_CLASSES}\\Applications\\{app_exe}"
        with winreg.CreateKey(root, app) as key:
            winreg.SetValueEx(key, "FriendlyAppName", 0, winreg.REG_SZ, APP_NAME)
        set_default(app + r"\shell\open\command", command)
        with winreg.CreateKey(root, app + r"\SupportedTypes") as key:
            for ext in _LAST_SUFFIX_ONLY:
                winreg.SetValueEx(key, "." + ext, 0, winreg.REG_SZ, "")

    for ext in _LAST_SUFFIX_ONLY:
        with winreg.CreateKey(
            root, f"{_WIN_CLASSES}\\.{ext}\\OpenWithProgids"
        ) as key:
            winreg.SetValueEx(key, _WIN_PROGID, 0, winreg.REG_NONE, b"")

    _win_notify()
    _say(f"Added '{APP_NAME}' to the right-click 'Open with' menu.")


def _uninstall_windows() -> None:
    import winreg

    root = winreg.HKEY_CURRENT_USER
    removed = _win_delete_tree(winreg, root, f"{_WIN_CLASSES}\\{_WIN_PROGID}")
    _win_delete_tree(
        winreg, root, f"{_WIN_CLASSES}\\Applications\\arrayview-gui.exe"
    )
    for ext in _LAST_SUFFIX_ONLY:
        try:
            with winreg.OpenKey(
                root,
                f"{_WIN_CLASSES}\\.{ext}\\OpenWithProgids",
                0,
                winreg.KEY_SET_VALUE,
            ) as key:
                winreg.DeleteValue(key, _WIN_PROGID)
        except OSError:
            pass
    _win_notify()
    _say(
        f"Removed '{APP_NAME}' from the right-click menu."
        if removed
        else "Nothing to remove."
    )


# ── macOS ────────────────────────────────────────────────────────────────────

_MAC_BUNDLE_ID = "io.github.arrayview.openwith"
_LSREGISTER = (
    "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
    "LaunchServices.framework/Support/lsregister"
)


def _mac_app() -> Path:
    return Path.home() / "Applications" / f"{APP_NAME}.app"


def _applescript_string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _mac_set_icon(app: Path, name: str) -> bool:
    """Replace the applet's script icon with the ArrayView logo."""
    import tempfile

    if not _ICON.is_file():
        return False
    resources = app / "Contents" / "Resources"
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "arrayview.iconset"
        iconset.mkdir()
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                px = size * scale
                if px > 512:  # source is 512 px; do not upscale
                    continue
                name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
                if _run(["sips", "-z", str(px), str(px), str(_ICON),
                         "--out", str(iconset / name)]) is None:
                    return False
        icns = Path(tmp) / f"{name}.icns"
        if _run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns)]) is None:
            return False
        shutil.copyfile(icns, resources / f"{name}.icns")
    (resources / "Assets.car").unlink(missing_ok=True)
    return True


def _install_macos() -> None:
    import plistlib

    app = _mac_app()
    app.parent.mkdir(parents=True, exist_ok=True)
    if app.exists():
        shutil.rmtree(app)

    # Finder hands files to an app as an "open" event, not as arguments, so
    # the wrapper has to be a droplet that forwards them.
    script = (
        "on open theFiles\n"
        '    set args to ""\n'
        "    repeat with f in theFiles\n"
        '        set args to args & " " & quoted form of POSIX path of f\n'
        "    end repeat\n"
        f"    set py to quoted form of {_applescript_string(_python())}\n"
        '    do shell script py & " -m arrayview" & args & '
        '" > /dev/null 2>&1 &"\n'
        "end open\n"
    )
    try:
        res = subprocess.run(
            ["osacompile", "-o", str(app), "-e", script],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except OSError as exc:
        _say(f"Could not build the wrapper app: {exc}")
        sys.exit(1)
    if res.returncode != 0:
        _say(f"Could not build the wrapper app: {res.stderr.strip()}")
        sys.exit(1)

    plist_path = app / "Contents" / "Info.plist"
    with plist_path.open("rb") as fh:
        info = plistlib.load(fh)
    # osacompile names the icon "droplet" for an on-open script; overwrite
    # whichever one the bundle points at. Finder draws the app icon on the
    # document page of handled files.
    icon_name = str(info.get("CFBundleIconFile") or "droplet").removesuffix(".icns")
    has_icon = _mac_set_icon(app, icon_name)
    if has_icon:
        info["CFBundleIconFile"] = icon_name
        info.pop("CFBundleIconName", None)  # would select Assets.car instead
    info["CFBundleIdentifier"] = _MAC_BUNDLE_ID
    info["CFBundleName"] = APP_NAME
    info["CFBundleDisplayName"] = APP_NAME
    info["LSUIElement"] = True  # no Dock icon for the half-second it runs
    doc_type = {
        "CFBundleTypeName": "Array file",
        "CFBundleTypeRole": "Viewer",
        # Alternate: offered in Open With, never the double-click default.
        "LSHandlerRank": "Alternate",
        "CFBundleTypeExtensions": [*_LAST_SUFFIX_ONLY, "nii.gz", "gipl.gz"],
    }
    if has_icon:
        # Full-size logo as the file icon instead of a small badge on a
        # blank page. Only shows where ArrayView is the double-click app.
        doc_type["CFBundleTypeIconFile"] = icon_name
    info["CFBundleDocumentTypes"] = [doc_type]
    with plist_path.open("wb") as fh:
        plistlib.dump(info, fh)

    # Editing Info.plist invalidates the applet's signature; re-sign ad hoc.
    _run(["codesign", "--force", "--deep", "--sign", "-", str(app)])
    _run([_LSREGISTER, "-f", str(app)])

    _say(f"Created {app}")
    _say(f"'{APP_NAME}' is now in Finder's right-click 'Open With' menu.")


def _uninstall_macos() -> None:
    app = _mac_app()
    if not app.exists():
        _say("Nothing to remove.")
        return
    _run([_LSREGISTER, "-u", str(app)])
    shutil.rmtree(app)
    _say(f"Removed '{APP_NAME}' from the right-click menu.")


# ── Entry points ─────────────────────────────────────────────────────────────


def install_desktop() -> None:
    """Offer ArrayView in the file manager's right-click "Open With" menu."""
    _warn_if_ephemeral()
    if sys.platform == "win32":
        _install_windows()
    elif sys.platform == "darwin":
        _install_macos()
    else:
        _install_linux()
    _say("Undo with: arrayview --uninstall-desktop")


def uninstall_desktop() -> None:
    """Remove everything :func:`install_desktop` wrote."""
    if sys.platform == "win32":
        _uninstall_windows()
    elif sys.platform == "darwin":
        _uninstall_macos()
    else:
        _uninstall_linux()
