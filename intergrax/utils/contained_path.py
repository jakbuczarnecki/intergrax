# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Filesystem containment: refuse any relative path that can leave a root."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath


def safe_relative_path(relative_path: str) -> Path:
    """Return a clean relative path or raise ``ValueError``.

    Refuses empty and NUL paths, any root, drive or anchor (Windows and POSIX
    forms are both checked on every platform, so ``/x``, ``\\x``, ``C:x``,
    ``C:\\x`` and ``//host/share/x`` are refused everywhere) and any ``..``.
    Backslashes are separators on every platform.
    """
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError(f"unsafe relative path: {relative_path!r}")
    if "\x00" in relative_path:
        raise ValueError("unsafe relative path: contains NUL")
    normalized = relative_path.replace("\\", "/")
    windows = PureWindowsPath(normalized)
    posix = PurePosixPath(normalized)
    if (
        windows.drive
        or windows.root
        or windows.anchor
        or posix.anchor
        or normalized.startswith("/")
        or ".." in posix.parts
        or ".." in windows.parts
        or not posix.parts
    ):
        raise ValueError(f"unsafe relative path: {relative_path}")
    return Path(*posix.parts)


def is_contained(root: Path, path: Path) -> bool:
    """True when ``path`` resolves (links followed) to a location under ``root``."""
    try:
        return path.resolve().is_relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError):
        return False


def resolve_contained(root: Path, relative_path: str) -> Path:
    """Resolve ``relative_path`` below ``root``; raise ``ValueError`` if it escapes.

    The resolved target (symlinks and junctions followed) must lie under the
    resolved root.
    """
    rel = safe_relative_path(relative_path)
    root_resolved = root.resolve()
    target = (root_resolved / rel).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"unsafe relative path escapes root: {relative_path}")
    return target
