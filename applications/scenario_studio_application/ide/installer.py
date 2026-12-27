# © Artur Czarnecki. All rights reserved.

"""Explicit install, status and uninstall of the extension files in a user-named folder.

Only the extension's own files are written, and each is recorded with its digest. A file that
the record does not name, or whose content no longer matches, is never overwritten or removed.
Every check runs before the first write, and the shared Execution Environment folders of an
Intergrax checkout are refused (D1). Nothing here starts a process or opens a connection.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal

from agents.scenario_factory.services import SFX_API_VERSION, SfxError, SfxPolicyError

RECORD_NAME: Final = "sfx-extension.json"
_EXTENSION_NAME: Final = "scenario-factory-ide"
_SOURCE: Final = Path(__file__).resolve().parent / "extension"
_PATTERNS: Final = ("*.md", "mcp.json", "personas/*.md", "steps/*.md")
_REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[3]
_SHARED_FOLDERS: Final = frozenset({"agent-env", ".claude", ".cursor", ".codex"})

FileState = Literal["installed", "changed", "missing"]


@dataclass(frozen=True, slots=True)
class ExtensionStatus:
    """What the target holds; ``files`` is empty when nothing is installed."""

    target: str
    installed: bool
    api_version: str | None
    files: Mapping[str, FileState]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _Record:
    api_version: str
    files: Mapping[str, str]
    #: Subfolders that the installer created, relative to the target; ``"."`` is the target.
    directories: tuple[str, ...]

    def dump(self) -> bytes:
        body = {
            "extension": _EXTENSION_NAME,
            "api_version": self.api_version,
            "files": dict(self.files),
            "directories": list(self.directories),
        }
        return (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")


def extension_files() -> dict[str, bytes]:
    """Relative path to content of every file the extension consists of."""
    paths = sorted(path for pattern in _PATTERNS for path in _SOURCE.glob(pattern))
    return {path.relative_to(_SOURCE).as_posix(): path.read_bytes() for path in paths}


def _digest(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def _refuse_shared(path: Path) -> None:
    for folder in (path, *path.parents):
        if folder.name.casefold() in _SHARED_FOLDERS and (
            folder.parent == _REPOSITORY_ROOT or (folder.parent / "agent-env").is_dir()
        ):
            raise SfxPolicyError(
                "sfx.ide.shared_environment", "the shared Execution Environment is never an install target"
            )


def _target(name: str) -> Path:
    if not name.strip() or name.startswith(("\\\\", "//")):
        raise SfxError("sfx.ide.target_invalid", "name a local folder")
    target = Path(name).resolve()
    _refuse_shared(target)
    if target.exists() and not target.is_dir():
        raise SfxError("sfx.ide.target_invalid", "the target is not a folder")
    return target


def _destination(target: Path, relative: str) -> Path:
    """The file's path, refused when a link would take it out of the target."""
    path = target / relative
    resolved = path.resolve()
    _refuse_shared(resolved)
    if path.is_symlink() or not resolved.is_relative_to(target):
        raise SfxPolicyError("sfx.ide.link_refused", f"{relative} is a link or leaves the target folder")
    return path


def _current_digest(path: Path, relative: str) -> str | None:
    if not path.exists():
        return None
    if not path.is_file():
        raise SfxPolicyError("sfx.ide.foreign_file", f"{relative} exists and is not a file of this extension")
    return _digest(path.read_bytes())


def _read_record(target: Path) -> _Record | None:
    path = _destination(target, RECORD_NAME)
    if not path.exists():
        return None
    known = set(extension_files())
    try:
        body = json.loads(path.read_bytes())
        record = _Record(body["api_version"], dict(body["files"]), tuple(body["directories"]))
        # A record can never name a path outside the extension, so uninstall cannot be steered.
        valid = (
            body["extension"] == _EXTENSION_NAME
            and isinstance(record.api_version, str)
            and set(record.files) <= known
            and set(record.directories) <= {".", *(Path(item).parent.as_posix() for item in known)}
            and all(isinstance(value, str) for value in record.files.values())
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise SfxPolicyError("sfx.ide.foreign_file", f"{RECORD_NAME} is not a record of this extension") from error
    if not valid:
        raise SfxPolicyError("sfx.ide.foreign_file", f"{RECORD_NAME} is not a record of this extension")
    return record


def install(target_name: str) -> ExtensionStatus:
    """Write the extension into ``target_name``; repeating it restores missing files."""
    target = _target(target_name)
    payload = extension_files()
    previous = _read_record(target) if target.is_dir() else None
    recorded = {} if previous is None else previous.files
    writes: list[tuple[Path, bytes]] = []
    for relative, content in payload.items():
        path = _destination(target, relative)
        current = _current_digest(path, relative)
        if current is not None and relative not in recorded:
            raise SfxPolicyError("sfx.ide.foreign_file", f"{relative} exists and this extension did not write it")
        if current is not None and current != recorded[relative]:
            raise SfxPolicyError("sfx.ide.changed_file", f"{relative} was changed after installation")
        writes.append((path, content))
    created = set(() if previous is None else previous.directories)
    for folder in {".", *(Path(relative).parent.as_posix() for relative in payload)}:
        if not (target / folder).exists():
            created.add(folder)
    record = _Record(
        SFX_API_VERSION,
        {relative: _digest(content) for relative, content in payload.items()},
        tuple(sorted(created)),
    )
    try:
        target.mkdir(parents=True, exist_ok=True)
        # The record comes first, so an interrupted installation stays removable.
        (target / RECORD_NAME).write_bytes(record.dump())
        for path, content in writes:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
    except OSError as error:
        raise SfxError("sfx.ide.io_failed", "the target folder cannot be written") from error
    return status(target_name)


def status(target_name: str) -> ExtensionStatus:
    target = _target(target_name)
    record = _read_record(target) if target.is_dir() else None
    if record is None:
        return ExtensionStatus(str(target), False, None, {})
    files: dict[str, FileState] = {}
    for relative, digest in sorted(record.files.items()):
        current = _current_digest(_destination(target, relative), relative)
        files[relative] = "missing" if current is None else "installed" if current == digest else "changed"
    return ExtensionStatus(str(target), True, record.api_version, files)


def uninstall(target_name: str) -> ExtensionStatus:
    """Remove the recorded files; one changed file refuses the whole removal."""
    found = status(target_name)
    if not found.installed:
        raise SfxError("sfx.ide.not_installed", "the extension is not installed in this folder")
    changed = sorted(name for name, state in found.files.items() if state == "changed")
    if changed:
        raise SfxPolicyError("sfx.ide.changed_file", f"changed after installation: {', '.join(changed)}")
    target = _target(target_name)
    record = _read_record(target)
    assert record is not None
    try:
        for relative, state in found.files.items():
            if state == "installed":
                (target / relative).unlink()
        (target / RECORD_NAME).unlink()
        # Deepest first; a folder that holds anything else stays.
        for folder in sorted(record.directories, key=lambda item: item == "."):
            path = target / folder
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    except OSError as error:
        raise SfxError("sfx.ide.io_failed", "the extension files cannot be removed") from error
    return status(target_name)
