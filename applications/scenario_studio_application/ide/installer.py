# © Artur Czarnecki. All rights reserved.

"""Explicit install, status and uninstall of the extension files in a user-named folder.

Only the extension's own files are written, and each is recorded with its digest. A file that
the record does not name, or whose content no longer matches, is never overwritten or removed.
Every check runs before the first write, and the shared Execution Environment folders of an
Intergrax checkout are refused (D1). Each file is replaced as a whole, and while an upgrade runs the
record also names the digests it replaces, so an interrupted one is finished or removed by the next call.
Nothing here starts a process or opens a connection.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal

from agents.scenario_factory.services import SFX_API_VERSION, SfxError, SfxPolicyError

RECORD_NAME: Final = "sfx-extension.json"
_EXTENSION_NAME: Final = "scenario-factory-ide"
_SOURCE: Final = Path(__file__).resolve().parent / "extension"
_PATTERNS: Final = ("*.md", "mcp.json", "personas/*.md", "steps/*.md")
#: Files of an earlier extension that this one no longer has; add a name here when a file is removed
#: or renamed, so that an installation of the earlier one can still be upgraded and removed.
_RETIRED_FILES: Final[frozenset[str]] = frozenset()
_REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[3]
_SHARED_FOLDERS: Final = frozenset({"agent-env", ".claude", ".cursor", ".codex"})

#: ``outdated`` is a file of the version that an interrupted upgrade was replacing.
FileState = Literal["installed", "outdated", "changed", "missing"]
_STAGED_SUFFIX: Final = ".sfx-new"
#: The first bytes of every record (``_Record.dump``).
_RECORD_START: Final = b'{\n  "api_version": '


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
    #: Digests being replaced; only the record of an unfinished upgrade has them.
    previous: Mapping[str, str]

    def owns(self, relative: str, digest: str) -> bool:
        return digest in (self.files.get(relative), self.previous.get(relative))

    def dump(self) -> bytes:
        body = {
            "extension": _EXTENSION_NAME,
            "api_version": self.api_version,
            "files": dict(self.files),
            "directories": list(self.directories),
        }
        if self.previous:
            body["previous"] = dict(self.previous)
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
    known = set(extension_files()) | _RETIRED_FILES
    try:
        body = json.loads(path.read_bytes())
        record = _Record(
            body["api_version"], dict(body["files"]), tuple(body["directories"]), dict(body.get("previous", {}))
        )
        # A record can never name a path outside the extension, so uninstall cannot be steered.
        valid = (
            body["extension"] == _EXTENSION_NAME
            and isinstance(record.api_version, str)
            and set(record.files) <= known
            and set(record.directories) <= {".", *(Path(item).parent.as_posix() for item in known)}
            and set(record.previous) <= set(record.files)
            and all(isinstance(value, str) for value in (*record.files.values(), *record.previous.values()))
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise SfxPolicyError("sfx.ide.foreign_file", f"{RECORD_NAME} is not a record of this extension") from error
    if not valid:
        raise SfxPolicyError("sfx.ide.foreign_file", f"{RECORD_NAME} is not a record of this extension")
    return record


def _own_staged(target: Path, relative: str, content: bytes | None, record: _Record | None) -> bool:
    """Whether the staged file beside ``relative`` was left by an interrupted write of this installer.

    Such a file holds the beginning of what the installer writes, or a whole content its record names.
    An empty file proves nothing, so it is the user's.
    """
    staged = target / (relative + _STAGED_SUFFIX)
    if staged.is_symlink() or not staged.is_file() or not staged.resolve().is_relative_to(target):
        return False
    held = staged.read_bytes()
    if not held:
        return False
    if relative == RECORD_NAME:
        return held.startswith(_RECORD_START) or _RECORD_START.startswith(held)
    return (content is not None and content.startswith(held)) or (
        record is not None and record.owns(relative, _digest(held))
    )


def _refuse_foreign_staged(target: Path, relative: str, content: bytes, record: _Record | None) -> None:
    staged = target / (relative + _STAGED_SUFFIX)
    if (staged.is_symlink() or staged.exists()) and not _own_staged(target, relative, content, record):
        raise SfxPolicyError(
            "sfx.ide.foreign_file", f"{relative}{_STAGED_SUFFIX} exists and this extension did not write it"
        )


def _write(path: Path, content: bytes) -> None:
    """Replace ``path`` as a whole: an interrupted write leaves the earlier content."""
    staged = path.with_name(path.name + _STAGED_SUFFIX)
    staged.unlink(missing_ok=True)
    # Exclusive creation follows no link and never writes into a file that appeared meanwhile.
    with staged.open("xb") as stream:
        stream.write(content)
    os.replace(staged, path)


def install(target_name: str) -> ExtensionStatus:
    """Write the extension into ``target_name``; repeating it restores missing files."""
    target = _target(target_name)
    payload = extension_files()
    previous = _read_record(target) if target.is_dir() else None
    _refuse_foreign_staged(target, RECORD_NAME, b"", previous)
    writes: list[tuple[Path, bytes]] = []
    replaced: dict[str, str] = {}
    for relative, content in payload.items():
        path = _destination(target, relative)
        _refuse_foreign_staged(target, relative, content, previous)
        current = _current_digest(path, relative)
        if current is not None and (previous is None or relative not in previous.files):
            raise SfxPolicyError("sfx.ide.foreign_file", f"{relative} exists and this extension did not write it")
        if current is not None and previous is not None and not previous.owns(relative, current):
            raise SfxPolicyError("sfx.ide.changed_file", f"{relative} was changed after installation")
        writes.append((path, content))
        if current is not None and current != _digest(content):
            replaced[relative] = current
    retired: list[Path] = []
    for relative in sorted(set() if previous is None else set(previous.files) - set(payload)):
        assert previous is not None
        path = _destination(target, relative)
        current = _current_digest(path, relative)
        if current is None:
            continue
        if not previous.owns(relative, current):
            raise SfxPolicyError("sfx.ide.changed_file", f"{relative} was changed after installation")
        retired.append(path)
    created = set(() if previous is None else previous.directories)
    for folder in {".", *(Path(relative).parent.as_posix() for relative in payload)}:
        if not (target / folder).exists():
            created.add(folder)
    record = _Record(
        SFX_API_VERSION,
        {relative: _digest(content) for relative, content in payload.items()},
        tuple(sorted(created)),
        replaced,
    )
    try:
        target.mkdir(parents=True, exist_ok=True)
        # The earlier record still names the retired files, so an interruption here is repeatable.
        for path in retired:
            path.unlink()
        # The record comes first, so an interrupted installation stays removable.
        _write(target / RECORD_NAME, record.dump())
        for path, content in writes:
            path.parent.mkdir(exist_ok=True)
            _write(path, content)
        if replaced:
            _write(target / RECORD_NAME, replace(record, previous={}).dump())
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
        if current is None:
            files[relative] = "missing"
        elif current == digest:
            files[relative] = "installed"
        else:
            files[relative] = "outdated" if record.owns(relative, current) else "changed"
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
    payload = extension_files()
    try:
        for relative, state in found.files.items():
            if _own_staged(target, relative, payload.get(relative), record):
                (target / (relative + _STAGED_SUFFIX)).unlink()
            if state in ("installed", "outdated"):
                (target / relative).unlink()
        if _own_staged(target, RECORD_NAME, None, record):
            (target / (RECORD_NAME + _STAGED_SUFFIX)).unlink()
        (target / RECORD_NAME).unlink()
        # Deepest first; a folder that holds anything else stays.
        for folder in sorted(record.directories, key=lambda item: item == "."):
            path = target / folder
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    except OSError as error:
        raise SfxError("sfx.ide.io_failed", "the extension files cannot be removed") from error
    return status(target_name)
