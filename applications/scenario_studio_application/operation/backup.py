# © Artur Czarnecki. All rights reserved.

"""A backup of everything the Studio stores in files, taken while no host runs.

The manifest states the digest of every file and is written last, so an interrupted backup has
none and cannot be restored. Only the Studio's own stores are taken: another file in the data
directory, where a credential could lie, refuses the backup. The job records in PostgreSQL are
not files of this host and are not part of it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from scenario_studio_application.host.resources import CUSTOMER_EXPORT_DIR, OBJECT_STORAGE_DIR, long_path
from scenario_studio_application.operation.deletions import read_deletions
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.locks import HOSTS_DIR, MAINTENANCE_LOCK, maintenance_lock
from scenario_studio_application.operation.store_format import (
    FORMAT,
    MARKER,
    holds_stores,
    new_marker,
    read_marker,
    write_marker,
)
from scenario_studio_application.operation.worker import RUNTIME_DIR

MANIFEST = "manifest.json"
MANIFEST_SCHEMA = "scenario-studio-backup-1"
DATA = "data"
WORKSPACE = "workspace"
RESTORE_RECORD = "restore_record.json"
_TREES = (OBJECT_STORAGE_DIR, RUNTIME_DIR, CUSTOMER_EXPORT_DIR)
_SKIPPED_SUFFIXES = (".lock", ".tmp", "-wal", "-shm", "-journal")
_SQLITE_HEADER = b"SQLite format 3\x00"


@dataclass(frozen=True)
class BackupReport:
    files: int
    deletions: int
    manifest_digest: str


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _is_database(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(len(_SQLITE_HEADER)) == _SQLITE_HEADER


def _tree(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise OperationRefused("sfx.backup.link", f"{path.name} is a link; a backup follows none")
        if path.is_file() and not path.name.endswith(_SKIPPED_SUFFIXES):
            yield path


def is_store_entry(path: Path) -> bool:
    """Whether a top-level entry of a data directory is one of the Studio's own stores."""
    if path.is_symlink():
        return False
    if path.is_dir():
        return path.name in _TREES
    return path.is_file() and (path.name in (MARKER, RESTORE_RECORD) or _is_database(path))


def lies_within(path: Path, directory: Path) -> bool:
    """Both sides resolved the same way: a long-path prefix on one of them must not hide it."""
    return long_path(path).resolve().is_relative_to(long_path(directory).resolve())


def is_transient(name: str) -> bool:
    return name in (HOSTS_DIR, MAINTENANCE_LOCK) or name.endswith(_SKIPPED_SUFFIXES)


def _data_files(data: Path) -> Iterator[Path]:
    unknown = []
    for path in sorted(data.iterdir()):
        if is_transient(path.name):
            continue
        if not is_store_entry(path):
            unknown.append(path.name)
        elif path.is_dir():
            yield from _tree(path)
        else:
            yield path
    if unknown:
        raise OperationRefused(
            "sfx.backup.unknown_entry",
            f"not a store of the Studio, move it out of the data directory: {', '.join(unknown)}",
        )


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if _is_database(source):
        with closing(sqlite3.connect(source)) as reading, closing(sqlite3.connect(target)) as writing:
            reading.backup(writing)
    else:
        shutil.copyfile(source, target)


def back_up(data_dir: Path, out_dir: Path, workspace_root: Path | None = None) -> BackupReport:
    data, out = long_path(data_dir), long_path(out_dir)
    workspace = None if workspace_root is None else long_path(workspace_root)
    if not data.is_dir():
        raise OperationRefused("sfx.backup.no_data", "the data directory does not exist")
    if lies_within(out, data) or (workspace is not None and lies_within(out, workspace)):
        raise OperationRefused("sfx.backup.inside", "the backup directory lies inside what it would copy")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise OperationRefused("sfx.backup.not_empty", "the backup directory must be new or empty")
    with maintenance_lock(data):
        marker = read_marker(data)
        if marker is None:
            # Stores without a marker stay format 0; a backup upgrades nothing.
            marker = new_marker(0 if holds_stores(data) else FORMAT)
            write_marker(data, marker)
        sources = [(DATA, data, path) for path in _data_files(data)]
        if workspace is not None and workspace.is_dir():
            sources += [(WORKSPACE, workspace, path) for path in _tree(workspace)]
        out.mkdir(parents=True, exist_ok=True)
        files = {}
        for part, root, path in sources:
            name = f"{part}/{path.relative_to(root).as_posix()}"
            _copy(path, out / name)
            files[name] = sha256_of(out / name)
        proofs = sorted(item.proof_digest for item in read_deletions(out / DATA))
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "format": marker.format,
        "installation_id": marker.installation_id,
        "created_at": datetime.now(UTC).isoformat(),
        "deletion_proofs": proofs,
        "files": files,
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return BackupReport(len(files), len(proofs), sha256_of(out / MANIFEST))
