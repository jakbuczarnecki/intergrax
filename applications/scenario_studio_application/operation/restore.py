# © Artur Czarnecki. All rights reserved.

"""A restore into an empty directory that keeps deleted customer data deleted.

The backup cannot know what was deleted after it. The deletions come from the current data
directory, or from an exported file that a named person states is complete; without either
nothing is restored. Everything is built beside the target and moved there when it is whole.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from scenario_studio_application.host.resources import long_path
from scenario_studio_application.operation.backup import (
    DATA,
    MANIFEST,
    MANIFEST_SCHEMA,
    RESTORE_RECORD,
    WORKSPACE,
    sha256_of,
)
from scenario_studio_application.operation.deletions import Deletion, apply_deletion, read_deletions
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.ledger import read_ledger
from scenario_studio_application.operation.locks import maintenance_lock
from scenario_studio_application.operation.store_format import FORMAT, read_marker


@dataclass(frozen=True)
class DeletionSource:
    """Where the deletions up to now come from."""

    current_data_dir: Path | None = None
    ledger: Path | None = None
    #: Who states that the file holds every deletion up to now.
    confirmed_complete_by: str | None = None


@dataclass(frozen=True)
class RestoreReport:
    files: int
    deletions_applied: int
    #: A customer was closed after the backup: memberships and closed state need the closing again.
    closing_to_repeat: bool


@dataclass(frozen=True)
class _Manifest:
    format: int
    installation_id: str
    deletion_proofs: frozenset[str]
    files: dict[str, str]


def _damaged(what: str) -> OperationRefused:
    return OperationRefused("sfx.restore.backup_damaged", f"the backup is damaged or incomplete: {what}")


def _read_manifest(backup: Path) -> _Manifest:
    try:
        document = json.loads((backup / MANIFEST).read_text(encoding="utf-8"))
        if document["schema"] != MANIFEST_SCHEMA:
            raise _damaged("the manifest is of another kind")
        manifest = _Manifest(
            int(document["format"]),
            str(document["installation_id"]),
            frozenset(document["deletion_proofs"]),
            {str(name): str(digest) for name, digest in document["files"].items()},
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise _damaged("the manifest cannot be read") from error
    for name in manifest.files:
        parts = PurePosixPath(name).parts
        if len(parts) < 2 or parts[0] not in (DATA, WORKSPACE) or ".." in parts or "\\" in name or ":" in name:
            raise _damaged("the manifest names a file outside the backup")
    return manifest


def _verify(backup: Path, manifest: _Manifest) -> None:
    present = {path.relative_to(backup).as_posix() for path in backup.rglob("*") if path.is_file()} - {MANIFEST}
    if present != set(manifest.files):
        raise _damaged("its files are not the ones the manifest names")
    for name, digest in manifest.files.items():
        if sha256_of(backup / name) != digest:
            raise _damaged(f"the digest of {name} differs")


def _deletions(source: DeletionSource, installation_id: str) -> tuple[Deletion, ...]:
    if source.current_data_dir is not None and source.ledger is None:
        current = long_path(source.current_data_dir)
        marker = read_marker(current) if current.is_dir() else None
        if marker is None or marker.installation_id != installation_id:
            raise OperationRefused(
                "sfx.restore.other_installation", "the current data directory is not of the installation backed up"
            )
        with maintenance_lock(current):
            return read_deletions(current)
    if source.ledger is not None and source.current_data_dir is None and (source.confirmed_complete_by or "").strip():
        return read_ledger(source.ledger, installation_id)
    raise OperationRefused(
        "sfx.restore.deletions_unknown",
        "state the current data directory, or a file of deletions and who confirms that it is complete",
    )


def _empty_target(path: Path, what: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise OperationRefused("sfx.restore.not_empty", f"the {what} directory to restore into must be new or empty")


def _move(staging: Path, target: Path) -> None:
    if target.exists():
        target.rmdir()
    os.replace(staging, target)


def restore(
    backup_dir: Path, into_dir: Path, source: DeletionSource, workspace_into: Path | None = None
) -> RestoreReport:
    backup, into = long_path(backup_dir), long_path(into_dir)
    manifest = _read_manifest(backup)
    if manifest.format > FORMAT:
        raise OperationRefused("sfx.store.newer", "the backup was made by a newer program; use that one")
    _empty_target(into, "data")
    has_workspace = any(name.startswith(WORKSPACE + "/") for name in manifest.files)
    workspace = None if workspace_into is None else long_path(workspace_into)
    if has_workspace and workspace is None:
        raise OperationRefused("sfx.restore.workspace", "the backup holds a workspace tree; name where it goes")
    if workspace is not None:
        _empty_target(workspace, "workspace")
    _verify(backup, manifest)
    entries = _deletions(source, manifest.installation_id)
    if not manifest.deletion_proofs <= {item.proof_digest for item in entries}:
        raise OperationRefused(
            "sfx.restore.deletions_older", "the stated deletions lack proofs the backup holds; they are older than it"
        )
    later = [item for item in entries if item.proof_digest not in manifest.deletion_proofs]
    targets = {DATA: into, WORKSPACE: workspace}
    stagings = {
        part: target.with_name(target.name + ".restoring") for part, target in targets.items() if target is not None
    }
    if any(staging.exists() for staging in stagings.values()):
        raise OperationRefused("sfx.restore.leftover", "remove the *.restoring directory of an interrupted restore")
    moved = False
    try:
        for staging in stagings.values():
            staging.mkdir(parents=True)
        for name in manifest.files:
            part, _, relative = name.partition("/")
            path = stagings[part] / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(backup / name, path)
        for item in later:
            apply_deletion(stagings[DATA], item)
        record = {
            "restored_at": datetime.now(UTC).isoformat(),
            "backup_manifest": sha256_of(backup / MANIFEST),
            "deletions_applied": [item.proof_digest for item in later],
            "confirmed_complete_by": source.confirmed_complete_by,
        }
        (stagings[DATA] / RESTORE_RECORD).write_text(json.dumps(record, indent=1), encoding="utf-8")
        for part, staging in stagings.items():
            target = targets[part]
            assert target is not None, "a staging exists for a named target only"
            _move(staging, target)
        moved = True
    finally:
        if not moved:
            for staging in stagings.values():
                shutil.rmtree(staging, ignore_errors=True)
    return RestoreReport(len(manifest.files), len(later), any(item.closure for item in later))
