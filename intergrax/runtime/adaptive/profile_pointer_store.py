# © Artur Czarnecki. All rights reserved.

"""Active profile version pointer store (Phase W-ADAPT-4.4–4.5)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from intergrax.runtime.adaptive.contracts import ProfileArtifactType


class ProfileActivePointerConflictError(Exception):
    """Concurrent or stale active profile pointer mutation."""


class ProfileActivePointer(BaseModel):
    """Active version pointer with rollback reference."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    task_class: str
    artifact_type: ProfileArtifactType
    active_version_id: str
    previous_version_id: str | None = None
    workspace_id: str | None = None
    """``None`` is the tenant-wide pointer; otherwise an override for one workspace."""


_WORKSPACE_SCHEMA = """
CREATE TABLE IF NOT EXISTS profile_workspace_active_pointers (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    task_class TEXT NOT NULL,
    artifact_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, task_class, artifact_type)
);
"""


def ensure_workspace_pointer_schema(conn: sqlite3.Connection) -> None:
    conn.execute(_WORKSPACE_SCHEMA)


def read_workspace_pointer(
    conn: sqlite3.Connection,
    *,
    tenant_id: str,
    workspace_id: str,
    task_class: str,
    artifact_type: ProfileArtifactType,
) -> ProfileActivePointer | None:
    row = conn.execute(
        "SELECT payload_json FROM profile_workspace_active_pointers "
        "WHERE tenant_id = ? AND workspace_id = ? AND task_class = ? AND artifact_type = ?",
        (tenant_id, workspace_id, task_class, artifact_type.value),
    ).fetchone()
    return None if row is None else ProfileActivePointer.model_validate_json(row[0])


def write_workspace_pointer(
    conn: sqlite3.Connection,
    pointer: ProfileActivePointer,
    *,
    expected_active_version_id: str | None,
) -> None:
    """Compare-and-set one workspace override. ``None`` expects that no override exists."""
    key = (pointer.tenant_id, pointer.workspace_id, pointer.task_class, pointer.artifact_type.value)
    if expected_active_version_id is None:
        written = conn.execute(
            "INSERT OR IGNORE INTO profile_workspace_active_pointers VALUES (?, ?, ?, ?, ?)",
            (*key, pointer.model_dump_json()),
        )
    else:
        written = conn.execute(
            "UPDATE profile_workspace_active_pointers SET payload_json = ? "
            "WHERE tenant_id = ? AND workspace_id = ? AND task_class = ? AND artifact_type = ? "
            "AND json_extract(payload_json, '$.active_version_id') = ?",
            (pointer.model_dump_json(), *key, expected_active_version_id),
        )
    if written.rowcount == 0:
        raise ProfileActivePointerConflictError("workspace profile pointer changed before swap")


def effective_active_pointer(
    store: ProfileActivePointerStore,
    *,
    tenant_id: str,
    workspace_id: str,
    task_class: str,
    artifact_type: ProfileArtifactType,
) -> ProfileActivePointer | None:
    """The workspace override when one exists, otherwise the tenant-wide pointer."""
    scope = {"tenant_id": tenant_id, "task_class": task_class, "artifact_type": artifact_type}
    override = store.get_pointer(**scope, workspace_id=workspace_id)
    return override if override is not None else store.get_pointer(**scope)


class ProfileActivePointerStore(Protocol):
    """Tracks active profile version pointers per tenant/task/artifact."""

    def get_pointer(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        workspace_id: str | None = None,
    ) -> ProfileActivePointer | None: ...

    def swap_active(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        new_active_version_id: str,
        expected_active_version_id: str | None,
        workspace_id: str | None = None,
    ) -> ProfileActivePointer: ...

    def clear(self) -> None: ...


def default_adaptive_profile_db_path(repo_root: Path | None = None) -> Path:
    from intergrax.runtime.adaptive.profile_mutation_store import (
        default_adaptive_profile_db_path as _default_path,
    )

    return _default_path(repo_root)


class InMemoryProfileActivePointerStore:
    """In-process active pointer store for unit tests."""

    def __init__(self) -> None:
        self._pointers: dict[tuple[str | None, ...], ProfileActivePointer] = {}

    def _key(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        workspace_id: str | None = None,
    ) -> tuple[str | None, ...]:
        return (tenant_id, task_class, artifact_type, workspace_id)

    def get_pointer(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        workspace_id: str | None = None,
    ) -> ProfileActivePointer | None:
        return self._pointers.get(
            self._key(
                tenant_id=tenant_id,
                task_class=task_class,
                artifact_type=artifact_type,
                workspace_id=workspace_id,
            )
        )

    def swap_active(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        new_active_version_id: str,
        expected_active_version_id: str | None,
        workspace_id: str | None = None,
    ) -> ProfileActivePointer:
        key = self._key(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
            workspace_id=workspace_id,
        )
        existing = self._pointers.get(key)
        actual_active = existing.active_version_id if existing else None
        if actual_active != expected_active_version_id:
            raise ProfileActivePointerConflictError("active profile pointer changed before swap")
        pointer = ProfileActivePointer(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
            active_version_id=new_active_version_id,
            previous_version_id=existing.active_version_id if existing else None,
            workspace_id=workspace_id,
        )
        self._pointers[key] = pointer
        return pointer

    def put_workspace_pointer(self, pointer: ProfileActivePointer) -> None:
        """Set an override already compared against the effective pointer."""
        if pointer.workspace_id is None:
            raise ValueError("workspace_id is required")
        key = self._key(
            tenant_id=pointer.tenant_id,
            task_class=pointer.task_class,
            artifact_type=pointer.artifact_type,
            workspace_id=pointer.workspace_id,
        )
        self._pointers[key] = pointer

    def clear(self) -> None:
        self._pointers.clear()


class SQLiteProfileActivePointerStore:
    """SQLite-backed active pointer store."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = db_path or default_adaptive_profile_db_path()
        self._ensure_schema()

    def _connection(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profile_active_pointers (
                    tenant_id TEXT NOT NULL,
                    task_class TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, task_class, artifact_type)
                );
                """
            )
            ensure_workspace_pointer_schema(conn)

    def get_pointer(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        workspace_id: str | None = None,
    ) -> ProfileActivePointer | None:
        with self._connection() as conn:
            if workspace_id is not None:
                return read_workspace_pointer(
                    conn,
                    tenant_id=tenant_id,
                    workspace_id=workspace_id,
                    task_class=task_class,
                    artifact_type=artifact_type,
                )
            row = conn.execute(
                """
                SELECT payload_json FROM profile_active_pointers
                WHERE tenant_id = ? AND task_class = ? AND artifact_type = ?
                """,
                (tenant_id, task_class, artifact_type.value),
            ).fetchone()
        if row is None:
            return None
        return ProfileActivePointer.model_validate_json(row["payload_json"])

    def swap_active(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        new_active_version_id: str,
        expected_active_version_id: str | None,
        workspace_id: str | None = None,
    ) -> ProfileActivePointer:
        pointer = ProfileActivePointer(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
            active_version_id=new_active_version_id,
            previous_version_id=expected_active_version_id,
            workspace_id=workspace_id,
        )
        # Tenant-wide payloads keep their stored shape.
        payload = pointer.model_dump_json(exclude_none=True)
        with self._connection() as conn:
            if workspace_id is not None:
                write_workspace_pointer(conn, pointer, expected_active_version_id=expected_active_version_id)
                return pointer
            if expected_active_version_id is None:
                inserted = conn.execute(
                    """
                    INSERT INTO profile_active_pointers (
                        tenant_id, task_class, artifact_type, payload_json
                    )
                    SELECT ?, ?, ?, ?
                    WHERE NOT EXISTS (
                        SELECT 1 FROM profile_active_pointers
                        WHERE tenant_id = ? AND task_class = ? AND artifact_type = ?
                    )
                    """,
                    (
                        tenant_id,
                        task_class,
                        artifact_type.value,
                        payload,
                        tenant_id,
                        task_class,
                        artifact_type.value,
                    ),
                )
                if inserted.rowcount == 0:
                    raise ProfileActivePointerConflictError("active profile pointer already exists")
                return pointer

            updated = conn.execute(
                """
                UPDATE profile_active_pointers
                SET payload_json = ?
                WHERE tenant_id = ? AND task_class = ? AND artifact_type = ?
                  AND json_extract(payload_json, '$.active_version_id') = ?
                """,
                (
                    payload,
                    tenant_id,
                    task_class,
                    artifact_type.value,
                    expected_active_version_id,
                ),
            )
            if updated.rowcount == 0:
                raise ProfileActivePointerConflictError("active profile pointer changed before swap")
        return pointer

    def clear(self) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM profile_active_pointers")
            conn.execute("DELETE FROM profile_workspace_active_pointers")
