"""Durable single-host SQLite replay stores bound to exactly one tenant (T-IGX-184-A)."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict

from intergrax.runtime.replay.contracts.artifact_dto import ArtifactDTO
from intergrax.runtime.replay.contracts.artifact_store import ReplayArtifactStore
from intergrax.runtime.replay.contracts.run_record_dto import RunRecordDTO
from intergrax.runtime.replay.contracts.run_record_store import RunRecordStore


class ReplayStoreClosedError(RuntimeError):
    """The store was used after ``close()``."""


class ReplayStoreTenantMismatchError(PermissionError):
    """The caller's tenant is not the tenant the store is bound to."""


class ReplayRunNotFoundError(LookupError):
    """No run record exists for the requested run."""


class ReplayStoreCorruptRecordError(RuntimeError):
    """A persisted row cannot be read back as a valid record."""


class _TenantBoundSQLiteStore:
    def __init__(self, db_path: str, *, tenant_id: str) -> None:
        path = db_path.strip()
        if not path or path == ":memory:" or path.lower().startswith("file:"):
            raise ValueError("db_path must be an explicit on-disk database file path")
        if not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        self._db_path = db_path
        self._tenant_id = tenant_id
        self._closed = False
        with self._connection() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS replay_run_records ("
                "tenant_id TEXT NOT NULL, run_id TEXT NOT NULL, record_json TEXT NOT NULL, "
                "PRIMARY KEY (tenant_id, run_id))"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS replay_artifacts ("
                "tenant_id TEXT NOT NULL, run_id TEXT NOT NULL, artifact_id TEXT NOT NULL, "
                "artifact_json TEXT NOT NULL, PRIMARY KEY (tenant_id, run_id, artifact_id))"
            )

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    def close(self) -> None:
        self._closed = True

    def _require_tenant(self, tenant_id: str) -> None:
        if tenant_id != self._tenant_id:
            raise ReplayStoreTenantMismatchError("tenant does not match the store binding")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise ReplayStoreClosedError("replay store is closed")
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute("PRAGMA synchronous=FULL;")
            with conn:
                yield conn


class SQLiteRunRecordStore(_TenantBoundSQLiteStore, RunRecordStore):
    """Run records for one tenant; a run is recorded once and never overwritten."""

    def save(self, tenant_id: str, record: RunRecordDTO) -> None:
        self._require_tenant(tenant_id)
        if not record.run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        payload = json.dumps(asdict(record), sort_keys=True)
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO replay_run_records (tenant_id, run_id, record_json) VALUES (?, ?, ?)",
                (self._tenant_id, record.run_id, payload),
            )

    def get(self, tenant_id: str, run_id: str) -> RunRecordDTO:
        self._require_tenant(tenant_id)
        with self._connection() as conn:
            row = conn.execute(
                "SELECT record_json FROM replay_run_records WHERE tenant_id = ? AND run_id = ?",
                (self._tenant_id, run_id),
            ).fetchone()
        if row is None:
            raise ReplayRunNotFoundError(f"no run record for run {run_id!r}")
        return _read_run_record(run_id, row[0])


class SQLiteReplayArtifactStore(_TenantBoundSQLiteStore, ReplayArtifactStore):
    """Artifact metadata for one tenant, listed only for runs known to the database."""

    def save(self, tenant_id: str, run_id: str, artifact: ArtifactDTO) -> None:
        self._require_tenant(tenant_id)
        if not run_id.strip() or not artifact.artifact_id.strip():
            raise ValueError("run_id and artifact_id must be non-empty strings")
        payload = json.dumps(asdict(artifact), sort_keys=True)
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO replay_artifacts (tenant_id, run_id, artifact_id, artifact_json) VALUES (?, ?, ?, ?)",
                (self._tenant_id, run_id, artifact.artifact_id, payload),
            )

    def list_for_run(self, tenant_id: str, run_id: str) -> list[ArtifactDTO]:
        self._require_tenant(tenant_id)
        with self._connection() as conn:
            known = conn.execute(
                "SELECT 1 FROM replay_run_records WHERE tenant_id = ? AND run_id = ?",
                (self._tenant_id, run_id),
            ).fetchone()
            rows = conn.execute(
                "SELECT artifact_json FROM replay_artifacts WHERE tenant_id = ? AND run_id = ? ORDER BY rowid",
                (self._tenant_id, run_id),
            ).fetchall()
        if known is None:
            raise ReplayRunNotFoundError(f"no run record for run {run_id!r}")
        return [_read_artifact(payload) for (payload,) in rows]


def _read_run_record(run_id: str, payload: str) -> RunRecordDTO:
    try:
        record = RunRecordDTO(**json.loads(payload))
    except (TypeError, ValueError) as exc:
        raise ReplayStoreCorruptRecordError("run record row is unreadable") from exc
    started = record.started_at
    if (
        record.run_id != run_id
        or not isinstance(record.status, str)
        or not isinstance(started, (int, float))
        or not math.isfinite(started)
    ):
        raise ReplayStoreCorruptRecordError("run record row is invalid")
    return record


def _read_artifact(payload: str) -> ArtifactDTO:
    try:
        artifact = ArtifactDTO(**json.loads(payload))
    except (TypeError, ValueError) as exc:
        raise ReplayStoreCorruptRecordError("artifact row is unreadable") from exc
    if not isinstance(artifact.artifact_id, str):
        raise ReplayStoreCorruptRecordError("artifact row is invalid")
    return artifact
