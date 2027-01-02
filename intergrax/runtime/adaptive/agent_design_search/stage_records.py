# © Artur Czarnecki. All rights reserved.

"""Durable, versioned, append-only records of ADAS stages (AHS-W2-06).

A stage occurrence has one ``started`` record and, once it ends, one terminal record. A started
record without a terminal one is a stage that did not finish. Records carry digests of the
references, never payloads. Every read is bound to one tenant and workspace.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.runtime.adaptive.agent_design_search.archive import purge_selects, require_archive_read_scope
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAuthorization,
    require_run_purge_authorization,
)

SCHEMA_ADAS_STAGE_RECORD_V1 = "adas_stage_record.v1"


class AdasStageRecordError(RuntimeError):
    """A stage record is conflicting, out of scope or in an unreadable form; fail closed."""


class AdasStageStatus(StrEnum):
    STARTED = "started"
    COMPLETED = "completed"
    STOPPED = "stopped"
    # The search does not perform the stage; never counts as performed.
    SKIPPED = "skipped"
    # Switched off by the recorded protocol (experience retrieval only).
    DISABLED = "disabled"


class AdasStageProtocol(BaseModel):
    """The protocol settings that may switch a stage off; experience retrieval is on by default."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_ref: str
    experience_retrieval_enabled: bool = Field(default=True, strict=True)

    @field_validator("protocol_ref")
    @classmethod
    def _protocol_ref(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("protocol_ref must not be blank")
        return value.strip()

    def digest(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.model_dump(mode="json"))).hexdigest()


def references_digest(references: Sequence[str]) -> str:
    return hashlib.sha256(canonical_json_bytes({"references": list(references)})).hexdigest()


class AdasStageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    search_run_id: str
    tenant_id: str
    workspace_id: str
    objective_id: str
    stage: str
    candidate_id: str | None = None
    occurrence: int = Field(strict=True, ge=0)
    status: AdasStageStatus
    reason_code: str | None = None
    input_digest: str
    output_digest: str | None = None
    started_at: datetime
    finished_at: datetime | None = None

    @field_validator("search_run_id", "tenant_id", "workspace_id", "objective_id", "stage")
    @classmethod
    def _identifiers(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("identifier must not be blank")
        return value

    @field_validator("started_at", "finished_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value


class AdasStageRecordStore(Protocol):
    def append(self, record: AdasStageRecord) -> None:
        """Append once; the same record again is a no-op, a different one under its key raises."""
        ...

    def records(self, *, tenant_id: str, workspace_id: str, search_run_id: str) -> tuple[AdasStageRecord, ...]:
        """Records of one search run in append order."""
        ...


_Key = tuple[str, str, str, str, str, int, str]


def _key(record: AdasStageRecord) -> _Key:
    phase = "started" if record.status is AdasStageStatus.STARTED else "terminal"
    return (
        record.tenant_id,
        record.workspace_id,
        record.search_run_id,
        record.stage,
        record.candidate_id or "",
        record.occurrence,
        phase,
    )


def _require_scope(tenant_id: str, workspace_id: str, search_run_id: str) -> None:
    if not all(value.strip() for value in (tenant_id, workspace_id, search_run_id)):
        raise AdasStageRecordError("tenant, workspace and search run are required")


def _open_runs(keys: Sequence[_Key]) -> frozenset[str]:
    stages = {key[:6] for key in keys if key[6] == "started"} - {key[:6] for key in keys if key[6] == "terminal"}
    return frozenset(key[2] for key in stages)


def _encode(record: AdasStageRecord) -> str:
    body = {"schema_version": SCHEMA_ADAS_STAGE_RECORD_V1, **record.model_dump(mode="json")}
    return json.dumps(body, sort_keys=True)


def _decode(payload: str) -> AdasStageRecord:
    data: Any = json.loads(payload)
    if not isinstance(data, dict) or data.pop("schema_version", None) != SCHEMA_ADAS_STAGE_RECORD_V1:
        raise AdasStageRecordError("unsupported stage record schema version")
    return AdasStageRecord.model_validate(data)


class InMemoryAdasStageRecordStore:
    """Process-local store (LAB and tests); not restart-safe."""

    is_durable = False

    def __init__(self) -> None:
        self._rows: dict[_Key, str] = {}

    def append(self, record: AdasStageRecord) -> None:
        payload = _encode(record)
        if self._rows.setdefault(_key(record), payload) != payload:
            raise AdasStageRecordError("conflicting stage record")

    def records(self, *, tenant_id: str, workspace_id: str, search_run_id: str) -> tuple[AdasStageRecord, ...]:
        _require_scope(tenant_id, workspace_id, search_run_id)
        scope = (tenant_id, workspace_id, search_run_id)
        return tuple(_decode(payload) for key, payload in self._rows.items() if key[:3] == scope)

    def open_search_run_ids(self, *, tenant_id: str, workspace_id: str) -> frozenset[str]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        return _open_runs([key for key in self._rows if key[:2] == (tenant_id, workspace_id)])

    def purge_scope(
        self,
        tenant_id: str,
        workspace_id: str,
        *,
        authorization: AdasDataAuthorization,
        held_search_run_ids: frozenset[str] = frozenset(),
        only_search_run_ids: frozenset[str] | None = None,
    ) -> int:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        require_run_purge_authorization(
            authorization,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            only_search_run_ids=only_search_run_ids,
        )
        doomed = [
            key
            for key in self._rows
            if key[:2] == (tenant_id, workspace_id) and purge_selects(key[2], held_search_run_ids, only_search_run_ids)
        ]
        for key in doomed:
            del self._rows[key]
        return len(doomed)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS adas_stage_records (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    occurrence INTEGER NOT NULL,
    phase TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, search_run_id, stage, candidate_id, occurrence, phase)
);
"""


class SQLiteAdasStageRecordStore:
    """Restart-safe stage record store."""

    @property
    def is_durable(self) -> bool:
        return str(self._db_path) != ":memory:"

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            self._connection = sqlite3.connect(self._db_path, isolation_level=None)
            self._connection.executescript(_SCHEMA)
        return self._connection

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def append(self, record: AdasStageRecord) -> None:
        key = _key(record)
        payload = _encode(record)
        connection = self._connect()
        connection.execute("INSERT OR IGNORE INTO adas_stage_records VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (*key, payload))
        row = connection.execute(
            "SELECT payload FROM adas_stage_records WHERE tenant_id = ? AND workspace_id = ? AND search_run_id = ? "
            "AND stage = ? AND candidate_id = ? AND occurrence = ? AND phase = ?",
            key,
        ).fetchone()
        if row is None or row[0] != payload:
            raise AdasStageRecordError("conflicting stage record")

    def records(self, *, tenant_id: str, workspace_id: str, search_run_id: str) -> tuple[AdasStageRecord, ...]:
        _require_scope(tenant_id, workspace_id, search_run_id)
        rows = self._connect().execute(
            "SELECT payload FROM adas_stage_records WHERE tenant_id = ? AND workspace_id = ? AND search_run_id = ? "
            "ORDER BY rowid",
            (tenant_id, workspace_id, search_run_id),
        )
        return tuple(_decode(payload) for (payload,) in rows.fetchall())

    def open_search_run_ids(self, *, tenant_id: str, workspace_id: str) -> frozenset[str]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        rows = self._connect().execute(
            "SELECT tenant_id, workspace_id, search_run_id, stage, candidate_id, occurrence, phase "
            "FROM adas_stage_records WHERE tenant_id = ? AND workspace_id = ?",
            (tenant_id, workspace_id),
        )
        return _open_runs(rows.fetchall())

    def purge_scope(
        self,
        tenant_id: str,
        workspace_id: str,
        *,
        authorization: AdasDataAuthorization,
        held_search_run_ids: frozenset[str] = frozenset(),
        only_search_run_ids: frozenset[str] | None = None,
    ) -> int:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        require_run_purge_authorization(
            authorization,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            only_search_run_ids=only_search_run_ids,
        )
        scope = (tenant_id, workspace_id)
        connection = self._connect()
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("BEGIN IMMEDIATE")
        try:
            runs = connection.execute(
                "SELECT DISTINCT search_run_id FROM adas_stage_records WHERE tenant_id = ? AND workspace_id = ?",
                scope,
            ).fetchall()
            removed = 0
            for (run_id,) in runs:
                if purge_selects(run_id, held_search_run_ids, only_search_run_ids):
                    removed += connection.execute(
                        "DELETE FROM adas_stage_records WHERE tenant_id = ? AND workspace_id = ? AND search_run_id = ?",
                        (*scope, run_id),
                    ).rowcount
            connection.execute("COMMIT")
        finally:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
        return removed
