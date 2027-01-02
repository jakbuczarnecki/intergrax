# © Artur Czarnecki. All rights reserved.

"""SQLite-backed ``ProcedureMemoryStore`` that keeps ADAS experience across restarts (AHE-W4-02).

LAB-only reference index (AHS-XP-03): no production path may write trusted experience here;
the Memory-owned port in ``intergrax.memory.trusted_experience_service`` is the trusted store.
The store refuses to be constructed outside the LAB environment (AHS-W4-02).
Persistence only: Memory governance admits every write through ``ProceduralMemoryService``,
publication consent stays with ``ExperienceAuthorityPort`` and recall re-corroborates evidence.
Revision and supersession rules are Memory's reference store applied inside one transaction.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from intergrax.memory.contracts.experience_consent import ExperienceEnvironment, experience_environment_from_env
from intergrax.memory.contracts.procedural_memory import (
    ProceduralMemoryScope,
    ProcedureMemoryViolation,
    ProcedureQuery,
    ProcedureRecord,
    ProcedureSupersessionRequest,
    procedure_id_for_source_memory,
)
from intergrax.memory.stores.in_memory_procedural_memory_store import InMemoryProceduralMemoryStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS adas_experience_procedures (
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    procedure_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, user_id, workspace_id, procedure_id)
);
"""

_SCOPE_FILTER = "tenant_id = ? AND user_id = ? AND workspace_id = ?"
_RECORD = TypeAdapter(ProcedureRecord)

SCHEMA_ADAS_EXPERIENCE_PROCEDURE_V1 = "adas_experience_procedure.v1"


class AdasExperienceSchemaError(ProcedureMemoryViolation):
    """A stored procedure carries a schema version this build does not read."""


def _encode(record: ProcedureRecord) -> str:
    """Stored form: the record envelope plus the ``schema_version`` key; the record contract is unchanged."""
    body = json.loads(_RECORD.dump_json(record))
    return json.dumps({"schema_version": SCHEMA_ADAS_EXPERIENCE_PROCEDURE_V1, **body})


def _scope_key(scope: ProceduralMemoryScope) -> tuple[str, str, str]:
    tenant = (scope.tenant_id or "").strip()
    if not tenant:
        raise ProcedureMemoryViolation("tenant_id must be non-empty")
    workspace = ""
    if scope.workspace_id is not None:
        workspace = scope.workspace_id.strip()
        if not workspace:
            raise ProcedureMemoryViolation("workspace_id when set must be non-empty for procedural scope")
    return (tenant, (scope.user_id or "").strip(), workspace)


def _decode(payload: str, procedure_id: str) -> ProcedureRecord:
    try:
        data = json.loads(payload)
        if isinstance(data, dict) and "schema_version" in data:
            version = data.pop("schema_version")
            if version != SCHEMA_ADAS_EXPERIENCE_PROCEDURE_V1:
                raise AdasExperienceSchemaError(
                    f"unsupported procedure schema version {version!r}; "
                    f"expected {SCHEMA_ADAS_EXPERIENCE_PROCEDURE_V1!r}"
                )
            payload = json.dumps(data)
        # A row with no version key was written before versioning: validated as before, never rewritten by a read.
        record = _RECORD.validate_json(payload)
    except AdasExperienceSchemaError:
        raise
    except (ValidationError, ProcedureMemoryViolation, json.JSONDecodeError) as exc:
        raise ProcedureMemoryViolation("persisted procedure integrity violation") from exc
    if record.procedure_id.strip() != procedure_id:
        raise ProcedureMemoryViolation("persisted procedure integrity violation")
    return record


class SQLiteAdasExperienceStore:
    """Durable, scope-isolated procedural projections using stdlib sqlite3."""

    def __init__(
        self,
        db_path: Path,
        *,
        environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
    ) -> None:
        if environment() is not ExperienceEnvironment.LAB:
            raise ProcedureMemoryViolation("the ADAS experience store is LAB-only; use the Memory experience port")
        self._db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            self._connection = sqlite3.connect(self._db_path, isolation_level=None)
            self._connection.row_factory = sqlite3.Row
            self._connection.executescript(_SCHEMA)
        return self._connection

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> SQLiteAdasExperienceStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.execute("COMMIT")
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")

    def _staged(
        self,
        conn: sqlite3.Connection,
        scope: ProceduralMemoryScope,
        *procedure_ids: str,
    ) -> InMemoryProceduralMemoryStore:
        """Reference store holding the persisted records an operation touches."""
        staged = InMemoryProceduralMemoryStore()
        for procedure_id in procedure_ids:
            record = self._load(conn, scope, procedure_id)
            if record is not None:
                staged.upsert_procedure(scope, record)
        return staged

    def _load(
        self,
        conn: sqlite3.Connection,
        scope: ProceduralMemoryScope,
        procedure_id: str,
    ) -> ProcedureRecord | None:
        wanted = procedure_id.strip()
        row = conn.execute(
            f"SELECT payload_json FROM adas_experience_procedures WHERE {_SCOPE_FILTER} AND procedure_id = ?",
            (*_scope_key(scope), wanted),
        ).fetchone()
        return None if row is None else _decode(row["payload_json"], wanted)

    def _save(self, conn: sqlite3.Connection, scope: ProceduralMemoryScope, record: ProcedureRecord) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO adas_experience_procedures VALUES (?, ?, ?, ?, ?)",
            (*_scope_key(scope), record.procedure_id.strip(), _encode(record)),
        )

    def upsert_procedure(self, scope: ProceduralMemoryScope, record: ProcedureRecord) -> ProcedureRecord:
        with self._write() as conn:
            stored = self._staged(conn, scope, record.procedure_id).upsert_procedure(scope, record)
            self._save(conn, scope, stored)
        return stored

    def get_procedure(self, scope: ProceduralMemoryScope, procedure_id: str) -> ProcedureRecord | None:
        return self._load(self._connect(), scope, procedure_id)

    def query_procedure_candidates(
        self,
        scope: ProceduralMemoryScope,
        query: ProcedureQuery,
    ) -> tuple[ProcedureRecord, ...]:
        rows = (
            self._connect()
            .execute(
                "SELECT procedure_id, payload_json FROM adas_experience_procedures "
                f"WHERE {_SCOPE_FILTER} ORDER BY procedure_id",
                _scope_key(scope),
            )
            .fetchall()
        )
        staged = InMemoryProceduralMemoryStore()
        for row in rows:
            staged.upsert_procedure(scope, _decode(row["payload_json"], row["procedure_id"]))
        return staged.query_procedure_candidates(scope, query)

    def deprecate_procedure(self, scope: ProceduralMemoryScope, procedure_id: str) -> ProcedureRecord | None:
        with self._write() as conn:
            updated = self._staged(conn, scope, procedure_id).deprecate_procedure(scope, procedure_id)
            if updated is not None:
                self._save(conn, scope, updated)
        return updated

    def apply_supersession(
        self,
        scope: ProceduralMemoryScope,
        request: ProcedureSupersessionRequest,
    ) -> tuple[ProcedureRecord, ProcedureRecord]:
        with self._write() as conn:
            staged = self._staged(conn, scope, request.superseded_procedure_id, request.superseding_record.procedure_id)
            superseded, superseding = staged.apply_supersession(scope, request)
            self._save(conn, scope, superseded)
            self._save(conn, scope, superseding)
        return superseded, superseding

    def delete_by_source_memory(self, scope: ProceduralMemoryScope, source_memory_id: str) -> int:
        memory_id = (source_memory_id or "").strip()
        if not memory_id:
            return 0
        with self._write() as conn:
            cursor = conn.execute(
                f"DELETE FROM adas_experience_procedures WHERE {_SCOPE_FILTER} AND procedure_id = ?",
                (*_scope_key(scope), procedure_id_for_source_memory(scope, memory_id)),
            )
        return cursor.rowcount
