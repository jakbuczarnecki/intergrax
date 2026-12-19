# © Artur Czarnecki. All rights reserved.

"""ADAS active registration, modes A and E (AHI-ADAS-70.6, 70.7, 70.9).

Append-only per tenant, workspace, application and objective. The latest entry is the registry
pointer (A) and the scope binding (E); a rollback appends the snapshot that preceded the
activation. The canonical agent registry is not written here.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionConflictError,
)

Scope = tuple[str, str, str, str]


class AgentActiveRegistration(BaseModel):
    """``candidate_id`` is ``None`` when the baseline is active again."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    application_id: str = Field(min_length=1)
    objective_id: str = Field(min_length=1)
    task_class: str = Field(min_length=1)
    candidate_id: str | None = None
    version_id: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    rollback_of: str | None = None


def _scope(entry: AgentActiveRegistration) -> Scope:
    return (entry.tenant_id, entry.workspace_id, entry.application_id, entry.objective_id)


def _next_entry(
    history: list[AgentActiveRegistration], entry: AgentActiveRegistration
) -> AgentActiveRegistration | None:
    """The entry to append, or ``None`` when this operation is already recorded."""
    if any(item.operation_id == entry.operation_id for item in history):
        return None
    if entry.rollback_of is None:
        return entry
    if not history or history[-1].operation_id != entry.rollback_of:
        raise PromotionConflictError("active registration no longer matches the activation")
    # By version, not position: an earlier entry may name a candidate that was rolled back since.
    for earlier in reversed(history[:-1]):
        if earlier.rollback_of is None and earlier.version_id == entry.version_id:
            return entry.model_copy(update={"candidate_id": earlier.candidate_id})
    return entry


class AgentRegistrationStore(Protocol):
    def record(self, entry: AgentActiveRegistration) -> None:
        """Append once per operation. A rollback entry restores the preceding snapshot."""
        ...

    def history(self, scope: Scope) -> list[AgentActiveRegistration]:
        """Entries of (tenant, workspace, application, objective); the last one is active."""
        ...


class InMemoryAgentRegistrationStore:
    def __init__(self) -> None:
        self._entries: dict[Scope, list[AgentActiveRegistration]] = {}

    def record(self, entry: AgentActiveRegistration) -> None:
        history = self._entries.setdefault(_scope(entry), [])
        appended = _next_entry(history, entry)
        if appended is not None:
            history.append(appended)

    def history(self, scope: Scope) -> list[AgentActiveRegistration]:
        return list(self._entries.get(scope, ()))


SCHEMA_ADAS_ACTIVE_REGISTRATION_V1 = "adas_active_registration.v1"


def _encode(entry: AgentActiveRegistration) -> str:
    """Stored form: the record body plus the ``schema_version`` key."""
    return json.dumps({"schema_version": SCHEMA_ADAS_ACTIVE_REGISTRATION_V1, **json.loads(entry.model_dump_json())})


def _decode(payload: str) -> AgentActiveRegistration:
    """A row without the ``schema_version`` key was written before versioning and is read as it is."""
    data = json.loads(payload)
    if isinstance(data, dict) and "schema_version" in data:
        version = data.pop("schema_version")
        if version != SCHEMA_ADAS_ACTIVE_REGISTRATION_V1:
            raise PromotionConflictError(
                f"unsupported active registration schema version {version!r}; "
                f"expected {SCHEMA_ADAS_ACTIVE_REGISTRATION_V1!r}"
            )
        payload = json.dumps(data)
    return AgentActiveRegistration.model_validate_json(payload)


class SQLiteAgentRegistrationStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS adas_active_registrations ("
                "entry INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT NOT NULL, "
                "workspace_id TEXT NOT NULL, application_id TEXT NOT NULL, "
                "objective_id TEXT NOT NULL, payload_json TEXT NOT NULL)"
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _read(conn: sqlite3.Connection, scope: Scope) -> list[AgentActiveRegistration]:
        rows = conn.execute(
            "SELECT payload_json FROM adas_active_registrations WHERE tenant_id = ? "
            "AND workspace_id = ? AND application_id = ? AND objective_id = ? ORDER BY entry",
            scope,
        ).fetchall()
        return [_decode(row[0]) for row in rows]

    def record(self, entry: AgentActiveRegistration) -> None:
        scope = _scope(entry)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            appended = _next_entry(self._read(conn, scope), entry)
            if appended is not None:
                conn.execute(
                    "INSERT INTO adas_active_registrations "
                    "(tenant_id, workspace_id, application_id, objective_id, payload_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (*scope, _encode(appended)),
                )

    def history(self, scope: Scope) -> list[AgentActiveRegistration]:
        with self._connection() as conn:
            return self._read(conn, scope)
