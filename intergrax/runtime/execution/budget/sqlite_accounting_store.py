# © Artur Czarnecki. All rights reserved.

"""Durable append-only event store of the aggregate accounting owner (AHS-XP-02).

One table of events; update and delete are refused by triggers. The owner replays the events on
construction, so reservations stay charged and records stay recorded across a restart.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from intergrax.runtime.execution.budget.aggregate_accounting import AccountingEvent, AccountingScope

SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1 = "aggregate_accounting_event.v1"
_VERSION_KEY = "schema_version"


class AccountingEventSchemaError(ValueError):
    """An accounting event payload cannot be stored or read under the schema version."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS aggregate_accounting_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    scope_ref TEXT NOT NULL,
    kind TEXT NOT NULL,
    event_key TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS aggregate_accounting_events_no_update
BEFORE UPDATE ON aggregate_accounting_events
BEGIN SELECT RAISE(ABORT, 'aggregate accounting events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS aggregate_accounting_events_no_delete
BEFORE DELETE ON aggregate_accounting_events
BEGIN SELECT RAISE(ABORT, 'aggregate accounting events are append-only'); END;
"""


def _event_payload(stored: str) -> dict[str, object]:
    """The event payload of a stored row without the version key; an unknown version is refused.

    A row with no ``schema_version`` key was written before versioning and is read as it is. Rows are
    append-only and are never rewritten.
    """
    data = json.loads(stored)
    if not isinstance(data, dict):
        raise AccountingEventSchemaError("stored accounting event payload is not a JSON object")
    if _VERSION_KEY not in data:
        return data
    version = data.pop(_VERSION_KEY)
    if version != SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1:
        raise AccountingEventSchemaError(
            f"unsupported accounting event schema version {version!r}; "
            f"expected {SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1!r}"
        )
    return data


class SqliteAccountingEventLog:
    """``AccountingEventLog`` in a single SQLite file; appends are committed immediately."""

    is_durable = True  # a regular file path only; non-persistent database names are refused above

    def __init__(self, db_path: Path) -> None:
        raw = str(db_path).strip()
        if not raw or raw == ":memory:" or raw.startswith("file:"):
            # SQLite treats these as private in-memory or temporary databases that vanish on close.
            raise ValueError(f"accounting store needs a file path, not a non-persistent database: {raw!r}")
        self._db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            self._connection = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
            self._connection.executescript(_SCHEMA)
        return self._connection

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> SqliteAccountingEventLog:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def append(self, event: AccountingEvent) -> None:
        if _VERSION_KEY in event.payload:
            raise AccountingEventSchemaError(f"event payload must not use the reserved key {_VERSION_KEY!r}")
        payload = json.dumps(
            {**event.payload, _VERSION_KEY: SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        with self._lock:
            self._connect().execute(
                "INSERT INTO aggregate_accounting_events"
                " (tenant_id, workspace_id, scope_ref, kind, event_key, payload) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    event.scope.tenant_id,
                    event.scope.workspace_id,
                    event.scope.scope_ref,
                    event.kind,
                    event.key,
                    payload,
                ),
            )

    def load(self) -> tuple[AccountingEvent, ...]:
        with self._lock:
            rows = (
                self._connect()
                .execute(
                    "SELECT tenant_id, workspace_id, scope_ref, kind, event_key, payload"
                    " FROM aggregate_accounting_events ORDER BY seq"
                )
                .fetchall()
            )
        return tuple(
            AccountingEvent(AccountingScope(tenant, workspace, scope_ref), kind, key, _event_payload(payload))
            for tenant, workspace, scope_ref, kind, key, payload in rows
        )
