# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Durable, tenant-scoped SQLite implementation of ``ExecutionMetricsStore``."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict

from intergrax.runtime.governance.contracts.metrics_record_dto import RunMetricsRecord
from intergrax.runtime.governance.contracts.metrics_store import ExecutionMetricsStore
from intergrax.runtime.replay.metrics import ExecutionMetrics

_COUNT_FIELDS = (
    "step_count",
    "total_llm_calls",
    "total_tool_calls",
    "total_artifacts",
    "total_tokens",
)
_RATIO_FIELDS = ("tool_steps_ratio", "llm_steps_ratio")
_METRIC_FIELDS = frozenset((*_COUNT_FIELDS, *_RATIO_FIELDS, "duration"))


class ExecutionMetricsStoreClosedError(RuntimeError):
    """The store was used after ``close()``."""


class ExecutionMetricsStoreCorruptRecordError(RuntimeError):
    """A persisted metrics row cannot be read back as a valid record."""


class SQLiteExecutionMetricsStore(ExecutionMetricsStore):
    """Single-host execution metrics history bound to exactly one tenant."""

    def __init__(self, db_path: str, *, tenant_id: str) -> None:
        path = db_path.strip()
        if not path or path == ":memory:" or path.lower().startswith("file:"):
            raise ValueError("db_path must be an explicit on-disk database file path")
        if not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        self._db_path = db_path
        self._tenant_id = tenant_id
        self._closed = False
        self._init_schema()

    def save(self, record: RunMetricsRecord) -> None:
        payload = json.dumps(asdict(record.metrics), sort_keys=True)
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO execution_metrics (tenant_id, agent_id, run_id, metrics_json) VALUES (?, ?, ?, ?)",
                (self._tenant_id, record.agent_id, record.run_id, payload),
            )

    def get_recent(self, agent_id: str, limit: int) -> list[RunMetricsRecord]:
        if isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT run_id, metrics_json FROM execution_metrics "
                "WHERE tenant_id = ? AND agent_id = ? ORDER BY sequence DESC LIMIT ?",
                (self._tenant_id, agent_id, limit),
            ).fetchall()
        return [_read_record(agent_id, run_id, payload) for run_id, payload in reversed(rows)]

    def close(self) -> None:
        self._closed = True

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise ExecutionMetricsStoreClosedError("execution metrics store is closed")
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute("PRAGMA synchronous=FULL;")
            with conn:
                yield conn

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS execution_metrics ("
                "sequence INTEGER PRIMARY KEY AUTOINCREMENT, "
                "tenant_id TEXT NOT NULL, "
                "agent_id TEXT NOT NULL, "
                "run_id TEXT NOT NULL, "
                "metrics_json TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS execution_metrics_tenant_agent "
                "ON execution_metrics (tenant_id, agent_id, sequence)"
            )


def _read_record(agent_id: str, run_id: object, payload: object) -> RunMetricsRecord:
    if not isinstance(run_id, str) or not isinstance(payload, str):
        raise ExecutionMetricsStoreCorruptRecordError("execution metrics row has invalid columns")
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ExecutionMetricsStoreCorruptRecordError(
            f"execution metrics row for run {run_id!r} is not valid JSON"
        ) from exc
    if not isinstance(data, dict) or data.keys() != _METRIC_FIELDS:
        raise ExecutionMetricsStoreCorruptRecordError(
            f"execution metrics row for run {run_id!r} has an unexpected shape"
        )
    valid = (
        all(type(data[name]) is int for name in _COUNT_FIELDS)
        and all(type(data[name]) in (int, float) for name in _RATIO_FIELDS)
        and (data["duration"] is None or type(data["duration"]) in (int, float))
    )
    if not valid:
        raise ExecutionMetricsStoreCorruptRecordError(
            f"execution metrics row for run {run_id!r} has invalid value types"
        )
    return RunMetricsRecord(run_id=run_id, agent_id=agent_id, metrics=ExecutionMetrics(**data))
