# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from intergrax.runtime.governance.contracts.metrics_record_dto import RunMetricsRecord
from intergrax.runtime.governance.sqlite_execution_metrics_store import (
    ExecutionMetricsStoreClosedError,
    ExecutionMetricsStoreCorruptRecordError,
    SQLiteExecutionMetricsStore,
)
from intergrax.runtime.replay.metrics import ExecutionMetrics

pytestmark = pytest.mark.unit


def _record(run_id: str, agent_id: str = "agent-a", duration: float | None = 1.5) -> RunMetricsRecord:
    return RunMetricsRecord(
        run_id=run_id,
        agent_id=agent_id,
        metrics=ExecutionMetrics(
            step_count=3,
            total_llm_calls=2,
            total_tool_calls=1,
            total_artifacts=4,
            total_tokens=120,
            duration=duration,
            tool_steps_ratio=1 / 3,
            llm_steps_ratio=2 / 3,
        ),
    )


def _db(tmp_path: Path) -> str:
    return str(tmp_path / "metrics.sqlite3")


def test_records_survive_restart(tmp_path: Path) -> None:
    first = SQLiteExecutionMetricsStore(_db(tmp_path), tenant_id="tenant-a")
    first.save(_record("run-1"))
    first.save(_record("run-2", duration=None))
    first.close()

    reopened = SQLiteExecutionMetricsStore(_db(tmp_path), tenant_id="tenant-a")

    assert reopened.get_recent("agent-a", 10) == [
        _record("run-1"),
        _record("run-2", duration=None),
    ]
    reopened.close()


def test_tenants_sharing_a_database_are_isolated(tmp_path: Path) -> None:
    tenant_a = SQLiteExecutionMetricsStore(_db(tmp_path), tenant_id="tenant-a")
    tenant_b = SQLiteExecutionMetricsStore(_db(tmp_path), tenant_id="tenant-b")
    tenant_a.save(_record("run-a"))
    tenant_b.save(_record("run-b"))

    assert tenant_a.get_recent("agent-a", 10) == [_record("run-a")]
    assert tenant_b.get_recent("agent-a", 10) == [_record("run-b")]
    tenant_a.close()
    tenant_b.close()


def test_get_recent_returns_newest_window_oldest_first_per_agent(tmp_path: Path) -> None:
    store = SQLiteExecutionMetricsStore(_db(tmp_path), tenant_id="tenant-a")
    for index in range(1, 5):
        store.save(_record(f"run-{index}"))
        store.save(_record(f"other-{index}", agent_id="agent-b"))

    assert [r.run_id for r in store.get_recent("agent-a", 2)] == ["run-3", "run-4"]
    assert [r.run_id for r in store.get_recent("agent-a", 10)] == [
        "run-1",
        "run-2",
        "run-3",
        "run-4",
    ]
    assert store.get_recent("unknown-agent", 5) == []
    store.close()


@pytest.mark.parametrize("tenant_id", ["", "   "])
def test_empty_tenant_id_is_rejected(tmp_path: Path, tenant_id: str) -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        SQLiteExecutionMetricsStore(_db(tmp_path), tenant_id=tenant_id)


@pytest.mark.parametrize(
    "db_path",
    ["", "   ", ":memory:", "file::memory:?cache=shared", "file:metrics?mode=memory"],
)
def test_non_durable_database_path_is_rejected(db_path: str) -> None:
    with pytest.raises(ValueError, match="db_path"):
        SQLiteExecutionMetricsStore(db_path, tenant_id="tenant-a")


@pytest.mark.parametrize("limit", [0, -1, True])
def test_non_positive_limit_is_rejected(tmp_path: Path, limit: int) -> None:
    store = SQLiteExecutionMetricsStore(_db(tmp_path), tenant_id="tenant-a")
    store.save(_record("run-1"))

    with pytest.raises(ValueError, match="limit"):
        store.get_recent("agent-a", limit)
    store.close()


def test_closed_store_fails_closed(tmp_path: Path) -> None:
    store = SQLiteExecutionMetricsStore(_db(tmp_path), tenant_id="tenant-a")
    store.close()

    with pytest.raises(ExecutionMetricsStoreClosedError):
        store.save(_record("run-1"))
    with pytest.raises(ExecutionMetricsStoreClosedError):
        store.get_recent("agent-a", 1)


@pytest.mark.parametrize(
    "payload",
    [
        "not-json",
        "[]",
        "{}",
        '{"step_count": "3"}',
    ],
)
def test_unreadable_row_fails_closed(tmp_path: Path, payload: str) -> None:
    store = SQLiteExecutionMetricsStore(_db(tmp_path), tenant_id="tenant-a")
    store.save(_record("run-1"))
    connection = sqlite3.connect(_db(tmp_path))
    with connection:
        connection.execute("UPDATE execution_metrics SET metrics_json = ?", (payload,))
    connection.close()

    with pytest.raises(ExecutionMetricsStoreCorruptRecordError):
        store.get_recent("agent-a", 1)
    store.close()
