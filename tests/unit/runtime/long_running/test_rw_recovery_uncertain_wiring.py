# © Artur Czarnecki. All rights reserved.

"""AFS-W3-11 PDC-D7-R015: the production wiring composes the UNCERTAIN reconciler (no double execution)."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
from intergrax.runtime.execution.execution_terminal.persistence import InMemoryExecutionTerminalStore
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.long_running.scheduled_resume import ScheduledResume
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.long_running.wiring import wire_long_running_scheduler_with_host_execution

pytestmark = [pytest.mark.unit]

_RUN_AT = datetime(2026, 3, 1, tzinfo=UTC)
_TENANT = "t-wire"


def _make_uncertain(store: SQLiteTaskCheckpointStore) -> ScheduledResume:
    entry = store.schedule(
        ScheduledResume(
            task_id=f"task_{uuid.uuid4().hex[:8]}",
            tenant_id=_TENANT,
            resume_token="tok",
            run_at_utc=_RUN_AT.isoformat(),
        )
    )
    claims = store.claim_due(before_utc_iso=_RUN_AT.isoformat(), owner_id="w", lease_seconds=300, limit=50)
    assert entry.schedule_id in {c.schedule_id for c in claims}
    with sqlite3.connect(store._db_path) as conn:
        conn.execute("UPDATE scheduled_resumes SET status = 'uncertain' WHERE schedule_id = ?", (entry.schedule_id,))
    return entry


def _status(store: SQLiteTaskCheckpointStore, schedule_id: str) -> str:
    with sqlite3.connect(store._db_path) as conn:
        return str(
            conn.execute("SELECT status FROM scheduled_resumes WHERE schedule_id = ?", (schedule_id,)).fetchone()[0]
        )


def _wire(store: SQLiteTaskCheckpointStore, terminal: ExecutionTerminalService, host: MagicMock, **extra: object):
    wiring = wire_long_running_scheduler_with_host_execution(
        checkpoint_store=store,
        host_execution=host,
        execution_terminal=terminal,
        **extra,  # type: ignore[arg-type]
    )
    assert wiring is not None
    return wiring


# "now" is before the schedule is due, so a tick can only run the reconcile phase, never a resume.
_BEFORE_DUE = _RUN_AT - timedelta(hours=1)


@pytest.mark.asyncio
async def test_wiring_reconciles_terminal_task_without_execution(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "w.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry = _make_uncertain(store)
    terminal.commit_terminal_outcome(
        tenant_id=_TENANT, task_id=entry.task_id, outcome=ExecutionTerminalOutcome.COMPLETED
    )
    host = MagicMock()
    wiring = _wire(store, terminal, host, attempt_counter=lambda tenant_id, task_id: 1)

    await wiring.scheduler.tick(now=_BEFORE_DUE)

    assert _status(store, entry.schedule_id) == "completed"
    assert host.mock_calls == [], "the reconciler must never execute a resume"
    await wiring.scheduler.tick(now=_BEFORE_DUE)
    assert _status(store, entry.schedule_id) == "completed"


@pytest.mark.asyncio
async def test_wiring_not_started_proven_returns_to_pending_and_is_not_executed_by_reconcile(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "w.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry = _make_uncertain(store)
    host = MagicMock()
    wiring = _wire(store, terminal, host, attempt_counter=lambda tenant_id, task_id: 0)

    await wiring.scheduler.tick(now=_BEFORE_DUE)

    assert _status(store, entry.schedule_id) == "pending"
    assert host.mock_calls == []


@pytest.mark.asyncio
async def test_wiring_without_attempt_evidence_fails_closed(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "w.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry = _make_uncertain(store)
    # A row that predates the started marker has no attempt evidence (unknown, never zero).
    with sqlite3.connect(store._db_path) as conn:
        conn.execute("UPDATE scheduled_resumes SET started_count = NULL WHERE schedule_id = ?", (entry.schedule_id,))
    terminal.commit_terminal_outcome(
        tenant_id=_TENANT, task_id=entry.task_id, outcome=ExecutionTerminalOutcome.COMPLETED
    )
    host = MagicMock()
    wiring = _wire(store, terminal, host)

    await wiring.scheduler.tick(now=_BEFORE_DUE)

    assert _status(store, entry.schedule_id) == "uncertain"
    assert host.mock_calls == []


@pytest.mark.asyncio
async def test_wiring_observed_double_execution_is_never_resolved(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "w.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry = _make_uncertain(store)
    host = MagicMock()
    wiring = _wire(store, terminal, host, attempt_counter=lambda tenant_id, task_id: 2)

    await wiring.scheduler.tick(now=_BEFORE_DUE)

    assert _status(store, entry.schedule_id) == "uncertain"
    assert host.mock_calls == []


class _FailingTerminalService(ExecutionTerminalService):
    """Real service whose terminal read raises (store outage)."""

    def get_terminal_record(self, *, tenant_id: str, task_id: str):  # type: ignore[no-untyped-def]
        raise RuntimeError("terminal store unavailable")


@pytest.mark.asyncio
async def test_wiring_terminal_read_failure_fails_closed_even_with_zero_attempts(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "w.db")
    terminal = _FailingTerminalService(InMemoryExecutionTerminalStore())
    entry = _make_uncertain(store)
    host = MagicMock()
    wiring = _wire(store, terminal, host, attempt_counter=lambda tenant_id, task_id: 0)

    await wiring.scheduler.tick(now=_BEFORE_DUE)

    assert _status(store, entry.schedule_id) == "uncertain", (
        "an unreadable terminal authority must not prove not-started"
    )
    assert host.mock_calls == []


@pytest.mark.asyncio
async def test_wiring_attempt_counter_failure_fails_closed(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "w.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry = _make_uncertain(store)
    terminal.commit_terminal_outcome(
        tenant_id=_TENANT, task_id=entry.task_id, outcome=ExecutionTerminalOutcome.COMPLETED
    )
    host = MagicMock()

    def _boom(tenant_id: str, task_id: str) -> int | None:
        raise RuntimeError("attempt store unavailable")

    wiring = _wire(store, terminal, host, attempt_counter=_boom)

    await wiring.scheduler.tick(now=_BEFORE_DUE)

    assert _status(store, entry.schedule_id) == "uncertain"
    assert host.mock_calls == []
