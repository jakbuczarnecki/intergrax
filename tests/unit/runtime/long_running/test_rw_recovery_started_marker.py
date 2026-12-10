# © Artur Czarnecki. All rights reserved.

"""AFS-W3-11 PDC-D7-R015: the durable execution-started marker is the production attempt authority."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.runtime.execution.execution_terminal.persistence import InMemoryExecutionTerminalStore
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.long_running.scheduled_resume import ScheduledResume
from intergrax.runtime.long_running.scheduler import LongRunningScheduler
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.long_running.uncertain_reconciler import (
    DoubleExecutionCheck,
    StartedMarker,
    StartedMarkerSource,
    UncertainOutcome,
    UncertainReconciler,
    attempts_from_started_marker,
)
from intergrax.runtime.long_running.wiring import wire_long_running_scheduler_with_host_execution
from tests.qualification.dist_scale_x._p2_support import pg_port_open
from tests.qualification.pdc_x.d7_repair._support import RecordingExecutor, save_paused

pytestmark = [pytest.mark.unit]

_RUN_AT = datetime(2026, 3, 1, tzinfo=UTC)
_BEFORE_DUE = _RUN_AT - timedelta(hours=1)  # only the reconcile phase can act
_TENANT = "t-marker"


def _claimed(store: SQLiteTaskCheckpointStore):
    entry = store.schedule(
        ScheduledResume(
            task_id=f"task_{uuid.uuid4().hex[:8]}",
            tenant_id=_TENANT,
            resume_token="tok",
            run_at_utc=_RUN_AT.isoformat(),
        )
    )
    claims = store.claim_due(before_utc_iso=_RUN_AT.isoformat(), owner_id="w", lease_seconds=300, limit=50)
    return entry, next(c for c in claims if c.schedule_id == entry.schedule_id)


def _sql(store: SQLiteTaskCheckpointStore, sql: str, *params: object) -> None:
    with sqlite3.connect(store._db_path) as conn:
        conn.execute(sql, params)


def _uncertain(store: SQLiteTaskCheckpointStore, schedule_id: str) -> None:
    _sql(store, "UPDATE scheduled_resumes SET status = 'uncertain' WHERE schedule_id = ?", schedule_id)


def _status(store: SQLiteTaskCheckpointStore, schedule_id: str) -> str:
    with sqlite3.connect(store._db_path) as conn:
        row = conn.execute("SELECT status FROM scheduled_resumes WHERE schedule_id = ?", (schedule_id,)).fetchone()
    return str(row[0])


def _wire(store: SQLiteTaskCheckpointStore, terminal: ExecutionTerminalService, host: MagicMock):
    # No attempt_counter: the production default composes the started-marker counter.
    wiring = wire_long_running_scheduler_with_host_execution(
        checkpoint_store=store, host_execution=host, execution_terminal=terminal
    )
    assert wiring is not None
    return wiring


def _terminal(entry: ScheduledResume, terminal: ExecutionTerminalService) -> None:
    terminal.commit_terminal_outcome(
        tenant_id=_TENANT, task_id=entry.task_id, outcome=ExecutionTerminalOutcome.COMPLETED
    )


@pytest.mark.asyncio
async def test_started_marker_and_terminal_record_resolves_completed(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "m.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry, claim = _claimed(store)
    store.mark_execution_started(claim)
    _uncertain(store, entry.schedule_id)
    _terminal(entry, terminal)
    host = MagicMock()
    await _wire(store, terminal, host).scheduler.tick(now=_BEFORE_DUE)
    assert _status(store, entry.schedule_id) == "completed"
    assert host.mock_calls == []


@pytest.mark.asyncio
async def test_claimed_row_that_never_reached_execution_is_pending_exactly_once(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "m.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry, _claim = _claimed(store)  # claimed (fence 1), marker never written
    _uncertain(store, entry.schedule_id)
    host = MagicMock()
    wiring = _wire(store, terminal, host)
    await wiring.scheduler.tick(now=_BEFORE_DUE)
    assert _status(store, entry.schedule_id) == "pending"
    await wiring.scheduler.tick(now=_BEFORE_DUE)  # nothing UNCERTAIN left to resolve a second time
    assert _status(store, entry.schedule_id) == "pending"
    assert host.mock_calls == []


@pytest.mark.asyncio
async def test_started_marker_without_terminal_record_stays_uncertain(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "m.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry, claim = _claimed(store)
    store.mark_execution_started(claim)
    _uncertain(store, entry.schedule_id)
    await _wire(store, terminal, MagicMock()).scheduler.tick(now=_BEFORE_DUE)
    assert _status(store, entry.schedule_id) == "uncertain"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_terminal", [False, True])
async def test_legacy_row_with_null_marker_column_stays_uncertain(tmp_path: Path, with_terminal: bool) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "m.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry, _claim = _claimed(store)
    _sql(
        store,
        "UPDATE scheduled_resumes SET started_count = NULL, started_fence = NULL WHERE schedule_id = ?",
        entry.schedule_id,
    )
    _uncertain(store, entry.schedule_id)
    if with_terminal:
        _terminal(entry, terminal)
    assert store.read_started_marker(entry.schedule_id) is None
    await _wire(store, terminal, MagicMock()).scheduler.tick(now=_BEFORE_DUE)
    assert _status(store, entry.schedule_id) == "uncertain"


def test_pre_marker_database_is_migrated_additively_and_reads_unknown(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE scheduled_resumes (schedule_id TEXT PRIMARY KEY, task_id TEXT NOT NULL,"
            " tenant_id TEXT NOT NULL, resume_token TEXT NOT NULL, run_at_utc TEXT NOT NULL,"
            " status TEXT NOT NULL DEFAULT 'pending', resume_metadata_json TEXT NOT NULL DEFAULT '{}',"
            " created_at_utc TEXT NOT NULL, owner_id TEXT, lease_expires_at_utc TEXT,"
            " fence INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute(
            "INSERT INTO scheduled_resumes (schedule_id, task_id, tenant_id, resume_token, run_at_utc, status,"
            " created_at_utc, fence) VALUES ('old1', 't', ?, 'tok', ?, 'uncertain', ?, 3)",
            (_TENANT, _RUN_AT.isoformat(), _RUN_AT.isoformat()),
        )
    store = SQLiteTaskCheckpointStore(db_path=db)
    assert store.read_started_marker("old1") is None
    assert store.list_uncertain(10)[0].fence == 3


@pytest.mark.asyncio
async def test_started_marker_read_failure_stays_uncertain(tmp_path: Path) -> None:
    class _Broken(SQLiteTaskCheckpointStore):
        def read_started_marker(self, schedule_id: str):  # type: ignore[no-untyped-def]
            raise RuntimeError("store read failed")

    store = _Broken(db_path=tmp_path / "m.db")
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    entry, _claim = _claimed(store)
    _uncertain(store, entry.schedule_id)  # no terminal record; the marker cannot be read
    await _wire(store, terminal, MagicMock()).scheduler.tick(now=_BEFORE_DUE)
    assert _status(store, entry.schedule_id) == "uncertain"


def test_double_execution_stays_reachable_across_fences(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "m.db")
    entry, claim = _claimed(store)
    store.mark_execution_started(claim)
    _sql(store, "UPDATE scheduled_resumes SET status = 'pending' WHERE schedule_id = ?", entry.schedule_id)
    second = store.claim_due(before_utc_iso=_RUN_AT.isoformat(), owner_id="w2", lease_seconds=300)[0]
    assert second.fence == claim.fence + 1
    store.mark_execution_started(second)
    marker = store.read_started_marker(entry.schedule_id)
    assert marker == StartedMarker(started_fence=second.fence, started_count=2)
    assert attempts_from_started_marker(marker, fence=second.fence) == 2
    _uncertain(store, entry.schedule_id)
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    _terminal(entry, terminal)
    reconciler = _wire(store, terminal, MagicMock()).scheduler._uncertain_reconciler
    assert isinstance(reconciler, UncertainReconciler)
    (record,) = reconciler.reconcile_once(_BEFORE_DUE)
    assert record.double_execution is DoubleExecutionCheck.VIOLATED
    assert record.outcome is UncertainOutcome.UNPROVEN
    assert _status(store, entry.schedule_id) == "uncertain"


def test_attempts_from_started_marker_is_fail_closed() -> None:
    f = attempts_from_started_marker
    assert f(None, fence=1) is None
    assert f(StartedMarker(None, 0), fence=1) == 0
    assert f(StartedMarker(1, 1), fence=1) == 1
    assert f(StartedMarker(1, 1), fence=2) == 1  # earlier start: never proven not started
    assert f(StartedMarker(3, 1), fence=2) is None  # marker ahead of the row fence: incoherent
    assert f(StartedMarker(None, 1), fence=1) is None
    assert f(StartedMarker(1, -1), fence=1) is None
    assert f(StartedMarker(2, 0), fence=2) is None


def test_mark_execution_started_is_fenced_and_once_per_fence(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "m.db")
    entry, claim = _claimed(store)
    assert isinstance(store, StartedMarkerSource)
    store.mark_execution_started(claim)
    with pytest.raises(StaleClaimError):
        store.mark_execution_started(claim)  # same fence twice
    assert store.read_started_marker(entry.schedule_id) == StartedMarker(claim.fence, 1)


@pytest.mark.asyncio
async def test_scheduler_writes_marker_before_host_handoff_and_not_at_claim(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "m.db")
    seen: list[StartedMarker | None] = []
    holder: dict[str, str] = {}

    class _Executor(RecordingExecutor):
        async def resume_task(self, task, *, checkpoint):  # type: ignore[no-untyped-def]
            seen.append(store.read_started_marker(holder["id"]))
            return await super().resume_task(task, checkpoint=checkpoint)

    scheduler = LongRunningScheduler(store, _Executor(), schedule_store=store, ledger=store, owner_id="a")
    checkpoint = save_paused(store)
    entry = scheduler.schedule_resume(
        task_id=checkpoint.task_id,
        tenant_id=checkpoint.tenant_id,
        resume_token=checkpoint.resume_token,
        run_at_utc=(datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
    )
    holder["id"] = entry.schedule_id
    assert store.read_started_marker(entry.schedule_id) == StartedMarker(None, 0)  # scheduling: not started
    await scheduler.tick(now=datetime.now(UTC))
    assert seen == [StartedMarker(1, 1)], "marker must be durable when the host hand-off happens"


@pytest.mark.asyncio
async def test_failed_marker_write_means_no_execution(tmp_path: Path) -> None:
    class _NoMark(SQLiteTaskCheckpointStore):
        def mark_execution_started(self, claim):  # type: ignore[no-untyped-def]
            raise RuntimeError("marker write failed")

    store = _NoMark(db_path=tmp_path / "m.db")
    executor = RecordingExecutor()
    scheduler = LongRunningScheduler(store, executor, schedule_store=store, ledger=store, owner_id="a")
    checkpoint = save_paused(store)
    scheduler.schedule_resume(
        task_id=checkpoint.task_id,
        tenant_id=checkpoint.tenant_id,
        resume_token=checkpoint.resume_token,
        run_at_utc=(datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
    )
    with pytest.raises(RuntimeError):
        await scheduler.tick(now=datetime.now(UTC))
    assert executor.fired == []


@pytest.mark.skipif(not pg_port_open(), reason="PostgreSQL qual infra unavailable")
def test_postgresql_started_marker_contract() -> None:
    from intergrax.integrations.providers.relational_store.postgresql.config import PostgreSQLIntegrationConfig
    from intergrax.runtime.long_running.postgresql_task_checkpoint_store import PostgreSQLTaskCheckpointStore

    schema = f"afs_w311_{uuid.uuid4().hex[:8]}"
    config = PostgreSQLIntegrationConfig.from_env().model_copy(update={"tenant_schema": schema})
    store = PostgreSQLTaskCheckpointStore(config=config)
    assert isinstance(store, StartedMarkerSource)
    entry = store.schedule(
        ScheduledResume(task_id="t", tenant_id=_TENANT, resume_token="tok", run_at_utc=_RUN_AT.isoformat())
    )
    assert store.read_started_marker(entry.schedule_id) == StartedMarker(None, 0)
    claim = store.claim_due(before_utc_iso=_RUN_AT.isoformat(), owner_id="w", lease_seconds=300)[0]
    assert store.read_started_marker(entry.schedule_id) == StartedMarker(None, 0)
    store.mark_execution_started(claim)
    assert store.read_started_marker(entry.schedule_id) == StartedMarker(claim.fence, 1)
    with pytest.raises(StaleClaimError):
        store.mark_execution_started(claim)
    with store._provider.transaction() as session:
        session.execute(
            "UPDATE scheduled_resumes SET started_count = NULL WHERE schedule_id = %s", (entry.schedule_id,)
        )
    assert store.read_started_marker(entry.schedule_id) is None


# ---------------------------------------------------------------- crash windows through the scheduler


def _scheduler_with_reconciler(store: SQLiteTaskCheckpointStore, executor: RecordingExecutor) -> LongRunningScheduler:
    from intergrax.runtime.long_running.uncertain_reconciler import ExecutionTerminalEvidence
    from intergrax.runtime.long_running.wiring import started_marker_attempt_counter

    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    reconciler = UncertainReconciler(
        store,
        ExecutionTerminalEvidence(terminal, schedule_attempt_counter=started_marker_attempt_counter(store)),
    )
    return LongRunningScheduler(
        store,
        executor,
        schedule_store=store,
        ledger=store,
        owner_id="a",
        execution_terminal=terminal,
        uncertain_reconciler=reconciler,
    )


def _schedule_due(store: SQLiteTaskCheckpointStore, scheduler: LongRunningScheduler) -> ScheduledResume:
    checkpoint = save_paused(store)
    return scheduler.schedule_resume(
        task_id=checkpoint.task_id,
        tenant_id=checkpoint.tenant_id,
        resume_token=checkpoint.resume_token,
        run_at_utc=(datetime.now(UTC) - timedelta(seconds=5)).isoformat(),
    )


def _expire_leases(store: SQLiteTaskCheckpointStore) -> None:
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    for table in ("scheduled_resumes", "scheduler_ledger"):
        _sql(store, f"UPDATE {table} SET lease_expires_at_utc = ? WHERE lease_expires_at_utc IS NOT NULL", past)  # noqa: S608


@pytest.mark.asyncio
async def test_crash_before_the_marker_is_redriven_exactly_once(tmp_path: Path) -> None:
    class _FailsOnce(SQLiteTaskCheckpointStore):
        failed = False

        def mark_execution_started(self, claim):  # type: ignore[no-untyped-def]
            if not self.failed:
                type(self).failed = True
                raise RuntimeError("crash before the marker")
            super().mark_execution_started(claim)

    store = _FailsOnce(db_path=tmp_path / "m.db")
    executor = RecordingExecutor()
    scheduler = _scheduler_with_reconciler(store, executor)
    entry = _schedule_due(store, scheduler)
    with pytest.raises(RuntimeError):
        await scheduler.tick(now=datetime.now(UTC))
    assert executor.fired == []
    _expire_leases(store)
    await scheduler.tick(now=datetime.now(UTC))  # lease expiry -> UNCERTAIN -> reconciled NOT_STARTED -> pending
    assert _status(store, entry.schedule_id) == "pending"
    await scheduler.tick(now=datetime.now(UTC))
    assert len(executor.fired) == 1
    assert _status(store, entry.schedule_id) == "completed"


@pytest.mark.asyncio
async def test_crash_after_the_ledger_claim_is_never_redriven_into_a_silent_skip(tmp_path: Path) -> None:
    class _CrashAfterLedgerClaim(SQLiteTaskCheckpointStore):
        crashed = False

        def claim_action(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            claim = super().claim_action(*args, **kwargs)
            if claim is not None and not type(self).crashed:
                type(self).crashed = True
                raise RuntimeError("crash right after the ledger claim")
            return claim

    store = _CrashAfterLedgerClaim(db_path=tmp_path / "m.db")
    executor = RecordingExecutor()
    scheduler = _scheduler_with_reconciler(store, executor)
    entry = _schedule_due(store, scheduler)
    with pytest.raises(RuntimeError):
        await scheduler.tick(now=datetime.now(UTC))
    _expire_leases(store)
    for _ in range(3):
        await scheduler.tick(now=datetime.now(UTC))
    # The ledger action is owned by the interrupted attempt: the row is not provably not started, so it stays
    # UNCERTAIN for an operator. It is never pending-then-SKIPPED (a silently lost resume) and never executed twice.
    assert _status(store, entry.schedule_id) == "uncertain"
    assert executor.fired == []
