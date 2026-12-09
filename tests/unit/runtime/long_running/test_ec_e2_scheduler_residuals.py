# © Artur Czarnecki. All rights reserved.

"""EC-E2 scheduler residuals: UncertainScheduleSource stores, notify_channel precedence, idempotency."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from intergrax.runtime.long_running import coordinator as coordinator_module
from intergrax.runtime.long_running.notification import NotificationAdapter
from intergrax.runtime.long_running.scheduled_resume import ScheduledResume, ScheduledResumeStatus
from intergrax.runtime.long_running.scheduler import LongRunningScheduler
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.long_running.uncertain_reconciler import (
    UncertainOutcome,
    UncertainScheduleSource,
)
from intergrax.runtime.long_running.wiring import wire_long_running_scheduler_with_host_execution
from intergrax.runtime.notifications.models import NotificationMessage
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskLongRunningOptions
from tests.qualification.dist_scale_x._p2_support import pg_port_open
from tests.qualification.pdc_x.d7_repair._support import RecordingExecutor, save_paused

pytestmark = [pytest.mark.unit]


class _Recording(NotificationAdapter):
    def __init__(self) -> None:
        self.messages: list[NotificationMessage] = []

    async def notify(self, message: NotificationMessage) -> None:
        self.messages.append(message)


# ---------------------------------------------------------------- UncertainScheduleSource


def _make_uncertain(store, *, tenant_id: str, run_at: datetime) -> ScheduledResume:
    entry = store.schedule(
        ScheduledResume(
            task_id=f"task_{uuid.uuid4().hex[:8]}",
            tenant_id=tenant_id,
            resume_token="tok",
            run_at_utc=run_at.isoformat(),
        )
    )
    claims = store.claim_due(before_utc_iso=run_at.isoformat(), owner_id="w", lease_seconds=300, limit=50)
    assert entry.schedule_id in {c.schedule_id for c in claims}
    with sqlite3.connect(store._db_path) as conn:
        conn.execute("UPDATE scheduled_resumes SET status = 'uncertain' WHERE schedule_id = ?", (entry.schedule_id,))
    return entry


def _status(store, schedule_id: str) -> str:
    with sqlite3.connect(store._db_path) as conn:
        return conn.execute("SELECT status FROM scheduled_resumes WHERE schedule_id = ?", (schedule_id,)).fetchone()[0]


def test_sqlite_store_implements_uncertain_source(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "u.db")
    assert isinstance(store, UncertainScheduleSource)


def test_sqlite_list_uncertain_is_ordered_limited_and_tenant_scoped(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "u.db")
    t0 = datetime(2026, 3, 1, tzinfo=UTC)
    a = _make_uncertain(store, tenant_id="ta", run_at=t0)
    b = _make_uncertain(store, tenant_id="tb", run_at=t0 + timedelta(minutes=1))
    c = _make_uncertain(store, tenant_id="ta", run_at=t0 + timedelta(minutes=2))
    assert [e.schedule_id for e in store.list_uncertain(10)] == [a.schedule_id, b.schedule_id, c.schedule_id]
    assert [e.schedule_id for e in store.list_uncertain(2)] == [a.schedule_id, b.schedule_id]
    assert [e.schedule_id for e in store.list_uncertain(10, tenant_id="ta")] == [a.schedule_id, c.schedule_id]
    assert store.list_uncertain(0) == []
    assert all(e.status is ScheduledResumeStatus.UNCERTAIN for e in store.list_uncertain(10))


def test_sqlite_list_uncertain_skips_malformed_row_without_starving_others(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "u.db")
    t0 = datetime(2026, 3, 1, tzinfo=UTC)
    bad = _make_uncertain(store, tenant_id="ta", run_at=t0)
    good = _make_uncertain(store, tenant_id="ta", run_at=t0 + timedelta(minutes=1))
    with sqlite3.connect(store._db_path) as conn:
        conn.execute(
            "UPDATE scheduled_resumes SET resume_metadata_json = 'not json' WHERE schedule_id = ?",
            (bad.schedule_id,),
        )
    assert [e.schedule_id for e in store.list_uncertain(1)] == [good.schedule_id]


def test_sqlite_resolve_uncertain_is_fenced_tenant_scoped_and_once(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "u.db")
    entry = _make_uncertain(store, tenant_id="ta", run_at=datetime(2026, 3, 1, tzinfo=UTC))
    proven = UncertainOutcome.EXECUTION_PROVEN
    assert store.resolve_uncertain(entry.schedule_id, expected_fence=99, outcome=proven) is False
    assert store.resolve_uncertain(entry.schedule_id, expected_fence=1, outcome=proven, tenant_id="other") is False
    assert _status(store, entry.schedule_id) == "uncertain"
    with pytest.raises(ValueError):
        store.resolve_uncertain(entry.schedule_id, expected_fence=1, outcome=UncertainOutcome.UNPROVEN)
    assert store.resolve_uncertain(entry.schedule_id, expected_fence=1, outcome=proven, tenant_id="ta")
    assert _status(store, entry.schedule_id) == "completed"
    assert store.resolve_uncertain(entry.schedule_id, expected_fence=1, outcome=proven) is False


def test_sqlite_not_started_proven_returns_row_to_pending_for_one_redrive(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "u.db")
    t0 = datetime(2026, 3, 1, tzinfo=UTC)
    entry = _make_uncertain(store, tenant_id="ta", run_at=t0)
    assert store.resolve_uncertain(entry.schedule_id, expected_fence=1, outcome=UncertainOutcome.NOT_STARTED_PROVEN)
    assert _status(store, entry.schedule_id) == "pending"
    assert store.list_uncertain(10) == []
    claims = store.claim_due(before_utc_iso=t0.isoformat(), owner_id="w2", lease_seconds=60)
    assert [c.schedule_id for c in claims] == [entry.schedule_id]
    assert claims[0].fence == 2


@pytest.mark.skipif(not pg_port_open(), reason="PostgreSQL qual infra unavailable")
def test_postgresql_store_uncertain_source_contract() -> None:
    from intergrax.integrations.providers.relational_store.postgresql.config import PostgreSQLIntegrationConfig
    from intergrax.runtime.long_running.postgresql_task_checkpoint_store import PostgreSQLTaskCheckpointStore

    schema = f"ec_e2_{uuid.uuid4().hex[:8]}"
    config = PostgreSQLIntegrationConfig.from_env().model_copy(update={"tenant_schema": schema})
    store = PostgreSQLTaskCheckpointStore(config=config)
    assert isinstance(store, UncertainScheduleSource)
    t0 = datetime(2026, 3, 1, tzinfo=UTC)
    entries = []
    for i, tenant in enumerate(("ta", "tb")):
        run_at = t0 + timedelta(minutes=i)
        entry = store.schedule(
            ScheduledResume(
                task_id=f"task_{uuid.uuid4().hex[:8]}",
                tenant_id=tenant,
                resume_token="tok",
                run_at_utc=run_at.isoformat(),
            )
        )
        store.claim_due(before_utc_iso=run_at.isoformat(), owner_id="w", lease_seconds=300)
        with store._provider.transaction() as session:
            session.execute(
                "UPDATE scheduled_resumes SET status = %s WHERE schedule_id = %s", ("uncertain", entry.schedule_id)
            )
        entries.append(entry)
    proven = UncertainOutcome.EXECUTION_PROVEN
    assert [e.schedule_id for e in store.list_uncertain(10)] == [e.schedule_id for e in entries]
    assert [e.schedule_id for e in store.list_uncertain(10, tenant_id="tb")] == [entries[1].schedule_id]
    target = entries[0]
    assert store.resolve_uncertain(target.schedule_id, expected_fence=99, outcome=proven) is False
    assert store.resolve_uncertain(target.schedule_id, expected_fence=1, outcome=proven, tenant_id="tb") is False
    assert store.resolve_uncertain(target.schedule_id, expected_fence=1, outcome=UncertainOutcome.NOT_STARTED_PROVEN)
    assert (
        store.resolve_uncertain(target.schedule_id, expected_fence=1, outcome=UncertainOutcome.NOT_STARTED_PROVEN)
        is False
    )


# ---------------------------------------------------------------- notify_channel precedence


def _long_running_task(channel: str | None) -> Task:
    return Task(
        tenant_id="t1",
        user_id="u1",
        message="m",
        options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True, notify_channel=channel)),
    )


def _scheduler(tmp_path, host: NotificationAdapter) -> LongRunningScheduler:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "n.db")
    return LongRunningScheduler(
        store, RecordingExecutor(), schedule_store=store, ledger=store, notification_adapter=host, owner_id="a"
    )


def test_scheduler_task_notify_channel_wins_over_host_adapter(tmp_path) -> None:
    scheduler = _scheduler(tmp_path, _Recording())
    assert scheduler._notification_adapter_for(_long_running_task(" slack ")) is None
    assert scheduler._notification_adapter_for(_long_running_task("log")) is None


def test_scheduler_host_adapter_is_fallback_without_task_channel(tmp_path) -> None:
    host = _Recording()
    scheduler = _scheduler(tmp_path, host)
    for channel in (None, "", "  "):
        assert scheduler._notification_adapter_for(_long_running_task(channel)) is host


@pytest.mark.asyncio
async def test_scheduled_resume_notifies_task_channel_not_host_adapter(tmp_path, monkeypatch) -> None:
    channel_adapter = _Recording()
    monkeypatch.setattr(coordinator_module, "resolve_notification_adapter", lambda channel: channel_adapter)
    host = _Recording()
    scheduler = _scheduler(tmp_path, host)
    task = _long_running_task("slack")
    checkpoint = save_paused(scheduler._checkpoint_store)
    await scheduler._execute_resume(task, checkpoint, subject="s", body="b", ledger_action="scheduled_resume")
    assert len(channel_adapter.messages) == 1
    assert host.messages == []


# ---------------------------------------------------------------- wiring threads the adapter


def test_wiring_threads_notification_adapter_into_scheduler(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "w.db")
    host = _Recording()
    wiring = wire_long_running_scheduler_with_host_execution(
        checkpoint_store=store, host_execution=AsyncMock(), notification_adapter=host
    )
    assert wiring is not None
    assert wiring.scheduler._notification_adapter is host


# ---------------------------------------------------------------- idempotency


@pytest.mark.asyncio
async def test_same_resume_token_scheduled_twice_executes_once(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "i.db")
    executor = RecordingExecutor()
    host = _Recording()
    scheduler = LongRunningScheduler(
        store, executor, schedule_store=store, ledger=store, notification_adapter=host, owner_id="a"
    )
    checkpoint = save_paused(store)
    run_at = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    for _ in range(2):
        scheduler.schedule_resume(
            task_id=checkpoint.task_id,
            tenant_id=checkpoint.tenant_id,
            resume_token=checkpoint.resume_token,
            run_at_utc=run_at,
        )
    await scheduler.tick(now=datetime.now(UTC))
    await scheduler.tick(now=datetime.now(UTC))
    assert len(executor.fired) == 1
