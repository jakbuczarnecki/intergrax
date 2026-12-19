"""AFS-W3-23-P16: a due schedule is WHEN-only and never counts as a human approval."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.scheduler import HostTaskResumeExecutor, LongRunningScheduler
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.task.task_state import TaskState
from tests.qualification.sched_01.test_sched_01_gates import (
    _ok_result,
    _paused_checkpoint,
    _RecordingNotifier,
    _schedule_due,
)


def _status(db_path, schedule_id: str) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT status FROM scheduled_resumes WHERE schedule_id = ?", (schedule_id,)).fetchone()
    return row[0]


def _build(tmp_path, state: TaskState):
    db_path = tmp_path / "p16.db"
    store = SQLiteTaskCheckpointStore(db_path=db_path)
    port = AsyncMock(spec=HostTaskExecutionPort)
    port.execute = AsyncMock(return_value=_ok_result())
    scheduler = LongRunningScheduler(
        store,
        HostTaskResumeExecutor(port),
        schedule_store=store,
        ledger=store,
        owner_id="p16",
        notification_adapter=_RecordingNotifier(),
    )
    base = _paused_checkpoint()
    snapshot = dict(base.task_snapshot)
    snapshot["state"] = state.value
    checkpoint = base.model_copy(update={"task_state": state, "task_snapshot": snapshot})
    store.save(checkpoint)
    return scheduler, store, port, checkpoint, db_path


@pytest.mark.asyncio
async def test_due_schedule_does_not_resume_task_awaiting_human(tmp_path) -> None:
    scheduler, store, port, checkpoint, db_path = _build(tmp_path, TaskState.WAITING_FOR_HUMAN)
    entry = _schedule_due(store, checkpoint)

    assert await scheduler.tick(now=datetime.now(UTC)) == 0

    port.execute.assert_not_awaited()
    assert _status(db_path, entry.schedule_id) == "skipped"
    assert store.list_due(before_utc_iso=datetime.now(UTC).isoformat()) == []
    assert store.list_uncertain(10) == []
    assert [c.checkpoint_id for c in store.list_paused()] == [checkpoint.checkpoint_id]
    assert await scheduler.tick(now=datetime.now(UTC)) == 0
    port.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_due_schedule_still_resumes_task_not_awaiting_human(tmp_path) -> None:
    scheduler, store, port, checkpoint, _ = _build(tmp_path, TaskState.WAITING_FOR_RESOURCES)
    _schedule_due(store, checkpoint)

    assert await scheduler.tick(now=datetime.now(UTC)) == 1
    port.execute.assert_awaited_once()
