"""AFS-W3-23-P13 defect 1: a notifier configuration error is found before the started marker and the claim."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.scheduler import HostTaskResumeExecutor, LongRunningScheduler
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from tests.qualification.sched_01.test_sched_01_gates import (
    _ok_result,
    _paused_checkpoint,
    _RecordingNotifier,
    _schedule_due,
)


@pytest.mark.asyncio
async def test_config_error_leaves_due_resume_claimable_after_fix(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "p13.db")
    port = AsyncMock(spec=HostTaskExecutionPort)
    port.execute = AsyncMock(return_value=_ok_result())
    broken = LongRunningScheduler(
        store, HostTaskResumeExecutor(port), schedule_store=store, ledger=store, owner_id="p13"
    )
    checkpoint = _paused_checkpoint()
    store.save(checkpoint)
    _schedule_due(store, checkpoint)

    with pytest.raises(IntegrationConfigurationError, match="notify_channel"):
        await broken.tick(now=datetime.now(UTC))
    port.execute.assert_not_awaited()

    fixed = LongRunningScheduler(
        store,
        HostTaskResumeExecutor(port),
        schedule_store=store,
        ledger=store,
        owner_id="p13",
        notification_adapter=_RecordingNotifier(),
    )
    assert await fixed.tick(now=datetime.now(UTC)) == 1
    port.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_execution_sees_checkpoint_written_after_preflight(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "p13_latest.db")
    port = AsyncMock(spec=HostTaskExecutionPort)
    port.execute = AsyncMock(return_value=_ok_result())
    scheduler = LongRunningScheduler(
        store,
        HostTaskResumeExecutor(port),
        schedule_store=store,
        ledger=store,
        owner_id="p13",
        notification_adapter=_RecordingNotifier(),
    )
    checkpoint = _paused_checkpoint()
    store.save(checkpoint)
    _schedule_due(store, checkpoint)

    newer = checkpoint.model_copy(update={"checkpoint_id": "cp-newer-than-preflight"})
    real_mark = store.mark_execution_started

    def _mark_and_write(claim):
        real_mark(claim)
        store.get_latest = lambda *_a: newer  # type: ignore[method-assign]

    store.mark_execution_started = _mark_and_write  # type: ignore[method-assign]

    import intergrax.runtime.long_running.scheduler as scheduler_module

    captured: list[object] = []
    real_build = scheduler_module.build_scheduled_resume_task

    def _spy(cp, entry, *, latest_checkpoint=None, **kwargs):
        captured.append(latest_checkpoint)
        return real_build(cp, entry, latest_checkpoint=latest_checkpoint, **kwargs)

    scheduler_module.build_scheduled_resume_task = _spy
    try:
        assert await scheduler.tick(now=datetime.now(UTC)) == 1
    finally:
        scheduler_module.build_scheduled_resume_task = real_build
    assert len(captured) == 2
    assert captured[1] is newer
    assert captured[0] is not newer
