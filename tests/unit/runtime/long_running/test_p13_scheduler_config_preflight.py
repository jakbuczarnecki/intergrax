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
