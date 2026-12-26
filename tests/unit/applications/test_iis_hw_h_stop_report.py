# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: the task status reports why a run stopped, from recorded history only."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.async_task_dispatch import (
    AsyncTaskHandle,
    InMemoryAsyncTaskIndex,
    get_async_status,
)
from intergrax.applications._shared.task_control_wiring import resolve_harness_task_reconstruction_reader
from intergrax.runtime.human.escalation import STOP_REASON_PAYLOAD_KEY
from intergrax.runtime.task.task import TaskResult
from intergrax.runtime.task.task_state import ControlledStopReason, TaskState

pytestmark = [pytest.mark.unit]


def _index(state: TaskState, *, tenant_id: str | None = "tenant-a") -> InMemoryAsyncTaskIndex:
    index = InMemoryAsyncTaskIndex()
    result = TaskResult.model_construct(task_id="task-1", run_id="run-1", state=state, answer="")
    index._handles["task-1"] = AsyncTaskHandle(task_id="task-1", status=state.value, result=result, tenant_id=tenant_id)
    return index


def _event(event_id: str, *, parent: str | None = None, reason: ControlledStopReason | None = None, tenant="tenant-a"):
    payload = {} if reason is None else {STOP_REASON_PAYLOAD_KEY: reason.value}
    return SimpleNamespace(
        event=SimpleNamespace(
            event_id=event_id,
            parent_event_id=parent,
            payload=payload,
            tenant_id=tenant,
            node_id=None,
            event_type=SimpleNamespace(value="step"),
        )
    )


def _reader(*events, tenant_id: str = "tenant-a") -> MagicMock:
    reader = MagicMock()
    reader.reconstruct_execution.return_value = SimpleNamespace(
        tenant_id=tenant_id, positioned_events=events, is_runtime_history_complete=True
    )
    return reader


async def test_stopped_run_reports_reason_and_parent_chain() -> None:
    reader = _reader(_event("e1"), _event("e2", parent="e1", reason=ControlledStopReason.DENIED))

    payload = await get_async_status("task-1", index=_index(TaskState.FAILED), reconstruction_reader=reader)

    assert payload["stop"]["reconstructable"] is True
    assert payload["stop"]["reason"] == ControlledStopReason.DENIED.value
    assert [item["event_id"] for item in payload["stop"]["chain"]] == ["e1", "e2"]
    reader.reconstruct_execution.assert_called_once_with("tenant-a", "task-1", "run-1")


async def test_completed_run_reads_no_history() -> None:
    reader = _reader()

    payload = await get_async_status("task-1", index=_index(TaskState.COMPLETED), reconstruction_reader=reader)

    assert "stop" not in payload
    reader.reconstruct_execution.assert_not_called()


@pytest.mark.parametrize(
    "reader",
    [None, _reader(), _reader(_event("e1", reason=ControlledStopReason.DENIED, tenant="tenant-b"))],
    ids=["no_reader", "no_history", "foreign_event"],
)
async def test_missing_or_foreign_history_is_not_reconstructable(reader) -> None:
    payload = await get_async_status("task-1", index=_index(TaskState.FAILED), reconstruction_reader=reader)

    assert payload["stop"]["reconstructable"] is False
    assert payload["stop"]["reason"] is None
    assert payload["stop"]["chain"] == []
    assert payload["stop"]["limitations"]


async def test_unreadable_history_is_not_reconstructable() -> None:
    reader = MagicMock()
    reader.reconstruct_execution.side_effect = OSError("store unavailable")

    payload = await get_async_status("task-1", index=_index(TaskState.FAILED), reconstruction_reader=reader)

    assert payload["stop"]["reconstructable"] is False


async def test_foreign_tenant_sees_nothing_and_reads_nothing() -> None:
    reader = _reader()

    payload = await get_async_status(
        "task-1", index=_index(TaskState.FAILED), tenant_id="tenant-b", reconstruction_reader=reader
    )

    assert payload == {"task_id": "task-1", "status": "not_found"}
    reader.reconstruct_execution.assert_not_called()


def test_host_without_diagnostic_persistence_has_no_reader() -> None:
    assert resolve_harness_task_reconstruction_reader(None) is None
    assert resolve_harness_task_reconstruction_reader(MagicMock(host_diagnostic_dependencies=None)) is None
