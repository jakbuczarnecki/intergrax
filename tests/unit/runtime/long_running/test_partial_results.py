# © Artur Czarnecki. All rights reserved.

import pytest
from intergrax.agents.agent_contract import Agent  # noqa: F401 — stabilize import order
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.debug.progress_service import TaskProgressService
from intergrax.runtime.long_running.checkpoint_resume_validation import snapshot_validation_summary
from intergrax.runtime.long_running.coordinator import LongRunningCoordinator
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.partial_results import (
    build_task_progress_view,
    partial_result_from_checkpoint,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskLongRunningOptions
from pydantic import BaseModel, ValidationError

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


def test_partial_result_from_checkpoint_extracts_runtime_fields(tmp_path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "partial.db")
    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="monitor",
        state=TaskState.WAITING_FOR_HUMAN,
        context=TaskContext(capability="echo.basic"),
        options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True)),
    )
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=mint_execution_id(),
    )
    try:
        LongRunningCoordinator.persist_checkpoint(
            task,
            store,
            run_id=run_id,
            attempt_id=attempt_id,
            progress_message="step 1 complete",
        )
    finally:
        reset_active_execution_identity(token)
    checkpoint = store.get_latest(task.task_id, "t1")
    assert checkpoint is not None

    partial = partial_result_from_checkpoint(checkpoint)
    assert partial.progress_message == "step 1 complete"
    assert partial.checkpoint_id == checkpoint.checkpoint_id


def _minimal_checkpoint(*, task_id: str, snapshot_task_id: str) -> TaskCheckpoint:
    return TaskCheckpoint(
        task_id=task_id,
        tenant_id="t1",
        resume_token="rt_j5",
        task_state=TaskState.WAITING_FOR_HUMAN,
        progress_message="awaiting human input",
        task_snapshot={
            "task_id": snapshot_task_id,
            "tenant_id": "t1",
            "user_id": "u1",
            "message": "hello",
            "context": {"capability": "hitl.basic"},
        },
    )


class _Reader:
    def __init__(self, checkpoint: TaskCheckpoint) -> None:
        self._checkpoint = checkpoint

    def list_for_task(self, task_id: str, tenant_id: str) -> list[TaskCheckpoint]:
        return [self._checkpoint]

    def get_latest(self, task_id: str, tenant_id: str) -> TaskCheckpoint | None:
        return self._checkpoint


def test_progress_response_flags_invalid_task_snapshot() -> None:
    task_id = mint_task_id()
    checkpoint = _minimal_checkpoint(task_id=task_id, snapshot_task_id="not-a-canonical-id")

    response = TaskProgressService(_Reader(checkpoint)).get_progress(task_id, "t1")

    assert response.task_snapshot_valid is False
    assert "task_id" in response.task_snapshot_error
    assert "not-a-canonical-id" not in response.task_snapshot_error
    assert response.human_request_expires_at is None
    assert response.is_paused is True


def test_snapshot_validation_summary_hides_supplied_keys_and_bounds_details() -> None:
    class _Keyed(BaseModel):
        metadata: dict[str, int]

    with pytest.raises(ValidationError) as caught:
        _Keyed.model_validate({"metadata": {f"supplied-key-{index}": "x" for index in range(25)}})

    summary = snapshot_validation_summary(caught.value)

    assert "supplied-key" not in summary
    assert summary.startswith("task_snapshot_invalid (25): metadata.<key>: int_parsing")
    assert summary.count("int_parsing") == 10
    assert summary.endswith(", +15 more")


@pytest.mark.parametrize("corrupt_task_id", [None, 7])
def test_progress_response_reports_a_snapshot_whose_task_id_is_not_a_string(
    corrupt_task_id: object, caplog: pytest.LogCaptureFixture
) -> None:
    task_id = mint_task_id()
    checkpoint = _minimal_checkpoint(task_id=task_id, snapshot_task_id=task_id)
    checkpoint.task_snapshot["task_id"] = corrupt_task_id

    with caplog.at_level("WARNING", logger="intergrax.runtime.long_running.checkpoint_resume_validation"):
        response = TaskProgressService(_Reader(checkpoint)).get_progress(task_id, "t1")

    assert response.task_snapshot_valid is False
    assert response.task_snapshot_error == "task_snapshot_invalid: TypeError"
    (record,) = caplog.records
    assert checkpoint.checkpoint_id in record.getMessage()
    assert "TypeError raised in" in record.getMessage()
    assert record.exc_info is None
    assert response.checkpoint_count == 1
    assert response.is_paused is True


def test_progress_response_accepts_valid_minimal_snapshot() -> None:
    task_id = mint_task_id()
    checkpoint = _minimal_checkpoint(task_id=task_id, snapshot_task_id=task_id)

    response = TaskProgressService(_Reader(checkpoint)).get_progress(task_id, "t1")

    assert response.checkpoint_count == 1
    assert response.task_snapshot_valid is True
    assert response.task_snapshot_error is None


def test_build_task_progress_view_aggregates_checkpoints() -> None:
    task_id = mint_task_id()
    checkpoint = TaskCheckpoint(
        task_id=task_id,
        tenant_id="t1",
        resume_token="rt_j5",
        task_state=TaskState.WAITING_FOR_HUMAN,
        progress_message="awaiting human input",
        task_snapshot={
            "task_id": task_id,
            "tenant_id": "t1",
            "user_id": "u1",
            "message": "hello",
            "context": {"capability": "hitl.basic"},
            "options": {
                "isolation": {},
                "human": {},
                "governance": {},
                "long_running": {"enabled": True},
                "context": {},
            },
            "runtime": {
                "orchestration": {},
                "governance": {"human_request_expires_at": "2026-05-27T12:00:00+00:00"},
                "classification": {},
                "isolation": {},
            },
            "metadata": {},
            "state": "waiting_for_human",
        },
    )
    view = build_task_progress_view(
        task_id=task_id,
        tenant_id="t1",
        checkpoints=[checkpoint],
    )
    response = TaskProgressService(_Reader(checkpoint)).get_progress(task_id, "t1")
    assert response.task_snapshot_valid is True
    assert view["is_paused"] is True
    assert view["progress_message"] == "awaiting human input"
    assert view["human_request_expires_at"] == "2026-05-27T12:00:00+00:00"
    assert len(view["partial_results"]) == 1
