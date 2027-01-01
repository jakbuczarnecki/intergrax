# © Artur Czarnecki. All rights reserved.

"""IIS-W8-06 - the host task execution records how each root execution ended."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from unittest.mock import AsyncMock, patch

import pytest
from intergrax.contracts.execution.execution_terminal_outcome_by_execution_id import (
    ExecutionTerminalOutcomeByExecutionIdDisposition,
)
from intergrax.contracts.execution_identity import (
    ExecutionId,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.runtime.execution.execution_terminal_outcome_by_execution_id import (
    InMemoryExecutionTerminalOutcomeByExecutionIdStore,
)
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.human.pause import HumanApprovalResolutionError
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from tests.fixtures.harness_host_task_execution import build_harness_host_task_execution

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_SUCCEEDED = ExecutionTerminalOutcomeByExecutionIdDisposition.SUCCEEDED
_FAILED = ExecutionTerminalOutcomeByExecutionIdDisposition.FAILED
_AGENT = "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute"


class _RecordingStore(InMemoryExecutionTerminalOutcomeByExecutionIdStore):
    def __init__(self) -> None:
        super().__init__()
        self.written: list[tuple[ExecutionId, ExecutionTerminalOutcomeByExecutionIdDisposition]] = []

    def record_terminal_disposition(self, execution_id, disposition) -> None:
        super().record_terminal_disposition(execution_id, disposition)
        self.written.append((execution_id, disposition))


class _BrokenStore(InMemoryExecutionTerminalOutcomeByExecutionIdStore):
    def record_terminal_disposition(self, execution_id, disposition) -> None:
        raise ConnectionError("store is down")


@dataclass
class _Publisher:
    store: InMemoryExecutionTerminalOutcomeByExecutionIdStore
    seen_at_publication: list[ExecutionTerminalOutcomeByExecutionIdDisposition | None] = field(default_factory=list)

    async def publish_terminal(self, task, *, run_id, attempt_id, execution_id) -> None:
        self.seen_at_publication.append(self.store.get_recorded_disposition(execution_id))


def _execution(store: InMemoryExecutionTerminalOutcomeByExecutionIdStore) -> HostTaskExecution:
    execution = build_harness_host_task_execution(
        NexusLoop(AgentRegistry(), production_mode=False),
        orchestration_triggers=frozenset(),
    )
    return replace(execution, _terminal_publisher=None, _terminal_outcome_store=store)


def _task() -> Task:
    return Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="outcome proof",
        context=TaskContext(capability="echo.basic"),
        agent_id="search",
    )


def _result(task: Task, state: TaskState) -> TaskResult:
    return TaskResult(
        task_id=task.task_id,
        run_id=mint_run_id(),
        state=state,
        answer=state.value,
        agent_id=task.agent_id,
        authoritative_decision_exposure=(
            terminal_task_result_exposure_no_decision_gate()
            if state
            in {
                TaskState.COMPLETED,
                TaskState.PARTIALLY_COMPLETED,
                TaskState.FAILED,
                TaskState.CANCELLED,
                TaskState.EXPIRED,
            }
            else None
        ),
    )


async def _run(execution: HostTaskExecution, state: TaskState, **identity: object) -> TaskResult:
    task = _task()
    with patch(_AGENT, new_callable=AsyncMock, return_value=_result(task, state)):
        return await execution.execute(task, **identity)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (TaskState.COMPLETED, _SUCCEEDED),
        (TaskState.PARTIALLY_COMPLETED, _SUCCEEDED),
        (TaskState.FAILED, _FAILED),
        (TaskState.CANCELLED, _FAILED),
        (TaskState.EXPIRED, _FAILED),
    ],
)
async def test_ending_is_recorded_under_the_execution_id(state, expected) -> None:
    store = _RecordingStore()
    execution_id = mint_execution_id()

    await _run(_execution(store), state, execution_id=execution_id)

    assert store.written == [(execution_id, expected)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [TaskState.WAITING_FOR_HUMAN, TaskState.NEEDS_MORE_INFORMATION, TaskState.RUNNING],
)
async def test_waiting_run_records_nothing_until_it_ends(state) -> None:
    store = _RecordingStore()
    execution = _execution(store)
    execution_id = mint_execution_id()

    await _run(execution, state, execution_id=execution_id)
    assert store.written == []

    await _run(execution, TaskState.COMPLETED, execution_id=execution_id)
    assert store.written == [(execution_id, _SUCCEEDED)]


@pytest.mark.asyncio
async def test_exception_records_failed_and_keeps_the_error() -> None:
    store = _RecordingStore()
    execution_id = mint_execution_id()

    with patch(_AGENT, new_callable=AsyncMock, side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            await _execution(store).execute(_task(), execution_id=execution_id)

    assert store.written == [(execution_id, _FAILED)]


@pytest.mark.asyncio
async def test_refused_human_answer_records_nothing() -> None:
    store = _RecordingStore()
    refusal = HumanApprovalResolutionError.__new__(HumanApprovalResolutionError)

    with patch(_AGENT, new_callable=AsyncMock, side_effect=refusal):
        with pytest.raises(HumanApprovalResolutionError):
            await _execution(store).execute(_task())

    assert store.written == []


@pytest.mark.asyncio
async def test_retry_with_a_new_execution_id_keeps_both_endings() -> None:
    store = _RecordingStore()
    execution = _execution(store)
    run_id = mint_run_id()
    first, second = mint_execution_id(), mint_execution_id()

    await _run(execution, TaskState.FAILED, run_id=run_id, attempt_id=mint_attempt_id(), execution_id=first)
    await _run(execution, TaskState.COMPLETED, run_id=run_id, attempt_id=mint_attempt_id(), execution_id=second)

    assert store.get_recorded_disposition(first) is _FAILED
    assert store.get_recorded_disposition(second) is _SUCCEEDED


@pytest.mark.asyncio
async def test_repeated_and_conflicting_endings_keep_the_first_record(caplog) -> None:
    store = _RecordingStore()
    execution = _execution(store)
    execution_id = mint_execution_id()

    await _run(execution, TaskState.COMPLETED, execution_id=execution_id)
    await _run(execution, TaskState.COMPLETED, execution_id=execution_id)
    assert "execution terminal outcome write failed" not in caplog.text

    with caplog.at_level(logging.ERROR):
        result = await _run(execution, TaskState.FAILED, execution_id=execution_id)

    assert result.state is TaskState.FAILED
    assert store.get_recorded_disposition(execution_id) is _SUCCEEDED
    assert "execution terminal outcome write failed" in caplog.text


@pytest.mark.asyncio
async def test_failed_write_keeps_the_result_and_is_logged(caplog) -> None:
    execution_id = mint_execution_id()

    with caplog.at_level(logging.ERROR):
        result = await _run(_execution(_BrokenStore()), TaskState.COMPLETED, execution_id=execution_id)

    assert result.state is TaskState.COMPLETED
    assert str(execution_id) in caplog.text
    assert "ConnectionError" in caplog.text


@pytest.mark.asyncio
async def test_failed_write_does_not_mask_the_run_error() -> None:
    with patch(_AGENT, new_callable=AsyncMock, side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            await _execution(_BrokenStore()).execute(_task())


@pytest.mark.asyncio
async def test_ending_is_readable_when_the_terminal_event_is_published() -> None:
    store = _RecordingStore()
    publisher = _Publisher(store)
    execution = replace(_execution(store), _terminal_publisher=publisher)

    await _run(execution, TaskState.COMPLETED)

    assert publisher.seen_at_publication == [_SUCCEEDED]
