# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: every controlled stop is reconstructable from the published runtime events."""

from types import SimpleNamespace

import pytest
from intergrax.contracts.execution_identity import ActiveExecutionIdentity
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.human.escalation import STOP_REASON_PAYLOAD_KEY, reconstruct_stop
from intergrax.runtime.human.pause import CONTROLLED_STOP_REASON_KEY
from intergrax.runtime.nexus.orchestration.task_events import NexusRuntimeEventPublisher
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import ControlledStopReason, TaskState
from testing_support.builder import build_task_for_tests, canonical_governed_execution_scope

pytestmark = pytest.mark.unit

_SEED = "iis-hw-j"


def _publisher() -> tuple[NexusRuntimeEventPublisher, Task, list]:
    bus = RuntimeEventBus()
    events: list = []

    async def _capture(event) -> None:
        events.append(event)

    bus.subscribe(_capture, event_types=set(RuntimeEventType))
    task = build_task_for_tests(seed=_SEED, tenant_id="tenant-a", user_id="user-1")
    publisher = NexusRuntimeEventPublisher(bus, current_task=lambda: task, execution_identity=ActiveExecutionIdentity())
    return publisher, task, events


def _stop(task: Task, state: TaskState, reason: ControlledStopReason | None) -> None:
    task.state = state
    if reason is not None:
        task.metadata[CONTROLLED_STOP_REASON_KEY] = reason.value


def _reconstruct(events: list):
    return reconstruct_stop(
        SimpleNamespace(
            positioned_events=tuple(SimpleNamespace(event=event) for event in events),
            is_runtime_history_complete=True,
        ),
    )


async def _emit(publisher: NexusRuntimeEventPublisher, task: Task, event_type: RuntimeEventType) -> None:
    await publisher.publish_from_task_state(
        task,
        message="test",
        event_type=event_type,
        phase=ExecutionPhase.HUMAN_APPROVAL,
        payload={},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "reason"),
    [
        (TaskState.FAILED, ControlledStopReason.NON_PROGRESS),
        (TaskState.FAILED, ControlledStopReason.IMPOSSIBLE),
        (TaskState.FAILED, ControlledStopReason.DENIED),
        (TaskState.FAILED, ControlledStopReason.BUDGET_EXHAUSTED),
        (TaskState.CANCELLED, ControlledStopReason.CANCELLED),
        (TaskState.WAITING_FOR_HUMAN, ControlledStopReason.AWAITING_RECONCILIATION),
    ],
)
async def test_terminal_event_reconstructs_the_stop(state: TaskState, reason: ControlledStopReason) -> None:
    publisher, task, events = _publisher()
    _stop(task, state, reason)
    with canonical_governed_execution_scope(_SEED):
        await publisher.publish_terminal(task)

    assert _reconstruct(events)[0] is reason


@pytest.mark.asyncio
async def test_cancellation_event_is_the_parent_of_the_terminal_event() -> None:
    publisher, task, events = _publisher()
    with canonical_governed_execution_scope(_SEED):
        await _emit(publisher, task, RuntimeEventType.CANCELLED)
        _stop(task, TaskState.CANCELLED, None)
        await publisher.publish_terminal(task)

    reason, chain, _ = _reconstruct(events)
    assert reason is ControlledStopReason.CANCELLED
    assert [event.event_id for event in chain] == [event.event_id for event in events]


@pytest.mark.asyncio
async def test_completed_run_reports_no_stop_despite_stale_metadata() -> None:
    publisher, task, events = _publisher()
    _stop(task, TaskState.COMPLETED, ControlledStopReason.NON_PROGRESS)
    with canonical_governed_execution_scope(_SEED):
        await publisher.publish_terminal(task)

    assert STOP_REASON_PAYLOAD_KEY not in events[-1].payload
    assert _reconstruct(events)[0] is None


@pytest.mark.asyncio
async def test_resume_then_completion_forgets_the_earlier_wait() -> None:
    publisher, task, events = _publisher()
    with canonical_governed_execution_scope(_SEED):
        _stop(task, TaskState.WAITING_FOR_HUMAN, None)
        await publisher.publish_terminal(task)
        await _emit(publisher, task, RuntimeEventType.RESUMED)
        _stop(task, TaskState.COMPLETED, None)
        await publisher.publish_terminal(task)

    assert _reconstruct(events)[0] is None


@pytest.mark.asyncio
async def test_resume_then_different_stop_reports_the_later_one() -> None:
    publisher, task, events = _publisher()
    with canonical_governed_execution_scope(_SEED):
        _stop(task, TaskState.WAITING_FOR_HUMAN, None)
        await publisher.publish_terminal(task)
        await _emit(publisher, task, RuntimeEventType.RESUMED)
        _stop(task, TaskState.FAILED, ControlledStopReason.BUDGET_EXHAUSTED)
        await publisher.publish_terminal(task)

    reason, chain, _ = _reconstruct(events)
    assert reason is ControlledStopReason.BUDGET_EXHAUSTED
    assert len(chain) == 1
