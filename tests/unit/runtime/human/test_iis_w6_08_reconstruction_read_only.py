# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: reconstructing a stop changes no task state, event history or grant."""

from __future__ import annotations

import pytest
from intergrax.contracts.execution_identity import ActiveExecutionIdentity
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.stores.memory_runtime_event_store import InMemoryRuntimeEventStore
from intergrax.runtime.human.escalation import reconstruct_stop
from intergrax.runtime.human.pause import CONTROLLED_STOP_REASON_KEY, HumanPauseCoordinator
from intergrax.runtime.nexus.orchestration.task_events import NexusRuntimeEventPublisher
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.runtime.observability.reconstruction import ExecutionReconstructor
from intergrax.runtime.task.task_state import ControlledStopReason, TaskState
from testing_support.builder import build_task_for_tests, canonical_governed_execution_scope

pytestmark = pytest.mark.unit

_SEED = "iis-w6-08-read-only"
_TENANT = "tenant-a"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "reason"),
    [
        (TaskState.WAITING_FOR_HUMAN, ControlledStopReason.WAITING_FOR_HUMAN),
        (TaskState.FAILED, ControlledStopReason.DENIED),
    ],
)
async def test_reconstruction_leaves_state_history_and_grants_unchanged(
    state: TaskState, reason: ControlledStopReason
) -> None:
    store = InMemoryRuntimeEventStore()
    bus = RuntimeEventBus()

    async def _persist(event: RuntimeEvent) -> None:
        store.append(event, tenant_id=_TENANT)

    bus.subscribe(_persist, event_types=set(RuntimeEventType))
    task = build_task_for_tests(seed=_SEED, tenant_id=_TENANT, user_id="user-1")
    publisher = NexusRuntimeEventPublisher(bus, current_task=lambda: task, execution_identity=ActiveExecutionIdentity())
    task.state = state
    task.metadata[CONTROLLED_STOP_REASON_KEY] = reason.value
    with canonical_governed_execution_scope(_SEED) as run_id:
        await publisher.publish_terminal(task)
    reconstructor = ExecutionReconstructor(runtime_events=store, causal_evidence=InMemoryCausalEvidencePersistence())

    def _history() -> list[str]:
        return [repr(item) for item in store.list_positioned_for_run(run_id, tenant_id=_TENANT)]

    task_before = task.model_dump_json()
    history_before = _history()
    assert history_before
    assert not HumanPauseCoordinator.is_approval_granted(task)

    first = reconstruct_stop(reconstructor.reconstruct_execution(_TENANT, task.task_id, run_id))
    second = reconstruct_stop(reconstructor.reconstruct_execution(_TENANT, task.task_id, run_id))

    assert first[0] is reason
    assert (second[0], [event.event_id for event in second[1]]) == (reason, [event.event_id for event in first[1]])
    assert task.model_dump_json() == task_before
    assert _history() == history_before
    assert not HumanPauseCoordinator.is_approval_granted(task)
