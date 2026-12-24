# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""AFS-W7-05 (DF-115): a human pause is scoped to its tenant and task, not only to the request id."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest
from intergrax.agents.harness_reference_agent import HarnessReferenceAgent
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, HumanRequest
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.execution_continuation import (
    ExecutionContinuationError,
    ExecutionContinuationLookup,
)
from intergrax.contracts.execution_identity import (
    RunId,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.governed_continuation_correlation import ContinuationReason
from intergrax.contracts.human_approver import local_development_approver_evidence
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.execution.continuation.composition import (
    wire_execution_engine_continuation_dependencies,
)
from intergrax.runtime.execution.continuation.durable_serialized_seal_store import (
    open_serialized_seal_execution_continuation_state_store,
)
from intergrax.runtime.execution.continuation.persistence import (
    default_execution_continuation_state_store,
)
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.pause import HumanApprovalResolutionError, HumanPauseCoordinator
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.orchestration import graph_runner
from intergrax.runtime.nexus.orchestration.internal_continuation_orchestration import (
    InternalOrchestrationContinuation,
    establish_canonical_hitl_pause,
    execution_continuation_identity_for_task,
)
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskLongRunningOptions
from testing_support.builder import FakeLLMAdapter, build_in_memory_session_manager
from testing_support.nexus_lab_task_execution import resume_lab_nexus_hitl, run_lab_nexus_task

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REQUEST_ID = "hr_shared"
_LEGACY_ID = f"gcr_hr_{_REQUEST_ID}"
_CAPABILITY = "hitl.shared_request_id"


class _SharedRequestIdAgent(HarnessReferenceAgent):
    """Every pause carries the same ``HumanRequest.request_id``."""

    def __init__(self) -> None:
        self.effects: list[str] = []

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="hitl_shared_request_id",
            name="HITL shared request id",
            description="gated effect",
            capabilities=[_CAPABILITY],
            max_steps=2,
        )

    def can_handle(self, task_context: object) -> CapabilityMatchResult:
        return CapabilityMatchResult(
            matched=True,
            agent_id="hitl_shared_request_id",
            matched_capabilities=[_CAPABILITY],
            score=1.0,
        )

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(fixed_text="ok"),
            enable_rag=False,
            production_mode=False,
            tenant_id=request.tenant_id,
        )
        return RuntimeContext.build(config=config, session_manager=build_in_memory_session_manager())

    def get_steps(self) -> list[AgentStep]:
        return [AgentStep(step_id="review", step_name="review", step_index=0)]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        return StepOutput(step_id=step.step_id, summary="review")

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        if ctx.request and ctx.request.metadata.get("human_approved"):
            self.effects.append(ctx.request.tenant_id)
            return AgentDecision(type=AgentDecisionType.COMPLETE, reason="approved")
        return AgentDecision(
            type=AgentDecisionType.REQUEST_HUMAN,
            reason="approval required",
            human_request=HumanRequest(request_id=_REQUEST_ID, prompt="Approve?"),
        )


@dataclass
class _Paused:
    tenant_id: str
    run_id: RunId
    result: TaskResult


def _loop(agent: _SharedRequestIdAgent, store: SQLiteTaskCheckpointStore, continuation_store=None):
    registry = AgentRegistry()
    registry.register(agent)
    return NexusLoop(
        registry,
        checkpoint_store=store,
        notification_adapter=LoggingNotificationAdapter(),
        execution_continuation_state_store=continuation_store,
        production_mode=False,
    )


async def _pause(loop: NexusLoop, tenant_id: str) -> _Paused:
    run_id = mint_run_id()
    result = await run_lab_nexus_task(
        loop,
        Task(
            tenant_id=tenant_id,
            user_id="u1",
            message="gated case",
            context=TaskContext(capability=_CAPABILITY),
            options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True)),
        ),
        run_id=run_id,
    )
    assert result.state == TaskState.WAITING_FOR_HUMAN
    return _Paused(tenant_id=tenant_id, run_id=run_id, result=result)


async def _approve(loop: NexusLoop, store: SQLiteTaskCheckpointStore, paused: _Paused) -> TaskResult:
    return await resume_lab_nexus_hitl(
        loop,
        paused=paused.result,
        checkpoint_store=store,
        tenant_id=paused.tenant_id,
        user_id="u1",
        message="gated case",
        capability=_CAPABILITY,
        run_id=paused.run_id,
        verdict=HumanResponseVerdict.APPROVE,
    )


def _snapshot(store: SQLiteTaskCheckpointStore, paused: _Paused) -> Task:
    checkpoint = store.get_latest(paused.result.task_id, paused.tenant_id)
    assert checkpoint is not None
    return Task.model_validate(checkpoint.task_snapshot)


def _continuation_id(store: SQLiteTaskCheckpointStore, paused: _Paused) -> str:
    task = _snapshot(store, paused)
    assert task.runtime.governance.pause_record is not None
    request = task.runtime.governance.human_request
    assert request is not None and request.governed_continuation is not None
    return request.governed_continuation.continuation_request_id


@pytest.mark.asyncio
@pytest.mark.parametrize("second_tenant", ["t2", "t1"])
async def test_same_request_id_gives_two_independent_pauses(tmp_path: Path, second_tenant: str) -> None:
    agent = _SharedRequestIdAgent()
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
    loop = _loop(agent, store)

    first = await _pause(loop, "t1")
    second = await _pause(loop, second_tenant)

    assert _continuation_id(store, first) != _continuation_id(store, second)
    assert (await _approve(loop, store, second)).state == TaskState.COMPLETED
    assert (await _approve(loop, store, first)).state == TaskState.COMPLETED
    assert agent.effects == [second_tenant, "t1"]


@pytest.mark.asyncio
async def test_same_request_id_after_the_first_pause_completed(tmp_path: Path) -> None:
    agent = _SharedRequestIdAgent()
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
    loop = _loop(agent, store)
    first = await _pause(loop, "t1")
    assert (await _approve(loop, store, first)).state == TaskState.COMPLETED

    second = await _pause(loop, "t2")

    assert (await _approve(loop, store, second)).state == TaskState.COMPLETED
    assert agent.effects == ["t1", "t2"]


@pytest.mark.asyncio
async def test_same_request_id_with_a_durable_store_after_restart(tmp_path: Path) -> None:
    agent = _SharedRequestIdAgent()
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
    state_file = tmp_path / "continuations.json"
    continuation_store = open_serialized_seal_execution_continuation_state_store(state_file)
    try:
        loop = _loop(agent, store, continuation_store)
        first = await _pause(loop, "t1")
        second = await _pause(loop, "t2")
    finally:
        continuation_store.close()

    reopened = open_serialized_seal_execution_continuation_state_store(state_file)
    try:
        restarted = _loop(agent, store, reopened)
        assert (await _approve(restarted, store, first)).state == TaskState.COMPLETED
        assert (await _approve(restarted, store, second)).state == TaskState.COMPLETED
    finally:
        reopened.close()
    assert agent.effects == ["t1", "t2"]


async def _pause_under_old_id(loop: NexusLoop, tenant_id: str) -> _Paused:
    """Store a pause exactly as the earlier code did: under ``gcr_hr_<request_id>``."""
    with patch.object(graph_runner, "resolve_continuation_id_for_execution", lambda *_a, **_k: _LEGACY_ID):
        return await _pause(loop, tenant_id)


@pytest.mark.asyncio
async def test_pause_stored_under_the_old_id_is_answered_by_its_own_task(tmp_path: Path) -> None:
    agent = _SharedRequestIdAgent()
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
    loop = _loop(agent, store)
    old = await _pause_under_old_id(loop, "t1")
    assert _continuation_id(store, old) == _LEGACY_ID

    assert (await _approve(loop, store, old)).state == TaskState.COMPLETED
    assert agent.effects == ["t1"]


@pytest.mark.asyncio
async def test_pause_stored_under_the_old_id_is_refused_for_a_foreign_task_or_tenant(tmp_path: Path) -> None:
    agent = _SharedRequestIdAgent()
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
    continuation_store = default_execution_continuation_state_store()
    loop = _loop(agent, store, continuation_store)
    old = await _pause_under_old_id(loop, "t1")
    port = wire_execution_engine_continuation_dependencies(state_store=continuation_store).continuation
    stored = port.get_pending(ExecutionContinuationLookup(continuation_id=_LEGACY_ID))
    own = _snapshot(store, old)
    record = own.runtime.governance.pause_record
    assert record is not None

    def refused(task: Task, tenant_id: str, match: str) -> None:
        with pytest.raises(HumanApprovalResolutionError, match=match):
            HumanPauseCoordinator.validate_human_answer(
                task,
                HumanResponseVerdict.APPROVE,
                approver=local_development_approver_evidence(tenant_id=tenant_id),
                continuation=port,
                pause_id=record.pause_id,
                human_request_id=_REQUEST_ID,
                attempt_id=str(stored.identity.attempt_id),
                execution_id=str(stored.identity.execution_id),
            )

    refused(own, "t2", "tenant_id mismatch")

    foreign = own.model_copy(deep=True, update={"tenant_id": "t2", "task_id": mint_task_id()})
    refused(foreign, "t2", "continuation task_id mismatch")

    request = foreign.runtime.governance.human_request
    assert request is not None
    foreign.runtime.governance.human_request = request.model_copy(update={"governed_continuation": None})
    refused(foreign, "t2", "continuation not found")

    assert port.get_pending(ExecutionContinuationLookup(continuation_id=_LEGACY_ID)) == stored
    assert agent.effects == []


def test_establishing_a_pause_never_advances_the_record_of_another_task() -> None:
    deps = wire_execution_engine_continuation_dependencies(state_store=default_execution_continuation_state_store())
    capability = InternalOrchestrationContinuation(port=deps.continuation, lifecycle_driver=deps.lifecycle_driver)

    def establish(task: Task, run_id: RunId) -> None:
        establish_canonical_hitl_pause(
            task,
            identity=execution_continuation_identity_for_task(
                task,
                run_id=run_id,
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
            ),
            continuation_id="gcr_collision",
            reason=ContinuationReason.COMPLIANCE,
            pause_id="pause_1",
            human_request_id=_REQUEST_ID,
            capability=capability,
        )

    establish(Task(tenant_id="t1", user_id="u1", message="x"), mint_run_id())
    stored = deps.continuation.get_pending(ExecutionContinuationLookup(continuation_id="gcr_collision"))

    with pytest.raises(ExecutionContinuationError, match="another task"):
        establish(Task(tenant_id="t2", user_id="u1", message="x"), mint_run_id())

    assert deps.continuation.get_pending(ExecutionContinuationLookup(continuation_id="gcr_collision")) == stored
