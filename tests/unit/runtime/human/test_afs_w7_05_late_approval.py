# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""AFS-W7-05 (INV-27): an answer that arrives after the request expired must not run the effect."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from intergrax.agents.harness_reference_agent import HarnessReferenceAgent
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, HumanRequest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.execution_identity import mint_run_id
from intergrax.contracts.human_approver import local_development_approver_evidence
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.pause import HumanApprovalResolutionError, HumanPauseCoordinator
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.long_running.scheduler import LongRunningScheduler, UnifiedTaskResumeExecutor
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskLongRunningOptions
from intergrax.utils.time_provider import SystemTimeProvider
from testing_support.builder import FakeLLMAdapter, build_in_memory_session_manager
from testing_support.nexus_lab_task_execution import (
    build_lab_unified_task_runner,
    resume_lab_nexus_hitl,
    run_lab_nexus_task,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TIMEOUT_SECONDS = 60
_CAPABILITY = "hitl.late_answer"
_APPROVE = HumanResponseVerdict.APPROVE
_REJECT = HumanResponseVerdict.REJECT
_ESCALATE = HumanResponseVerdict.ESCALATE


class _GatedAgent(HarnessReferenceAgent):
    """The effect is recorded only when the runtime reports a granted approval."""

    def __init__(self, on_timeout: AgentDecisionType) -> None:
        self.on_timeout = on_timeout
        self.effects: list[str] = []

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="hitl_late_answer",
            name="HITL late answer",
            description="gated effect",
            capabilities=[_CAPABILITY],
            max_steps=2,
        )

    def can_handle(self, task_context: object) -> CapabilityMatchResult:
        return CapabilityMatchResult(
            matched=True,
            agent_id="hitl_late_answer",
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
            self.effects.append("ran")
            return AgentDecision(type=AgentDecisionType.COMPLETE, reason="approved")
        return AgentDecision(
            type=AgentDecisionType.REQUEST_HUMAN,
            reason="approval required",
            human_request=HumanRequest(
                request_id="hr_late_answer",
                prompt="Approve?",
                options=["approve", "reject", "escalate"],
                timeout_seconds=_TIMEOUT_SECONDS,
                default_on_timeout=self.on_timeout,
            ),
        )


async def _paused(tmp_path, on_timeout: AgentDecisionType):
    agent = _GatedAgent(on_timeout)
    registry = AgentRegistry()
    registry.register(agent)
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
    loop = NexusLoop(
        registry,
        checkpoint_store=store,
        notification_adapter=LoggingNotificationAdapter(),
        production_mode=False,
    )
    run_id = mint_run_id()
    paused = await run_lab_nexus_task(
        loop,
        Task(
            tenant_id="t1",
            user_id="u1",
            message="gated case",
            context=TaskContext(capability=_CAPABILITY),
            options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True)),
        ),
        run_id=run_id,
    )
    assert paused.state == TaskState.WAITING_FOR_HUMAN

    async def answer(verdict: HumanResponseVerdict):
        return await resume_lab_nexus_hitl(
            loop,
            paused=paused,
            checkpoint_store=store,
            tenant_id="t1",
            user_id="u1",
            message="gated case",
            capability=_CAPABILITY,
            run_id=run_id,
            verdict=verdict,
        )

    scheduler = LongRunningScheduler(
        store,
        UnifiedTaskResumeExecutor(build_lab_unified_task_runner(loop)),
        schedule_store=store,
        ledger=store,
        notification_adapter=LoggingNotificationAdapter(),
    )
    return agent, answer, scheduler, store, paused


def _deadline(store: SQLiteTaskCheckpointStore, task_id: str) -> datetime:
    checkpoint = store.get_latest(task_id, "t1")
    assert checkpoint is not None
    raw = Task.model_validate(checkpoint.task_snapshot).runtime.governance.human_request_expires_at
    assert raw
    return datetime.fromisoformat(raw)


@pytest.mark.asyncio
async def test_approval_before_the_deadline_runs_the_effect(tmp_path) -> None:
    agent, answer, _, store, paused = await _paused(tmp_path, AgentDecisionType.FAIL)
    just_before = _deadline(store, paused.task_id) - timedelta(microseconds=1)

    with patch.object(SystemTimeProvider, "utc_now", return_value=just_before):
        result = await answer(_APPROVE)

    assert result.state == TaskState.COMPLETED
    assert agent.effects == ["ran"]


@pytest.mark.asyncio
@pytest.mark.parametrize("on_timeout", [AgentDecisionType.FAIL, AgentDecisionType.ESCALATE])
@pytest.mark.parametrize("late_by", [timedelta(0), timedelta(days=2)])
async def test_late_approval_is_refused_and_the_timeout_policy_still_applies(
    tmp_path, on_timeout: AgentDecisionType, late_by: timedelta
) -> None:
    agent, answer, scheduler, store, paused = await _paused(tmp_path, on_timeout)
    late = _deadline(store, paused.task_id) + late_by

    with patch.object(SystemTimeProvider, "utc_now", return_value=late):
        with pytest.raises(HumanApprovalResolutionError, match="expired"):
            await answer(_APPROVE)
        assert agent.effects == []
        assert await scheduler.tick(now=late) == 1

    assert agent.effects == []
    checkpoint = store.get_latest(paused.task_id, "t1")
    assert checkpoint is not None
    restored = Task.model_validate(checkpoint.task_snapshot)
    if on_timeout is AgentDecisionType.ESCALATE:
        assert restored.runtime.governance.escalation_level == 1


def _expired_task(on_timeout: AgentDecisionType | None, timeout_seconds: int | None = _TIMEOUT_SECONDS):
    task = Task(tenant_id="t1", user_id="u1", message="x")
    HumanPauseCoordinator.apply_pause(
        task,
        AgentExecutionResult(
            agent_id="hitl_late_answer",
            run_id="run_matrix",
            status=AgentExecutionStatus.NEEDS_INPUT,
            human_request=HumanRequest(
                request_id="hr_matrix",
                prompt="Approve?",
                timeout_seconds=timeout_seconds,
                default_on_timeout=on_timeout if timeout_seconds is not None else None,
            ),
        ),
        pause_id="pause_matrix",
    )
    return task


def _resolve(task: Task, verdict: HumanResponseVerdict):
    return HumanPauseCoordinator.resolve_human_response(
        task,
        verdict,
        approver=local_development_approver_evidence(tenant_id="t1"),
        pause_id="pause_matrix",
        human_request_id="hr_matrix",
    )


@pytest.mark.parametrize(
    ("on_timeout", "verdict", "accepted"),
    [
        (AgentDecisionType.FAIL, _APPROVE, False),
        (AgentDecisionType.FAIL, _REJECT, True),
        (AgentDecisionType.FAIL, _ESCALATE, False),
        (AgentDecisionType.CANCEL, _REJECT, True),
        (AgentDecisionType.ESCALATE, _APPROVE, False),
        (AgentDecisionType.ESCALATE, _REJECT, False),
        (AgentDecisionType.ESCALATE, _ESCALATE, True),
        (None, _APPROVE, False),
        (None, _REJECT, True),
        (None, _ESCALATE, True),
    ],
)
def test_answers_after_expiry_follow_the_configured_policy(
    on_timeout: AgentDecisionType | None, verdict: HumanResponseVerdict, accepted: bool
) -> None:
    task = _expired_task(on_timeout)
    after = datetime.now(UTC) + timedelta(seconds=_TIMEOUT_SECONDS + 1)

    with patch.object(SystemTimeProvider, "utc_now", return_value=after):
        if accepted:
            assert _resolve(task, verdict).verdict is verdict
        else:
            with pytest.raises(HumanApprovalResolutionError, match="expired"):
                _resolve(task, verdict)
            assert task.runtime.governance.hitl_resolution is None


def test_request_without_a_deadline_stays_answerable() -> None:
    task = _expired_task(AgentDecisionType.FAIL, timeout_seconds=None)
    far_future = datetime.now(UTC) + timedelta(days=3650)

    with patch.object(SystemTimeProvider, "utc_now", return_value=far_future):
        assert _resolve(task, _APPROVE).verdict is _APPROVE


def test_deadline_of_an_earlier_request_does_not_bind_a_request_without_one() -> None:
    task = _expired_task(AgentDecisionType.FAIL)
    earlier_deadline = task.runtime.governance.human_request_expires_at
    assert earlier_deadline
    request = task.runtime.governance.human_request
    assert request is not None
    task.runtime.governance.human_request = request.model_copy(update={"timeout_seconds": None})
    after = datetime.now(UTC) + timedelta(days=2)

    with patch.object(SystemTimeProvider, "utc_now", return_value=after):
        assert _resolve(task, _APPROVE).verdict is _APPROVE


@pytest.mark.parametrize("expires_at", [None, ""])
def test_timed_request_without_a_deadline_is_not_approvable(expires_at: str | None) -> None:
    task = _expired_task(None, 60)
    task.runtime.governance.human_request_expires_at = expires_at

    with pytest.raises(HumanApprovalResolutionError):
        _resolve(task, HumanResponseVerdict.APPROVE)


def test_timed_request_without_a_deadline_still_accepts_a_reject() -> None:
    task = _expired_task(None, 60)
    task.runtime.governance.human_request_expires_at = None

    _resolve(task, HumanResponseVerdict.REJECT)
