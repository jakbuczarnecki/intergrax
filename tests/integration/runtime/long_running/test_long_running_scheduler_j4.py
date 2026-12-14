# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from intergrax.agents.agent_contract import Agent
from intergrax.agents.harness_reference_agent import HarnessReferenceAgent
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import (
    AgentDecision,
    AgentDecisionType,
    HumanRequest,
)
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.execution_identity import mint_run_id
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.long_running.scheduler import (
    LongRunningScheduler,
    UnifiedTaskResumeExecutor,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.task_contract import (
    TaskExecutionOptions,
    TaskLongRunningOptions,
)
from intergrax.utils import attribute_access
from intergrax.utils.time_provider import SystemTimeProvider
from testing_support.builder import FakeLLMAdapter, build_in_memory_session_manager
from testing_support.nexus_lab_task_execution import (
    build_lab_unified_task_runner,
    run_lab_nexus_task,
)

pytestmark = [pytest.mark.integration, pytest.mark.gate]


class _TimeoutFailAgent(HarnessReferenceAgent):
    runs = 0

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="hitl_timeout_fail",
            name="HITL timeout fail",
            description="auto-fail on timeout",
            capabilities=["hitl.timeout_fail"],
            max_steps=2,
        )

    def can_handle(self, task_context: object) -> CapabilityMatchResult:
        cap = attribute_access.optional(task_context, "capability", None)
        if cap in (None, "hitl.timeout_fail"):
            return CapabilityMatchResult(
                matched=True,
                agent_id="hitl_timeout_fail",
                matched_capabilities=["hitl.timeout_fail"],
                score=1.0,
            )
        return CapabilityMatchResult(matched=False, rationale="no")

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(fixed_text="ok"),
            enable_rag=False,
            production_mode=False,
            tenant_id=request.tenant_id,
        )
        return RuntimeContext.build(
            config=config,
            session_manager=build_in_memory_session_manager(),
        )

    def get_steps(self) -> list[AgentStep]:
        return [AgentStep(step_id="review", step_name="review", step_index=0)]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        _TimeoutFailAgent.runs += 1
        return StepOutput(step_id=step.step_id, summary="review")

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        _ = step, output
        if ctx.request and ctx.request.metadata.get("human_approved"):
            return AgentDecision(type=AgentDecisionType.COMPLETE, reason="approved")
        return AgentDecision(
            type=AgentDecisionType.REQUEST_HUMAN,
            reason="approval required",
            human_request=HumanRequest(
                request_id="hr_timeout_fail",
                prompt="Approve?",
                options=["approve", "reject"],
                timeout_seconds=30,
                default_on_timeout=AgentDecisionType.FAIL,
            ),
        )


class _TimeoutEscalateAgent(HarnessReferenceAgent):
    runs = 0

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="hitl_timeout_escalate",
            name="HITL timeout escalate",
            description="auto-escalate on timeout",
            capabilities=["hitl.timeout_escalate"],
            max_steps=2,
        )

    def can_handle(self, task_context: object) -> CapabilityMatchResult:
        cap = attribute_access.optional(task_context, "capability", None)
        if cap in (None, "hitl.timeout_escalate"):
            return CapabilityMatchResult(
                matched=True,
                agent_id="hitl_timeout_escalate",
                matched_capabilities=["hitl.timeout_escalate"],
                score=1.0,
            )
        return CapabilityMatchResult(matched=False, rationale="no")

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(fixed_text="ok"),
            enable_rag=False,
            production_mode=False,
            tenant_id=request.tenant_id,
        )
        return RuntimeContext.build(
            config=config,
            session_manager=build_in_memory_session_manager(),
        )

    def get_steps(self) -> list[AgentStep]:
        return [AgentStep(step_id="review", step_name="review", step_index=0)]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        _TimeoutEscalateAgent.runs += 1
        return StepOutput(step_id=step.step_id, summary="review")

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        _ = step, output
        if ctx.request and ctx.request.metadata.get("human_approved"):
            return AgentDecision(type=AgentDecisionType.COMPLETE, reason="approved")
        return AgentDecision(
            type=AgentDecisionType.REQUEST_HUMAN,
            reason="approval required",
            human_request=HumanRequest(
                request_id="hr_timeout_escalate",
                prompt="Approve?",
                options=["approve", "reject", "escalate"],
                timeout_seconds=30,
                default_on_timeout=AgentDecisionType.ESCALATE,
            ),
        )


class _DelayedResumeAgent(HarnessReferenceAgent):
    runs = 0

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="delayed_resume",
            name="Delayed resume",
            description="completes after scheduled resume",
            capabilities=["hitl.delayed"],
            max_steps=2,
        )

    def can_handle(self, task_context: object) -> CapabilityMatchResult:
        cap = attribute_access.optional(task_context, "capability", None)
        if cap in (None, "hitl.delayed"):
            return CapabilityMatchResult(
                matched=True,
                agent_id="delayed_resume",
                matched_capabilities=["hitl.delayed"],
                score=1.0,
            )
        return CapabilityMatchResult(matched=False, rationale="no")

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(fixed_text="ok"),
            enable_rag=False,
            production_mode=False,
            tenant_id=request.tenant_id,
        )
        return RuntimeContext.build(
            config=config,
            session_manager=build_in_memory_session_manager(),
        )

    def get_steps(self) -> list[AgentStep]:
        return [AgentStep(step_id="review", step_name="review", step_index=0)]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        _DelayedResumeAgent.runs += 1
        return StepOutput(step_id=step.step_id, summary="review")

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        _ = step, output
        if ctx.request and ctx.request.metadata.get("scheduler_delayed_resume"):
            return AgentDecision(type=AgentDecisionType.COMPLETE, reason="delayed resume")
        return AgentDecision(
            type=AgentDecisionType.REQUEST_HUMAN,
            reason="approval required",
            human_request=HumanRequest(
                request_id="hr_delayed",
                prompt="Approve?",
                options=["approve", "reject"],
            ),
        )


def _build_scheduler(tmp_path, agent: Agent) -> tuple[LongRunningScheduler, NexusLoop, SQLiteTaskCheckpointStore]:
    _TimeoutFailAgent.runs = 0
    _TimeoutEscalateAgent.runs = 0
    _DelayedResumeAgent.runs = 0
    registry = AgentRegistry()
    registry.register(agent)
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "scheduler_ckpt.db")
    loop = NexusLoop(
        registry,
        checkpoint_store=store,
        notification_adapter=LoggingNotificationAdapter(),
        production_mode=False,
    )
    runner = build_lab_unified_task_runner(loop)
    scheduler = LongRunningScheduler(
        store,
        UnifiedTaskResumeExecutor(runner),
        schedule_store=store,
        ledger=store,
        notification_adapter=LoggingNotificationAdapter(),
        poll_interval_seconds=0.01,
    )
    return scheduler, loop, store


@pytest.mark.asyncio
async def test_scheduler_enforces_human_timeout_fail(tmp_path) -> None:
    scheduler, loop, store = _build_scheduler(tmp_path, _TimeoutFailAgent())
    run_id = mint_run_id()
    paused = await run_lab_nexus_task(
        loop,
        Task(
            tenant_id="t1",
            user_id="u1",
            message="timeout fail case",
            context=TaskContext(capability="hitl.timeout_fail"),
            options=TaskExecutionOptions(
                long_running=TaskLongRunningOptions(enabled=True),
            ),
        ),
        run_id=run_id,
    )
    assert paused.state == TaskState.WAITING_FOR_HUMAN
    after_expiry = datetime.now(UTC) + timedelta(seconds=31)

    with patch.object(SystemTimeProvider, "utc_now", return_value=after_expiry):
        processed = await scheduler.tick(now=after_expiry)

    assert processed == 1
    assert _TimeoutFailAgent.runs == 1
    checkpoint = store.list_paused()[0]
    assert store.has_action(f"timeout:{checkpoint.checkpoint_id}")

    with patch.object(SystemTimeProvider, "utc_now", return_value=after_expiry):
        assert await scheduler.tick(now=after_expiry) == 0


@pytest.mark.asyncio
async def test_scheduler_enforces_human_timeout_escalate(tmp_path) -> None:
    scheduler, loop, store = _build_scheduler(tmp_path, _TimeoutEscalateAgent())
    run_id = mint_run_id()
    paused = await run_lab_nexus_task(
        loop,
        Task(
            tenant_id="t1",
            user_id="u1",
            message="timeout escalate case",
            context=TaskContext(capability="hitl.timeout_escalate"),
            options=TaskExecutionOptions(
                long_running=TaskLongRunningOptions(enabled=True),
            ),
        ),
        run_id=run_id,
    )
    assert paused.state == TaskState.WAITING_FOR_HUMAN
    after_expiry = datetime.now(UTC) + timedelta(seconds=31)

    with patch.object(SystemTimeProvider, "utc_now", return_value=after_expiry):
        processed = await scheduler.tick(now=after_expiry)

    assert processed == 1
    assert _TimeoutEscalateAgent.runs == 1
    checkpoint = store.get_latest(paused.task_id, "t1")
    assert checkpoint is not None
    restored = Task.model_validate(checkpoint.task_snapshot)
    assert restored.runtime.governance.escalation_level == 1
    assert restored.state == TaskState.WAITING_FOR_HUMAN


@pytest.mark.asyncio
async def test_scheduler_delayed_resume_does_not_approve_pending_human_gate(tmp_path) -> None:
    scheduler, loop, store = _build_scheduler(tmp_path, _DelayedResumeAgent())
    run_id = mint_run_id()
    paused = await run_lab_nexus_task(
        loop,
        Task(
            tenant_id="t1",
            user_id="u1",
            message="delayed resume case",
            context=TaskContext(capability="hitl.delayed"),
            options=TaskExecutionOptions(
                long_running=TaskLongRunningOptions(enabled=True),
            ),
        ),
        run_id=run_id,
    )
    token = paused.summary.resume_token
    assert token
    assert paused.state == TaskState.WAITING_FOR_HUMAN

    checkpoint = store.get_latest(paused.task_id, "t1")
    assert checkpoint is not None and checkpoint.runtime is not None
    run_at = datetime.now(UTC) - timedelta(seconds=1)
    scheduler.schedule_resume(
        task_id=paused.task_id,
        tenant_id="t1",
        resume_token=token,
        run_at_utc=run_at.isoformat(),
        resume_metadata={"correlation": "delayed-lab"},
    )

    # A schedule is WHEN-only (STATE-X-R3-R4 SX-F13): a timer is never a human approval, so a task that
    # still waits for a human decision stays paused. The row ends without executing the agent.
    runs_at_pause = _DelayedResumeAgent.runs
    processed = await scheduler.tick(now=datetime.now(UTC))
    assert processed == 0
    assert _DelayedResumeAgent.runs == runs_at_pause
    due = store.list_due(before_utc_iso=datetime.now(UTC).isoformat())
    assert due == []
    assert store.list_uncertain(10) == []
    still_paused = store.get_latest(paused.task_id, "t1")
    assert still_paused is not None
    assert still_paused.task_state == TaskState.WAITING_FOR_HUMAN
    assert await scheduler.tick(now=datetime.now(UTC)) == 0
    assert _DelayedResumeAgent.runs == runs_at_pause
