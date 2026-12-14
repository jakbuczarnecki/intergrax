# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P27 - the LLM usage tracker is finalized at run end and never overwrites unknown with zero."""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import pytest
from intergrax.agents.agent_contract import Agent
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.policy_action import PolicyAction
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.llm_adapters.contracts.llm_usage_report import LLMUsageReport
from intergrax.llm_adapters.contracts.llm_usage_stats import LLMRunStats
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.nexus.uaep.uaep_executor import UAEPExecutor
from testing_support.builder import FakeLLMAdapter, build_in_memory_session_manager

pytestmark = pytest.mark.unit


def _state(total: LLMRunStats) -> SimpleNamespace:
    report = LLMUsageReport(run_id="r", total=total, entries=[], by_provider_model={}, adapter_instance_ids={})
    return SimpleNamespace(
        llm_usage_tracker=SimpleNamespace(build_report=lambda: report),
        trace_event=lambda **_k: None,
        run_id="r",
        context=SimpleNamespace(config=SimpleNamespace(enable_llm_usage_collection=False)),
    )


def _finalize(state: SimpleNamespace, answer: RuntimeAnswer) -> None:
    request = SimpleNamespace(session_id="s", user_id="u")
    asyncio.run(RuntimeState.finalize_llm_tracker(state, request, answer))  # type: ignore[arg-type]


def test_run_end_calls_finalize_llm_tracker() -> None:
    assert "finalize_llm_tracker" in inspect.getsource(UAEPExecutor.execute)


def test_finalize_attaches_report_and_run_totals_when_adapters_made_calls() -> None:
    answer = RuntimeAnswer(run_id="r", answer="a")
    _finalize(_state(LLMRunStats(calls=2, input_tokens=7, output_tokens=3, total_tokens=10, duration_ms=40)), answer)
    assert answer.llm_usage_report is not None
    assert (answer.stats.total_tokens, answer.stats.duration_ms) == (10, 40)


def test_finalize_without_any_call_keeps_unknown_stats_instead_of_writing_zero() -> None:
    answer = RuntimeAnswer(run_id="r", answer="a")
    _finalize(_state(LLMRunStats()), answer)
    assert answer.llm_usage_report is not None
    assert answer.stats.total_tokens is None
    assert "cost" not in answer.stats.extra


# --- ECS-S5-42-P33 R-FINALIZE-TRACKER-PATHS: drive UAEPExecutor.execute, no source-text pin ----------------------


class _PathAgent(Agent):
    """One step; ``fail_step`` makes the step raise."""

    def __init__(self, *, fail_step: bool = False, pause_step: bool = False) -> None:
        self.fail_step = fail_step
        self.pause_step = pause_step

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="uaep-finalize-paths",
            name="UAEP finalize paths",
            description="finalize path probe",
            capabilities=["stub.basic"],
            max_steps=3,
        )

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        _ = request
        raise NotImplementedError("UAEP stub executes via UAEPExecutor")

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        _ = request
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(fixed_text="stub"),
            enable_rag=False,
            production_mode=False,
            tenant_id="t1",
        )
        return RuntimeContext.build(config=config, session_manager=build_in_memory_session_manager())

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        return [AgentStep(step_id="s1", step_name="only", step_index=0)]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        _ = ctx
        if self.fail_step:
            raise RuntimeError("step failed")
        if self.pause_step:
            from intergrax.contracts.runtime_policy import PolicyDecision
            from intergrax.runtime.interrupts.handler import GovernanceResolution
            from intergrax.runtime.nexus.tools.mse_governed_continuation_hitl_bridge import (
                GovernedContinuationHitlPauseRequired,
            )

            governance = GovernanceResolution(
                policy_decision=PolicyDecision(action=PolicyAction.REQUIRE_HUMAN),
                agent_decision=AgentDecision(type=AgentDecisionType.REQUEST_HUMAN, reason="pause"),
            )

            class _RaisablePause(GovernedContinuationHitlPauseRequired):
                # The frozen dataclass refuses the interpreter's traceback assignment; the executor only
                # needs the isinstance relation and the ``governance`` field.
                __setattr__ = BaseException.__setattr__
                __delattr__ = BaseException.__delattr__

            raise _RaisablePause(
                governed_continuation_request=SimpleNamespace(continuation_request_id="c1", operation_id="o1"),  # type: ignore[arg-type]
                governance=governance,
            )
        return StepOutput(step_id=step.step_id, summary="ok")

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        _ = step, output, ctx
        return AgentDecision(type=AgentDecisionType.COMPLETE, reason="done")


def _path_request(**metadata: object) -> RuntimeRequest:
    return RuntimeRequest(
        tenant_id="t1",
        user_id="u1",
        session_id="s1",
        agent_id="uaep-finalize-paths",
        message="hi",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        metadata=dict(metadata),
    )


@pytest.fixture
def finalize_calls(monkeypatch: pytest.MonkeyPatch) -> list[RuntimeAnswer | None]:
    calls: list[RuntimeAnswer | None] = []
    original = RuntimeState.finalize_llm_tracker

    async def recording(self: RuntimeState, request: object, runtime_answer: RuntimeAnswer | None) -> None:
        calls.append(runtime_answer)
        await original(self, request, runtime_answer)  # type: ignore[arg-type]

    monkeypatch.setattr(RuntimeState, "finalize_llm_tracker", recording)
    token = bind_active_execution_identity(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    try:
        yield calls
    finally:
        reset_active_execution_identity(token)


@pytest.mark.asyncio
async def test_execute_finalizes_the_tracker_exactly_once_on_completion(
    finalize_calls: list[RuntimeAnswer | None],
) -> None:
    answer, validation, _governance = await UAEPExecutor().execute(_PathAgent(), _path_request())

    assert validation.valid
    assert finalize_calls == [answer]
    assert answer.llm_usage_report is not None


@pytest.mark.asyncio
async def test_execute_finalizes_the_tracker_once_when_a_step_fails_and_keeps_the_original_error(
    finalize_calls: list[RuntimeAnswer | None],
) -> None:
    with pytest.raises(RuntimeError, match="step failed"):
        await UAEPExecutor().execute(_PathAgent(fail_step=True), _path_request())

    assert finalize_calls == [None]


@pytest.mark.asyncio
async def test_execute_finalizes_the_tracker_once_with_the_answer_when_the_run_is_cancelled(
    finalize_calls: list[RuntimeAnswer | None],
) -> None:
    answer, validation, _governance = await UAEPExecutor().execute(
        _PathAgent(), _path_request(cancellation_requested=True)
    )

    assert not validation.valid
    assert finalize_calls == [answer]


@pytest.mark.asyncio
async def test_a_failing_finalize_on_the_abort_path_does_not_mask_the_original_error(
    monkeypatch: pytest.MonkeyPatch,
    finalize_calls: list[RuntimeAnswer | None],
) -> None:
    async def broken(self: RuntimeState, request: object, runtime_answer: RuntimeAnswer | None) -> None:
        finalize_calls.append(runtime_answer)
        raise ValueError("finalize broke")

    monkeypatch.setattr(RuntimeState, "finalize_llm_tracker", broken)

    with pytest.raises(RuntimeError, match="step failed"):
        await UAEPExecutor().execute(_PathAgent(fail_step=True), _path_request())

    assert finalize_calls == [None]


@pytest.mark.asyncio
async def test_each_execute_call_finalizes_its_own_tracker_once(finalize_calls: list[RuntimeAnswer | None]) -> None:
    first = await UAEPExecutor().execute(_PathAgent(fail_step=False), _path_request())
    second = await UAEPExecutor().execute(_PathAgent(fail_step=False), _path_request())

    assert finalize_calls == [first[0], second[0]]


@pytest.mark.asyncio
async def test_execute_finalizes_the_tracker_once_with_the_pause_answer_when_the_run_pauses_for_human_input(
    finalize_calls: list[RuntimeAnswer | None],
) -> None:
    answer, validation, governance = await UAEPExecutor().execute(_PathAgent(pause_step=True), _path_request())

    assert not validation.valid
    assert validation.errors == ["awaiting human input"]
    assert governance.should_pause
    # The finally block would also finalize, but with None: the pause answer must be what is passed.
    assert len(finalize_calls) == 1
    assert finalize_calls[0] is answer
