# © Artur Czarnecki. All rights reserved.

"""ECS-X-POSTURE (CF-NEXUSLOOP-POSTURE): planner and retry selection follow the loop posture.

A ``production_mode=True`` NexusLoop must not plan onto, or retry onto, an agent its own router
refuses. The engine already refuses such an agent at execution (control test); the defect is that
selection ignored the posture, so a routable alternate was passed over for a refused one.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.planning.nexus_llm_plan_builder import build_nexus_plan_from_llm
from intergrax.runtime.nexus.planning.nexus_plan_bridge import build_nexus_plan_unified
from intergrax.runtime.nexus.planning.task_planner import TaskPlanner
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.builder import (
    FakeLLMAdapter,
    build_runtime_request_for_tests,
    canonical_governed_execution_scope,
)

pytestmark = pytest.mark.unit

CAPABILITY = "ecsx.posture"
REFUSED = "ecsx_dev_agent"
ROUTABLE = "ecsx_prod_agent"


class _Agent:
    def __init__(self, agent_id: str, state: AgentLifecycleState) -> None:
        self._contract = AgentContract(
            id=agent_id,
            name=agent_id,
            description="ecsx",
            capabilities=[CAPABILITY],
            max_steps=1,
            lifecycle_state=state,
        )

    def get_contract(self) -> AgentContract:
        return self._contract

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        return AgentRunResult(output="ran")

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        return CapabilityMatchResult(matched=True, score=1.0, reason="ecsx")


class _RecordingRegistry(AgentRegistry):
    on_list = None

    def list_routable_agent_ids(self, *, production_mode: bool = False) -> list[str]:
        if self.on_list is not None:
            self.on_list(production_mode)
        return super().list_routable_agent_ids(production_mode=production_mode)


def _registry(*, with_routable: bool = True) -> AgentRegistry:
    registry = AgentRegistry()
    # The refused agent is registered first so registry order prefers it.
    registry.register(_Agent(REFUSED, AgentLifecycleState.DEVELOPMENT))
    if with_routable:
        registry.register(_Agent(ROUTABLE, AgentLifecycleState.PRODUCTION))
    return registry


def _loop(registry: AgentRegistry, *, production_mode: bool) -> NexusLoop:
    return NexusLoop(
        registry,
        production_mode=production_mode,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=ContextManager(context_engine=MagicMock(), llm_adapter=MagicMock()),
    )


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="ecsx", context=TaskContext(capability=CAPABILITY))


def _result(agent_id: str) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id=agent_id,
        run_id="r1",
        status=AgentExecutionStatus.COMPLETED,
        summary="x",
    )


async def _drive_retry(loop: NexusLoop, registry: AgentRegistry, *, first: str) -> list[str]:
    ran: list[str] = []

    async def execute_fn(agent):  # type: ignore[no-untyped-def]
        ran.append(agent.get_contract().id)
        return _result(agent.get_contract().id)

    def validate_fn(execution, agent):  # type: ignore[no-untyped-def]
        # Fail the first agent so a retry is decided; accept whichever agent runs next.
        if agent.get_contract().id == first:
            return ValidationResult(valid=False, errors=["force retry"])
        return ValidationResult(valid=True)

    retry = loop._retry_engine  # noqa: SLF001
    retry._policy = RetryPolicy(max_retries=2)  # noqa: SLF001  (loop composition needs 0 without a durable store)
    await retry.execute_with_retry(_task(), registry.get(first), execute_fn, validate_fn=validate_fn)
    return ran


def test_production_planner_does_not_plan_onto_an_agent_the_router_refuses() -> None:
    registry = _registry()
    loop = _loop(registry, production_mode=True)
    assert registry.is_routable(REFUSED, production_mode=True) is False  # control: the posture refuses it
    with canonical_governed_execution_scope("ecsx-plan"):
        routed = loop.agent_router.route(_task())
    assert routed.get_contract().id == ROUTABLE
    plan = loop._planner.plan(_task(), registry)  # noqa: SLF001
    assert plan.steps[0].agent_id == ROUTABLE


def test_production_planner_without_any_routable_agent_plans_no_refused_agent() -> None:
    registry = _registry(with_routable=False)
    loop = _loop(registry, production_mode=True)
    plan = loop._planner.plan(_task(), registry)  # noqa: SLF001
    assert plan.steps[0].agent_id is None


def test_production_retry_alternate_is_never_a_refused_agent() -> None:
    registry = _registry()
    loop = _loop(registry, production_mode=True)
    alternate = loop._retry_engine._find_alternate_agent(_task(), excluded=set())  # noqa: SLF001
    assert alternate == ROUTABLE
    no_capability = Task(tenant_id="t1", user_id="u1", message="ecsx")
    assert loop._retry_engine._find_alternate_agent(no_capability, excluded=set()) == ROUTABLE  # noqa: SLF001


@pytest.mark.asyncio
async def test_production_retry_runs_only_routable_agents() -> None:
    registry = _registry()
    ran = await _drive_retry(_loop(registry, production_mode=True), registry, first=ROUTABLE)
    assert REFUSED not in ran


def test_lab_selection_is_unchanged() -> None:
    registry = _registry()
    loop = _loop(registry, production_mode=False)
    assert loop._planner.plan(_task(), registry).steps[0].agent_id == REFUSED  # noqa: SLF001
    assert loop._retry_engine._find_alternate_agent(_task(), excluded=set()) == REFUSED  # noqa: SLF001


def test_injected_retry_engine_is_kept_as_given() -> None:
    registry = _registry()
    injected = RetryEngine(registry, production_mode=True)
    loop = NexusLoop(
        registry,
        production_mode=True,
        retry_engine=injected,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=ContextManager(context_engine=MagicMock(), llm_adapter=MagicMock()),
    )
    assert loop._retry_engine is injected  # noqa: SLF001


@pytest.mark.asyncio
async def test_engine_refuses_the_agent_at_execution_fail_closed() -> None:
    """Control: even if selection picked it, the production engine does not execute the refused agent."""
    registry = _registry()
    loop = _loop(registry, production_mode=True)
    with canonical_governed_execution_scope("ecsx-engine"):
        request = build_runtime_request_for_tests(
            seed="ecsx-engine",
            tenant_id="t1",
            user_id="u1",
            session_id="s1",
            agent_id=REFUSED,
            message="ecsx",
        )
        with pytest.raises(ValueError, match="not routable"):
            await loop.agent_engine.run_with_result(request)


def test_set_retry_policy_keeps_the_posture_of_the_engine_it_replaces() -> None:
    registry = _registry()
    loop = _loop(registry, production_mode=True)
    executor = loop._graph_executor  # noqa: SLF001
    executor.set_retry_policy(RetryPolicy(max_retries=2))
    rebuilt = executor._retry_engine  # noqa: SLF001
    assert rebuilt._find_alternate_agent(_task(), excluded=set()) == ROUTABLE  # noqa: SLF001


def test_set_retry_policy_in_lab_is_unchanged() -> None:
    registry = _registry()
    loop = _loop(registry, production_mode=False)
    executor = loop._graph_executor  # noqa: SLF001
    executor.set_retry_policy(RetryPolicy(max_retries=2))
    assert executor._retry_engine._find_alternate_agent(_task(), excluded=set()) == REFUSED  # noqa: SLF001


def _plan_json(agent_id: str) -> str:
    return json.dumps(
        {"steps": [{"step_id": "step_1", "agent_id": agent_id, "capability": CAPABILITY, "description": "d"}]},
    )


def test_llm_plan_builder_lists_only_routable_agents_for_a_production_planner() -> None:
    registry = _RecordingRegistry()
    registry.register(_Agent(REFUSED, AgentLifecycleState.DEVELOPMENT))
    registry.register(_Agent(ROUTABLE, AgentLifecycleState.PRODUCTION))
    seen: list[bool] = []
    registry.on_list = seen.append
    task = _task()
    build_nexus_plan_from_llm(
        task,
        registry,
        FakeLLMAdapter(fixed_text=_plan_json(ROUTABLE)),
        fallback=TaskPlanner(production_mode=True),
    )
    assert seen and set(seen) == {True}


def test_llm_plan_builder_lab_posture_is_unchanged() -> None:
    registry = _RecordingRegistry()
    registry.register(_Agent(REFUSED, AgentLifecycleState.DEVELOPMENT))
    seen: list[bool] = []
    registry.on_list = seen.append
    build_nexus_plan_from_llm(
        _task(),
        registry,
        FakeLLMAdapter(fixed_text=_plan_json(REFUSED)),
        fallback=TaskPlanner(),
    )
    assert seen and set(seen) == {False}


def test_llm_plan_with_no_routable_agent_falls_back_to_the_posture_aware_planner() -> None:
    registry = _registry(with_routable=False)
    plan, debug = build_nexus_plan_unified(
        _task(),
        registry,
        FakeLLMAdapter(fixed_text=_plan_json(REFUSED)),
        fallback=TaskPlanner(production_mode=True),
        prompt_text="p",
    )
    assert debug.used_fallback is True
    assert plan.steps[0].agent_id is None
