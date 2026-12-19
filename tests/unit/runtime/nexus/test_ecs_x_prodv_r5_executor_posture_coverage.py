# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R5: V3-1 (executor posture covers engine, UAEP executor and context manager), V3-7 (helper context).

The posture a ``GraphExecutor`` reports covers everything it executes with; a lab or undeclared member keeps it from
reporting production and a production ``NexusLoop`` refuses it, naming the role.
"""

from __future__ import annotations

import asyncio
import threading

import pytest
from intergrax.context.bootstrap import materialize_context_plugin_registry
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_event_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.runtime.execution.request import ExecutionCapability, ExecutionRequest
from intergrax.runtime.llm.model_call_attribution import (
    bind_pending_context_assembly_event_id,
    peek_pending_context_assembly_event_id,
    reset_pending_context_assembly_event_id,
)
from intergrax.runtime.nexus.agent_router import AgentRouter
from intergrax.runtime.nexus.agents.agent_engine import AgentEngine
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.handoff.coordinator import HandoffCoordinator
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy
from intergrax.runtime.nexus.uaep import UAEPExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from testing_support.builder import FakeLLMAdapter
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent

pytestmark = pytest.mark.unit


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(UaepPipelineStubAgent(agent_id="r5_a", capability="r5.cap"))
    return registry


def _production_context_manager() -> ContextManager:
    engine = DefaultNexusContextEngine(registry=materialize_context_plugin_registry(["intergrax.builtin"]))
    return ContextManager(context_engine=engine, llm_adapter=FakeLLMAdapter(fixed_text="r5"))


def _production_engine(registry: AgentRegistry) -> AgentEngine:
    context_manager = _production_context_manager()
    return AgentEngine(
        registry,
        production_mode=True,
        uaep_executor=UAEPExecutor(
            production_mode=True,
            context_engine=context_manager.context_engine,
            llm_adapter=context_manager.llm_adapter,
        ),
    )


def _executor(registry: AgentRegistry, **overrides: object) -> GraphExecutor:
    members: dict[str, object] = {
        "engine": _production_engine(registry),
        "router": AgentRouter(registry, production_mode=True),
        "retry_engine": RetryEngine(registry, production_mode=True),
        "handoff_coordinator": HandoffCoordinator(registry, production_mode=True),
        "context_manager": _production_context_manager(),
    }
    members.update(overrides)
    return GraphExecutor(registry, **members)  # type: ignore[arg-type]


def _loop(registry: AgentRegistry, executor: GraphExecutor) -> NexusLoop:
    return NexusLoop(
        registry,
        production_mode=True,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=_production_context_manager(),
        graph_executor=executor,
    )


def test_full_production_composition_reports_production_and_is_accepted() -> None:
    registry = _registry()
    executor = _executor(registry)
    assert executor.production_mode is True
    assert executor.posture_gaps == ()
    assert _loop(registry, executor).graph_executor is executor


def test_laboratory_composition_is_lab_and_works_as_before() -> None:
    registry = _registry()
    executor = GraphExecutor(registry)
    assert executor.production_mode is False
    assert executor.posture_gaps == (
        "router",
        "retry engine",
        "handoff coordinator",
        "agent engine",
        "UAEP executor",
        "context manager",
    )
    assert GraphExecutor(registry, context_manager=_production_context_manager()).production_mode is False


def _engine_with_lab_uaep(registry: AgentRegistry) -> dict[str, object]:
    """A production engine whose UAEP executor is a lab one (AgentEngine refuses this at build; a later swap)."""
    engine = _production_engine(registry)
    engine._uaep = UAEPExecutor()
    return {"engine": engine}


@pytest.mark.parametrize(
    ("role", "build"),
    [
        ("agent engine", lambda registry: {"engine": AgentEngine(registry)}),
        ("UAEP executor", _engine_with_lab_uaep),
        ("context manager", lambda registry: {"context_manager": ContextManager()}),
    ],
)
def test_one_lab_role_keeps_the_executor_from_production_and_the_loop_names_it(role: str, build) -> None:
    registry = _registry()
    executor = _executor(registry, **build(registry))
    assert executor.production_mode is False
    assert role in executor.posture_gaps
    with pytest.raises(ValueError, match=rf"refuses graph executor GraphExecutor .*not production: .*{role}"):
        _loop(registry, executor)


# ---------------------------------------------------------------- V3-7: helper without a Context copy


def test_helpers_without_a_context_copy_see_an_empty_pending_id_not_a_foreign_one() -> None:
    """Pins the residual: ``run_in_executor`` and ``threading.Thread`` do not copy the Context, so the helper sees
    an empty pending context-assembly id (detectable, never another execution's id); ``asyncio.to_thread`` copies it."""
    event = str(mint_event_id())
    seen: dict[str, str] = {}

    async def scenario() -> None:
        token = bind_active_execution_identity(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        )
        bound = bind_pending_context_assembly_event_id(event)
        try:
            seen["executor"] = await asyncio.get_running_loop().run_in_executor(
                None,
                peek_pending_context_assembly_event_id,
            )
            seen["to_thread"] = await asyncio.to_thread(peek_pending_context_assembly_event_id)
            thread = threading.Thread(
                target=lambda: seen.__setitem__("thread", peek_pending_context_assembly_event_id()),
            )
            thread.start()
            thread.join()
            seen["own"] = peek_pending_context_assembly_event_id()
        finally:
            reset_pending_context_assembly_event_id(bound)
            reset_active_execution_identity(token)

    asyncio.run(scenario())
    assert seen == {"executor": "", "to_thread": event, "thread": "", "own": event}


# ---------------------------------------------------------------- V4-R1: posture and execution read one engine


class _RecordingEngine(AgentEngine):
    """An engine that records which one executed (the subclass keeps its declared posture)."""

    executed: int = 0

    async def run_with_result(self, request):  # type: ignore[override]
        self.executed += 1
        return AgentExecutionResult(
            agent_id=request.agent_id,
            run_id=request.run_id,
            status=AgentExecutionStatus.COMPLETED,
            summary="recorded",
        )


def _recording_engine(registry: AgentRegistry, *, production: bool) -> _RecordingEngine:
    if not production:
        return _RecordingEngine(registry)
    context_manager = _production_context_manager()
    return _RecordingEngine(
        registry,
        production_mode=True,
        uaep_executor=UAEPExecutor(
            production_mode=True,
            context_engine=context_manager.context_engine,
            llm_adapter=context_manager.llm_adapter,
        ),
    )


def _execute_one_node(executor: GraphExecutor) -> None:
    run_id = mint_run_id()
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    try:
        request = ExecutionRequest(
            input=RuntimeRequest(
                agent_id="r5_a",
                user_id="u",
                session_id="s",
                message="m",
                task_id=mint_task_id(),
                run_id=run_id,
            ),
            output_type=AgentExecutionResult,
            capabilities=frozenset({ExecutionCapability.TOOLS}),
        )
        asyncio.run(executor._strategy_router.execute(request))  # noqa: SLF001
    finally:
        reset_active_execution_identity(token)


@pytest.mark.parametrize(("initial_production", "swapped_production"), [(True, False), (False, True)])
def test_posture_describes_the_engine_that_executes_after_a_swap(
    initial_production: bool, swapped_production: bool
) -> None:
    registry = _registry()
    initial = _recording_engine(registry, production=initial_production)
    swapped = _recording_engine(registry, production=swapped_production)
    executor = _executor(registry, engine=initial)
    executor._engine = swapped  # noqa: SLF001
    _execute_one_node(executor)
    assert (swapped.executed, initial.executed) == (1, 0)
    assert ("agent engine" in executor.posture_gaps) is (not swapped_production)
