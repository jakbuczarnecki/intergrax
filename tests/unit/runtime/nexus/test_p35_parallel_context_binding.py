# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P35: parallel graph nodes with a context manager must not reset a token of another Context."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from intergrax.context.bootstrap import materialize_context_plugin_registry
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import peek_active_execution_id
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.llm import model_call_attribution as attribution
from intergrax.runtime.llm.model_call_runtime_evidence_adapter import ModelCallRuntimeEvidenceAdapter
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.nexus.retry.retry_engine import RetryPolicy
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from testing_support.builder import (
    FakeLLMAdapter,
    build_task_for_tests,
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent

pytestmark = pytest.mark.unit

_CAP = "p35.cap"
_CAP_A = "p35.child.a"
_CAP_B = "p35.child.b"


def _context_manager() -> ContextManager:
    engine = DefaultNexusContextEngine(registry=materialize_context_plugin_registry(["intergrax.builtin"]))
    return ContextManager(context_engine=engine, llm_adapter=FakeLLMAdapter(fixed_text="p35"))


class _ModelCallingAgent(UaepPipelineStubAgent):
    """A stub whose step makes a real model call through the evidence adapter (attribution scope)."""

    async def run_step(self, step: Any, ctx: Any) -> Any:
        ModelCallRuntimeEvidenceAdapter(FakeLLMAdapter(fixed_text="p35")).generate_messages(
            [ChatMessage(role="user", content="p35")]
        )
        return await super().run_step(step, ctx)


class _TwoParallel:
    production_mode = True

    def __init__(self, *, delegated: bool, parallel: bool) -> None:
        self._delegated = delegated
        self._parallel = parallel

    def plan(self, task: Task, registry: object) -> NexusPlan:
        # the declared parent is checked against the running run (IIS-W4-02)
        parent_run = str(canonical_run_id_for_tests("p35-run"))

        def child(step_id: str, agent_id: str, cap: str, depends_on: str) -> PlanStep:
            return PlanStep(
                step_id=step_id,
                agent_id=agent_id,
                capability=cap,
                depends_on=list(dict.fromkeys(["parent", depends_on])),
                delegation=(
                    DelegationSpec(child_agent_id=agent_id, parent_run_id=parent_run, parent_node_id="parent")
                    if self._delegated
                    else None
                ),
            )

        return NexusPlan(
            task_id=task.task_id,
            classification="single_agent_default",
            steps=[
                PlanStep(step_id="parent", agent_id="p35_parent", capability=_CAP),
                child("child_a", "p35_a", _CAP_A, "parent"),
                child("child_b", "p35_b", _CAP_B, "parent" if self._parallel else "child_a"),
            ],
        )


async def _run(tmp_path: Path, *, delegated: bool, parallel: bool) -> TaskState:
    registry = AgentRegistry()
    for agent_id, cap in (("p35_parent", _CAP), ("p35_a", _CAP_A), ("p35_b", _CAP_B)):
        # the parent makes no model call, so its pending binding stays on the stack the children inherit
        agent_type = UaepPipelineStubAgent if agent_id == "p35_parent" else _ModelCallingAgent
        registry.register(agent_type(agent_id=agent_id, capability=cap))
    loop = NexusLoop(
        registry,
        production_mode=True,
        context_manager=_context_manager(),
        planner=_TwoParallel(delegated=delegated, parallel=parallel),
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "p35.db"),
    )
    seed = "p35-run"
    run_id = canonical_run_id_for_tests(seed)
    task = build_task_for_tests(seed=seed, tenant_id="t1", user_id="u1", message="p35").model_copy(
        update={"context": TaskContext(capability=_CAP)},
    )
    with canonical_governed_execution_scope(seed, governance_tenant_id="t1", governance_principal_id="u1"):
        token = bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
        try:
            result = await loop.handle_task(task, run_id=run_id)
        finally:
            reset_active_execution_authority(token)
    return result.state


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True])
async def test_parallel_nodes_complete(tmp_path: Path, delegated: bool) -> None:
    assert await _run(tmp_path, delegated=delegated, parallel=True) is TaskState.COMPLETED


@pytest.mark.asyncio
async def test_sequential_control_completes(tmp_path: Path) -> None:
    assert await _run(tmp_path, delegated=True, parallel=False) is TaskState.COMPLETED


def _bound_events_and_model_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Record (execution id, event id) per binding and (execution id, pending id seen) per model call."""
    bound: list[tuple[str, str]] = []
    calls: list[tuple[str, str]] = []
    original_bind = attribution.bind_pending_context_assembly_event_id
    original_generate = FakeLLMAdapter.generate_messages

    def bind(event_id: Any) -> Any:
        binding = original_bind(event_id)
        bound.append((str(binding.execution_id), binding.event_id))
        return binding

    def generate(self: FakeLLMAdapter, *args: Any, **kwargs: Any) -> Any:
        calls.append((str(peek_active_execution_id()), attribution.peek_pending_context_assembly_event_id()))
        return original_generate(self, *args, **kwargs)

    monkeypatch.setattr(attribution, "bind_pending_context_assembly_event_id", bind)
    monkeypatch.setattr(FakeLLMAdapter, "generate_messages", generate)
    return bound, calls


@pytest.mark.asyncio
async def test_each_parallel_node_model_call_uses_its_own_context_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bound, calls = _bound_events_and_model_calls(monkeypatch)
    assert await _run(tmp_path, delegated=False, parallel=True) is TaskState.COMPLETED
    assert len(bound) == 3 and len(calls) == 2  # parent binds only; both children bind and call
    bound_by_execution: dict[str, set[str]] = {}
    for execution_id, event_id in bound:
        bound_by_execution.setdefault(execution_id, set()).add(event_id)
    assert len(bound_by_execution) >= 3, "parent and both parallel nodes bind in their own execution"
    assert len({execution_id for execution_id, _ in calls}) == 2
    for execution_id, pending_id in calls:
        assert pending_id, "a model call must be attributed to a context assembly"
        assert pending_id in bound_by_execution[execution_id], "never a sibling's or the parent's pending id"


@pytest.mark.asyncio
async def test_child_task_pops_inherited_binding_and_parent_state_survives() -> None:
    import asyncio

    seed = "p35-unit"
    with canonical_governed_execution_scope(seed, governance_tenant_id="t1", governance_principal_id="u1"):
        event_a = "evt_" + "a" * 32
        event_b = "evt_" + "b" * 32
        parent_binding = attribution.bind_pending_context_assembly_event_id(event_a)

        async def child() -> tuple[str, str]:
            assert attribution.peek_pending_context_assembly_event_id() == event_a  # inherited copy
            attribution.bind_pending_context_assembly_event_id(event_b)  # pops the inherited binding
            seen_own = attribution.peek_pending_context_assembly_event_id()
            attribution.clear_pending_context_assembly_event_id()
            return seen_own, attribution.peek_pending_context_assembly_event_id()

        results = await asyncio.gather(child(), child())
        own, after_clear = results[0]
        assert results[0] == results[1]  # siblings do not see each other
        assert own == event_b
        assert after_clear == ""  # the child's clear restores the state before the parent's binding, in its Context
        # the parent's Context is untouched and its binding is still the active head
        assert attribution.peek_pending_context_assembly_event_id() == event_a
        attribution.reset_pending_context_assembly_event_id(parent_binding)
        assert attribution.peek_pending_context_assembly_event_id() == ""
