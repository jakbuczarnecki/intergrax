# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R4: pending context-assembly bindings across asyncio tasks (parallel delegated children).

An asyncio task runs in a copy of its creator's Context. The parent's pending binding (and its ``Token``) is
visible in the copy, but ``ContextVar.reset(token)`` is only legal in the Context that created the token.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from intergrax.agents.authoring import acp_run  # noqa: F401  (import order parity with the delegated tests)
from intergrax.context.bootstrap import materialize_context_plugin_registry
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_event_id,
    mint_execution_id,
    mint_run_id,
    peek_active_execution_id,
    reset_active_execution_identity,
)
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.llm.model_call_attribution import (
    ModelCallAttributionOverlay,
    bind_pending_context_assembly_event_id,
    clear_pending_context_assembly_event_id,
    model_call_attribution_scope,
    peek_model_call_attribution_ids,
    peek_pending_context_assembly_event_id,
    reset_pending_context_assembly_event_id,
)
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


@pytest.fixture(autouse=True)
def _execution_identity() -> Any:
    token = bind_active_execution_identity(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    try:
        yield
    finally:
        clear_pending_context_assembly_event_id()
        reset_active_execution_identity(token)


@contextmanager
def _own_execution() -> Iterator[None]:
    """A delegated child runs under its own ExecutionId (same run and attempt as its parent)."""
    token = bind_active_execution_identity(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    try:
        yield
    finally:
        reset_active_execution_identity(token)


async def _sibling(seen: dict[str, Any], name: str, hold: asyncio.Event, release: asyncio.Event) -> None:
    with _own_execution():
        await _sibling_body(seen, name, hold, release)


async def _sibling_body(seen: dict[str, Any], name: str, hold: asyncio.Event, release: asyncio.Event) -> None:
    """A child task: sees the parent's state, binds its own event, lets the sibling interleave, resets."""
    seen[f"{name}_inherited"] = peek_pending_context_assembly_event_id()
    with model_call_attribution_scope():
        own = str(mint_event_id())
        binding = bind_pending_context_assembly_event_id(own)
        seen[f"{name}_own"] = own
        hold.set()
        await release.wait()
        seen[f"{name}_peek"] = peek_pending_context_assembly_event_id()
        reset_pending_context_assembly_event_id(binding)
        seen[f"{name}_after_reset"] = peek_pending_context_assembly_event_id()


# ------------------------------------------------------------ lowest level


@pytest.mark.asyncio
async def test_parallel_tasks_bind_and_reset_over_an_inherited_parent_binding() -> None:
    parent_event = str(mint_event_id())
    parent_binding = bind_pending_context_assembly_event_id(parent_event)
    seen: dict[str, Any] = {}
    a_bound, b_bound, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def orchestrate() -> None:
        await asyncio.gather(
            _sibling(seen, "a", a_bound, release),
            _sibling(seen, "b", b_bound, release),
            _release_when_both_bound(a_bound, b_bound, release),
        )

    await orchestrate()
    assert seen["a_peek"] == seen["a_own"] and seen["b_peek"] == seen["b_own"]
    assert seen["a_own"] != seen["b_own"]
    # A child never sees the parent's pending id, neither inherited nor after its own reset.
    assert seen["a_inherited"] == "" and seen["b_inherited"] == ""
    assert seen["a_after_reset"] == "" and seen["b_after_reset"] == ""
    # The parent's binding is intact and still resets in its own Context.
    assert peek_pending_context_assembly_event_id() == parent_event
    reset_pending_context_assembly_event_id(parent_binding)
    assert peek_pending_context_assembly_event_id() == ""


async def _release_when_both_bound(a: asyncio.Event, b: asyncio.Event, release: asyncio.Event) -> None:
    await a.wait()
    await b.wait()
    release.set()


@pytest.mark.asyncio
async def test_child_does_not_see_the_parent_event_as_its_own() -> None:
    parent_event = str(mint_event_id())
    parent_binding = bind_pending_context_assembly_event_id(parent_event)
    observed: list[str] = []

    async def child() -> None:
        with _own_execution(), model_call_attribution_scope():
            observed.append(peek_pending_context_assembly_event_id())

    await asyncio.gather(child(), child())
    assert observed == ["", ""]
    assert peek_pending_context_assembly_event_id() == parent_event
    reset_pending_context_assembly_event_id(parent_binding)


@pytest.mark.asyncio
async def test_child_scope_exit_leaves_the_parent_binding_intact() -> None:
    parent_event = str(mint_event_id())
    parent_binding = bind_pending_context_assembly_event_id(parent_event)

    async def child() -> None:
        with model_call_attribution_scope(ModelCallAttributionOverlay(node_id="c")):
            bind_pending_context_assembly_event_id(str(mint_event_id()))
            assert peek_model_call_attribution_ids()[0] == "c"

    await asyncio.gather(child(), child())
    assert peek_pending_context_assembly_event_id() == parent_event
    assert peek_model_call_attribution_ids()[0] == ""
    reset_pending_context_assembly_event_id(parent_binding)


@pytest.mark.asyncio
async def test_child_clear_does_not_touch_the_parent() -> None:
    parent_event = str(mint_event_id())
    parent_binding = bind_pending_context_assembly_event_id(parent_event)

    async def child() -> None:
        clear_pending_context_assembly_event_id()
        assert peek_pending_context_assembly_event_id() == ""

    await asyncio.gather(child(), child())
    assert peek_pending_context_assembly_event_id() == parent_event
    reset_pending_context_assembly_event_id(parent_binding)


# ------------------------------------------------------------ negative: same-context behaviour unchanged


def test_wrong_order_reset_in_one_context_still_raises() -> None:
    with model_call_attribution_scope():  # inside a scope a second bind stacks instead of replacing
        first = bind_pending_context_assembly_event_id(str(mint_event_id()))
        second = bind_pending_context_assembly_event_id(str(mint_event_id()))
        with pytest.raises(ValueError, match="not the active stack head"):
            reset_pending_context_assembly_event_id(first)
        reset_pending_context_assembly_event_id(second)
        reset_pending_context_assembly_event_id(first)
        assert peek_pending_context_assembly_event_id() == ""


def test_double_reset_in_one_context_still_raises() -> None:
    binding = bind_pending_context_assembly_event_id(str(mint_event_id()))
    reset_pending_context_assembly_event_id(binding)
    with pytest.raises(ValueError, match="not the active stack head"):
        reset_pending_context_assembly_event_id(binding)


@pytest.mark.asyncio
async def test_child_cannot_reset_the_parents_binding() -> None:
    parent_binding = bind_pending_context_assembly_event_id(str(mint_event_id()))

    async def child() -> None:
        with pytest.raises(ValueError, match="not the active stack head"):
            reset_pending_context_assembly_event_id(parent_binding)

    await asyncio.gather(child())
    assert peek_pending_context_assembly_event_id() == parent_binding.event_id
    reset_pending_context_assembly_event_id(parent_binding)


@pytest.mark.asyncio
async def test_sequential_children_are_unchanged() -> None:
    seen: list[str] = []

    async def child() -> None:
        with model_call_attribution_scope():
            own = str(mint_event_id())
            binding = bind_pending_context_assembly_event_id(own)
            seen.append(peek_pending_context_assembly_event_id() + "|" + own)
            reset_pending_context_assembly_event_id(binding)

    await child()
    await child()
    assert all(item.split("|")[0] == item.split("|")[1] for item in seen)
    assert peek_pending_context_assembly_event_id() == ""


def test_same_context_nested_scopes_keep_the_stack_discipline() -> None:
    outer = str(mint_event_id())
    with model_call_attribution_scope():
        outer_binding = bind_pending_context_assembly_event_id(outer)
        with model_call_attribution_scope():
            inner = str(mint_event_id())
            inner_binding = bind_pending_context_assembly_event_id(inner)
            assert peek_pending_context_assembly_event_id() == inner
            reset_pending_context_assembly_event_id(inner_binding)
        assert peek_pending_context_assembly_event_id() == outer
        reset_pending_context_assembly_event_id(outer_binding)
    assert peek_pending_context_assembly_event_id() == ""


# ------------------------------------------------------------ real parallel delegated children, real engine

CAPABILITY = "r4.cap"
CHILD_CAPABILITY = "r4.child.cap"


class _SiblingPlanner:
    production_mode = True

    def plan(self, task: Task, registry: object) -> NexusPlan:
        def child(step_id: str, agent_id: str) -> PlanStep:
            return PlanStep(
                step_id=step_id,
                agent_id=agent_id,
                capability=CHILD_CAPABILITY,
                depends_on=["parent"],
                delegation=DelegationSpec(
                    child_agent_id=agent_id,
                    parent_run_id=str(mint_run_id()),
                    parent_node_id="parent",
                ),
            )

        return NexusPlan(
            task_id=task.task_id,
            classification="single_agent_default",
            steps=[
                PlanStep(step_id="parent", agent_id="r4_parent", capability=CAPABILITY),
                child("child_a", "r4_child_a"),
                child("child_b", "r4_child_b"),
            ],
        )


@pytest.mark.asyncio
async def test_real_parallel_delegated_children_with_the_real_context_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.runtime.nexus.context import uaep_assemble

    real_assemble: Callable[..., Awaitable[Any]] = uaep_assemble.assemble_uaep_session_messages
    pending_seen: dict[str, list[str]] = {}
    after_seen: dict[str, list[str]] = {}
    execution_ids: dict[str, Any] = {}

    async def spy(request: Any, *, agent_id: str, **kwargs: Any) -> Any:
        # Real engine underneath; observe only what the child sees around the real call.
        execution_ids[agent_id] = peek_active_execution_id()
        before = peek_pending_context_assembly_event_id()
        result = await real_assemble(request, agent_id=agent_id, **kwargs)
        pending_seen.setdefault(agent_id, []).append(before)
        after_seen.setdefault(agent_id, []).append(peek_pending_context_assembly_event_id())
        return result

    monkeypatch.setattr(uaep_assemble, "assemble_uaep_session_messages", spy)
    registry = AgentRegistry()
    for agent_id, capability in (
        ("r4_parent", CAPABILITY),
        ("r4_child_a", CHILD_CAPABILITY),
        ("r4_child_b", CHILD_CAPABILITY),
    ):
        registry.register(UaepPipelineStubAgent(agent_id=agent_id, capability=capability))
    engine = DefaultNexusContextEngine(registry=materialize_context_plugin_registry(["intergrax.builtin"]))
    loop = NexusLoop(
        registry,
        production_mode=True,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=ContextManager(context_engine=engine, llm_adapter=FakeLLMAdapter(fixed_text="r4")),
        planner=_SiblingPlanner(),
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "r4_siblings.db"),
    )
    seed = "r4-siblings"
    task = build_task_for_tests(seed=seed, tenant_id="t1", user_id="u1", message="r4").model_copy(
        update={"context": TaskContext(capability=CAPABILITY)},
    )
    run_id = canonical_run_id_for_tests(seed)
    with canonical_governed_execution_scope(seed, governance_tenant_id="t1", governance_principal_id="u1"):
        token = bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
        try:
            result = await loop.handle_task(task, run_id=run_id)
        finally:
            reset_active_execution_authority(token)
    assert result.state is TaskState.COMPLETED
    assert {"r4_child_a", "r4_child_b"} <= set(pending_seen)
    for agent_id in ("r4_child_a", "r4_child_b"):
        assert pending_seen[agent_id] == [""] * len(pending_seen[agent_id])  # nothing inherited is visible
    attributed = {agent_id: after_seen[agent_id][-1] for agent_id in ("r4_child_a", "r4_child_b")}
    # Each sibling's pending id is its own context assembly event: set, distinct from the other and the parent's.
    assert all(attributed.values())
    assert len({*attributed.values(), after_seen["r4_parent"][-1]}) == 3
    # Canonical identity that separates the children: every delegated child runs under its own ExecutionId
    # (same run and attempt as the parent), so execution id alone distinguishes parent and siblings.
    ids = [execution_ids[name] for name in ("r4_parent", "r4_child_a", "r4_child_b")]
    assert all(ids) and len(set(ids)) == 3


# ------------------------------------------------------------ same execution, helper thread or task


@pytest.mark.asyncio
@pytest.mark.parametrize("in_scope", [False, True])
async def test_to_thread_in_the_same_execution_sees_the_event_and_leaves_the_scope(in_scope: bool) -> None:
    event = str(mint_event_id())

    def helper() -> tuple[str, str]:
        with model_call_attribution_scope():
            seen = peek_pending_context_assembly_event_id()
        return seen, peek_pending_context_assembly_event_id()

    if in_scope:
        with model_call_attribution_scope():
            binding = bind_pending_context_assembly_event_id(event)
            inside, _after = await asyncio.to_thread(helper)
            assert peek_pending_context_assembly_event_id() == event
            reset_pending_context_assembly_event_id(binding)
    else:
        binding = bind_pending_context_assembly_event_id(event)
        inside, _after = await asyncio.to_thread(helper)
        assert peek_pending_context_assembly_event_id() == event
        reset_pending_context_assembly_event_id(binding)
    assert inside == event
    assert peek_pending_context_assembly_event_id() == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("in_scope", [False, True])
async def test_create_task_in_the_same_execution_sees_the_event_and_leaves_the_scope(in_scope: bool) -> None:
    event = str(mint_event_id())

    async def helper() -> str:
        with model_call_attribution_scope():
            return peek_pending_context_assembly_event_id()

    if in_scope:
        with model_call_attribution_scope():
            binding = bind_pending_context_assembly_event_id(event)
            inside = await asyncio.create_task(helper())
            assert peek_pending_context_assembly_event_id() == event
            reset_pending_context_assembly_event_id(binding)
    else:
        binding = bind_pending_context_assembly_event_id(event)
        inside = await asyncio.create_task(helper())
        assert peek_pending_context_assembly_event_id() == event
        reset_pending_context_assembly_event_id(binding)
    assert inside == event


@pytest.mark.asyncio
async def test_a_child_with_another_execution_identity_sees_nothing_and_exits_cleanly() -> None:
    parent_event = str(mint_event_id())
    parent_binding = bind_pending_context_assembly_event_id(parent_event)

    async def other_execution_child() -> list[str]:
        token = bind_active_execution_identity(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        )
        try:
            seen = [peek_pending_context_assembly_event_id()]
            with model_call_attribution_scope():
                seen.append(peek_pending_context_assembly_event_id())
            seen.append(peek_pending_context_assembly_event_id())
            return seen
        finally:
            reset_active_execution_identity(token)

    assert await asyncio.create_task(other_execution_child()) == ["", "", ""]
    assert await asyncio.to_thread(lambda: peek_pending_context_assembly_event_id()) == parent_event
    assert peek_pending_context_assembly_event_id() == parent_event
    reset_pending_context_assembly_event_id(parent_binding)


def test_a_binding_holds_no_strong_reference_to_its_task() -> None:
    import gc
    import weakref

    async def bind_in_task() -> tuple[Any, weakref.ReferenceType[Any]]:
        task = asyncio.current_task()
        assert task is not None
        return bind_pending_context_assembly_event_id(str(mint_event_id())), weakref.ref(task)

    loop = asyncio.new_event_loop()
    try:
        binding, task_ref = loop.run_until_complete(loop.create_task(bind_in_task()))
    finally:
        loop.close()
    gc.collect()
    assert task_ref() is None  # the frozen record did not keep the finished task alive


@pytest.mark.asyncio
async def test_inference_executor_model_call_keeps_the_execution_context_event() -> None:
    from types import SimpleNamespace

    from intergrax.runtime.execution.inference import InferenceExecutor
    from intergrax.runtime.execution.request import ExecutionRequest

    seen: list[str] = []

    class _Adapter:  # external edge: the model adapter
        def supports_structured_output(self) -> bool:
            return True

        def generate_structured(self, messages: Any, output_type: Any, *, run_id: Any) -> Any:
            seen.append(peek_pending_context_assembly_event_id())
            return SimpleNamespace(parsed={"ok": True})

    executor = InferenceExecutor(_Adapter(), pre_model_gate=lambda **_kw: None)  # type: ignore[arg-type]
    event = str(mint_event_id())
    binding = bind_pending_context_assembly_event_id(event)
    result = await executor.execute(ExecutionRequest(input=(), output_type=dict))
    assert result.output == {"ok": True}
    assert seen == [event]
    reset_pending_context_assembly_event_id(binding)
