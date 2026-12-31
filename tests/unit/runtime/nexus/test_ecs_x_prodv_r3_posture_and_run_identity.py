# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R3: V2-5 (explicit executor posture), V2-6 (delegated child run id), V2-9 (resume posture).

V2-6 pins the decision that a delegated child shares the active Run of its parent: the Run is the unit that owns
the Execution Tree (UNIFIED_EXECUTION_ARCHITECTURE: child Executions live "under the same Run and Attempt"),
and siblings stay distinguishable by node identity, by the lineage metadata and by their own ExecutionId.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.agents.authoring import acp_run
from intergrax.context.bootstrap import materialize_context_plugin_registry
from intergrax.contracts.agent_run import AgentRunRequest, RequestIdentity
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import mint_run_id, validate_run_id
from intergrax.runtime.adaptive.canary_traffic import should_route_canary_traffic
from intergrax.runtime.execution.continuation.persistence import (
    ExecutionContinuationDurableBacking,
    execution_continuation_state_store_from_durable_export,
    export_durable_continuation_state,
)
from intergrax.runtime.execution.harness_task_execution_port import build_harness_root_task_execution_port
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus import agent_router as agent_router_module
from intergrax.runtime.nexus.agent_router import AgentRouter
from intergrax.runtime.nexus.agents.agent_engine import AgentEngine
from intergrax.runtime.nexus.context import uaep_assemble
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.execution import graph_executor as graph_executor_module
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.handoff import coordinator as handoff_module
from intergrax.runtime.nexus.handoff.coordinator import HandoffCoordinator
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.planning import task_planner as task_planner_module
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.nexus.retry import retry_engine as retry_engine_module
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy
from intergrax.runtime.nexus.uaep import UAEPExecutor
from intergrax.runtime.nexus.uaep import uaep_executor as uaep_executor_module
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.task_contract import (
    TaskExecutionOptions,
    TaskHumanInput,
    TaskLongRunningOptions,
)
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from intergrax.runtime.task_memory.delegation_memory import TaskMemoryMetadataKey
from testing_support.admitted_root_governance_identity import (
    lab_admitted_root_governance_identity_for_task,
)
from testing_support.builder import (
    FakeLLMAdapter,
    build_task_for_tests,
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)
from testing_support.nexus_hitl_test_agent import NexusBasicHitlTestAgent, prepare_nexus_hitl_resume_task
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent

pytestmark = pytest.mark.unit

CAPABILITY = "r3.cap"
CHILD_CAPABILITY = "r3.child.cap"


def _registry(*agents: UaepPipelineStubAgent) -> AgentRegistry:
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    return registry


def _context_manager() -> ContextManager:
    engine = DefaultNexusContextEngine(registry=materialize_context_plugin_registry(["intergrax.builtin"]))
    return ContextManager(context_engine=engine, llm_adapter=FakeLLMAdapter(fixed_text="r3"))


def _loop(registry: AgentRegistry, *, production_mode: bool, **extra: Any) -> NexusLoop:
    return NexusLoop(
        registry,
        production_mode=production_mode,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=_context_manager(),
        **extra,
    )


# ---------------------------------------------------------------- V2-5


def _production_executor(registry: AgentRegistry) -> GraphExecutor:
    context_manager = _context_manager()
    return GraphExecutor(
        registry,
        engine=AgentEngine(
            registry,
            production_mode=True,
            uaep_executor=UAEPExecutor(
                production_mode=True,
                context_engine=context_manager.context_engine,
                llm_adapter=context_manager.llm_adapter,
            ),
        ),
        router=AgentRouter(registry, production_mode=True),
        retry_engine=RetryEngine(registry, production_mode=True),
        handoff_coordinator=HandoffCoordinator(registry, production_mode=True),
        context_manager=context_manager,
    )


def test_graph_executor_reports_the_effective_posture_of_router_retry_and_handoff() -> None:
    registry = _registry(UaepPipelineStubAgent(agent_id="r3_a", capability=CAPABILITY))
    assert GraphExecutor(registry).production_mode is False
    executor = _production_executor(registry)
    assert executor.production_mode is True
    executor._retry_engine = RetryEngine(registry)  # a follower that disagrees with the production router
    assert executor.production_mode is False
    with pytest.raises(AttributeError):
        executor.production_mode = True  # type: ignore[misc]


def test_production_loop_refuses_an_explicit_executor_with_a_non_production_router() -> None:
    registry = _registry(UaepPipelineStubAgent(agent_id="r3_a", capability=CAPABILITY))
    with pytest.raises(
        ValueError,
        match=r"NexusLoop with production_mode=True refuses graph executor GraphExecutor "
        r"that has production_mode=False; build it with production_mode=True\.",
    ):
        _loop(registry, production_mode=True, graph_executor=GraphExecutor(registry))


def test_production_loop_refuses_an_executor_that_declares_no_posture() -> None:
    registry = _registry(UaepPipelineStubAgent(agent_id="r3_a", capability=CAPABILITY))
    with pytest.raises(ValueError, match="refuses graph executor MagicMock"):
        _loop(registry, production_mode=True, graph_executor=MagicMock(spec=[]))


def test_production_loop_accepts_a_production_executor() -> None:
    registry = _registry(UaepPipelineStubAgent(agent_id="r3_a", capability=CAPABILITY))
    executor = _production_executor(registry)
    assert _loop(registry, production_mode=True, graph_executor=executor).graph_executor is executor


def test_non_production_loop_keeps_accepting_any_executor() -> None:
    registry = _registry(UaepPipelineStubAgent(agent_id="r3_a", capability=CAPABILITY))
    for executor in (GraphExecutor(registry), _production_executor(registry), MagicMock()):
        assert _loop(registry, production_mode=False, graph_executor=executor).graph_executor is executor


# ---------------------------------------------------------------- V2-6


class _SiblingPlanner:
    """Production-posture planner: one parent step and two sibling delegated children."""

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
                    parent_run_id=str(canonical_run_id_for_tests("r3-siblings")),
                    parent_node_id="parent",
                ),
            )

        return NexusPlan(
            task_id=task.task_id,
            classification="single_agent_default",
            steps=[
                PlanStep(step_id="parent", agent_id="r3_parent", capability=CAPABILITY),
                child("child_a", "r3_child_a"),
                child("child_b", "r3_child_b"),
            ],
        )


async def _run_sibling_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[Any], list[Any]]:
    seen_requests: list[Any] = []
    assembly_requests: list[Any] = []

    async def record_only(request: Any, *, agent_id: str, **kwargs: Any) -> tuple[()]:
        # External edge: the context engine call is replaced; the request builder under test stays real.
        seen_requests.append(request)
        assembly_requests.append(uaep_assemble.build_uaep_assembly_request(request, agent_id=agent_id))
        return ()

    monkeypatch.setattr(uaep_assemble, "assemble_uaep_session_messages", record_only)
    registry = _registry(
        UaepPipelineStubAgent(agent_id="r3_parent", capability=CAPABILITY),
        UaepPipelineStubAgent(agent_id="r3_child_a", capability=CHILD_CAPABILITY),
        UaepPipelineStubAgent(agent_id="r3_child_b", capability=CHILD_CAPABILITY),
    )
    loop = _loop(
        registry,
        production_mode=True,
        planner=_SiblingPlanner(),
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "r3_siblings.db"),
    )
    seed = "r3-siblings"
    task = build_task_for_tests(seed=seed, tenant_id="t1", user_id="u1", message="r3").model_copy(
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
    return run_id, seen_requests, assembly_requests


@pytest.mark.asyncio
async def test_sibling_children_share_the_canonical_run_and_stay_distinguishable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id, requests, assembly = await _run_sibling_graph(tmp_path, monkeypatch)
    children = [r for r in requests if r.metadata.get("graph_node_id") in {"child_a", "child_b"}]
    assert sorted(r.metadata["graph_node_id"] for r in children) == ["child_a", "child_b"]
    for request in children:
        # Contract: a child is an Execution under the parent's Run; the id is canonical, never "<task>:<node>".
        assert request.metadata["run_id"] == str(run_id)
        assert validate_run_id(request.metadata["run_id"]) == run_id
        # Lineage and node identity are carried by the dedicated keys, not by a derived run id.
        assert request.metadata[TaskMemoryMetadataKey.PARENT_NODE_ID] == "parent"
        assert request.metadata[TaskMemoryMetadataKey.PARENT_RUN_ID]
    a, b = sorted(children, key=lambda r: r.metadata["graph_node_id"])
    assert a.metadata["graph_node_id"] != b.metadata["graph_node_id"]
    # uaep_assemble: run_id and trace_id are the canonical run for every request; siblings share the
    # execution scope run:task by design (one task, one run) and are told apart upstream by node identity.
    assert len(assembly) == 3
    for built in assembly:
        assert built.run_id == built.trace_id == str(run_id)
        validate_run_id(built.run_id)


def test_acp_identity_minting_gives_siblings_one_run_and_distinct_executions() -> None:
    run_id = mint_run_id()

    def mint(node: str) -> Any:
        request = AgentRunRequest(
            input="m",
            identity=RequestIdentity(tenant_id="t1", user_id="u1"),
            metadata={"run_id": str(run_id), "graph_node_id": node},
        )
        return acp_run._resolve_acp_session_identity(request)

    (_, root_a), (_, root_b) = mint("child_a"), mint("child_b")
    assert root_a.run_id == root_b.run_id == run_id
    assert root_a.execution_id != root_b.execution_id
    assert root_a.attempt_id != root_b.attempt_id


def test_adaptive_routing_key_is_a_stateless_run_level_cohort_choice() -> None:
    run_id = str(mint_run_id())
    decisions = {
        should_route_canary_traffic(
            tenant_id="t1",
            routing_key=run_id,
            canary_tenant_allowlist=[],
            canary_traffic_percent=50.0,
        )
        for _ in ("child_a", "child_b")
    }
    # Pure function of (tenant, key): siblings of one run land in the same cohort, no state is shared or mixed.
    assert len(decisions) == 1


# ---------------------------------------------------------------- V2-9


class _HitlAgent(NexusBasicHitlTestAgent):
    def __init__(self) -> None:
        super().__init__(track_step_runs=True, extended_human_approval=True)


@pytest.mark.asyncio
async def test_resumed_production_run_uses_the_production_collaborators(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    NexusBasicHitlTestAgent.step_run_count = 0
    registry = AgentRegistry()
    registry.register(_HitlAgent())
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "r3_resume.db")
    loop = NexusLoop(
        registry,
        production_mode=True,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=_context_manager(),
        checkpoint_store=store,
        notification_adapter=LoggingNotificationAdapter(),
        execution_continuation_state_store=execution_continuation_state_store_from_durable_export(
            export_durable_continuation_state(ExecutionContinuationDurableBacking()),
        ),
    )
    executor = loop.graph_executor
    assert executor.production_mode is True
    runner = UnifiedTaskRunner(
        build_harness_root_task_execution_port(loop),
        admitted_governance_identity_for_task=lab_admitted_root_governance_identity_for_task,
    )
    run_id = mint_run_id()
    paused = await runner.run_task(
        Task(
            tenant_id="t1",
            user_id="u1",
            message="r3 resume",
            context=TaskContext(capability="hitl.basic"),
            options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True)),
        ),
        run_id=run_id,
    )
    assert paused.state == TaskState.WAITING_FOR_HUMAN
    token = paused.summary.resume_token
    checkpoint = store.get_latest(paused.task_id, "t1")
    assert checkpoint is not None and checkpoint.runtime is not None

    constructed: list[str] = []
    for module, name in (
        (retry_engine_module, "RetryEngine"),
        (agent_router_module, "AgentRouter"),
        (handoff_module, "HandoffCoordinator"),
        (graph_executor_module, "GraphExecutor"),
        (task_planner_module, "TaskPlanner"),
    ):
        original = vars(module)[name]

        def make(orig: type, label: str) -> type:
            class _Spy(orig):  # type: ignore[valid-type, misc]
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    constructed.append(label)
                    super().__init__(*args, **kwargs)

            return _Spy

        monkeypatch.setattr(module, name, make(original, name))

    kernel_calls: list[tuple[bool, bool]] = []
    real_session = uaep_executor_module.build_kernel_session

    def spy_session(**kwargs: Any) -> Any:
        session = real_session(**kwargs)
        kernel_calls.append((kwargs.get("production_mode") is True, session.production_mode is True))
        return session

    monkeypatch.setattr(uaep_executor_module, "build_kernel_session", spy_session)

    resume_task = Task(
        tenant_id="t1",
        user_id="u1",
        message="r3 resume",
        context=TaskContext(capability="hitl.basic"),
        task_id=paused.task_id,
        options=TaskExecutionOptions(
            long_running=TaskLongRunningOptions(enabled=True, resume_token=token),
            human=TaskHumanInput(response_text="approve", verdict=HumanResponseVerdict.APPROVE),
        ),
        metadata={"human_approved": True, "resume_token": token},
    )
    prepare_nexus_hitl_resume_task(resume_task, loaded=checkpoint, run_id=run_id, human_approved=True)
    completed = await runner.run_task(
        resume_task,
        run_id=run_id,
        attempt_id=checkpoint.runtime.attempt_id,
        resume_checkpoint=checkpoint,
    )

    assert completed.state == TaskState.COMPLETED
    # The resume path constructs no collaborator: it runs on the ones the production loop was built with.
    assert constructed == []
    assert loop.graph_executor is executor and executor.production_mode is True
    assert kernel_calls and all(pair == (True, True) for pair in kernel_calls)
