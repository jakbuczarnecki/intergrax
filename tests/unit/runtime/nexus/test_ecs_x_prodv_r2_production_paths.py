# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R2 (N2 finding 1): production-posture entry paths that run on this host.

Each test runs a ``production_mode=True`` path with the real code and a spy on ``build_kernel_session``
(the call site that carries the posture, EQOA-A4-015 rows 16 and 19). The spy records, at the moment the
kernel session is built, the posture it is asked for, the governance identity bound at that moment and the
posture of the session it returns. A path that runs here must show ``(True, identity, True)`` for every call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from intergrax.context.bootstrap import materialize_context_plugin_registry
from intergrax.contracts.agent_handoff import AgentHandoff
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    RunId,
    TaskId,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.fastapi_core.execution.models import ExecutionRequest as FastApiExecutionRequest
from intergrax.integrations.providers.relational_store.sqlite.paths import ENV_TASK_CHECKPOINTS_DB
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.execution.continuation.persistence import (
    ExecutionContinuationDurableBacking,
    execution_continuation_state_store_from_durable_export,
    export_durable_continuation_state,
)
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    peek_active_execution_governance_identity,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.nexus.retry.retry_engine import RetryPolicy
from intergrax.runtime.nexus.uaep import uaep_executor as uaep_executor_module
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.nexus_worker_execution import NexusWorkerRuntime
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_run_bridge import task_to_execution_payload
from intergrax.runtime.task.worker_payload import encode_execution_request
from testing_support.admitted_root_governance_identity import (
    lab_admitted_root_governance_identity_for_task,
)
from testing_support.builder import (
    FakeLLMAdapter,
    build_task_for_tests,
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)
from testing_support.reference_root_execution_authority_admission import (
    REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
)
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent

pytestmark = pytest.mark.unit

CAPABILITY = "r2.path.cap"
HANDOFF_CAPABILITY = "r2.path.handoff"
KernelCall = tuple[bool, ActiveExecutionGovernanceIdentity | None, bool]


@pytest.fixture
def kernel_calls(monkeypatch: pytest.MonkeyPatch) -> list[KernelCall]:
    calls: list[KernelCall] = []
    real = uaep_executor_module.build_kernel_session

    def spy(**kwargs: Any) -> Any:
        requested = kwargs.get("production_mode") is True
        bound = peek_active_execution_governance_identity()
        session = real(**kwargs)
        calls.append((requested, bound, session.production_mode is True))
        return session

    monkeypatch.setattr(uaep_executor_module, "build_kernel_session", spy)
    return calls


def _assert_production_with_identity(calls: list[KernelCall]) -> None:
    assert calls, "the path never built a kernel session"
    for requested, identity, built_production in calls:
        assert requested is True
        assert identity is not None
        assert built_production is True


def _context_manager() -> ContextManager:
    engine = DefaultNexusContextEngine(registry=materialize_context_plugin_registry(["intergrax.builtin"]))
    return ContextManager(context_engine=engine, llm_adapter=FakeLLMAdapter(fixed_text="r2"))


def _registry(*agents: UaepPipelineStubAgent) -> AgentRegistry:
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    return registry


def _loop(registry: AgentRegistry, tmp_path: Path) -> NexusLoop:
    return NexusLoop(
        registry,
        production_mode=True,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=_context_manager(),
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "r2_paths.db"),
    )


async def _handle(loop: NexusLoop, seed: str, capability: str) -> TaskResult:
    task = build_task_for_tests(seed=seed, tenant_id="t1", user_id="u1", message="r2 path").model_copy(
        update={"context": TaskContext(capability=capability)},
    )
    with canonical_governed_execution_scope(seed, governance_tenant_id="t1", governance_principal_id="u1"):
        token = bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
        try:
            return await loop.handle_task(task, run_id=canonical_run_id_for_tests(seed))
        finally:
            reset_active_execution_authority(token)


@pytest.mark.asyncio
async def test_execute_path_builds_a_production_kernel_session_with_identity(
    tmp_path: Path,
    kernel_calls: list[KernelCall],
) -> None:
    loop = _loop(_registry(UaepPipelineStubAgent(agent_id="r2_exec", capability=CAPABILITY)), tmp_path)
    result = await _handle(loop, "r2-exec", CAPABILITY)
    assert result.state is TaskState.COMPLETED
    _assert_production_with_identity(kernel_calls)


def test_worker_path_builds_a_production_kernel_session_with_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kernel_calls: list[KernelCall],
) -> None:
    monkeypatch.setenv(ENV_TASK_CHECKPOINTS_DB, str(tmp_path / "r2_worker_tasks.db"))
    runtime = NexusWorkerRuntime.from_registry(
        _registry(UaepPipelineStubAgent(agent_id="r2_worker", capability=CAPABILITY)),
        production_mode=True,
        context_manager=_context_manager(),
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
        root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        execution_continuation_state_store=execution_continuation_state_store_from_durable_export(
            export_durable_continuation_state(ExecutionContinuationDurableBacking()),
        ),
        host_tenant_id="t1",
    )
    identity = BackgroundExecutionIdentity(
        tenant_id="t1",
        task_id=TaskId(mint_task_id()),
        run_id=RunId(mint_run_id()),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    task = Task(tenant_id="t1", user_id="u1", message="r2 worker", context=TaskContext(capability=CAPABILITY))
    payload = encode_execution_request(
        FastApiExecutionRequest(
            run_id=str(identity.run_id),
            tenant_id="t1",
            user_id="u1",
            input_payload=task_to_execution_payload(task),
        ),
    )
    out = runtime.execute_payload(payload, tenant_id="t1", run_id=str(identity.run_id), execution_identity=identity)
    assert out
    _assert_production_with_identity(kernel_calls)


@pytest.mark.asyncio
async def test_handoff_path_builds_a_production_kernel_session_for_each_agent(
    tmp_path: Path,
    kernel_calls: list[KernelCall],
) -> None:
    handoff = AgentHandoff(from_agent_id="r2_src", to_capability=HANDOFF_CAPABILITY, reason="delegate downstream")
    registry = _registry(
        UaepPipelineStubAgent(
            agent_id="r2_src",
            capability=CAPABILITY,
            route_extra={"pending_handoff": handoff.model_dump(mode="json")},
        ),
        UaepPipelineStubAgent(agent_id="r2_dst", capability=HANDOFF_CAPABILITY),
    )
    loop = _loop(registry, tmp_path)
    result = await _handle(loop, "r2-handoff", CAPABILITY)
    assert result.state is TaskState.COMPLETED
    assert len(kernel_calls) >= 2
    _assert_production_with_identity(kernel_calls)


class _DelegatingPlanner:
    """A production-posture planner whose second step is a delegated child of the first."""

    production_mode = True

    def plan(self, task: Task, registry: object) -> NexusPlan:
        return NexusPlan(
            task_id=task.task_id,
            classification="single_agent_default",
            steps=[
                PlanStep(step_id="parent", agent_id="r2_parent", capability=CAPABILITY),
                PlanStep(
                    step_id="child",
                    agent_id="r2_child",
                    capability=HANDOFF_CAPABILITY,
                    depends_on=["parent"],
                    delegation=DelegationSpec(
                        child_agent_id="r2_child",
                        parent_run_id=str(canonical_run_id_for_tests("r2-child")),
                        parent_node_id="parent",
                    ),
                ),
            ],
        )


@pytest.mark.asyncio
async def test_child_path_builds_a_production_kernel_session_for_the_delegated_node(
    tmp_path: Path,
    kernel_calls: list[KernelCall],
) -> None:
    registry = _registry(
        UaepPipelineStubAgent(agent_id="r2_parent", capability=CAPABILITY),
        UaepPipelineStubAgent(agent_id="r2_child", capability=HANDOFF_CAPABILITY),
    )
    loop = NexusLoop(
        registry,
        production_mode=True,
        planner=_DelegatingPlanner(),
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=_context_manager(),
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "r2_child.db"),
    )
    result = await _handle(loop, "r2-child", CAPABILITY)
    assert result.state is TaskState.COMPLETED
    assert len(kernel_calls) == 2
    _assert_production_with_identity(kernel_calls)
