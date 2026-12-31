# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P33: a delegated graph node's request carries the active run id in ``metadata["run_id"]``.

#1751 changed the value from ``f"{task_id}:{node_id}"`` (per node, not a canonical run id) to the active run id
(``str(active_run_id)``, shared by all nodes of a run). The nodes are told apart by ``graph_node_id`` and
``parent_node_id``, and each node gets its own request object. The test runs the real ``GraphExecutor`` through
``NexusLoop`` with two delegated nodes of one run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.context.bootstrap import materialize_context_plugin_registry
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import validate_run_id
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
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

_CAP = "p33.cap"
_CAP_A = "p33.child.a"
_CAP_B = "p33.child.b"


def _context_manager() -> ContextManager:
    engine = DefaultNexusContextEngine(registry=materialize_context_plugin_registry(["intergrax.builtin"]))
    return ContextManager(context_engine=engine, llm_adapter=FakeLLMAdapter(fixed_text="p33"))


class _TwoDelegatedChildren:
    production_mode = True

    def plan(self, task: Task, registry: object) -> NexusPlan:
        # the declared parent is checked against the running run (IIS-W4-02)
        parent_run = str(canonical_run_id_for_tests("p33-run-id"))

        def child(step_id: str, agent_id: str, cap: str, depends_on: str) -> PlanStep:
            return PlanStep(
                step_id=step_id,
                agent_id=agent_id,
                capability=cap,
                depends_on=list(dict.fromkeys(["parent", depends_on])),
                delegation=DelegationSpec(child_agent_id=agent_id, parent_run_id=parent_run, parent_node_id="parent"),
            )

        return NexusPlan(
            task_id=task.task_id,
            classification="single_agent_default",
            steps=[
                PlanStep(step_id="parent", agent_id="p33_parent", capability=_CAP),
                child("child_a", "p33_a", _CAP_A, "parent"),
                child("child_b", "p33_b", _CAP_B, "child_a"),
            ],
        )


@pytest.mark.asyncio
async def test_delegated_requests_carry_the_active_run_id_and_stay_separate(tmp_path: Path) -> None:
    registry = AgentRegistry()
    agents = {
        "p33_parent": UaepPipelineStubAgent(agent_id="p33_parent", capability=_CAP, track_request_metadata=True),
        "p33_a": UaepPipelineStubAgent(agent_id="p33_a", capability=_CAP_A, track_request_metadata=True),
        "p33_b": UaepPipelineStubAgent(agent_id="p33_b", capability=_CAP_B, track_request_metadata=True),
    }
    for agent in agents.values():
        registry.register(agent)
    loop = NexusLoop(
        registry,
        production_mode=True,
        context_manager=_context_manager(),
        planner=_TwoDelegatedChildren(),
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "p33.db"),
    )
    seed = "p33-run-id"
    run_id = canonical_run_id_for_tests(seed)
    task = build_task_for_tests(seed=seed, tenant_id="t1", user_id="u1", message="p33").model_copy(
        update={"context": TaskContext(capability=_CAP)},
    )
    with canonical_governed_execution_scope(seed, governance_tenant_id="t1", governance_principal_id="u1"):
        token = bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
        try:
            result = await loop.handle_task(task, run_id=run_id)
        finally:
            reset_active_execution_authority(token)
    assert result.state is TaskState.COMPLETED

    req_a = agents["p33_a"].last_request
    req_b = agents["p33_b"].last_request
    assert req_a is not None and req_b is not None
    assert req_a is not req_b and req_a.metadata is not req_b.metadata
    # the active run id, in canonical form (the old "<task_id>:<node_id>" is not a valid run id)
    assert req_a.metadata["run_id"] == str(run_id)
    assert req_b.metadata["run_id"] == str(run_id)
    assert validate_run_id(req_a.metadata["run_id"]) == run_id
    # the nodes of one run share the run id and are told apart by their own node metadata
    assert req_a.metadata["graph_node_id"] != req_b.metadata["graph_node_id"]
    assert req_a.metadata["run_id"] == req_b.metadata["run_id"]
