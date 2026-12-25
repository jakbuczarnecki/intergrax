"""AFS-W3-22-P23: a paused task is re-seeded only when its plan came from this topology."""

from __future__ import annotations

import pytest
from intergrax.applications.contracts.graph_spec import ApplicationGraphSpec, GraphEdge, GraphEdgeKind, GraphNode
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.runtime.execution.application_graph_spec_to_plan import (
    application_graph_spec_to_nexus_plan,
    should_seed_plan_from_graph_spec,
)
from intergrax.runtime.long_running.execution_tree_checkpoint import (
    ExecutionCheckpointEntry,
    ExecutionCheckpointStatus,
    ExecutionTreeSnapshot,
)
from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint
from intergrax.runtime.task.task import Task, TaskContext

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _spec(*agents: str) -> ApplicationGraphSpec:
    names = agents or ("AgentA", "AgentB")
    return ApplicationGraphSpec(
        nodes=[GraphNode(agent_id=name) for name in names],
        edges=[
            GraphEdge(source_agent_id=a, target_agent_id=b, kind=GraphEdgeKind.DEPENDS_ON)
            for a, b in zip(names, names[1:], strict=False)
        ],
    )


def _checkpoint(snapshot: dict[str, object] | None) -> RuntimeCheckpoint:
    task_id, run_id, attempt_id = mint_task_id(), mint_run_id(), mint_attempt_id()
    return RuntimeCheckpoint(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_tree=ExecutionTreeSnapshot(
            task_id=task_id,
            run_id=run_id,
            attempt_id=attempt_id,
            entries=[
                ExecutionCheckpointEntry(
                    execution_id=mint_execution_id(),
                    parent_execution_id=None,
                    status=ExecutionCheckpointStatus.RUNNING,
                )
            ],
        ),
        plan_snapshot=snapshot,
    )


def _task(plan_id: str | None, checkpoint: RuntimeCheckpoint | None) -> Task:
    task = Task(tenant_id="t1", user_id="u1", message="m", context=TaskContext(capability="echo.pipeline"))
    task.runtime.orchestration.plan_id = plan_id
    task.runtime.orchestration.runtime_checkpoint = checkpoint
    return task


def _seeded_snapshot(spec: ApplicationGraphSpec) -> dict[str, object]:
    plan = application_graph_spec_to_nexus_plan(spec, _task(None, None), classification="")
    metadata = dict(plan.plan_metadata)
    metadata["planner_source"] = "graph_spec"
    return plan.model_copy(update={"plan_metadata": metadata}).model_dump(mode="json")


def test_paused_plan_seeded_from_this_topology_is_reseeded() -> None:
    spec = _spec()
    snapshot = _seeded_snapshot(spec)
    task = _task(str(snapshot["plan_id"]), _checkpoint(snapshot))
    assert should_seed_plan_from_graph_spec(task, spec) is True


def test_paused_prebuilt_plan_is_not_reseeded() -> None:
    spec = _spec()
    snapshot = _seeded_snapshot(spec)
    snapshot["plan_id"] = "prebuilt_plan_1"
    snapshot["plan_metadata"] = {}
    task = _task("prebuilt_plan_1", _checkpoint(snapshot))
    assert should_seed_plan_from_graph_spec(task, spec) is False


def test_prebuilt_plan_with_graph_like_step_ids_but_other_source_is_not_reseeded() -> None:
    spec = _spec()
    snapshot = _seeded_snapshot(spec)
    snapshot["plan_metadata"] = {"planner_source": "default"}
    task = _task(str(snapshot["plan_id"]), _checkpoint(snapshot))
    assert should_seed_plan_from_graph_spec(task, spec) is False


def test_paused_plan_of_another_topology_is_not_reseeded() -> None:
    snapshot = _seeded_snapshot(_spec("Other1", "Other2", "Other3"))
    task = _task(str(snapshot["plan_id"]), _checkpoint(snapshot))
    assert should_seed_plan_from_graph_spec(task, _spec()) is False


def test_snapshot_for_another_plan_id_is_not_reseeded() -> None:
    spec = _spec()
    task = _task("graph_plan_someone_else", _checkpoint(_seeded_snapshot(spec)))
    assert should_seed_plan_from_graph_spec(task, spec) is False


def test_checkpoint_without_plan_snapshot_is_not_reseeded() -> None:
    task = _task("graph_plan_x", _checkpoint(None))
    assert should_seed_plan_from_graph_spec(task, _spec()) is False


def test_plan_id_without_checkpoint_is_not_reseeded() -> None:
    assert should_seed_plan_from_graph_spec(_task("graph_plan_x", None), _spec()) is False


def test_no_plan_id_is_seeded_as_before() -> None:
    assert should_seed_plan_from_graph_spec(_task(None, None), _spec()) is True
