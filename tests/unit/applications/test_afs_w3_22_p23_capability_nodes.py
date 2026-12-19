"""AFS-W3-22-P23: per-capability node subset of an application graph topology."""

from __future__ import annotations

import pytest
from intergrax.contracts.application_graph_topology import (
    ApplicationGraphTopology,
    GraphEdge,
    GraphEdgeKind,
    GraphNode,
    effective_topology_for_capability,
)
from intergrax.runtime.execution.application_graph_spec_to_plan import (
    application_graph_spec_to_nexus_plan,
    should_seed_plan_from_graph_spec,
)
from intergrax.runtime.execution.host_orchestration_planner_classifier_wiring import GraphSpecSeedingPlanner
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.builder import canonical_task_id_for_tests

pytestmark = pytest.mark.unit


def _nodes() -> list[GraphNode]:
    return [GraphNode(agent_id="a"), GraphNode(agent_id="b"), GraphNode(agent_id="c")]


def _topology(**extra: object) -> ApplicationGraphTopology:
    return ApplicationGraphTopology(
        nodes=_nodes(),
        edges=[
            GraphEdge(source_agent_id="a", target_agent_id="b"),
            GraphEdge(source_agent_id="b", target_agent_id="c"),
        ],
        trigger_capabilities=["x.pipeline", "x.single"],
        **extra,
    )


def _task(capability: str) -> Task:
    return Task(
        task_id=str(canonical_task_id_for_tests("p23-cap")),
        tenant_id="ten",
        user_id="u",
        message="m",
        context=TaskContext(capability=capability),
    )


def test_without_entry_the_same_object_and_identical_plan() -> None:
    topology = _topology()
    assert effective_topology_for_capability(topology, "x.pipeline") is topology
    assert effective_topology_for_capability(topology, None) is topology
    plan = application_graph_spec_to_nexus_plan(topology, _task("x.pipeline"), classification="")
    assert [s.step_id for s in plan.steps] == ["node_a", "node_b", "node_c"]
    assert [s.depends_on for s in plan.steps] == [[], ["node_a"], ["node_b"]]


def test_entry_keeps_only_named_nodes_and_inner_edges() -> None:
    topology = _topology(capability_nodes={"x.single": ["c"]})
    effective = effective_topology_for_capability(topology, "x.single")
    assert [n.agent_id for n in effective.nodes] == ["c"] and effective.edges == []
    assert effective_topology_for_capability(topology, "x.pipeline") is topology
    plan = application_graph_spec_to_nexus_plan(effective, _task("x.single"), classification="")
    assert [s.step_id for s in plan.steps] == ["node_c"] and plan.steps[0].depends_on == []


@pytest.mark.parametrize(
    "entry",
    [{"x.other": ["a"]}, {"x.single": []}, {"x.single": ["a", "a"]}, {"x.single": ["zzz"]}],
)
def test_invalid_entries_are_rejected(entry: dict[str, list[str]]) -> None:
    with pytest.raises(ValueError):
        _topology(capability_nodes=entry)


def test_dropped_delegating_node_fails_closed() -> None:
    topology = ApplicationGraphTopology(
        nodes=_nodes(),
        edges=[GraphEdge(source_agent_id="a", target_agent_id="b", kind=GraphEdgeKind.DELEGATES_TO)],
        trigger_capabilities=["x.single"],
        capability_nodes={"x.single": ["b"]},
    )
    with pytest.raises(ValueError, match="delegating"):
        effective_topology_for_capability(topology, "x.single")


class _Source:
    def __init__(self, topology: ApplicationGraphTopology) -> None:
        self._topology = topology

    def current_graph_topology(self) -> ApplicationGraphTopology:
        return self._topology


class _Inner:
    production_mode = False

    def plan(self, task, registry):  # pragma: no cover - never reached
        raise AssertionError("inner planner must not run")


def test_planner_seeds_the_effective_topology_and_resume_check_uses_it() -> None:
    planner = GraphSpecSeedingPlanner(_Inner(), _Source(_topology(capability_nodes={"x.single": ["c"]})))
    single = planner.plan(_task("x.single"), registry=None)  # type: ignore[arg-type]
    assert [s.step_id for s in single.steps] == ["node_c"]
    full = planner.plan(_task("x.pipeline"), registry=None)  # type: ignore[arg-type]
    assert [s.step_id for s in full.steps] == ["node_a", "node_b", "node_c"]
    effective = effective_topology_for_capability(_topology(capability_nodes={"x.single": ["c"]}), "x.single")
    assert should_seed_plan_from_graph_spec(_task("x.single"), effective)
