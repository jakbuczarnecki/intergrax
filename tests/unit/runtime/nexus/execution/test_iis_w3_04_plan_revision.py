# © Artur Czarnecki. All rights reserved.

"""IIS-W3-04: versioned plan revision applied to a live execution graph."""

from __future__ import annotations

import pytest
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, PlanDelta
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.interrupts.handler import ExecutionInterruptHandler, admitted_plan_revision
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    REFUSAL_ACTIVE_NODE,
    REFUSAL_PERMISSION_WIDENING,
    REFUSAL_PLAN_INVALID,
    REFUSAL_STALE_REVISION,
    REFUSAL_UNSETTLED_EFFECT,
    PlanRevisionContext,
    apply_plan_revision,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    return registry


def _step(step_id: str, *depends_on: str, description: str = "") -> PlanStep:
    return PlanStep(
        step_id=step_id,
        agent_id="echo",
        capability="echo.basic",
        description=description,
        depends_on=list(depends_on),
    )


def _plan() -> NexusPlan:
    # a -> b -> c, and d on its own.
    return NexusPlan(
        plan_id="plan1",
        task_id="task1",
        classification="single_agent",
        steps=[_step("a"), _step("b", "a"), _step("c", "b"), _step("d")],
    )


def _result(node_id: str, **extra: object) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id="echo",
        run_id="run1",
        status=AgentExecutionStatus.COMPLETED,
        summary=node_id,
        evidence=[{"ref": node_id}],
        **extra,
    )


def _completed_graph() -> ExecutionGraph:
    return ExecutionGraph(
        graph_id="plan1",
        task_id="task1",
        nodes=[
            ExecutionNode(
                node_id=step.step_id,
                agent_id=step.agent_id,
                capability=step.capability,
                depends_on=list(step.depends_on),
                status=ExecutionNodeStatus.COMPLETED,
                execution_result=_result(step.step_id),
            )
            for step in _plan().steps
        ],
    )


def _delta(*, revision: int = 0, **changes: object) -> PlanDelta:
    return PlanDelta(description="new fact", parent_plan_id="plan1", parent_revision=revision, **changes)


def _change_b() -> PlanDelta:
    return _delta(replace_nodes=[_step("b", "a", description="revised").model_dump(mode="json")])


def _apply(graph: ExecutionGraph, delta: PlanDelta, plan: NexusPlan | None = None):
    context = PlanRevisionContext(plan=plan or _plan())
    return apply_plan_revision(graph, context, delta, registry=_registry(), requested_by="echo")


def test_revision_invalidates_downstream_and_preserves_the_rest() -> None:
    graph = _completed_graph()
    kept_a = graph.node_by_id("a").execution_result

    application, accepted = _apply(graph, _change_b())

    record = application.record
    assert record.applied
    assert (record.parent_revision, record.revision) == (0, 1)
    assert record.changed == ["b"]
    assert sorted(record.invalidated) == ["b", "c"]
    assert sorted(record.preserved) == ["a", "d"]
    assert accepted is not None
    assert accepted.plan.revision == graph.plan_revision == 1
    assert graph.node_by_id("a").execution_result is kept_a
    assert graph.node_by_id("c").status is ExecutionNodeStatus.PENDING
    history = {item.node_id: item for item in graph.superseded_results}
    assert history["c"].execution_result.evidence == [{"ref": "c"}]
    assert history["c"].plan_revision == 0


def test_dependency_change_is_recorded_and_removed_evidence_is_kept() -> None:
    graph = _completed_graph()

    application, _ = _apply(
        graph,
        _delta(remove_node_ids=["b"], replace_nodes=[_step("c", "a").model_dump(mode="json")]),
    )

    record = application.record
    assert record.removed == ["b"]
    assert record.dependency_changes == ["c: b -> a"]
    assert "b<-a" in record.topology_before
    assert "c<-a" in record.topology_after
    assert [node.node_id for node in graph.nodes] == ["a", "c", "d"]
    assert "b" in {item.node_id for item in graph.superseded_results}


def test_request_against_an_older_revision_is_stale() -> None:
    graph = _completed_graph()
    _, accepted = _apply(graph, _change_b())
    assert accepted is not None

    application, second = apply_plan_revision(graph, accepted, _change_b(), registry=_registry(), requested_by="echo")

    assert second is None
    assert application.record.refusals == [REFUSAL_STALE_REVISION]
    assert graph.plan_revision == 1


_WIDENED_B = _step("b", "a").model_copy(update={"delegation": DelegationSpec(child_agent_id="echo")})


@pytest.mark.parametrize(
    ("delta", "refusal"),
    [
        (_delta(replace_nodes=[_step("a", "c").model_dump(mode="json")]), REFUSAL_PLAN_INVALID),
        (
            _delta(add_nodes=[{"step_id": "e", "agent_id": "not_registered"}]),
            REFUSAL_PLAN_INVALID,
        ),
        (
            _delta(replace_nodes=[_WIDENED_B.model_dump(mode="json")]),
            REFUSAL_PERMISSION_WIDENING,
        ),
    ],
)
def test_refused_revision_changes_nothing(delta: PlanDelta, refusal: str) -> None:
    graph = _completed_graph()
    before = graph.model_dump(mode="json")

    application, accepted = _apply(graph, delta)

    assert accepted is None
    assert application.record.refusals == [refusal]
    assert graph.model_dump(mode="json") == before


def test_running_node_is_never_overwritten() -> None:
    graph = _completed_graph()
    graph.node_by_id("c").status = ExecutionNodeStatus.RUNNING

    application, _ = _apply(graph, _change_b())

    assert application.record.refusals == [REFUSAL_ACTIVE_NODE]
    assert graph.node_by_id("c").status is ExecutionNodeStatus.RUNNING


def test_unsettled_tool_effect_blocks_the_change() -> None:
    graph = _completed_graph()
    node = graph.node_by_id("c")
    node.status = ExecutionNodeStatus.FAILED
    node.execution_result = _result("c", used_tools=["send"])

    application, _ = _apply(graph, _change_b())

    assert application.record.refusals == [REFUSAL_UNSETTLED_EFFECT]


def _decision(delta: PlanDelta | None, **payload: object) -> AgentDecision:
    return AgentDecision(
        type=AgentDecisionType.MODIFY_PLAN,
        reason="new fact",
        suggested_plan_delta=delta,
        payload=dict(payload),
    )


def _governed_execution(handler: ExecutionInterruptHandler, decision: AgentDecision) -> AgentExecutionResult:
    resolution = handler.resolve_decision(
        decision,
        task_id="task1",
        run_id="run1",
        agent_id="echo",
        context={"nexus_replan_boundary": True},
    )
    return _result("a", agent_decision=decision).model_copy(
        update={"structured_data": {"governance": resolution.model_dump()}}
    )


def test_only_an_allowed_revision_request_is_admitted() -> None:
    allowed = ExecutionInterruptHandler(allow_dynamic_replan=True)
    disabled = ExecutionInterruptHandler(allow_dynamic_replan=False)

    assert admitted_plan_revision(_governed_execution(allowed, _decision(_change_b()))) is not None
    assert admitted_plan_revision(_governed_execution(disabled, _decision(_change_b()))) is None
    # A suggestion without a parent stays a suggestion.
    assert admitted_plan_revision(_governed_execution(allowed, _decision(PlanDelta(description="x")))) is None
    handoff = {"from_agent_id": "echo", "to_capability": "echo.basic", "reason": "handoff"}
    assert admitted_plan_revision(_governed_execution(allowed, _decision(_change_b(), handoff=handoff))) is None


async def _run(executor: GraphExecutor, graph: ExecutionGraph, task: Task):
    class _GraphDelegate:
        async def execute(self, _request: object) -> object:
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(
                    execution_id=require_active_execution_id(),
                    ledger=create_execution_budget_ledger(None),
                )
            try:
                return await executor.execute(graph, task)
            finally:
                if token is not None:
                    reset_active_execution_budget(token)

    return await ExecutionBoundary(
        _GraphDelegate(),
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)


def _task_with_plan(plan: NexusPlan) -> Task:
    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="revise",
        context=TaskContext(capability="echo.basic"),
    )
    task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = PlanRevisionContext(plan=plan).to_metadata()
    return task


@pytest.mark.asyncio
async def test_live_run_applies_the_revision_between_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    handler = ExecutionInterruptHandler(allow_dynamic_replan=True)
    plan = NexusPlan(
        plan_id="plan1",
        task_id="task1",
        classification="single_agent",
        steps=[_step("a"), _step("b", "a")],
    )
    delta = _delta(add_nodes=[_step("c", "b").model_dump(mode="json")])
    ran: list[str] = []

    async def _fake_execute_node(self, graph, task, node, prior_outputs, **kwargs):  # type: ignore[no-untyped-def]
        ran.append(node.node_id)
        if node.node_id == "a":
            execution = _governed_execution(handler, _decision(delta))
        else:
            execution = _result(node.node_id)
        node.status = ExecutionNodeStatus.COMPLETED
        node.execution_result = execution
        return execution, [], False, False, []

    monkeypatch.setattr(GraphExecutor, "_execute_node", _fake_execute_node)
    graph = ExecutionGraph(
        graph_id="plan1",
        task_id="task1",
        nodes=[
            ExecutionNode(node_id="a", agent_id="echo", capability="echo.basic"),
            ExecutionNode(node_id="b", agent_id="echo", capability="echo.basic", depends_on=["a"]),
        ],
    )
    task = _task_with_plan(plan)

    executions, _, graph, cancelled = await _run(GraphExecutor(_registry()), graph, task)

    assert not cancelled
    assert ran == ["a", "b", "c"]
    assert len(executions) == 3
    assert graph.plan_revision == 1
    accepted = PlanRevisionContext.from_metadata(task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY])
    assert accepted is not None
    assert [step.step_id for step in accepted.plan.steps] == ["a", "b", "c"]
