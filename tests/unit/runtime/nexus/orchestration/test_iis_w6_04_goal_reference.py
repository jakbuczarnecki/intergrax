# © Artur Czarnecki. All rights reserved.

"""IIS-W6-04 N1: a plan revision keeps the accepted goal and refuses one naming another goal."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_decision import PlanDelta
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNodeStatus
from intergrax.runtime.nexus.execution.graph_builder import plan_to_execution_graph
from intergrax.runtime.nexus.planning.plan_revision import (
    REFUSAL_INVALID_CHANGE,
    REFUSAL_PLAN_INVALID,
    REFUSAL_STALE_GOAL,
    PlanRevisionContext,
    apply_plan_revision,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry import AgentRegistry

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit


def _goal() -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id="t1",
        revision=1,
        parent=None,
        objective="Reconcile the open invoices",
        success_criteria=tuple(
            GoalSuccessCriterion(
                criterion_id=GoalCriterionId(criterion_id),
                statement=criterion_id,
                mandatory=True,
                verification_stage_kind=VerificationStageKind("deterministic.domain_oracle"),
                verification_ref="oracle:invoices@1",
                evidence_expectation="artifact digest",
            )
            for criterion_id in ("c-list", "c-report")
        ),
        constraints=(),
        scope_refs=("scope:ledger",),
        input_refs=("input:export-1",),
        budget_ref="budget:grant-1",
        policy_refs=("policy:autonomy-1",),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=datetime(2026, 12, 26, tzinfo=UTC),
    )


def _step(step_id: str, criterion: str, *depends_on: str, description: str = "work") -> PlanStep:
    return PlanStep(
        step_id=step_id,
        agent_id="echo",
        capability="echo.basic",
        description=description,
        depends_on=list(depends_on),
        covers_criteria=[criterion],
    )


def _accepted() -> tuple[ExecutionGraph, PlanRevisionContext]:
    plan = NexusPlan(
        plan_id="plan1",
        task_id="task1",
        classification="multi",
        steps=[_step("a", "c-list"), _step("b", "c-report", "a")],
    )
    return plan_to_execution_graph(plan), PlanRevisionContext(plan=plan, goal=_goal())


def _revise(graph: ExecutionGraph, context: PlanRevisionContext, replacement: dict[str, object], **named: object):
    registry = AgentRegistry()
    registry.register(EchoAgent())
    delta = PlanDelta.model_validate(
        {
            "description": "new fact",
            "parent_plan_id": "plan1",
            "parent_revision": 0,
            "replace_nodes": [replacement],
            **named,
        }
    )
    return apply_plan_revision(graph, context, delta, registry=registry, requested_by="echo")


def _changed_b(**changes: object) -> dict[str, object]:
    return {**_step("b", "c-report", "a", description="revised").model_dump(mode="json"), **changes}


def test_applied_revision_keeps_the_accepted_goal() -> None:
    graph, context = _accepted()
    assert context.goal is not None

    application, revised = _revise(graph, context, _changed_b(), goal_revision=1)

    assert application.record.applied
    assert application.record.goal_revision == 1
    assert revised is not None
    assert revised.goal is context.goal
    assert revised.goal.revision_ref == context.goal.revision_ref
    assert revised.goal.objective == "Reconcile the open invoices"


@pytest.mark.parametrize(
    ("replacement", "named", "refusal"),
    [
        (_changed_b(), {"goal_revision": 2}, REFUSAL_STALE_GOAL),
        (_changed_b(objective="Pay every invoice"), {}, REFUSAL_INVALID_CHANGE),
        (_changed_b(covers_criteria=["c-pay"]), {}, REFUSAL_PLAN_INVALID),
    ],
    ids=["names-another-goal-revision", "carries-an-objective", "serves-another-criterion"],
)
def test_revision_for_another_goal_is_refused_and_changes_nothing(
    replacement: dict[str, object],
    named: dict[str, object],
    refusal: str,
) -> None:
    graph, context = _accepted()
    before = graph.model_dump(mode="json")

    application, revised = _revise(graph, context, replacement, **named)

    assert application.record.refusals == [refusal]
    assert not application.record.applied
    assert revised is None
    assert graph.model_dump(mode="json") == before
    assert [node.status for node in graph.nodes] == [ExecutionNodeStatus.PENDING] * 2
