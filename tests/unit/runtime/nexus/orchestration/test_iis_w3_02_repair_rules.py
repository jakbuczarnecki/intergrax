# © Artur Czarnecki. All rights reserved.

"""IIS-W3-02 N1: a repaired plan meets the same rule set and is refused when it breaks a rule."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.contracts.reasoning_failure import ReasoningFailureKind
from intergrax.runtime.nexus.orchestration.planning_runner import NexusPlanningRunner
from intergrax.runtime.nexus.planning.plan_loop_models import (
    PLAN_REPAIR_REQUEST_METADATA_KEY,
    PLAN_REPAIR_SUPPORTED_METADATA_KEY,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _goal() -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id="t",
        revision=1,
        parent=None,
        objective="List the open invoices",
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=GoalCriterionId("c-list"),
                statement="List open invoices",
                mandatory=True,
                verification_stage_kind=VerificationStageKind("deterministic.domain_oracle"),
                verification_ref="oracle:invoices@1",
                evidence_expectation="artifact digest",
            ),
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


def _step(**changes: object) -> PlanStep:
    return PlanStep.model_validate(
        {"step_id": "s1", "agent_id": "echo", "covers_criteria": ["c-list"], **changes},
    )


class _RepairingPlanner:
    """Returns one step list per call, repeating the last; every plan is repairable."""

    def __init__(self, *plans: list[PlanStep]) -> None:
        self._plans = list(plans)
        self.requests: list[object] = []

    def plan(self, task: Task, registry: AgentRegistryRead) -> NexusPlan:
        steps = self._plans[min(len(self.requests), len(self._plans) - 1)]
        self.requests.append(task.metadata.get(PLAN_REPAIR_REQUEST_METADATA_KEY))
        return NexusPlan(
            task_id=task.task_id,
            classification="",
            steps=steps,
            plan_metadata={PLAN_REPAIR_SUPPORTED_METADATA_KEY: "true"},
        )


@pytest.mark.parametrize(
    ("broken", "error"),
    [
        ([_step(depends_on=["missing"])], "unknown depends_on 'missing'"),
        ([_step(agent_id="ghost")], "ghost"),
        ([_step(covers_criteria=["c-other"])], "c-other"),
        # Two steps: a single undecomposed step carries the whole objective by rule.
        ([_step(covers_criteria=[]), _step(step_id="s2", covers_criteria=[])], "no step covers it"),
    ],
    ids=["dependency", "agent", "unknown-criterion", "uncovered-criterion"],
)
def test_repaired_plan_breaking_a_rule_is_never_admitted(broken: list[PlanStep], error: str) -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    # The first plan breaks a dependency rule; every later answer, fallback included, is ``broken``.
    planner = _RepairingPlanner([_step(depends_on=["first"])], broken)
    runner = NexusPlanningRunner(
        classifier=MagicMock(),
        planner=planner,
        registry=registry,
        hitl=MagicMock(),
        publish=AsyncMock(),
        finish_task=AsyncMock(),
        maybe_checkpoint=AsyncMock(),
    )
    task = Task(tenant_id="t", user_id="u", message="hi", context=TaskContext())

    admission = runner._plan_and_admit(task, None, goal=_goal())  # noqa: SLF001

    assert any(error in item for item in admission.errors), admission.errors
    assert admission.stop_kind is ReasoningFailureKind.PLANNER_VALIDATION_FAILED
    assert admission.plan.plan_metadata["accepted_step_count"] == "0"
    # First plan, the bounded repair and the fallback: no further loop.
    assert len(planner.requests) == 3
