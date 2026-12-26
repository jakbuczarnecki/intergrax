# © Artur Czarnecki. All rights reserved.

"""Decomposition fields, goal coverage and estimate checks of Nexus plans (IIS-W3-03)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.nexus.planning.nexus_llm_plan_builder import build_nexus_plan_from_llm
from intergrax.runtime.nexus.planning.plan_loop_models import PLAN_ACCEPTED_GOAL_METADATA_KEY
from intergrax.runtime.nexus.planning.plan_validator import validate_nexus_plan
from intergrax.runtime.nexus.planning.task_planner import (
    NexusPlan,
    PlanStep,
    PlanStepEstimate,
    TaskPlanner,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task
from testing_support.builder import FakeLLMAdapter

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_MODEL = {"proposed_steps": "[]", "used_fallback": "false"}


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    return registry


def _criterion(criterion_id: str, *, mandatory: bool = True) -> GoalSuccessCriterion:
    return GoalSuccessCriterion(
        criterion_id=GoalCriterionId(criterion_id),
        statement=f"The greenhouse report states {criterion_id}",
        mandatory=mandatory,
        verification_stage_kind=VerificationStageKind("rules"),
        verification_ref="rules:report",
        evidence_expectation="a section of the report",
    )


def _goal() -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id="t",
        revision=1,
        parent=None,
        objective="Draft a watering schedule for an invented greenhouse",
        success_criteria=(_criterion("schedule"), _criterion("risks"), _criterion("cost", mandatory=False)),
        constraints=("no tap water after noon",),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:run",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="u",
        accepted_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _plan(*steps: PlanStep, metadata: dict[str, str] | None = None) -> NexusPlan:
    return NexusPlan(task_id="t1", classification="", steps=list(steps), plan_metadata=metadata or {})


def _step(step_id: str, **fields: object) -> PlanStep:
    agent_id = _registry().list_agent_ids()[0]
    return PlanStep(step_id=step_id, agent_id=agent_id, **fields)


def _codes(errors: list[str]) -> list[str]:
    return [error.rsplit("[", 1)[1].rstrip("]") for error in errors]


def test_old_plan_shape_stays_valid_with_budget() -> None:
    plan = _plan(_step("a"), _step("b", depends_on=["a"]))
    assert validate_nexus_plan(plan, _registry(), remaining_budget=RunBudget(max_llm_calls=0)) == []


def test_covered_decomposition_is_valid() -> None:
    plan = _plan(
        _step("a", outputs=["soil"], covers_criteria=["risks"]),
        _step("b", depends_on=["a"]),
        _step("c", depends_on=["b"], inputs=["soil"], covers_criteria=["schedule"]),
        metadata=_MODEL,
    )
    assert validate_nexus_plan(plan, _registry(), goal=_goal()) == []


def test_input_needs_a_producer_among_dependencies() -> None:
    plan = _plan(_step("a", outputs=["soil"]), _step("b", inputs=["soil"]))
    assert _codes(validate_nexus_plan(plan, _registry())) == ["unproduced_input"]


def test_missing_and_invented_criteria_are_refused() -> None:
    plan = _plan(_step("a", covers_criteria=["schedule", "moonlight"]), metadata=_MODEL)
    assert _codes(validate_nexus_plan(plan, _registry(), goal=_goal())) == [
        "unknown_criterion",
        "uncovered_criterion",
    ]


def test_single_deterministic_step_carries_the_whole_goal() -> None:
    assert validate_nexus_plan(_plan(_step("a")), _registry(), goal=_goal()) == []
    model = _plan(_step("a"), metadata=_MODEL)
    assert _codes(validate_nexus_plan(model, _registry(), goal=_goal())) == ["uncovered_criterion"] * 2


def test_step_that_contributes_to_nothing_is_refused() -> None:
    plan = _plan(_step("a", covers_criteria=["schedule", "risks"]), _step("b"), metadata=_MODEL)
    assert _codes(validate_nexus_plan(plan, _registry(), goal=_goal())) == ["unjustified_step"]


@pytest.mark.parametrize("production_mode", [False, True])
def test_model_cannot_invent_a_capability(production_mode: bool) -> None:
    plan = _plan(_step("a", capability="weather.control"), metadata=_MODEL)
    errors = validate_nexus_plan(plan, _registry(), production_mode=production_mode)
    assert "unknown_capability" in errors[-1]
    deterministic = _plan(_step("a", capability="weather.control"))
    assert "unknown_capability" not in " ".join(
        validate_nexus_plan(deterministic, _registry(), production_mode=production_mode),
    )


def test_estimates_are_summed_and_wall_time_follows_the_longest_chain() -> None:
    estimate = PlanStepEstimate(llm_calls=2, wall_time_seconds=10)
    parallel = _plan(_step("a", estimate=estimate), _step("b", estimate=estimate))
    budget = RunBudget(max_llm_calls=3, max_wall_time_seconds=15)
    assert _codes(validate_nexus_plan(parallel, _registry(), remaining_budget=budget)) == [
        "estimate_over_budget",
    ]
    chain = _plan(_step("a", estimate=estimate), _step("b", depends_on=["a"], estimate=estimate))
    assert len(validate_nexus_plan(chain, _registry(), remaining_budget=budget)) == 2


def test_model_decomposition_is_carried_into_the_plan_with_the_goal() -> None:
    registry = _registry()
    capability = registry.get_contract(registry.list_agent_ids()[0]).capabilities[0]
    goal = _goal()
    reply = {
        "steps": [
            {"capability": capability, "outputs": ["soil"], "covers_criteria": ["risks"]},
            {
                "capability": capability,
                "depends_on": ["llm_step_1"],
                "inputs": ["soil"],
                "covers_criteria": ["schedule"],
                "expected_evidence": ["a table"],
                "estimate": {"llm_calls": 1},
            },
        ],
    }
    task = Task(
        tenant_id="t",
        user_id="u",
        message=goal.objective,
        metadata={PLAN_ACCEPTED_GOAL_METADATA_KEY: goal},
    )

    plan = build_nexus_plan_from_llm(
        task,
        registry,
        FakeLLMAdapter(fixed_text=json.dumps(reply)),
        fallback=TaskPlanner(),
    )

    assert plan.steps[1].inputs == ["soil"]
    assert plan.steps[1].estimate == PlanStepEstimate(llm_calls=1)
    assert "goal:schedule" in plan.validation_criteria
    assert validate_nexus_plan(plan, registry, goal=goal) == []
