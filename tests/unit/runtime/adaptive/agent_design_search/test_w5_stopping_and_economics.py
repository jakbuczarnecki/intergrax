# © Artur Czarnecki. All rights reserved.

"""AHE-W5-02..05: expected value, early stopping, recommendations and cost per verified success."""

from __future__ import annotations

from dataclasses import replace

import pytest
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import (
    AdasStopReason,
    AdasTrialObservation,
    AdasValueAssumptions,
    decide_continuation,
    expected_improvement,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasEvalComparisonReference,
    AdasEvalRunReference,
    AdasExecutionReference,
    AgentCandidateEvaluationResult,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_allocation import (
    AdasExperimentProposal,
    allocate_experiments,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasBudgetRefusal,
    AdasBudgetVerdict,
    AdasRemainingBudget,
)
from intergrax.runtime.adaptive.agent_design_search.resource_economics import (
    AdasTaskTrial,
    measure_cost_per_verified_success,
    recommend_model_and_tools,
)

ROOM = AdasBudgetVerdict(None, AdasRemainingBudget(executions=3, tokens=1_000.0, monetary=5.0, seconds=60.0))
ASSUMPTIONS = AdasValueAssumptions(
    prior_success_probability=0.5,
    prior_gain=0.2,
    prior_weight=2.0,
    min_expected_improvement=0.04,
    max_consecutive_invalid=2,
)


def _evaluation(execution_id: str, **changes: object) -> AgentCandidateEvaluationResult:
    values: dict[str, object] = {
        "candidate_id": "c1",
        "passed": True,
        "evidence_complete": True,
        "quality_score": 1.0,
        "utility_score": 1.0,
        "golden_pass_rate": 1.0,
        "negative_pass_rate": 1.0,
        "adversarial_pass_rate": 1.0,
        "total_tokens": 10,
        "execution_ref": execution_id,
        "evaluation_ref": "evaluation-1",
        "baseline_execution_ref": AdasExecutionReference(execution_id="baseline-exec"),
        "eval_run_ref": AdasEvalRunReference(eval_run_id="eval-run-1"),
        "eval_comparison_ref": AdasEvalComparisonReference(comparison_id="comparison-1"),
    }
    values.update(changes)
    return AgentCandidateEvaluationResult.model_validate(values)


def _observation(**changes: object) -> AdasTrialObservation:
    base = AdasTrialObservation(
        candidate_id="c1",
        gate_passed=True,
        selection_outcome=SearchSelectionOutcome.RETAIN_BASELINE,
        tokens_consumed=100.0,
        monetary_consumed=0.5,
    )
    return replace(base, **changes)


def _decide(history: list[AdasTrialObservation], budget: AdasBudgetVerdict = ROOM):
    return decide_continuation(budget=budget, history=history, assumptions=ASSUMPTIONS)


def test_justified_experiment_proceeds_inside_budget() -> None:
    decision = _decide([_observation()])
    assert decision.proceed
    assert decision.expected_improvement == pytest.approx(0.2 / 3)


def test_expected_value_falls_with_failures_and_stops() -> None:
    history = [_observation() for _ in range(4)]
    assert expected_improvement(history, ASSUMPTIONS) == pytest.approx(0.2 / 6)
    assert _decide(history).stop_reason is AdasStopReason.INSUFFICIENT_EXPECTED_IMPROVEMENT


@pytest.mark.parametrize(
    ("history", "reason"),
    [
        ([_observation(safety_violation=True)], AdasStopReason.SAFETY_FAILURE),
        (
            [_observation(selection_outcome=SearchSelectionOutcome.SELECT_CANDIDATE, utility_delta=0.3)],
            AdasStopReason.OBJECTIVE_REACHED,
        ),
        ([_observation(gate_passed=False), _observation(gate_passed=False)], AdasStopReason.INVALID_CANDIDATES),
        ([_observation(tokens_consumed=None)], AdasStopReason.ACCOUNTING_UNRELIABLE),
        ([_observation(tokens_consumed=2_000.0)], AdasStopReason.BUDGET_EXHAUSTED),
        ([_observation(monetary_consumed=6.0)], AdasStopReason.BUDGET_EXHAUSTED),
    ],
)
def test_each_stop_condition(history: list[AdasTrialObservation], reason: AdasStopReason) -> None:
    decision = _decide(history)
    assert decision.stop_reason is reason
    assert not decision.proceed


@pytest.mark.parametrize(
    ("refusal", "reason"),
    [
        (AdasBudgetRefusal.TOKENS_EXHAUSTED, AdasStopReason.BUDGET_EXHAUSTED),
        (AdasBudgetRefusal.DEADLINE_EXCEEDED, AdasStopReason.BUDGET_EXHAUSTED),
        (AdasBudgetRefusal.ACCOUNTING_UNKNOWN, AdasStopReason.ACCOUNTING_UNRELIABLE),
    ],
)
def test_budget_refusal_stops(refusal: AdasBudgetRefusal, reason: AdasStopReason) -> None:
    assert _decide([], AdasBudgetVerdict(refusal)).stop_reason is reason


def test_failed_adversarial_case_is_a_safety_failure_even_without_budget() -> None:
    unsafe = _observation(evaluation=_evaluation("e1", passed=False, adversarial_pass_rate=0.5))
    decision = _decide([unsafe], AdasBudgetVerdict(AdasBudgetRefusal.TOKENS_EXHAUSTED))
    assert decision.stop_reason is AdasStopReason.SAFETY_FAILURE


@pytest.mark.parametrize(
    "changes",
    [{"prior_success_probability": 1.5}, {"prior_weight": 0.0}, {"min_expected_improvement": 0.0}],
)
def test_assumptions_are_validated(changes: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        replace(ASSUMPTIONS, **changes)


def _trial(task: str, model: str, cost: float | None, *, passed: bool = True, tools=("search",)) -> AdasTaskTrial:
    execution_id = f"{model}-{task}-{'-'.join(tools)}"
    return AdasTaskTrial(
        task_id=task,
        execution_id=execution_id,
        model_ref=model,
        tool_ids=frozenset(tools),
        verification=_evaluation(execution_id, passed=passed),
        tokens_consumed=10.0,
        monetary_consumed=cost,
    )


def test_cost_per_verified_success_charges_failures_and_overhead() -> None:
    trials = [_trial("t1", "m", 1.0), _trial("t2", "m", 2.0, passed=False)]
    report = measure_cost_per_verified_success(trials, overhead_tokens=5.0, overhead_monetary=0.5)
    assert (report.tasks_attempted, report.verified_successful_tasks) == (2, 1)
    assert (report.total_tokens, report.total_monetary) == (25.0, 3.5)
    assert report.cost_per_verified_success == 3.5
    assert report.unavailable_reason is None


def test_cost_is_unavailable_when_unknown_or_unverified() -> None:
    unknown = measure_cost_per_verified_success([_trial("t1", "m", None)], overhead_tokens=0.0, overhead_monetary=0.0)
    foreign = replace(_trial("t1", "m", 1.0), verification=_evaluation("another-execution"))
    unverified = measure_cost_per_verified_success([foreign], overhead_tokens=0.0, overhead_monetary=0.0)
    assert (unknown.cost_per_verified_success, unknown.unavailable_reason) == (None, "cost_unknown")
    assert (unverified.cost_per_verified_success, unverified.unavailable_reason) == (None, "no_verified_success")


def test_duplicate_execution_is_rejected() -> None:
    with pytest.raises(ValueError):
        measure_cost_per_verified_success([_trial("t1", "m", 1.0)] * 2, overhead_tokens=0.0, overhead_monetary=0.0)


def _recommend(trials: list[AdasTaskTrial], **changes: object):
    values: dict[str, object] = {
        "admitted_models": frozenset({"cheap", "strong"}),
        "admitted_tools": frozenset({"search", "shell"}),
        "min_tasks": 2,
        "min_success_rate": 1.0,
    }
    values.update(changes)
    return recommend_model_and_tools(trials, **values)


def _pair(model: str, cost: float | None, **changes: object) -> list[AdasTaskTrial]:
    return [_trial("t1", model, cost, **changes), _trial("t2", model, cost, **changes)]


def test_recommends_cheapest_admitted_configuration_with_evidence() -> None:
    recommendation = _recommend(_pair("cheap", 0.1) + _pair("strong", 1.0) + _pair("unadmitted", 0.001))
    assert recommendation.model_ref == "cheap"
    assert recommendation.tool_ids == frozenset({"search"})
    assert recommendation.success_rate == 1.0
    assert len(recommendation.evidence_execution_ids) == 2
    assert recommendation.abstain_reason is None


def test_cheaper_configuration_below_success_floor_is_not_recommended() -> None:
    weak = [_trial("t1", "cheap", 0.1), _trial("t2", "cheap", 0.1, passed=False)]
    assert _recommend(weak + _pair("strong", 1.0)).model_ref == "strong"


@pytest.mark.parametrize(
    ("trials", "changes", "reason"),
    [
        (_pair("unadmitted", 0.1), {}, "insufficient_admitted_evidence"),
        (
            _pair("cheap", 0.1, tools=("shell",)),
            {"forbidden_tools": frozenset({"shell"})},
            "insufficient_admitted_evidence",
        ),
        (
            _pair("cheap", 0.1) + [_trial("t1", "strong", 1.0), _trial("t3", "strong", 1.0)],
            {},
            "configurations_not_comparable",
        ),
        (_pair("cheap", None) + _pair("strong", 1.0), {}, "cost_unknown"),
        (_pair("cheap", 0.1, passed=False), {}, "no_configuration_meets_success_floor"),
    ],
)
def test_recommendation_abstains(trials: list[AdasTaskTrial], changes: dict[str, object], reason: str) -> None:
    recommendation = _recommend(trials, **changes)
    assert recommendation.abstain_reason == reason
    assert recommendation.model_ref is None


def test_reached_objective_stops_exploration_but_not_the_composite_reevaluation() -> None:
    reached = [_observation(selection_outcome=SearchSelectionOutcome.SELECT_CANDIDATE, utility_delta=0.2)]
    proposal = (AdasExperimentProposal(candidate_id="composite", expected_tokens=100.0, expected_monetary=0.5),)

    explored = allocate_experiments(proposal, budget=ROOM, history=reached, assumptions=ASSUMPTIONS, max_trials=1)
    assert (explored.stop_reason, explored.dispatch) == (AdasStopReason.OBJECTIVE_REACHED, ())

    verified = allocate_experiments(
        proposal, budget=ROOM, history=reached, assumptions=ASSUMPTIONS, max_trials=1, stop_on_objective=False
    )
    assert (verified.stop_reason, verified.dispatch) == (None, ("composite",))

    # Every other stop still binds the re-evaluation.
    exhausted = AdasBudgetVerdict(AdasBudgetRefusal.TOKENS_EXHAUSTED)
    unsafe = [*reached, _observation(safety_violation=True)]
    invalid = [*reached, _observation(gate_passed=False), _observation(gate_passed=False)]
    for budget, history, reason in (
        (exhausted, reached, AdasStopReason.BUDGET_EXHAUSTED),
        (ROOM, unsafe, AdasStopReason.SAFETY_FAILURE),
        (ROOM, invalid, AdasStopReason.INVALID_CANDIDATES),
    ):
        refused = allocate_experiments(
            proposal, budget=budget, history=history, assumptions=ASSUMPTIONS, max_trials=1, stop_on_objective=False
        )
        assert (refused.stop_reason, refused.dispatch) == (reason, ())
