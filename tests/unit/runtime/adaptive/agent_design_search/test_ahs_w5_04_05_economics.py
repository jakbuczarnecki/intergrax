# © Artur Czarnecki. All rights reserved.

"""AHS-W5-04/05: admitted-only recommendation, cost tie-break and benefit interval."""

from __future__ import annotations

from pathlib import Path

from intergrax.runtime.adaptive.agent_design_search.economic_evaluation import (
    DEMONSTRATED_BENEFIT,
    DEMONSTRATED_LOSS,
    NO_DEMONSTRATED_BENEFIT,
    AdasEconomicEvaluation,
    evaluate_search_economics,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasExperimentScope,
    AdasReservationRecord,
)
from intergrax.runtime.adaptive.agent_design_search.resource_economics import (
    AdasConfigurationOption,
    AdasTaskTrial,
    rank_configurations,
    recommend_model_and_tools,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from tests.unit.runtime.adaptive.agent_design_search.test_w5_stopping_and_economics import _evaluation


def _trial(task: str, side: str, cost: float, *, passed: bool = True, model: str = "m") -> AdasTaskTrial:
    execution_id = f"{side}-{task}"
    return AdasTaskTrial(task, execution_id, model, frozenset(), _evaluation(execution_id, passed=passed), 10.0, cost)


def test_non_admitted_model_is_rejected_and_reported() -> None:
    recommendation = recommend_model_and_tools(
        [_trial("t1", "a", 1.0), _trial("t1", "b", 0.1, model="foreign")],
        admitted_models=frozenset({"m"}),
        admitted_tools=frozenset(),
        min_tasks=1,
        min_success_rate=1.0,
    )
    assert recommendation.model_ref == "m"
    assert [(item.model_ref, item.reason) for item in recommendation.rejected] == [("foreign", "model_not_admitted")]


def test_equal_quality_ranks_the_cheaper_first_and_refuses_other_surfaces() -> None:
    ranking = rank_configurations(
        [
            AdasConfigurationOption("dear", "merge_strategy", 1.0, 2.0),
            AdasConfigurationOption("cheap", "merge_strategy", 1.0, 1.0),
            AdasConfigurationOption("other", "model", 1.0, 0.1),
        ],
        admitted_surfaces=frozenset({"merge_strategy"}),
    )
    assert ranking.ranked == ("cheap", "dear")
    assert ranking.rejected_surface == ("other",)


def test_interval_including_zero_states_no_demonstrated_benefit(tmp_path: Path) -> None:
    result = evaluate_search_economics(
        baseline_trials=[_trial("t1", "base", 1.0), _trial("t2", "base", 1.0)],
        selected_trials=[_trial("t1", "sel", 0.5), _trial("t2", "sel", 1.5)],
        search_records=[AdasReservationRecord("run:baseline", 100.0, 1.0, True, 40.0, 0.5)],
    )
    assert result.saving_per_task is not None and result.saving_per_task.includes_zero
    assert result.conclusion == NO_DEMONSTRATED_BENEFIT
    assert (result.search_tokens, result.search_monetary) == (40.0, 0.5)

    scope = AdasExperimentScope("tenant-a", "ws-a", "scope-1")
    with SQLiteAdasTrialJournal(tmp_path / "journal.db") as journal:
        journal.record_economic_evaluation(scope, "run-1", result)
        assert journal.economic_evaluation(scope, "run-1") == result


def test_zero_successes_give_undefined_cost() -> None:
    result = evaluate_search_economics(
        baseline_trials=[_trial("t1", "base", 1.0, passed=False)],
        selected_trials=[_trial("t1", "sel", 1.0, passed=False)],
        search_records=None,
    )
    assert result.baseline.cost_per_verified_success is None
    assert result.selected.unavailable_reason == "no_verified_success"
    assert result.search_monetary is None


def _evaluate(base: list[tuple[float, bool]], sel: list[tuple[float, bool]]) -> AdasEconomicEvaluation:
    def side(name: str, rows: list[tuple[float, bool]]) -> list[AdasTaskTrial]:
        return [_trial(f"t{index}", name, cost, passed=passed) for index, (cost, passed) in enumerate(rows)]

    return evaluate_search_economics(
        baseline_trials=side("base", base), selected_trials=side("sel", sel), search_records=None
    )


def test_saving_with_an_unresolved_quality_loss_is_not_an_overall_benefit() -> None:
    result = _evaluate([(2.0, True)] * 3, [(1.0, True), (1.0, True), (1.0, False)])
    assert result.cost_conclusion == DEMONSTRATED_BENEFIT
    assert result.quality_gain is not None and result.quality_gain.estimate < 0
    assert result.quality_conclusion == NO_DEMONSTRATED_BENEFIT
    assert result.conclusion == NO_DEMONSTRATED_BENEFIT


def test_saving_with_quality_not_estimated_as_worse_is_an_overall_benefit() -> None:
    result = _evaluate([(2.0, True)] * 3, [(1.0, True)] * 3)
    assert result.quality_conclusion == NO_DEMONSTRATED_BENEFIT
    assert result.conclusion == DEMONSTRATED_BENEFIT


def test_saving_without_a_quality_interval_is_not_an_overall_benefit() -> None:
    result = evaluate_search_economics(
        baseline_trials=[], selected_trials=[_trial("t0", "sel", 1.0)], search_records=None
    )
    assert result.quality_gain is None
    assert result.conclusion == NO_DEMONSTRATED_BENEFIT


def test_quality_gain_shows_the_cost_increase_and_is_not_an_overall_benefit() -> None:
    result = _evaluate([(1.0, False)] * 10, [(2.0, True)] * 10)
    assert result.quality_conclusion == DEMONSTRATED_BENEFIT
    assert result.cost_conclusion == DEMONSTRATED_LOSS
    assert result.conclusion == NO_DEMONSTRATED_BENEFIT


def test_report_shows_how_many_tasks_were_paired() -> None:
    result = _evaluate([(2.0, True)] * 3, [(1.0, True)] * 2)
    assert (result.paired_tasks, result.baseline.tasks_attempted) == (2, 3)
