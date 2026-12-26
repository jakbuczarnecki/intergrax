# © Artur Czarnecki. All rights reserved.

"""AHS-W5-04/05: admitted-only recommendation, cost tie-break and benefit interval."""

from __future__ import annotations

from pathlib import Path

from intergrax.runtime.adaptive.agent_design_search.economic_evaluation import (
    NO_DEMONSTRATED_BENEFIT,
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
