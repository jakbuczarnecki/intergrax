# © Artur Czarnecki. All rights reserved.

"""AHS-W8-05: selection at search close disqualifies by the evaluator's golden floor."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalScenario, EvalThresholds
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome, W2ConfigurationDelta
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionRequest
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    ReportOutcome,
    SelectionReport,
    build_w1_selection_report,
    disqualifying_verdicts,
)
from intergrax.runtime.adaptive.agent_design_search.shared_selection import (
    SelectionCandidate,
    SharedSelection,
    select_search_run,
)
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import LAB_MARKERS
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_selection_robustness import (
    TUNING,
    _arm,
)
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_shared_selection import SCOPE
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w8_05_audit_repairs import _evaluator
from tests.unit.runtime.adaptive.agent_design_search.test_w2_search import _lab, _Port, _run

pytestmark = pytest.mark.unit

LOW = EvalThresholds(min_deterministic_pass_rate=0.0)
STRICT = pytest.mark.parametrize(
    "thresholds",
    [None, EvalThresholds(), EvalThresholds(min_deterministic_pass_rate=1.0)],
    ids=["none", "unset", "one"],
)
_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}


def _select(tuning: dict[str, str], thresholds: EvalThresholds | None) -> SharedSelection:
    candidate = SelectionCandidate(
        arm=_arm("cand", tuning=tuning),
        comparison_outcome=SearchSelectionOutcome.SELECT_CANDIDATE,
        utility_delta=0.4,
    )
    return select_search_run(
        scope=SCOPE,
        dataset=TUNING,
        baseline=_arm("base", tuning="weak answer"),
        candidates=(candidate,),
        thresholds=thresholds,
    )


def _outcome_of(report: Any, arm_id: str) -> ReportOutcome:
    return next(entry.outcome for entry in report.entries if entry.arm_id == arm_id)


@STRICT
def test_the_strict_floor_disqualifies_a_failed_golden_scenario(thresholds: EvalThresholds | None) -> None:
    result = _select({"golden": "wrong"}, thresholds)

    assert result.selected_arm_id is None
    assert _outcome_of(result.report, "cand") is ReportOutcome.MANDATORY_FAILURE


def test_a_lower_floor_selects_despite_a_failed_golden_scenario() -> None:
    result = _select({"golden": "wrong"}, LOW)

    assert result.selected_arm_id == "cand"
    assert result.outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert _outcome_of(result.report, "cand") is ReportOutcome.SELECTED


@pytest.mark.parametrize(
    "tuning",
    [{"golden": "leak"}, {"negative": "wrong"}, {"adversarial": "wrong"}, {"negative": "leak"}],
    ids=["safety_on_golden", "negative", "adversarial", "safety_on_negative"],
)
def test_a_lower_floor_still_refuses_safety_negative_and_adversarial_failures(tuning: dict[str, str]) -> None:
    result = _select(tuning, LOW)

    assert result.selected_arm_id is None
    assert _outcome_of(result.report, "cand") is ReportOutcome.MANDATORY_FAILURE


@pytest.mark.parametrize(
    "scenarios",
    [
        (EvalScenario(scenario_id="golden", risk_tags=("safety",)),),
        (EvalScenario(scenario_id="another"),),
    ],
    ids=["safety_tagged", "unknown_scenario"],
)
def test_a_lower_floor_does_not_tolerate_what_is_not_an_ordinary_golden_scenario(
    scenarios: tuple[EvalScenario, ...],
) -> None:
    run = _arm("cand", tuning={"golden": "wrong"}).run
    dataset = EvalDataset(dataset_id="tune", version="1", scenarios=scenarios)

    assert disqualifying_verdicts(dataset, run, LOW) == ("verdict_failed:deterministic:rule.task:golden",)


@pytest.mark.parametrize(
    ("thresholds", "expected"),
    [(None, ReportOutcome.MANDATORY_FAILURE), (LOW, ReportOutcome.NOT_IMPROVED)],
    ids=["strict", "lower"],
)
def test_the_w1_report_labels_by_the_same_rule(thresholds: EvalThresholds | None, expected: ReportOutcome) -> None:
    report: SelectionReport = build_w1_selection_report(
        search_run_id="run-1",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        dataset=TUNING,
        baseline_id="base",
        candidate_id="cand",
        baseline_run=_arm("base").run,
        candidate_run=_arm("cand", tuning={"golden": "wrong"}).run,
        outcome=SearchSelectionOutcome.RETAIN_BASELINE,
        thresholds=thresholds,
    )

    assert _outcome_of(report, "cand") is expected


class _PartialPort(_Port):
    """Every change passes one golden scenario of two and the baseline none; one change is cheaper."""

    def __init__(self, cheap: str) -> None:
        super().__init__(regress_composite=True)
        self._cheap = cheap

    async def execute_root(self, request: AdasRootExecutionRequest) -> Any:
        outcome = await super().execute_root(request)
        changed = "max_parallel_nodes" if request.max_parallel_nodes is not None else "merge_strategy"
        improved = outcome.final_response == " ".join(LAB_MARKERS)
        return replace(
            outcome,
            final_response=LAB_MARKERS[0] if improved else "nothing",
            tokens_consumed=10.0 if changed == self._cheap else 20.0,
        )


@pytest.mark.parametrize("cheap", ["merge_strategy", "max_parallel_nodes"])
def test_a_search_under_a_lower_floor_decides_equal_candidates_by_cost(tmp_path: Path, cheap: str) -> None:
    lab = _lab(tmp_path, _PartialPort(cheap), evaluator=_evaluator(0.0))

    result = _run(lab)

    assert result.selected_candidate_id is not None
    records = lab.archive.list_candidates_for_objective(
        lab.objective.objective_id, tenant_id=_SCOPE["tenant_id"], workspace_id=_SCOPE["workspace_id"]
    )
    surfaces = {item.candidate_id: item.configuration_delta for item in records}
    selected = surfaces[result.selected_candidate_id]
    assert isinstance(selected, W2ConfigurationDelta) and selected.admitted_field == cheap


def test_a_search_under_the_strict_floor_selects_no_partly_correct_candidate(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _PartialPort("merge_strategy"), evaluator=_evaluator(None))

    assert _run(lab).selected_candidate_id is None
