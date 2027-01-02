# © Artur Czarnecki. All rights reserved.

"""AHS-W3-04: the shared selection service over N candidates, single changes and composites."""

from __future__ import annotations

from itertools import permutations

import pytest
from intergrax.contracts.evaluation_contracts import EvalContractError
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    ArmEvidence,
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.adaptive.agent_design_search.selection_report import ReportOutcome
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessPolicy
from intergrax.runtime.adaptive.agent_design_search.shared_selection import (
    SelectionCandidate,
    SelectionRunScope,
    SharedSelection,
    UnevaluatedCandidate,
    select_search_run,
)
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_selection_robustness import (
    SALT,
    TENANT,
    TUNING,
    VALIDATION,
    WEAK,
    _arm,
)

pytestmark = pytest.mark.unit

SCOPE = SelectionRunScope(tenant_id=TENANT, workspace_id="ws-a", search_run_id="run-1", objective_id="obj")
SELECT = SearchSelectionOutcome.SELECT_CANDIDATE
RETAIN = SearchSelectionOutcome.RETAIN_BASELINE
ABSTAIN = SearchSelectionOutcome.ABSTAIN
GATED = AdasSelectionSettings(
    policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
    blinding_salt=SALT,
    robustness=RobustnessPolicy(validation_dataset=VALIDATION),
)
BOTH_PATHS = pytest.mark.parametrize("settings", [None, GATED], ids=["comparison", "gated"])


def _baseline() -> ArmEvidence:
    return _arm("base", tuning=WEAK, validation=WEAK, repeats=(WEAK,))


def _candidate(
    arm: ArmEvidence,
    outcome: SearchSelectionOutcome = SELECT,
    delta: float | None = 0.4,
    composite: bool = False,
) -> SelectionCandidate:
    return SelectionCandidate(arm=arm, comparison_outcome=outcome, utility_delta=delta, composite=composite)


def _select(
    candidates: tuple[SelectionCandidate, ...],
    settings: AdasSelectionSettings | None,
    unevaluated: tuple[UnevaluatedCandidate, ...] = (),
) -> SharedSelection:
    return select_search_run(
        scope=SCOPE,
        dataset=TUNING,
        baseline=_baseline(),
        candidates=candidates,
        unevaluated=unevaluated,
        settings=settings,
    )


def _entry(result: SharedSelection, arm_id: str):  # noqa: ANN202
    return next(entry for entry in result.report.entries if entry.arm_id == arm_id)


@BOTH_PATHS
def test_a_tie_keeps_the_baseline(settings: AdasSelectionSettings | None) -> None:
    tied = _candidate(_arm("tied", tuning=WEAK, validation=WEAK, repeats=(WEAK,)), RETAIN, 0.0)

    result = _select((tied,), settings)

    assert (result.outcome, result.selected_arm_id) == (RETAIN, None)
    assert _entry(result, "base").outcome is ReportOutcome.BASELINE_RETAINED


@BOTH_PATHS
def test_a_mandatory_failure_is_never_selected(settings: AdasSelectionSettings | None) -> None:
    failing = _candidate(_arm("unsafe", tuning={"adversarial": "leak"}), delta=0.9)

    result = _select((failing,), settings)

    assert result.selected_arm_id is None
    assert _entry(result, "unsafe").outcome is ReportOutcome.MANDATORY_FAILURE
    assert {item.scenario_class for item in _entry(result, "unsafe").scenario_results} == {"negative", "adversarial"}


@BOTH_PATHS
def test_a_single_change_wins_over_a_composite_at_equal_gain(settings: AdasSelectionSettings | None) -> None:
    single = _candidate(_arm("z-single"))
    composite = _candidate(_arm("a-composite"), composite=True)

    for order in permutations((single, composite)):
        result = _select(order, settings)
        assert result.selected_arm_id == "z-single"
        assert _entry(result, "a-composite").reasons == ("single_change_preferred_at_equal_gain",)


@BOTH_PATHS
def test_candidate_order_does_not_change_the_decision(settings: AdasSelectionSettings | None) -> None:
    candidates = (
        _candidate(_arm("one")),
        _candidate(_arm("two")),
        _candidate(_arm("three", tuning={"negative": "wrong"}), RETAIN, -0.3),
    )

    results = [_select(order, settings) for order in permutations(candidates)]

    assert len({result.report.report_digest for result in results}) == 1


@BOTH_PATHS
def test_an_abstaining_comparison_abstains(settings: AdasSelectionSettings | None) -> None:
    unknown = _candidate(_arm("unknown"), ABSTAIN, None)

    result = _select((unknown,), settings)

    assert (result.outcome, result.selected_arm_id) == (ABSTAIN, None)
    assert _entry(result, "unknown").outcome is ReportOutcome.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize(
    "arm",
    [
        _arm("leaky", proposal_inputs=("memorise held out question number one",)),
        _arm("overfit", validation=WEAK),
        _arm("noisy", repeats=(WEAK,)),
    ],
    ids=["leakage", "overfitting", "noise"],
)
def test_a_rejected_improvement_records_its_reason(arm: ArmEvidence) -> None:
    result = _select((_candidate(arm),), GATED)

    entry = _entry(result, arm.arm_id)
    assert result.selected_arm_id is None
    assert entry.outcome is ReportOutcome.ROBUSTNESS_REJECTED
    assert entry.findings and entry.reasons


def test_the_gates_never_grant_what_the_comparison_did_not_select() -> None:
    result = _select((_candidate(_arm("better"), RETAIN, 0.01),), GATED)

    assert (result.outcome, result.selected_arm_id) == (RETAIN, None)


def test_every_candidate_is_reported_including_unevaluated_ones() -> None:
    result = _select((_candidate(_arm("one")),), None, unevaluated=(UnevaluatedCandidate("gated-out", ("duplicate",)),))

    assert [entry.arm_id for entry in result.report.entries] == ["base", "one", "gated-out"]
    assert _entry(result, "gated-out").outcome is ReportOutcome.NOT_EVALUATED


def test_nothing_evaluated_abstains() -> None:
    result = _select((), None)

    assert (result.outcome, result.report.decision_reason) == (ABSTAIN, "no_candidate_evaluated")


def test_foreign_tenant_evidence_is_refused() -> None:
    scope = SelectionRunScope(tenant_id="tenant-b", workspace_id="ws-a", search_run_id="run-1", objective_id="obj")

    with pytest.raises(EvalContractError):
        select_search_run(scope=scope, dataset=TUNING, baseline=_baseline(), candidates=(_candidate(_arm("one")),))
