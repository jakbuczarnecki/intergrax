# © Artur Czarnecki. All rights reserved.

"""W3 selection, W5 trial history and economics as wired into the search controller."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import pytest
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasTrialObservation
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.resource_economics import AdasEconomicReport
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AdasEconomicsSettings,
    AdasSelectionSettings,
    _combined_outcome,
)
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    FinalResponseLabRootPort,
    _lab_search,
)
from tests.unit.runtime.adaptive.agent_design_search.test_w5_experiment_budget import _gated


class _History:
    def __init__(self, *prior: AdasTrialObservation, fail_read: bool = False, fail_record: bool = False) -> None:
        self.trials = list(prior)
        self._fail_read = fail_read
        self._fail_record = fail_record

    def history(self, scope: AdasExperimentScope) -> Sequence[AdasTrialObservation]:
        if self._fail_read:
            raise RuntimeError("history down")
        return tuple(self.trials)

    def record(self, scope: AdasExperimentScope, observation: AdasTrialObservation) -> None:
        if self._fail_record:
            raise RuntimeError("history down")
        self.trials.append(observation)


def _selection(criterion: SelectionCriterion) -> AdasSelectionSettings:
    policy = SelectionPolicy(priority=(CriterionPreference(criterion=criterion),))
    return AdasSelectionSettings(policy=policy, blinding_salt=b"lab-blinding-salt-0123456789")


def _economics(reports: list[AdasEconomicReport], **changes: object) -> AdasEconomicsSettings:
    values: dict[str, object] = {
        "model_ref": "lab-model",
        "sink": lambda _run_id, report: reports.append(report),
        "overhead_tokens": 0.0,
        "overhead_monetary": 0.0,
    }
    values.update(changes)
    return AdasEconomicsSettings(**values)


@pytest.mark.asyncio
async def test_w3_selection_never_selects_on_unmeasured_ranked_criterion() -> None:
    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    controller._selection = _selection(SelectionCriterion.COST)
    result = await controller.run(objective)
    assert result.status == "completed"
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.stop_reason.startswith("w3_selection:")


@pytest.mark.asyncio
async def test_w3_failure_is_an_evaluation_failure_and_seals_nothing() -> None:
    port = FinalResponseLabRootPort()
    controller, objective, _, _ = _lab_search(port)
    controller._selection = AdasSelectionSettings(
        policy=_selection(SelectionCriterion.QUALITY).policy,
        blinding_salt=b"",
    )
    history = _History()
    controller._trial_history = history
    result = await controller.run(objective)
    assert result.status == "failed"
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    assert len(history.trials) == 1 and history.trials[0].invalid


@pytest.mark.asyncio
async def test_evaluated_trial_is_recorded_with_measured_consumption() -> None:
    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    history = _History()
    controller._trial_history = history
    result = await controller.run(objective)
    (trial,) = history.trials
    assert trial.candidate_id == result.generated_candidate_ids[0]
    assert trial.selection_outcome is result.selection_outcome
    assert (trial.tokens_consumed, trial.monetary_consumed) == (10.0, 0.01)


@pytest.mark.asyncio
async def test_unrecordable_trial_is_not_a_success() -> None:
    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    controller._trial_history = _History(fail_record=True)
    result = await controller.run(objective)
    assert result.status == "failed"
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "history",
    [
        _History(
            AdasTrialObservation(
                candidate_id="cand-unsafe",
                gate_passed=True,
                safety_violation=True,
                tokens_consumed=1.0,
                monetary_consumed=0.0,
            )
        ),
        _History(AdasTrialObservation(candidate_id="cand-unmeasured", gate_passed=True)),
    ],
)
async def test_recorded_history_stops_the_next_candidate(history: _History) -> None:
    port = FinalResponseLabRootPort()
    controller, objective, policy, _ = _lab_search(port)
    _gated(controller, policy, port)
    controller._trial_history = history
    result = await controller.run(objective)
    assert result.stop_reason.startswith("early_stop_")
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert len(port.execution_ids) == 1


@pytest.mark.asyncio
async def test_unreadable_history_blocks_the_candidate() -> None:
    port = FinalResponseLabRootPort()
    controller, objective, policy, _ = _lab_search(port)
    _gated(controller, policy, port)
    controller._trial_history = _History(fail_read=True)
    result = await controller.run(objective)
    assert result.status == "failed"
    assert len(port.execution_ids) == 1


@pytest.mark.asyncio
async def test_repeated_unevaluated_candidates_stop_the_scope() -> None:
    port = FinalResponseLabRootPort()
    controller, objective, policy, _ = _lab_search(port)
    _gated(controller, policy, port)
    failed = AdasTrialObservation(
        candidate_id="cand-failed", gate_passed=True, unevaluated=True, tokens_consumed=1.0, monetary_consumed=0.0
    )
    controller._trial_history = _History(failed, failed)
    result = await controller.run(objective)
    assert result.stop_reason.startswith("early_stop_")
    assert len(port.execution_ids) == 1


@pytest.mark.asyncio
async def test_economics_counts_the_verified_success_and_both_arms() -> None:
    reports: list[AdasEconomicReport] = []
    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    controller._economics = _economics(reports)
    await controller.run(objective)
    (report,) = reports
    assert report.tasks_attempted == 1
    assert report.verified_successful_tasks == 1
    assert report.total_tokens == 20.0


@pytest.mark.asyncio
async def test_unknown_overhead_keeps_that_total_unknown() -> None:
    reports: list[AdasEconomicReport] = []
    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    controller._economics = _economics(reports, overhead_tokens=None)
    await controller.run(objective)
    assert reports[0].total_tokens is None
    assert reports[0].total_monetary == 0.02


@pytest.mark.asyncio
async def test_failed_search_reports_no_verified_success() -> None:
    reports: list[AdasEconomicReport] = []
    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    controller._trial_history = _History(fail_record=True)
    controller._economics = _economics(reports)
    result = await controller.run(objective)
    assert result.status == "failed"
    assert reports[0].verified_successful_tasks == 0


@pytest.mark.asyncio
async def test_failing_economics_sink_does_not_change_the_search_result() -> None:
    def _down(_run_id: str, _report: AdasEconomicReport) -> None:
        raise RuntimeError("sink down")

    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    controller._economics = _economics([], sink=_down)
    result = await controller.run(objective)
    assert result.status == "completed"
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE


_SELECT = SearchSelectionOutcome.SELECT_CANDIDATE
_RETAIN = SearchSelectionOutcome.RETAIN_BASELINE
_ABSTAIN = SearchSelectionOutcome.ABSTAIN


@pytest.mark.parametrize(
    ("w1", "w3", "expected"),
    [
        (w1, w3, _ABSTAIN if _ABSTAIN in (w1, w3) or (w1, w3) == (_SELECT, _RETAIN) else w1 if w1 is w3 else _RETAIN)
        for w1 in (_SELECT, _RETAIN, _ABSTAIN)
        for w3 in (_SELECT, _RETAIN, _ABSTAIN)
    ],
)
def test_w3_can_only_tighten_the_w1_outcome(
    w1: SearchSelectionOutcome, w3: SearchSelectionOutcome, expected: SearchSelectionOutcome
) -> None:
    assert _combined_outcome(w1, SimpleNamespace(search_outcome=w3)) is expected
