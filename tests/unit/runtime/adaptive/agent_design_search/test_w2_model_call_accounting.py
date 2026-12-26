# © Artur Czarnecki. All rights reserved.

"""AHS-W3-03 / W5-01 on the W2 path: model-backed assessor calls stay inside the aggregate limit."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import (
    OwnerAggregateAccountingAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.pairwise_comparison import (
    PairwiseAnswer,
    PairwiseOutcome,
    PairwisePreference,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    LabRubricAssessor,
    Rubric,
    RubricCriterion,
    RubricScores,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AdasPairwiseSettings,
    AdasSelectionSettings,
)
from intergrax.runtime.adaptive.agent_design_search.selection_report import SearchRunReport
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.execution.budget.aggregate_accounting import (
    ExecutionAggregateAccounting,
    ModelUsage,
    StaticPriceSource,
)

from .cost_bound import TEST_MODEL, TEST_PRICE
from .lab_eval import lab_evaluator
from .test_w2_search import _Lab, _lab, _Port, _run
from .w2_settings_fixture import lab_w2_settings


class _ModelAssessor(LabRubricAssessor):
    """LAB assessor that makes one priced model call per ``assess`` and declares its bound."""

    def __init__(self, model: str = TEST_MODEL, *, report: bool = True) -> None:
        super().__init__()
        self._model = model
        self._report = report
        self.calls = 0
        self._pending: tuple[ModelUsage, ...] = ()

    def max_call_usage(self) -> ModelUsage:
        return ModelUsage(self._model, 200, 50)

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        self.calls += 1
        if self._report:
            self._pending = (*self._pending, ModelUsage(self._model, 200, 50))
        return super().assess(rubric, submission)

    def drain_model_usages(self) -> tuple[ModelUsage, ...]:
        drained, self._pending = self._pending, ()
        return drained


_RUBRIC = Rubric(
    rubric_id="r",
    revision="1",
    objective_id="obj-w2-lab",
    criteria=(RubricCriterion(criterion_id="c", description="answer"),),
)


def _assessed_lab(
    tmp_path: Path, assessor: LabRubricAssessor, **options: object
) -> tuple[_Lab, ExecutionAggregateAccounting]:
    owner = ExecutionAggregateAccounting(StaticPriceSource({TEST_MODEL: TEST_PRICE}))
    pairwise = options.pop("pairwise", None)
    extra = {} if pairwise is None else {"pairwise": pairwise}
    selection = AdasSelectionSettings(
        policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
        blinding_salt=b"lab-blinding-salt-0123456789",
        assessor=assessor,
        rubric=_RUBRIC,
        **extra,
    )
    lab = _lab(
        tmp_path,
        _Port(),
        settings=lab_w2_settings(tmp_path, selection=selection),
        accounting=options.pop("accounting", None) or OwnerAggregateAccountingAdapter(owner),
        evaluator=lab_evaluator(safety=True),
        **options,
    )
    return lab, owner


def _assessment_records(lab: _Lab, owner: ExecutionAggregateAccounting) -> list[object]:
    scope = AdasExperimentScope.from_envelope(lab.objective.envelope)
    records = OwnerAggregateAccountingAdapter(owner).read_records(scope)
    return [item for item in records or () if not item.arm]


def test_every_assessor_call_appears_in_the_aggregate(tmp_path: Path) -> None:
    assessor = _ModelAssessor()
    lab, owner = _assessed_lab(tmp_path, assessor)

    _run(lab)

    assert assessor.calls > 0
    assert assessor.drain_model_usages() == ()
    records = _assessment_records(lab, owner)
    assert len(records) == assessor.calls
    assert all(item.actual_tokens == 250 for item in records)
    assert all(item.actual_monetary is not None and item.actual_monetary > 0 for item in records)


class _Judge(_ModelAssessor):
    """Prefers the output with more lab markers; one priced call per presented order."""

    def __init__(self, *, outage: bool = False) -> None:
        super().__init__()
        self.outage = outage
        self.pair_calls = 0

    def assess_pair(self, rubric: Rubric, first: BlindedSubmission, second: BlindedSubmission) -> PairwiseAnswer | None:
        self.pair_calls += 1
        if self.outage:
            raise RuntimeError("judge outage")

        def score(item: BlindedSubmission) -> int:
            return sum(len(entry.output_text) for entry in item.items)

        preference = PairwisePreference.TIE
        if score(first) != score(second):
            preference = PairwisePreference.FIRST if score(first) > score(second) else PairwisePreference.SECOND
        return PairwiseAnswer(preference=preference, usage=ModelUsage(TEST_MODEL, 200, 50))


def _pairwise_lab(tmp_path: Path, judge: _Judge | None) -> tuple[_Lab, ExecutionAggregateAccounting]:
    pairwise = None if judge is None else AdasPairwiseSettings(assessor=judge, rubric=_RUBRIC)
    return _assessed_lab(tmp_path, LabRubricAssessor(), pairwise=pairwise)


def _report(lab: _Lab, run_id: str) -> SearchRunReport:
    report = lab.controller._settings.report_store.get_run("tenant-a", "ws-a", run_id)
    assert report is not None
    return report


def test_pairwise_comparison_is_off_by_default(tmp_path: Path) -> None:
    lab, _ = _pairwise_lab(tmp_path, None)

    assert _report(lab, _run(lab).search_run_id).pairwise == ()


def test_pairwise_verdicts_are_advisory_recorded_and_accounted(tmp_path: Path) -> None:
    (tmp_path / "off").mkdir()
    plain, _ = _pairwise_lab(tmp_path / "off", None)
    without = _run(plain)
    judge = _Judge()
    lab, owner = _pairwise_lab(tmp_path, judge)

    result = _run(lab)

    assert result.selection_outcome is without.selection_outcome
    assert result.stop_reason == without.stop_reason
    entries = _report(lab, result.search_run_id).pairwise
    assert len(entries) == len(result.candidates)
    assert all(item.verdict.advisory and item.verdict.uncertainty is not None for item in entries)
    assert judge.pair_calls == 2 * len(entries)
    assert len(_assessment_records(lab, owner)) == judge.pair_calls


def test_model_free_comparator_outage_abstains_without_changing_the_selection(tmp_path: Path) -> None:
    class _DownComparator(LabRubricAssessor):
        def assess_pair(
            self, rubric: Rubric, first: BlindedSubmission, second: BlindedSubmission
        ) -> PairwiseAnswer | None:
            raise RuntimeError("judge outage")

    plain_path = tmp_path / "plain"
    plain_path.mkdir()
    without = _run(_pairwise_lab(plain_path, None)[0])
    lab, _ = _pairwise_lab(tmp_path, _DownComparator())

    result = _run(lab)

    assert result.status == without.status
    assert result.stop_reason == without.stop_reason
    assert result.selection_outcome is without.selection_outcome
    entries = _report(lab, result.search_run_id).pairwise
    assert entries and all(item.verdict.outcome is PairwiseOutcome.ABSTAINED for item in entries)


def test_model_judge_outage_with_unknown_usage_abstains_the_search(tmp_path: Path) -> None:
    judge = _Judge(outage=True)
    lab, owner = _pairwise_lab(tmp_path, judge)

    result = _run(lab)

    assert result.status == "failed"
    assert result.stop_reason == "accounting_incomplete"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.selected_candidate_id is None
    # Nothing is dispatched after usage became unknown, and the one call stays in the aggregate.
    assert judge.pair_calls == 1
    assert len(_assessment_records(lab, owner)) == 1
    entries = _report(lab, result.search_run_id).pairwise
    assert entries and all(item.verdict.outcome is PairwiseOutcome.ABSTAINED for item in entries)


class _Unbounded(_ModelAssessor):
    max_call_usage = None  # type: ignore[assignment]


@pytest.mark.parametrize("case", ["no_declared_bound", "accounting_without_model_calls"])
def test_a_call_that_cannot_be_accounted_is_never_dispatched(tmp_path: Path, case: str) -> None:
    judge = _Unbounded() if case == "no_declared_bound" else _ModelAssessor()
    options: dict[str, object] = {}
    if case == "accounting_without_model_calls":
        options["accounting"] = SQLiteAdasAggregateAccounting(tmp_path / "other.db")
    lab, _ = _assessed_lab(tmp_path, judge, **options)

    result = _run(lab)

    assert result.stop_reason == "model_call_refused"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert judge.calls == 0


def test_a_call_that_does_not_fit_the_aggregate_is_not_dispatched(tmp_path: Path) -> None:
    class _Huge(_ModelAssessor):
        def max_call_usage(self) -> ModelUsage:
            return ModelUsage(TEST_MODEL, 10**12, 10**12)

    judge = _Huge()
    lab, owner = _assessed_lab(tmp_path, judge)

    result = _run(lab)

    assert result.stop_reason == "budget_exhausted"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert judge.calls == 0
    assert _assessment_records(lab, owner) == []
