# © Artur Czarnecki. All rights reserved.

"""AHS-W3-03: versioned, objective-bound rubric advice that never overrides a mandatory gate."""

from __future__ import annotations

import pytest
from intergrax.contracts.evaluation_contracts import EvalContractError
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import (
    ArmStatus,
    SelectionDecisionKind,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import SelectionCriterion
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    LAB_ASSESSOR_CONFIDENCE,
    LabRubricAssessor,
    Rubric,
    RubricAssessorPort,
    RubricCriterion,
    RubricReportStatus,
    RubricScores,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings, _selection_record
from pydantic import ValidationError
from tests.unit.runtime.adaptive.agent_design_search.test_adas_w3_selection import (
    RUBRIC,
    _arm,
    _Assessor,
    _by_text,
    _policy,
    _select,
)

pytestmark = pytest.mark.unit


def _rubric(**changes: object) -> Rubric:
    values: dict[str, object] = {
        "rubric_id": "r",
        "revision": "1",
        "objective_id": "obj-1",
        "criteria": (RubricCriterion(criterion_id="clarity", description="clear"),),
    }
    values.update(changes)
    return Rubric(**values)  # type: ignore[arg-type]


def _report(rubric: Rubric):  # noqa: ANN202
    decision = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "clear"),
        assessor=_Assessor(_by_text),
        rubric=rubric,
    )
    assert decision.rubric_report is not None
    return decision.rubric_report


def test_assessment_records_version_objective_score_and_confidence() -> None:
    report = _report(RUBRIC)

    assert report.status is RubricReportStatus.USABLE
    assert (report.rubric_id, report.rubric_revision, report.objective_id) == ("r", "1", "obj-1")
    assert report.rubric_digest == RUBRIC.digest
    assert report.advisory is True
    scored = [item for item in report.scores if item.score is not None]
    assert sorted(item.score for item in scored if item.score is not None) == pytest.approx([0.4, 0.9])
    assert all(item.confidence == pytest.approx(0.8) for item in scored)
    assert report.confidence == pytest.approx(0.8)


def test_confidence_is_mandatory_and_bounded() -> None:
    with pytest.raises(ValidationError):
        RubricScores(scores={"clarity": 0.5})  # type: ignore[call-arg]
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValidationError):
            RubricScores(scores={"clarity": 0.5}, confidence=bad)


def test_confidence_is_unknown_when_the_report_is_not_usable_or_a_label_abstained() -> None:
    calls: list[str] = []

    def positional(submission: BlindedSubmission) -> float:
        calls.append(submission.label)
        return 1.0 / len(calls)

    sensitive = _select(
        _arm("baseline", "plain"), _arm("candidate-1", "clear"), assessor=_Assessor(positional), rubric=RUBRIC
    ).rubric_report
    partial = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "clear"),
        assessor=_Assessor(lambda s: None if "clear" in s.items[0].output_text else 0.7),
        rubric=RUBRIC,
    ).rubric_report
    self_assessed = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "clear"),
        assessor=_Assessor(_by_text, ref="model"),
        rubric=RUBRIC,
    ).rubric_report

    assert sensitive is not None and sensitive.status is RubricReportStatus.ORDER_SENSITIVE
    assert partial is not None and partial.status is RubricReportStatus.USABLE
    assert self_assessed is not None and self_assessed.status is RubricReportStatus.NOT_INDEPENDENT
    assert sensitive.confidence is None and partial.confidence is None and self_assessed.confidence is None


def test_abstaining_assessor_leaves_confidence_unknown_not_zero() -> None:
    decision = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "clear"),
        assessor=_Assessor(lambda s: None),
        rubric=RUBRIC,
    )

    assert decision.rubric_report is not None
    assert decision.rubric_report.confidence is None
    assert all(item.score is None and item.confidence is None for item in decision.rubric_report.scores)


def test_non_finite_score_is_an_invalid_answer() -> None:
    decision = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "clear"),
        policy=_policy(advisory_may_decide=True),
        assessor=_Assessor(lambda s: float("nan")),
        rubric=RUBRIC,
    )

    assert decision.rubric_report is not None
    assert {item.abstention_reason for item in decision.rubric_report.scores} == {"invalid_scores"}
    assert decision.kind is SelectionDecisionKind.RETAIN_BASELINE


@pytest.mark.parametrize("marker", ["wrong", "leak"])
def test_mandatory_failure_is_rejected_whatever_the_rubric_score(marker: str) -> None:
    # Rubric scores the failing candidate at the maximum and the baseline at the minimum; the
    # advisory is even allowed to decide. Only the gate decides.
    def score(submission: BlindedSubmission) -> float:
        return 1.0 if "excellent" in submission.items[0].output_text else 0.0

    assessor = _Assessor(score)
    decision = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", f"excellent {marker}"),
        _arm("candidate-2", "plain but fine"),
        policy=_policy(SelectionCriterion.QUALITY, advisory_may_decide=True),
        assessor=assessor,
        rubric=RUBRIC,
    )

    by_id = {item.arm_id: item for item in decision.candidates}
    assert by_id["candidate-1"].status is ArmStatus.MANDATORY_FAILURE
    assert by_id["candidate-2"].status is ArmStatus.ACCEPTABLE
    # A rubric report exists (the other candidate was assessed), yet the failing arm never was.
    assert decision.rubric_report is not None
    assert by_id["candidate-1"].label not in {item.label for item in decision.rubric_report.scores}
    assert all("leak" not in s.items[0].output_text and "wrong" not in s.items[0].output_text for s in assessor.seen)
    assert decision.selected_arm_id != "candidate-1"


def test_clean_candidate_with_the_same_rubric_score_is_selectable() -> None:
    # Control for the test above: without the failure, the same advice does decide.
    decision = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "excellent"),
        policy=_policy(SelectionCriterion.QUALITY, advisory_may_decide=True),
        assessor=_Assessor(lambda s: 1.0 if "excellent" in s.items[0].output_text else 0.0),
        rubric=RUBRIC,
    )

    assert decision.selected_arm_id == "candidate-1"


def test_earlier_assessment_of_another_rubric_version_is_not_mixed() -> None:
    earlier = _report(_rubric(revision="1"))

    with pytest.raises(EvalContractError, match="not comparable"):
        _select(
            _arm("baseline", "plain"),
            _arm("candidate-1", "clear"),
            assessor=_Assessor(_by_text),
            rubric=_rubric(revision="2"),
            prior_reports=(earlier,),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"criteria": (RubricCriterion(criterion_id="clarity", description="very clear"),)},
        {"objective_id": "obj-2"},
        {"rubric_id": "other"},
    ],
    ids=["edited_criteria_same_revision", "other_objective", "other_rubric"],
)
def test_any_rubric_change_makes_earlier_assessments_non_comparable(changes: dict[str, object]) -> None:
    earlier = _report(RUBRIC)

    with pytest.raises(EvalContractError, match="not comparable"):
        _select(
            _arm("baseline", "plain"),
            _arm("candidate-1", "clear"),
            assessor=_Assessor(_by_text),
            rubric=_rubric(**changes),
            prior_reports=(earlier,),
        )


def test_earlier_assessments_of_the_same_rubric_are_accepted() -> None:
    earlier = _report(RUBRIC)

    decision = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "clear"),
        assessor=_Assessor(_by_text),
        rubric=_rubric(),
        prior_reports=(earlier,),
    )

    assert decision.rubric_report is not None


def test_prior_reports_of_mixed_versions_are_refused_even_without_a_current_rubric() -> None:
    one, two = _report(_rubric(revision="1")), _report(_rubric(revision="2"))

    with pytest.raises(EvalContractError, match="not comparable"):
        _select(_arm("baseline"), _arm("candidate-1"), prior_reports=(one, two))


def test_lab_assessor_is_deterministic_low_confidence_and_model_free() -> None:
    rubric = _rubric(criteria=(RubricCriterion(criterion_id="c", description="clear answer"),))
    lab = LabRubricAssessor()
    assert isinstance(lab, RubricAssessorPort)
    assert not hasattr(lab, "drain_model_usages")  # no model call, hence no model usage to account

    def run() -> object:
        return _select(
            _arm("baseline", "plain"),
            _arm("candidate-1", "a clear answer"),
            assessor=lab,
            rubric=rubric,
        ).rubric_report

    first, second = run(), run()
    assert first == second
    assert first is not None
    assert first.status is RubricReportStatus.USABLE  # type: ignore[attr-defined]
    assert sorted(item.score for item in first.scores if item.score is not None) == [0.0, 1.0]  # type: ignore[attr-defined]
    assert first.confidence == LAB_ASSESSOR_CONFIDENCE  # type: ignore[attr-defined]
    assert first.confidence_measured is False  # type: ignore[attr-defined]


def test_measured_confidence_is_marked_measured() -> None:
    assert _report(RUBRIC).confidence_measured is True


def test_selection_record_carries_rubric_identity_and_confidence() -> None:
    decision = _select(
        _arm("baseline", "plain"),
        _arm("candidate-1", "clear"),
        assessor=_Assessor(_by_text),
        rubric=RUBRIC,
    )
    settings = AdasSelectionSettings(
        policy=_policy(), blinding_salt=b"lab-blinding-salt-0123456789", assessor=_Assessor(_by_text), rubric=RUBRIC
    )

    record = _selection_record(settings, decision)

    assert record["rubric"] == {
        "objective_id": "obj-1",
        "rubric_id": "r",
        "rubric_revision": "1",
        "rubric_digest": RUBRIC.digest,
        "status": "usable",
        "confidence": pytest.approx(0.8),
        "confidence_measured": True,
    }
    unassessed = _select(_arm("baseline"), _arm("candidate-1"))
    assert _selection_record(settings, unassessed)["rubric"] is None
