# © Artur Czarnecki. All rights reserved.

"""AHS-W3-03 / W5-01 on the W2 path: model-backed assessor calls stay inside the aggregate limit."""

from __future__ import annotations

from pathlib import Path

from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import (
    OwnerAggregateAccountingAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    LabRubricAssessor,
    Rubric,
    RubricCriterion,
    RubricScores,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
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


def _assessed_lab(
    tmp_path: Path, assessor: LabRubricAssessor, **options: object
) -> tuple[_Lab, ExecutionAggregateAccounting]:
    owner = ExecutionAggregateAccounting(StaticPriceSource({TEST_MODEL: TEST_PRICE}))
    selection = AdasSelectionSettings(
        policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
        blinding_salt=b"lab-blinding-salt-0123456789",
        assessor=assessor,
        rubric=Rubric(
            rubric_id="r",
            revision="1",
            objective_id="obj-w2-lab",
            criteria=(RubricCriterion(criterion_id="c", description="answer"),),
        ),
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
