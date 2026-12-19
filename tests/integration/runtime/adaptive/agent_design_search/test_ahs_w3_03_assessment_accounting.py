# © Artur Czarnecki. All rights reserved.

"""AHS-W3-03: rubric assessment inside a real search: objective binding and accounted consumption."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.evaluation_contracts import (
    EvalSubject,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
)
from intergrax.llm_adapters.base.usage_log import LLMAdapterUsageLog
from intergrax.runtime.adaptive.agent_design_search import search_controller
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    LabRubricAssessor,
    Rubric,
    RubricCriterion,
    RubricScores,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AdasAccountingSettings,
    AdasSelectionSettings,
    AgentDesignSearchController,
)
from intergrax.runtime.adaptive.agent_design_search.search_policy import SearchAdmissionOutcome
from intergrax.runtime.execution.budget.aggregate_accounting import ConsumptionKind, ModelUsage
from tests.integration.runtime.adaptive.agent_design_search.test_ahs_xp_02_production_accounting import (
    _seam,  # noqa: F401 - autouse fixture of the shared seam
    _search,
    _UsageHost,
)
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import (
    LAB_CODE_SHA,
    LAB_DATASET,
    lab_registry,
    lab_revision,
)

pytestmark = pytest.mark.integration


def _submission() -> BlindedSubmission:
    return BlindedSubmission(tenant_id="tenant-a", label="option-x", items=())


class _ModelAssessor(LabRubricAssessor):
    """LAB assessor that reports one accounted usage per ``assess`` call, for the model it names."""

    def __init__(self, model: str) -> None:
        super().__init__()
        self._model = model
        self.calls = 0
        self._pending: tuple[ModelUsage, ...] = ()

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        self.calls += 1
        self._pending = (*self._pending, ModelUsage(self._model, 200, 50))
        return super().assess(rubric, submission)

    def drain_model_usages(self) -> tuple[ModelUsage, ...]:
        drained, self._pending = self._pending, ()
        return drained


class _LabSafety:
    """Passing safety rule: the lab has none, and an unmeasured safety criterion blocks assessment."""

    kind = EvaluatorKind.SAFETY
    evaluator_id = "lab.safety"

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome:
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED,
            score=1.0,
        )


def _assessable(controller: AgentDesignSearchController, objective_id: str, assessor: LabRubricAssessor) -> None:
    """Select with the given assessor on evidence that is complete enough to reach assessment."""
    registry = lab_registry()
    registry.register(_LabSafety())
    controller._evaluator = AgentCandidateEvaluator(
        dataset=LAB_DATASET,
        registry=registry,
        agent=lab_revision("adas_lab_baseline_agent"),
        model=lab_revision("adas_lab_model"),
        prompt=lab_revision("adas_lab_prompt"),
        code_sha=LAB_CODE_SHA,
    )
    controller._selection = _settings(objective_id, assessor)


def _settings(objective_id: str, assessor: LabRubricAssessor) -> AdasSelectionSettings:
    return AdasSelectionSettings(
        policy=SelectionPolicy(
            priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),),
        ),
        blinding_salt=b"lab-blinding-salt-0123456789",
        assessor=assessor,
        rubric=Rubric(
            rubric_id="r",
            revision="1",
            objective_id=objective_id,
            criteria=(RubricCriterion(criterion_id="c", description="answer"),),
        ),
    )


@pytest.mark.asyncio
async def test_rubric_bound_to_another_objective_fails_the_evaluation() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, _, _ = _search(host)
    assessor = _ModelAssessor("lab-model-aux")
    _assessable(controller, "another-objective", assessor)

    result = await controller.run(objective)

    assert result.status == "failed"
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == "evaluation failed"
    assert result.stop_reason == "EvalContractError"
    assert assessor.calls == 0  # refused before any assessment


@pytest.mark.asyncio
async def test_priced_assessment_consumption_is_in_the_aggregate() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    assessor = _ModelAssessor("lab-model-aux")
    _assessable(controller, objective.objective_id, assessor)

    result = await controller.run(objective)

    assert result.status == "completed"
    assert assessor.calls > 0
    assert owner.aggregate(scope).model_calls_by_kind[ConsumptionKind.ASSESSMENT_CALL] == 1
    (record,) = (r for r in owner.records(scope) if r.kind is ConsumptionKind.ASSESSMENT_CALL)
    assert len(record.usages) == assessor.calls
    assert owner.read_usage(scope).tokens == 3000 + 250 * assessor.calls
    assert owner.verify(scope).ok


@pytest.mark.asyncio
async def test_unpriced_assessment_cost_stays_unknown_never_zero() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    assessor = _ModelAssessor("model-without-price")
    _assessable(controller, objective.objective_id, assessor)

    await controller.run(objective)

    record = next(r for r in owner.records(scope) if r.kind is ConsumptionKind.ASSESSMENT_CALL)
    assert assessor.calls > 0
    assert record.tokens == 250 * assessor.calls
    assert record.monetary is None
    assert owner.read_usage(scope).monetary is None


@pytest.mark.asyncio
async def test_assessment_usage_is_accounted_when_selection_fails_afterwards(monkeypatch: pytest.MonkeyPatch) -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    assessor = _ModelAssessor("lab-model-aux")
    _assessable(controller, objective.objective_id, assessor)
    real = search_controller.select_among_candidates

    def assess_then_fail(**kwargs: object) -> object:
        real(**kwargs)  # type: ignore[arg-type]  # the assessor runs and consumes
        raise RuntimeError("selection failed after the assessment")

    monkeypatch.setattr(search_controller, "select_among_candidates", assess_then_fail)

    result = await controller.run(objective)

    assert result.status == "failed"
    assert assessor.calls > 0
    assert owner.aggregate(scope).model_calls_by_kind[ConsumptionKind.ASSESSMENT_CALL] == 1
    assert owner.read_usage(scope).tokens == 3000 + 250 * assessor.calls


@pytest.mark.asyncio
async def test_assessment_usage_charges_the_per_run_budget_when_the_accounting_cannot_record_it() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, _, _ = _search(host)
    controller._settings(objective)
    controller._accounting = SimpleNamespace(accounting=object())  # type: ignore[assignment]  # no record_model_call
    assessor = _ModelAssessor("lab-model-aux")
    assessor.assess(_settings(objective.objective_id, assessor).rubric, _submission())  # type: ignore[arg-type]

    error = controller._account_model_calls(objective, "r1", ConsumptionKind.ASSESSMENT_CALL, assessor)

    assert error is None
    policy = controller._policy
    assert policy.model_calls_charged
    evidence = policy.evidence()
    assert evidence.tokens_consumed == 250
    assert evidence.monetary_consumed is None  # unpriced here: unknown, never zero


class _NonRecordingAccounting:
    """Reserve and settle only: it cannot record model calls."""

    def reserve(self, scope: object, execution_id: str, *, tokens: float, monetary: float, now: object) -> None:
        return None

    def settle(self, scope: object, execution_id: str, *, tokens: float | None, monetary: float | None) -> None:
        return None


@pytest.mark.asyncio
async def test_non_recording_accounting_charges_the_run_and_admission_sees_it() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    assessor = _ModelAssessor("lab-model-aux")
    _assessable(controller, objective.objective_id, assessor)
    controller._accounting = AdasAccountingSettings(
        accounting=_NonRecordingAccounting(),  # type: ignore[arg-type]
        max_tokens_per_execution=5000,
        max_monetary_per_execution=10.0,
    )

    result = await controller.run(objective)

    assert result.status == "completed"
    assert assessor.calls > 0
    assert ConsumptionKind.ASSESSMENT_CALL not in owner.aggregate(scope).model_calls_by_kind  # owner never saw it
    # The charge reached the run record: both arms (3000) plus the assessment usage.
    assert result.resource_accounting.tokens_consumed == 3000 + 250 * assessor.calls
    assert result.resource_accounting.monetary_consumed is None  # unpriced here: unknown, never zero
    outcome, _ = controller._policy.admit_search_root(search_run_id="next", candidate_id="cand-next")
    assert outcome is SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING


@pytest.mark.asyncio
async def test_failed_assessment_accounting_on_the_failure_path_is_in_the_run_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, _, _ = _search(host)
    _assessable(controller, objective.objective_id, _ModelAssessor("lab-model-aux"))
    real = search_controller.select_among_candidates

    def assess_then_fail(**kwargs: object) -> object:
        real(**kwargs)  # type: ignore[arg-type]
        raise RuntimeError("selection failed after the assessment")

    def refuse(*args: object, **kwargs: object) -> object:
        raise OSError("store down")

    monkeypatch.setattr(search_controller, "select_among_candidates", assess_then_fail)
    monkeypatch.setattr(controller._owner_default, "record_model_call", refuse)

    result = await controller.run(objective)

    assert result.status == "failed"
    assert result.stop_reason == "RuntimeError; assessment accounting failed: OSError"
