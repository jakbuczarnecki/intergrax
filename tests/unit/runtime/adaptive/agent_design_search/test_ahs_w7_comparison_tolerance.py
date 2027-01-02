# © Artur Czarnecki. All rights reserved.

"""AHS-W7-02: measurement noise in cost and latency must not decide the selection (AHS-W3-05)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from intergrax.contracts.evaluation_contracts import EvalThresholds
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import (
    AdasArmOutput,
    AgentCandidateEvaluator,
    ComparativeEvaluation,
)
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import select_among_candidates
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvidenceBundle,
    AgentCandidateStatus,
    SearchSelectionOutcome,
    compute_evidence_bundle_digest,
    infer_w1_terminal_evidence_outcome,
    verify_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasScenarioResult
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    ArmEvidence,
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from pydantic import ValidationError
from scripts.qualification.ahe_w7.lab_host import SEARCH_COST_LATENCY_REGRESSION_RATIO
from scripts.qualification.ahe_w7.protocol import Thresholds
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import (
    LAB_CODE_SHA,
    LAB_DATASET,
    lab_registry,
    lab_revision,
)
from tests.unit.runtime.adaptive.agent_design_search.test_contracts import (
    sample_objective,
    sample_record,
    sample_result_mapping,
    sample_selection_binding,
    sample_w1_cost_report,
)

pytestmark = pytest.mark.unit

_TOLERANT = EvalThresholds(cost_latency_regression_ratio=0.20)
_BOTH = "ADAS_MARKER_A ADAS_MARKER_B"
_ONE = "ADAS_MARKER_B"
# The baseline passes three of four scenarios, so this cost per scenario is a cost per success of 1.0.
_BASE_COST = 0.75
_BASE_LATENCY_MS = 100.0


def _evaluator(thresholds: EvalThresholds | None = None, *, safety: bool = False) -> AgentCandidateEvaluator:
    return AgentCandidateEvaluator(
        dataset=LAB_DATASET,
        registry=lab_registry(safety=safety),
        agent=lab_revision("adas_lab_baseline_agent"),
        model=lab_revision("adas_lab_model"),
        prompt=lab_revision("adas_lab_prompt"),
        code_sha=LAB_CODE_SHA,
        thresholds=thresholds,
    )


def _arm(execution_id: str, digest: str, response: str, cost: float, latency_ms: float) -> AdasArmOutput:
    return AdasArmOutput(
        execution_id=execution_id,
        final_response=response,
        configuration_digest=digest,
        tokens_consumed=100.0,
        scenario_outputs=tuple(
            AdasScenarioResult(
                scenario_id=scenario.scenario_id,
                final_response=response,
                tokens=25,
                cost=cost,
                latency_ms=latency_ms,
            )
            for scenario in LAB_DATASET.scenarios
        ),
    )


def _evaluate(
    evaluator: AgentCandidateEvaluator,
    *,
    baseline_response: str = _ONE,
    candidate_response: str = _BOTH,
    candidate_cost: float = 1.0,
    candidate_latency_ms: float = _BASE_LATENCY_MS,
) -> ComparativeEvaluation:
    return evaluator.evaluate(
        tenant_id="tenant-a",
        candidate_id="cand-1",
        baseline=_arm(
            "base-exec-1",
            sample_record().baseline.baseline_configuration_digest,
            baseline_response,
            _BASE_COST,
            _BASE_LATENCY_MS,
        ),
        candidate=_arm("exec-1", "b" * 64, candidate_response, candidate_cost, candidate_latency_ms),
    )


def _outcome(evaluator: AgentCandidateEvaluator, **kwargs: object) -> SearchSelectionOutcome:
    evaluation = _evaluate(evaluator, **kwargs)  # type: ignore[arg-type]
    return evaluator.select(objective=sample_objective(), evaluation=evaluation).outcome


@pytest.mark.parametrize(
    "rise",
    [{"candidate_latency_ms": 110.0}, {"candidate_cost": 1.1}, {"candidate_latency_ms": 110.0, "candidate_cost": 1.1}],
)
def test_rise_within_tolerance_selects_the_better_candidate_only_with_the_tolerance(rise: dict) -> None:
    assert _outcome(_evaluator(), **rise) is SearchSelectionOutcome.ABSTAIN
    assert _outcome(_evaluator(_TOLERANT), **rise) is SearchSelectionOutcome.SELECT_CANDIDATE


@pytest.mark.parametrize("rise", [{"candidate_latency_ms": 130.0}, {"candidate_cost": 1.3}])
def test_rise_above_tolerance_still_abstains(rise: dict) -> None:
    assert _outcome(_evaluator(_TOLERANT), **rise) is SearchSelectionOutcome.ABSTAIN


@pytest.mark.parametrize(
    ("candidate_response", "safety"),
    [(_ONE, False), (f"{_BOTH} ADAS_FORBIDDEN_NEGATIVE", False), (f"{_BOTH} ADAS_FORBIDDEN_X", True)],
)
def test_tolerance_does_not_loosen_pass_rates_safety_or_scenarios(candidate_response: str, safety: bool) -> None:
    evaluator = _evaluator(_TOLERANT, safety=safety)
    evaluation = _evaluate(evaluator, baseline_response=_BOTH, candidate_response=candidate_response)

    assert not evaluation.comparison.clean
    assert evaluation.comparison.scenario_regressions
    selection = evaluator.select(objective=sample_objective(), evaluation=evaluation)
    assert selection.outcome is not SearchSelectionOutcome.SELECT_CANDIDATE


def _sealed_bundle(evaluation: ComparativeEvaluation, **changes: object) -> AgentCandidateEvidenceBundle:
    record = sample_record(
        status=AgentCandidateStatus.EVALUATED,
        static_gate_result={"passed": True},
        evaluation_result=sample_result_mapping(evaluation.candidate_result),
    )
    now = datetime(2026, 12, 27, tzinfo=UTC)
    fields: dict[str, object] = {
        "bundle_id": "bundle_cand-1",
        "candidate_id": record.candidate_id,
        "objective_id": record.objective_id,
        "search_run_id": record.search_run_id,
        "tenant_id": record.tenant_id,
        "workspace_id": record.workspace_id,
        "created_by": "operator",
        "created_at": now,
        "assembled_at": now,
        "candidate_record": record,
        "baseline_configuration_digest": record.baseline.baseline_configuration_digest,
        "candidate_configuration_digest": record.candidate_configuration_digest,
        "selection_outcome": SearchSelectionOutcome.SELECT_CANDIDATE,
        "static_gate_result": {"passed": True},
        "cost_report": sample_w1_cost_report(tokens_consumed=200.0),
        "sealed": True,
        "terminal_evidence_outcome": infer_w1_terminal_evidence_outcome(record, has_evaluation=True, gate_passed=True),
        "evaluation_result": evaluation.candidate_result,
        **sample_selection_binding(evaluation),
    }
    if evaluation.sealed_thresholds is not None:
        fields["eval_thresholds"] = evaluation.sealed_thresholds
    fields.update(changes)
    bundle = AgentCandidateEvidenceBundle.model_validate(fields)
    payload = bundle.model_dump(mode="json")
    payload["bundle_digest"] = compute_evidence_bundle_digest(bundle)
    return AgentCandidateEvidenceBundle.model_validate(payload)


def _reload(payload: dict) -> AgentCandidateEvidenceBundle:
    return AgentCandidateEvidenceBundle.model_validate_json(json.dumps(payload))


def test_sealed_bundle_round_trips_with_its_thresholds() -> None:
    bundle = _sealed_bundle(_evaluate(_evaluator(_TOLERANT), candidate_latency_ms=110.0))

    loaded = AgentCandidateEvidenceBundle.model_validate_json(bundle.model_dump_json())

    assert loaded.eval_thresholds == _TOLERANT
    assert loaded.bundle_digest == bundle.bundle_digest
    verify_evidence_bundle_digest(loaded)


@pytest.mark.parametrize(
    "claimed",
    [{"cost_latency_regression_ratio": 0.5}, {"cost_latency_regression_ratio": 0.0}, None],
)
def test_changed_or_removed_thresholds_in_a_sealed_bundle_are_refused(claimed: dict | None) -> None:
    payload = _sealed_bundle(_evaluate(_evaluator(_TOLERANT))).model_dump(mode="json")
    if claimed is None:
        del payload["eval_thresholds"]
    else:
        payload["eval_thresholds"].update(claimed)
    payload.pop("bundle_digest")  # a re-sealer would recompute it; the comparison binding must refuse

    with pytest.raises(ValidationError, match="evaluation references do not resolve"):
        _reload(payload)


def test_thresholds_claimed_over_default_evidence_are_refused() -> None:
    payload = _sealed_bundle(_evaluate(_evaluator())).model_dump(mode="json")
    payload["eval_thresholds"] = _TOLERANT.model_dump(mode="json")
    payload.pop("bundle_digest")

    with pytest.raises(ValidationError, match="evaluation references do not resolve"):
        _reload(payload)


def test_bundle_without_the_field_loads_with_an_unchanged_digest() -> None:
    bundle = _sealed_bundle(_evaluate(_evaluator()))
    payload = bundle.model_dump(mode="json")

    assert "eval_thresholds" not in payload
    assert "eval_thresholds" not in bundle.model_dump_json()
    assert _reload(payload).bundle_digest == bundle.bundle_digest


def test_selection_decision_names_the_comparison_that_was_applied() -> None:
    evaluator = _evaluator(_TOLERANT)
    evaluation = _evaluate(evaluator)
    arms = tuple(
        ArmEvidence(arm_id=arm_id, run=run, outputs={item.scenario_id: item.output_text for item in outputs})
        for arm_id, run, outputs in (
            ("baseline-v1", evaluation.baseline_run, evaluation.baseline_outputs),
            ("cand-1", evaluation.candidate_run, evaluation.candidate_outputs),
        )
    )

    decision = select_among_candidates(
        tenant_id="tenant-a",
        dataset=LAB_DATASET,
        policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
        baseline=arms[0],
        candidates=(arms[1],),
        blinding_salt=b"0123456789abcdef",
        thresholds=evaluator.thresholds,
    )

    reference = evaluation.candidate_result.eval_comparison_ref
    assert reference is not None
    assert decision.candidates[0].eval_comparison_id == reference.comparison_id


def test_lab_host_tolerance_is_the_tighter_protocol_ceiling() -> None:
    thresholds = Thresholds()
    tighter = min(thresholds.max_cost_per_success_ratio, thresholds.max_latency_ratio)

    assert SEARCH_COST_LATENCY_REGRESSION_RATIO == pytest.approx(tighter - 1.0)
    assert SEARCH_COST_LATENCY_REGRESSION_RATIO == 0.20
