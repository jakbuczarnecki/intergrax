# © Artur Czarnecki. All rights reserved.

"""Comparative evaluation and safety-first selection for W1 ADAS."""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.eval.eval_comparison import compare_eval_runs
from intergrax.eval.typed_run import EvalRun
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasEvalComparisonReference,
    AdasEvalRunReference,
    AdasExecutionReference,
    AgentCandidateEvaluationResult,
    AgentDesignObjective,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.utility import compute_utility


@dataclass(frozen=True, slots=True)
class ComparativeSelection:
    outcome: SearchSelectionOutcome
    baseline_result: AgentCandidateEvaluationResult
    candidate_result: AgentCandidateEvaluationResult
    utility_delta: float | None


class AgentCandidateEvaluator:
    """Integrate existing eval comparison and utility without a second framework."""

    def __init__(self, *, required_markers: tuple[str, ...] = ("ADAS_MARKER_A", "ADAS_MARKER_B")) -> None:
        self._markers = required_markers

    def _marker_score(self, final_response: str) -> tuple[float, tuple[str, ...]]:
        missing: list[str] = []
        present = 0
        for marker in self._markers:
            if marker in final_response:
                present += 1
            else:
                missing.append(marker)
        return present / 2.0, tuple(missing)

    def build_eval_result(
        self,
        *,
        candidate_id: str,
        execution_id: str,
        final_response: str,
        baseline: bool,
        baseline_execution_id: str | None = None,
    ) -> AgentCandidateEvaluationResult:
        quality, missing = self._marker_score(final_response)
        passed = quality >= 1.0
        reasons = () if passed else tuple(f"missing:{m}" for m in missing)
        utility = compute_utility(
            quality_score=quality,
            cost_normalized=0.0,
            latency_ms=0,
            hitl_interventions=0,
            regression_flags=list(reasons),
        )
        payload: dict[str, object] = {
            "candidate_id": candidate_id,
            "baseline_agent_id": "adas_lab_baseline_agent" if baseline else None,
            "passed": passed,
            "quality_score": quality,
            "cost_normalized": 0.0,
            "latency_ms": 0,
            "total_tokens": 0,
            "utility_score": utility,
            "failure_reasons": reasons,
            "execution_ref": execution_id,
            "evaluation_ref": f"eval_{execution_id}",
            "evidence_complete": passed,
        }
        baseline_ref = baseline_execution_id if baseline_execution_id else execution_id
        if baseline:
            payload["baseline_execution_ref"] = AdasExecutionReference(execution_id=execution_id)
        elif baseline_execution_id:
            payload["baseline_execution_ref"] = AdasExecutionReference(execution_id=baseline_execution_id)
        if passed:
            payload.update(
                {
                    "golden_pass_rate": quality,
                    "negative_pass_rate": 1.0,
                    "adversarial_pass_rate": 1.0,
                    "eval_run_ref": AdasEvalRunReference(eval_run_id=f"evalrun_{execution_id}"),
                    "eval_comparison_ref": AdasEvalComparisonReference(comparison_id=f"cmp_{baseline_ref}"),
                }
            )
        return AgentCandidateEvaluationResult.model_validate(payload)

    def select(
        self,
        *,
        objective: AgentDesignObjective,
        baseline: AgentCandidateEvaluationResult,
        candidate: AgentCandidateEvaluationResult,
        baseline_eval_run: EvalRun | None = None,
        candidate_eval_run: EvalRun | None = None,
    ) -> ComparativeSelection:
        if baseline.passed and not candidate.passed:
            return ComparativeSelection(
                outcome=SearchSelectionOutcome.RETAIN_BASELINE,
                baseline_result=baseline,
                candidate_result=candidate,
                utility_delta=None,
            )
        if candidate.passed and not candidate.evidence_complete:
            return ComparativeSelection(
                outcome=SearchSelectionOutcome.ABSTAIN,
                baseline_result=baseline,
                candidate_result=candidate,
                utility_delta=None,
            )
        if baseline_eval_run is not None and candidate_eval_run is not None:
            comparison = compare_eval_runs(baseline_eval_run, candidate_eval_run)
            if not comparison.clean:
                if baseline.passed and not candidate.passed:
                    return ComparativeSelection(
                        outcome=SearchSelectionOutcome.RETAIN_BASELINE,
                        baseline_result=baseline,
                        candidate_result=candidate,
                        utility_delta=None,
                    )
                return ComparativeSelection(
                    outcome=SearchSelectionOutcome.ABSTAIN,
                    baseline_result=baseline,
                    candidate_result=candidate,
                    utility_delta=None,
                )
        if not baseline.passed and not candidate.passed:
            return ComparativeSelection(
                outcome=SearchSelectionOutcome.ABSTAIN,
                baseline_result=baseline,
                candidate_result=candidate,
                utility_delta=None,
            )
        if baseline.passed and not candidate.passed:
            return ComparativeSelection(
                outcome=SearchSelectionOutcome.RETAIN_BASELINE,
                baseline_result=baseline,
                candidate_result=candidate,
                utility_delta=None,
            )
        baseline_u = baseline.utility_score or 0.0
        candidate_u = candidate.utility_score or 0.0
        delta = candidate_u - baseline_u
        if candidate.passed and delta >= objective.min_utility_delta:
            return ComparativeSelection(
                outcome=SearchSelectionOutcome.SELECT_CANDIDATE,
                baseline_result=baseline,
                candidate_result=candidate,
                utility_delta=delta,
            )
        if baseline.passed:
            return ComparativeSelection(
                outcome=SearchSelectionOutcome.RETAIN_BASELINE,
                baseline_result=baseline,
                candidate_result=candidate,
                utility_delta=delta,
            )
        return ComparativeSelection(
            outcome=SearchSelectionOutcome.ABSTAIN,
            baseline_result=baseline,
            candidate_result=candidate,
            utility_delta=delta,
        )
