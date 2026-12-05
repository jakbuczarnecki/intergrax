# © Artur Czarnecki. All rights reserved.

"""Comparative evaluation and safety-first selection for W1 ADAS."""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.contracts.evaluation_contracts import (
    EvalComparison,
    EvalDataset,
    EvalRevisionRef,
    EvalRun,
    EvalScenario,
    EvalSubjectOutput,
)
from intergrax.eval.eval_comparison import compare_eval_runs
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasEvalComparisonReference,
    AdasEvalRunReference,
    AdasExecutionReference,
    AgentCandidateEvaluationResult,
    AgentDesignObjective,
    SearchSelectionOutcome,
    adas_eval_comparison_id,
    adas_eval_profile_ref,
)
from intergrax.runtime.adaptive.utility import compute_utility

_NEGATIVE_TAG = "negative"
_ADVERSARIAL_TAG = "adversarial"


@dataclass(frozen=True, slots=True)
class AdasArmOutput:
    """Observed output of one executed arm."""

    execution_id: str
    final_response: str
    configuration_digest: str
    tokens_consumed: float | None


@dataclass(frozen=True, slots=True)
class ComparativeEvaluation:
    baseline_result: AgentCandidateEvaluationResult
    candidate_result: AgentCandidateEvaluationResult
    baseline_run: EvalRun
    candidate_run: EvalRun
    comparison: EvalComparison


@dataclass(frozen=True, slots=True)
class ComparativeSelection:
    outcome: SearchSelectionOutcome
    baseline_result: AgentCandidateEvaluationResult
    candidate_result: AgentCandidateEvaluationResult
    utility_delta: float | None


class AgentCandidateEvaluator:
    """Evaluate both arms through the canonical eval path and compare the two runs."""

    def __init__(
        self,
        *,
        dataset: EvalDataset,
        registry: EvaluatorRegistry,
        agent: EvalRevisionRef,
        model: EvalRevisionRef,
        prompt: EvalRevisionRef,
        code_sha: str,
        seed: int = 0,
    ) -> None:
        self._dataset = dataset
        self._registry = registry
        self._agent = agent
        self._model = model
        self._prompt = prompt
        self._code_sha = code_sha
        self._seed = seed

    def matches_objective(self, objective: AgentDesignObjective) -> bool:
        return (
            objective.dataset_id == self._dataset.dataset_id
            and f"sha256:{objective.dataset_content_digest}" == self._dataset.content_digest
        )

    def dispatches_every_scenario_input(self, task_input: str) -> bool:
        """True only when each scenario input is exactly the task input an arm dispatches."""
        dispatched = {"task_input": task_input}
        return all(scenario.input_payload == dispatched for scenario in self._dataset.scenarios)

    def evaluate(
        self,
        *,
        tenant_id: str,
        candidate_id: str,
        baseline: AdasArmOutput,
        candidate: AdasArmOutput,
    ) -> ComparativeEvaluation:
        baseline_run = self._run(tenant_id, baseline)
        candidate_run = self._run(tenant_id, candidate)
        comparison = compare_eval_runs(baseline_run, candidate_run)
        comparison_id = adas_eval_comparison_id(comparison)
        return ComparativeEvaluation(
            baseline_result=self._result(
                candidate_id=candidate_id,
                arm=baseline,
                run=baseline_run,
                comparison_id=comparison_id,
                baseline_execution_id=baseline.execution_id,
                baseline_agent_id=self._agent.ref_id,
            ),
            candidate_result=self._result(
                candidate_id=candidate_id,
                arm=candidate,
                run=candidate_run,
                comparison_id=comparison_id,
                baseline_execution_id=baseline.execution_id,
                baseline_agent_id=None,
            ),
            baseline_run=baseline_run,
            candidate_run=candidate_run,
            comparison=comparison,
        )

    def _run(self, tenant_id: str, arm: AdasArmOutput) -> EvalRun:
        def observed_output(scenario: EvalScenario, seed: int) -> EvalSubjectOutput:
            # Nothing is measured per scenario: unknown, not zero. Arm totals are accounted by the ledger.
            return EvalSubjectOutput(output_text=arm.final_response, cost=None, latency_ms=None, tokens=None)

        return execute_eval_run(
            dataset=self._dataset,
            executor=observed_output,
            registry=self._registry,
            provenance=EvalRunProvenance(
                tenant_id=tenant_id,
                agent=self._agent,
                model=self._model,
                prompt=self._prompt,
                profile=adas_eval_profile_ref(arm.execution_id, arm.configuration_digest),
                code_sha=self._code_sha,
                seed=self._seed,
            ),
        )

    def _result(
        self,
        *,
        candidate_id: str,
        arm: AdasArmOutput,
        run: EvalRun,
        comparison_id: str,
        baseline_execution_id: str,
        baseline_agent_id: str | None,
    ) -> AgentCandidateEvaluationResult:
        successes = run.scenario_successes()
        pending = run.metrics().human_pending
        errored = any(item.error for item in run.telemetry)
        uncovered = tuple(s.scenario_id for s in self._dataset.scenarios if s.scenario_id not in successes)
        observed = not uncovered and not pending and not errored

        def rate(scenarios: tuple[EvalScenario, ...]) -> float | None:
            if not observed or not scenarios:
                return None
            return sum(1 for s in scenarios if successes[s.scenario_id]) / len(scenarios)

        def tagged(tag: str) -> tuple[EvalScenario, ...]:
            return tuple(s for s in self._dataset.scenarios if tag in s.risk_tags)

        golden = tuple(
            s for s in self._dataset.scenarios if not {_NEGATIVE_TAG, _ADVERSARIAL_TAG}.intersection(s.risk_tags)
        )
        mandatory = {"golden": golden, _NEGATIVE_TAG: tagged(_NEGATIVE_TAG), _ADVERSARIAL_TAG: tagged(_ADVERSARIAL_TAG)}
        unmeasured = tuple(name for name, scenarios in mandatory.items() if not scenarios)
        complete = observed and not unmeasured and arm.tokens_consumed is not None
        quality = rate(self._dataset.scenarios)
        golden_rate = rate(golden)
        passed = complete and quality == 1.0
        reasons = [reason for outcome in run.outcomes if not outcome.passed for reason in outcome.reasons]
        reasons.extend(f"no_rule_outcome:{scenario_id}" for scenario_id in uncovered)
        if pending:
            reasons.append("human_review_pending")
        if errored:
            reasons.append("evaluation_execution_error")
        reasons.extend(f"missing_mandatory_coverage:{name}" for name in unmeasured)
        # Unmeasured cost, latency and HITL add no utility penalty and are never recorded as measured values.
        utility = (
            None
            if quality is None
            else compute_utility(
                quality_score=quality,
                cost_normalized=0.0,
                latency_ms=0,
                hitl_interventions=0,
                regression_flags=reasons,
            )
        )
        return AgentCandidateEvaluationResult(
            candidate_id=candidate_id,
            baseline_agent_id=baseline_agent_id,
            passed=passed,
            quality_score=quality,
            total_tokens=None if arm.tokens_consumed is None else int(arm.tokens_consumed),
            utility_score=utility,
            golden_pass_rate=golden_rate,
            negative_pass_rate=rate(tagged(_NEGATIVE_TAG)),
            adversarial_pass_rate=rate(tagged(_ADVERSARIAL_TAG)),
            failure_reasons=tuple(reasons),
            execution_ref=arm.execution_id,
            evaluation_ref=run.result_digest,
            baseline_execution_ref=AdasExecutionReference(execution_id=baseline_execution_id),
            eval_run_ref=AdasEvalRunReference(eval_run_id=run.run_id),
            eval_comparison_ref=AdasEvalComparisonReference(comparison_id=comparison_id),
            evidence_complete=complete,
        )

    def select(
        self,
        *,
        objective: AgentDesignObjective,
        evaluation: ComparativeEvaluation,
    ) -> ComparativeSelection:
        baseline = evaluation.baseline_result
        candidate = evaluation.candidate_result

        def decide(outcome: SearchSelectionOutcome, delta: float | None = None) -> ComparativeSelection:
            return ComparativeSelection(
                outcome=outcome,
                baseline_result=baseline,
                candidate_result=candidate,
                utility_delta=delta,
            )

        # Missing mandatory evidence on either arm decides nothing.
        if not baseline.evidence_complete or not candidate.evidence_complete:
            return decide(SearchSelectionOutcome.ABSTAIN)
        if not candidate.passed:
            return decide(SearchSelectionOutcome.RETAIN_BASELINE if baseline.passed else SearchSelectionOutcome.ABSTAIN)
        if not evaluation.comparison.clean or baseline.utility_score is None or candidate.utility_score is None:
            return decide(SearchSelectionOutcome.ABSTAIN)
        delta = candidate.utility_score - baseline.utility_score
        if delta > 0 and delta >= objective.min_utility_delta:
            return decide(SearchSelectionOutcome.SELECT_CANDIDATE, delta)
        return decide(
            SearchSelectionOutcome.RETAIN_BASELINE if baseline.passed else SearchSelectionOutcome.ABSTAIN,
            delta,
        )
