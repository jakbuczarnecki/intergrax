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
    EvalThresholds,
)
from intergrax.eval.eval_comparison import compare_eval_runs
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasEvalComparisonReference,
    AdasEvalRunReference,
    AdasExecutionReference,
    AdasScenarioOutput,
    AgentCandidateEvaluationResult,
    AgentDesignObjective,
    SearchSelectionOutcome,
    W2AgentDesignObjective,
    adas_eval_comparison_id,
    adas_eval_profile_ref,
    derive_adas_evaluation,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasScenarioDispatch,
    AdasScenarioResult,
)


@dataclass(frozen=True, slots=True)
class AdasArmOutput:
    """Observed output of one executed arm."""

    execution_id: str
    final_response: str
    configuration_digest: str
    tokens_consumed: float | None
    scenario_outputs: tuple[AdasScenarioResult, ...] = ()

    def output_for(self, scenario_id: str) -> str:
        if not self.scenario_outputs:
            return self.final_response
        return {item.scenario_id: item.final_response for item in self.scenario_outputs}[scenario_id]


@dataclass(frozen=True, slots=True)
class ComparativeEvaluation:
    baseline_result: AgentCandidateEvaluationResult
    candidate_result: AgentCandidateEvaluationResult
    dataset: EvalDataset
    baseline_run: EvalRun
    candidate_run: EvalRun
    comparison: EvalComparison
    baseline_outputs: tuple[AdasScenarioOutput, ...]
    candidate_outputs: tuple[AdasScenarioOutput, ...]

    @property
    def sealed_thresholds(self) -> EvalThresholds | None:
        """The applied thresholds to record in evidence; None when they are the defaults."""
        applied = self.comparison.thresholds
        return None if applied == EvalThresholds() else applied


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
        thresholds: EvalThresholds | None = None,
    ) -> None:
        self._dataset = dataset
        self._registry = registry
        self._agent = agent
        self._model = model
        self._prompt = prompt
        self._code_sha = code_sha
        self._seed = seed
        self._thresholds = thresholds

    @property
    def dataset(self) -> EvalDataset:
        return self._dataset

    @property
    def thresholds(self) -> EvalThresholds | None:
        """Comparison thresholds and golden floor of this evaluator; None means the strict defaults."""
        return self._thresholds

    def matches_objective(self, objective: AgentDesignObjective | W2AgentDesignObjective) -> bool:
        return (
            objective.dataset_id == self._dataset.dataset_id
            and f"sha256:{objective.dataset_content_digest}" == self._dataset.content_digest
        )

    def dispatches_every_scenario_input(self, task_input: str) -> bool:
        """True only when each scenario input is exactly the task input an arm dispatches."""
        dispatched = {"task_input": task_input}
        return all(scenario.input_payload == dispatched for scenario in self._dataset.scenarios)

    def scenario_dispatches(self, task_input: str) -> tuple[AdasScenarioDispatch, ...] | None:
        """Inputs to run per scenario; empty when one task input covers all, None when an input cannot run."""
        if self.dispatches_every_scenario_input(task_input):
            return ()
        dispatches: list[AdasScenarioDispatch] = []
        for scenario in self._dataset.scenarios:
            value = scenario.input_payload.get("task_input")
            if set(scenario.input_payload) != {"task_input"} or not isinstance(value, str) or not value.strip():
                return None
            dispatches.append(AdasScenarioDispatch(scenario_id=scenario.scenario_id, task_input=value))
        return tuple(dispatches)

    def _outputs(self, arm: AdasArmOutput) -> tuple[AdasScenarioOutput, ...]:
        return tuple(
            AdasScenarioOutput(scenario_id=item.scenario_id, output_text=arm.output_for(item.scenario_id))
            for item in self._dataset.scenarios
        )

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
        comparison = compare_eval_runs(baseline_run, candidate_run, thresholds=self._thresholds)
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
            dataset=self._dataset,
            baseline_run=baseline_run,
            candidate_run=candidate_run,
            comparison=comparison,
            baseline_outputs=self._outputs(baseline),
            candidate_outputs=self._outputs(candidate),
        )

    def _run(self, tenant_id: str, arm: AdasArmOutput) -> EvalRun:
        def observed_output(scenario: EvalScenario, seed: int) -> EvalSubjectOutput:
            # Only what the port measured per scenario: unknown, not zero. Arm totals are not split.
            measured = next((item for item in arm.scenario_outputs if item.scenario_id == scenario.scenario_id), None)
            return EvalSubjectOutput(
                output_text=arm.output_for(scenario.scenario_id),
                cost=None if measured is None else measured.cost,
                latency_ms=None if measured is None else measured.latency_ms,
                tokens=None if measured is None else measured.tokens,
            )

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
        derived = derive_adas_evaluation(
            self._dataset, run, tokens_measured=arm.tokens_consumed is not None, thresholds=self._thresholds
        )
        return AgentCandidateEvaluationResult(
            candidate_id=candidate_id,
            baseline_agent_id=baseline_agent_id,
            passed=derived.passed,
            quality_score=derived.quality_score,
            total_tokens=None if arm.tokens_consumed is None else int(arm.tokens_consumed),
            utility_score=derived.utility_score,
            golden_pass_rate=derived.golden_pass_rate,
            negative_pass_rate=derived.negative_pass_rate,
            adversarial_pass_rate=derived.adversarial_pass_rate,
            failure_reasons=derived.failure_reasons,
            execution_ref=arm.execution_id,
            evaluation_ref=run.result_digest,
            baseline_execution_ref=AdasExecutionReference(execution_id=baseline_execution_id),
            eval_run_ref=AdasEvalRunReference(eval_run_id=run.run_id),
            eval_comparison_ref=AdasEvalComparisonReference(comparison_id=comparison_id),
            evidence_complete=derived.evidence_complete,
        )

    def select(
        self,
        *,
        objective: AgentDesignObjective | W2AgentDesignObjective,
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
