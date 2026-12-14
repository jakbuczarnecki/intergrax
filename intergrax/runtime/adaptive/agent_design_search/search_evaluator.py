# © Artur Czarnecki. All rights reserved.

"""Search-time evaluation of a baseline and a candidate on one frozen partition (AHS-W3-01).

No second evaluation engine: arms are scored by ``AgentCandidateEvaluator`` (``execute_eval_run``), the
criteria by ``score_arm`` and the decision by ``select_among_candidates``. This module adds what those lack:
a frozen partition identified by digest, a declared minimum sample size, a hard safety floor, an uncertainty
interval and canonical references on every score. An unmeasured criterion is unknown, never zero.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
    EvalDataset,
    EvalRevisionRef,
    EvalRun,
    EvaluatorKind,
    EvaluatorOutcomeStatus,
)
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AdasArmOutput, AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import (
    SelectionDecision,
    SelectionDecisionKind,
    select_among_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasEvalRunReference,
    AdasExecutionReference,
    AgentDesignObjective,
    W2AgentDesignObjective,
    adas_eval_profile_ref,
    derive_adas_evaluation,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionOutcome
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    ArmEvidence,
    CriterionLimit,
    SelectionCriterion,
    SelectionPolicy,
    score_arm,
)
from intergrax.runtime.task.root_execution_port import is_production_root_execution_port

_Z95 = 1.96
_RULE_KINDS = frozenset({EvaluatorKind.DETERMINISTIC, EvaluatorKind.SAFETY})


class EvidenceClass(StrEnum):
    PRODUCTION = "production"
    LAB = "lab"


class EvaluationVerdict(StrEnum):
    CANDIDATE_ACCEPTED = "candidate_accepted"
    CANDIDATE_REJECTED = "candidate_rejected"
    ABSTAINED = "abstained"


class IntervalBasis(StrEnum):
    WILSON_95 = "wilson_95"
    MEAN_NORMAL_95 = "mean_normal_95"
    OBSERVED_COUNT = "observed_count"
    UNAVAILABLE = "interval_unavailable"
    UNKNOWN = "unknown"


class EvaluationPolicy(BaseModel):
    """Declared before evaluation: ranking and thresholds, the sample minimum and the hard safety floor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selection: SelectionPolicy
    min_samples: int = Field(ge=1)
    safety_floor: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)

    @property
    def effective_selection(self) -> SelectionPolicy:
        """The selection policy with the safety floor as a mandatory limit; it can only be tightened."""
        existing = [item for item in self.selection.limits if item.criterion is SelectionCriterion.SAFETY]
        bound = max([self.safety_floor, *(item.bound for item in existing)])
        others = tuple(item for item in self.selection.limits if item.criterion is not SelectionCriterion.SAFETY)
        floor = CriterionLimit(criterion=SelectionCriterion.SAFETY, bound=bound)
        return self.selection.model_copy(update={"limits": (*others, floor)})


@dataclass(frozen=True, slots=True)
class PartitionSelection:
    """One frozen dataset partition, identified by the content digest of its scenarios."""

    dataset: EvalDataset
    digest: str
    sample_size: int


class DatasetSelector:
    """Selects a registered frozen partition by identity and digest; an unknown digest is refused."""

    def __init__(self, partitions: Iterable[EvalDataset]) -> None:
        by_digest: dict[str, EvalDataset] = {}
        for dataset in partitions:
            known = by_digest.setdefault(dataset.content_digest, dataset)
            if known.dataset_id != dataset.dataset_id:
                raise EvalContractError("one digest names two datasets")
        self._by_digest = by_digest

    def select(self, *, dataset_id: str, digest: str) -> PartitionSelection:
        normalized = digest if digest.startswith("sha256:") else f"sha256:{digest}"
        dataset = self._by_digest.get(normalized)
        if dataset is None or dataset.dataset_id != dataset_id:
            raise EvalContractError("no frozen partition is registered for this dataset and digest")
        return PartitionSelection(dataset=dataset, digest=normalized, sample_size=len(dataset.scenarios))

    def for_objective(self, objective: AgentDesignObjective | W2AgentDesignObjective) -> PartitionSelection:
        return self.select(dataset_id=objective.dataset_id, digest=objective.dataset_content_digest)


class CriterionEstimate(BaseModel):
    """One criterion of one arm: value and uncertainty, bound to the records it was computed from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion: SelectionCriterion
    value: float | None
    lower: float | None
    upper: float | None
    sample_size: int = Field(ge=0)
    basis: IntervalBasis
    execution_ref: AdasExecutionReference
    eval_run_ref: AdasEvalRunReference
    result_digest: str

    @model_validator(mode="after")
    def _consistent(self) -> CriterionEstimate:
        if self.value is None and (self.lower is not None or self.upper is not None):
            raise ValueError("an unknown value carries no interval")
        if self.value is not None and self.basis is IntervalBasis.UNKNOWN:
            raise ValueError("a known value needs an interval basis")
        if (self.lower is None) != (self.upper is None):
            raise ValueError("an interval needs both bounds")
        if self.lower is not None and self.upper is not None and self.value is not None:
            if not self.lower - 1e-9 <= self.value <= self.upper + 1e-9:
                raise ValueError("the value lies outside its interval")
        return self

    @property
    def known(self) -> bool:
        return self.value is not None


class ArmVector(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    arm_id: str
    execution_ref: AdasExecutionReference
    eval_run_ref: AdasEvalRunReference
    result_digest: str
    partition_digest: str
    sample_size: int
    estimates: tuple[CriterionEstimate, ...]
    golden_pass_rate: float | None
    negative_pass_rate: float | None
    adversarial_pass_rate: float | None
    mandatory_failures: tuple[str, ...] = ()
    evidence_gaps: tuple[str, ...] = ()

    def estimate(self, criterion: SelectionCriterion) -> CriterionEstimate:
        return next(item for item in self.estimates if item.criterion is criterion)


class SearchEvaluation(BaseModel):
    """Advisory evaluation of one candidate against its baseline; it promotes nothing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    authorizes_promotion: Literal[False] = False
    evidence_class: EvidenceClass
    tenant_id: str
    partition_digest: str
    verdict: EvaluationVerdict
    reasons: tuple[str, ...]
    baseline: ArmVector
    candidate: ArmVector
    selection: SelectionDecision | None = None

    @property
    def production_evidence(self) -> bool:
        return self.evidence_class is EvidenceClass.PRODUCTION


@dataclass(frozen=True, slots=True)
class ExecutedArm:
    """An arm that was executed and evaluated: its execution record, its eval run and what a rubric may see."""

    arm_id: str
    execution_id: str
    run: EvalRun
    human_interventions: int | None = None
    outputs: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ArmOutcome:
    """The outcome one arm obtained from the canonical execution path, plus its configuration identity."""

    arm_id: str
    outcome: AdasRootExecutionOutcome
    configuration_digest: str
    human_interventions: int | None = None


def wilson_interval(rate: float, n: int) -> tuple[float, float]:
    """95 percent Wilson score interval of an observed rate over ``n`` samples."""
    if n < 1:
        raise ValueError("a rate needs at least one sample")
    z2 = _Z95 * _Z95
    centre = (rate + z2 / (2 * n)) / (1 + z2 / n)
    half = _Z95 * math.sqrt(rate * (1 - rate) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mean_interval(values: Sequence[float], *, upper_cap: float | None) -> tuple[float, float] | None:
    """Normal-approximation 95 percent interval of a mean; None when fewer than two samples exist."""
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    spread = _Z95 * math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
    upper = mean + spread if upper_cap is None else min(upper_cap, mean + spread)
    return max(0.0, mean - spread), upper


class SearchEvaluator:
    """Evaluates a baseline and a candidate on the same frozen partition over the canonical eval path."""

    def __init__(
        self,
        *,
        selector: DatasetSelector,
        registry: EvaluatorRegistry,
        agent: EvalRevisionRef,
        model: EvalRevisionRef,
        prompt: EvalRevisionRef,
        code_sha: str,
        policy: EvaluationPolicy,
        blinding_salt: bytes,
        production_execution: AdasProductionExecution | None = None,
        lab_seam: bool = False,
        seed: int = 0,
    ) -> None:
        if production_execution is not None and lab_seam:
            raise ValueError("pass either production_execution or lab_seam, not both")
        if production_execution is None and not lab_seam:
            raise ValueError("an evidence source is required: production_execution (default) or lab_seam (tests)")
        if production_execution is not None and not (
            isinstance(production_execution, AdasProductionExecution)
            and is_production_root_execution_port(production_execution.port)
        ):
            raise TypeError("production evaluation requires a port minted by the Execution owner")
        self._selector = selector
        self._registry = registry
        self._agent = agent
        self._model = model
        self._prompt = prompt
        self._code_sha = code_sha
        self._policy = policy
        self._salt = blinding_salt
        self._seed = seed
        self.evidence_class = EvidenceClass.PRODUCTION if production_execution is not None else EvidenceClass.LAB

    def evaluate_outcomes(
        self,
        *,
        tenant_id: str,
        partition: PartitionSelection,
        baseline: ArmOutcome,
        candidate: ArmOutcome,
    ) -> SearchEvaluation:
        """Score the outcomes of two executed arms; the eval runs are built by the existing engine."""
        for arm in (baseline, candidate):
            if not arm.outcome.execution_id or not arm.outcome.succeeded:
                raise EvalContractError(f"arm {arm.arm_id} has no successful canonical execution record")
        engine = AgentCandidateEvaluator(
            dataset=partition.dataset,
            registry=self._registry,
            agent=self._agent,
            model=self._model,
            prompt=self._prompt,
            code_sha=self._code_sha,
            seed=self._seed,
        )

        def output(arm: ArmOutcome) -> AdasArmOutput:
            return AdasArmOutput(
                execution_id=arm.outcome.execution_id,
                final_response=arm.outcome.final_response,
                configuration_digest=arm.configuration_digest,
                tokens_consumed=arm.outcome.tokens_consumed,
                scenario_outputs=arm.outcome.scenario_outputs,
            )

        evaluation = engine.evaluate(
            tenant_id=tenant_id,
            candidate_id=candidate.arm_id,
            baseline=output(baseline),
            candidate=output(candidate),
        )

        def executed(arm: ArmOutcome, run: EvalRun) -> ExecutedArm:
            texts = output(arm)
            return ExecutedArm(
                arm_id=arm.arm_id,
                execution_id=arm.outcome.execution_id,
                run=run,
                human_interventions=arm.human_interventions,
                outputs={s.scenario_id: texts.output_for(s.scenario_id) for s in partition.dataset.scenarios},
            )

        return self.evaluate_runs(
            tenant_id=tenant_id,
            partition=partition,
            baseline=executed(baseline, evaluation.baseline_run),
            candidate=executed(candidate, evaluation.candidate_run),
        )

    def evaluate_runs(
        self,
        *,
        tenant_id: str,
        partition: PartitionSelection,
        baseline: ExecutedArm,
        candidate: ExecutedArm,
    ) -> SearchEvaluation:
        if baseline.arm_id == candidate.arm_id:
            raise EvalContractError("baseline and candidate must be different arms")
        for arm in (baseline, candidate):
            self._require_records(arm)
        # Same partition, by digest: an arm that ran on anything else cannot be compared.
        digests = {baseline.run.dataset_digest, candidate.run.dataset_digest}
        if digests != {partition.digest} or partition.dataset.content_digest != partition.digest:
            raise EvalContractError("baseline and candidate were not evaluated on the same frozen partition")

        policy = self._policy.effective_selection
        vectors = {
            arm.arm_id: self._vector(tenant_id=tenant_id, partition=partition, arm=arm, policy=policy)
            for arm in (baseline, candidate)
        }
        base_vector, cand_vector = vectors[baseline.arm_id], vectors[candidate.arm_id]

        def done(
            verdict: EvaluationVerdict,
            reasons: Sequence[str],
            selection: SelectionDecision | None = None,
        ) -> SearchEvaluation:
            return SearchEvaluation(
                evidence_class=self.evidence_class,
                tenant_id=tenant_id,
                partition_digest=partition.digest,
                verdict=verdict,
                reasons=tuple(reasons),
                baseline=base_vector,
                candidate=cand_vector,
                selection=selection,
            )

        # Too few samples decide nothing, in either direction.
        thin = [
            f"insufficient_samples:{vector.arm_id}:{vector.sample_size}<{self._policy.min_samples}"
            for vector in (base_vector, cand_vector)
            if vector.sample_size < self._policy.min_samples
        ]
        if partition.sample_size < self._policy.min_samples:
            thin.append(f"insufficient_samples:partition:{partition.sample_size}<{self._policy.min_samples}")
        if thin:
            return done(EvaluationVerdict.ABSTAINED, thin)

        decision = select_among_candidates(
            tenant_id=tenant_id,
            dataset=partition.dataset,
            policy=policy,
            baseline=ArmEvidence(
                arm_id=baseline.arm_id,
                run=baseline.run,
                human_interventions=baseline.human_interventions,
                outputs=baseline.outputs,
            ),
            candidates=(
                ArmEvidence(
                    arm_id=candidate.arm_id,
                    run=candidate.run,
                    human_interventions=candidate.human_interventions,
                    outputs=candidate.outputs,
                ),
            ),
            blinding_salt=self._salt,
        )
        if decision.kind is SelectionDecisionKind.SELECT_CANDIDATE:
            return done(EvaluationVerdict.CANDIDATE_ACCEPTED, [decision.reason], decision)
        if decision.kind is SelectionDecisionKind.INSUFFICIENT_EVIDENCE:
            gaps = [*base_vector.evidence_gaps, *cand_vector.evidence_gaps]
            return done(EvaluationVerdict.ABSTAINED, [decision.reason, *gaps], decision)
        if cand_vector.evidence_gaps and not cand_vector.mandatory_failures:
            # A candidate that could not be fully measured is not rejected on evidence it does not have.
            return done(EvaluationVerdict.ABSTAINED, ["candidate_evidence_insufficient", *cand_vector.evidence_gaps])
        reasons = [decision.reason, *cand_vector.mandatory_failures, *cand_vector.evidence_gaps]
        return done(EvaluationVerdict.CANDIDATE_REJECTED, reasons, decision)

    @staticmethod
    def _require_records(arm: ExecutedArm) -> None:
        """A score refers to one canonical execution and one eval run; the two must be the same arm's."""
        if not arm.execution_id.strip():
            raise EvalContractError(f"arm {arm.arm_id} has no canonical execution record")
        expected = adas_eval_profile_ref(arm.execution_id, arm.run.profile.revision)
        if arm.run.profile.ref_id != expected.ref_id:
            raise EvalContractError(f"the eval run of arm {arm.arm_id} was not produced from its execution")

    def _vector(
        self,
        *,
        tenant_id: str,
        partition: PartitionSelection,
        arm: ExecutedArm,
        policy: SelectionPolicy,
    ) -> ArmVector:
        run = arm.run
        card = score_arm(
            tenant_id=tenant_id,
            dataset=partition.dataset,
            arm=ArmEvidence(
                arm_id=arm.arm_id,
                run=run,
                human_interventions=arm.human_interventions,
                outputs=arm.outputs,
            ),
            policy=policy,
        )
        derived = derive_adas_evaluation(partition.dataset, run, tokens_measured=True)
        execution_ref = AdasExecutionReference(execution_id=arm.execution_id)
        run_ref = AdasEvalRunReference(eval_run_id=run.run_id)
        total = len(partition.dataset.scenarios)
        decided = [item for item in run.outcomes if item.status is not EvaluatorOutcomeStatus.PENDING]
        rule_scores = [item.score for item in run.outcomes if item.kind in _RULE_KINDS]
        business_scores = [item.score for item in run.outcomes if item.evaluator_id in policy.business_evaluator_ids]

        def known(values: Sequence[float | None]) -> list[float]:
            return [value for value in values if value is not None]

        def sizes(criterion: SelectionCriterion) -> tuple[int, Sequence[float]]:
            """Sample size and, for mean criteria, the per-scenario samples."""
            if criterion is SelectionCriterion.DETERMINISTIC:
                return sum(1 for i in decided if i.kind is EvaluatorKind.DETERMINISTIC), ()
            if criterion is SelectionCriterion.SAFETY:
                return sum(1 for i in decided if i.kind is EvaluatorKind.SAFETY), ()
            if criterion is SelectionCriterion.QUALITY:
                return len(rule_scores), known(rule_scores)
            if criterion is SelectionCriterion.BUSINESS:
                return len(business_scores), known(business_scores)
            if criterion is SelectionCriterion.COST:
                return len(run.telemetry), known([item.cost for item in run.telemetry])
            if criterion is SelectionCriterion.LATENCY:
                return len(run.telemetry), known([item.latency_ms for item in run.telemetry])
            if criterion is SelectionCriterion.HUMAN_INTERVENTION:
                return 1, ()
            return total, ()

        def estimate(criterion: SelectionCriterion) -> CriterionEstimate:
            value = card.value(criterion)
            n, samples = sizes(criterion)
            lower: float | None = None
            upper: float | None = None
            basis = IntervalBasis.UNKNOWN
            if value is not None:
                if criterion is SelectionCriterion.HUMAN_INTERVENTION:
                    lower, upper, basis = value, value, IntervalBasis.OBSERVED_COUNT
                elif samples:
                    cap = 1.0 if criterion in (SelectionCriterion.QUALITY, SelectionCriterion.BUSINESS) else None
                    bounds = mean_interval(samples, upper_cap=cap)
                    if bounds is None:
                        basis = IntervalBasis.UNAVAILABLE
                    else:
                        lower, upper, basis = bounds[0], bounds[1], IntervalBasis.MEAN_NORMAL_95
                elif n >= 1:
                    lower, upper = wilson_interval(value, n)
                    basis = IntervalBasis.WILSON_95
                else:
                    basis = IntervalBasis.UNAVAILABLE
                if lower is not None and upper is not None:
                    lower, upper = min(lower, value), max(upper, value)
            return CriterionEstimate(
                criterion=criterion,
                value=value,
                lower=lower,
                upper=upper,
                sample_size=n,
                basis=basis,
                execution_ref=execution_ref,
                eval_run_ref=run_ref,
                result_digest=run.result_digest,
            )

        # Scenarios with a decided rule verdict; a missing verdict is not a sample.
        sampled = len({item.scenario_id for item in decided if item.kind in _RULE_KINDS})
        return ArmVector(
            arm_id=arm.arm_id,
            execution_ref=execution_ref,
            eval_run_ref=run_ref,
            result_digest=run.result_digest,
            partition_digest=partition.digest,
            sample_size=sampled,
            estimates=tuple(estimate(criterion) for criterion in SelectionCriterion),
            golden_pass_rate=derived.golden_pass_rate,
            negative_pass_rate=derived.negative_pass_rate,
            adversarial_pass_rate=derived.adversarial_pass_rate,
            mandatory_failures=card.mandatory_failures,
            evidence_gaps=card.evidence_gaps,
        )


__all__ = [
    "ArmOutcome",
    "ArmVector",
    "CriterionEstimate",
    "DatasetSelector",
    "EvaluationPolicy",
    "EvaluationVerdict",
    "EvidenceClass",
    "ExecutedArm",
    "IntervalBasis",
    "PartitionSelection",
    "SearchEvaluation",
    "SearchEvaluator",
    "mean_interval",
    "wilson_interval",
]
