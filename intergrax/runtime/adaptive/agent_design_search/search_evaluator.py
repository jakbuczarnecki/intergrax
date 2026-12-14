# © Artur Czarnecki. All rights reserved.

"""Search-time evaluation of a baseline and a candidate on one frozen partition (AHS-W3-01).

No second evaluation engine: runs are assembled by ``execute_eval_run``, criteria derived by ``score_arm`` and the
decision taken by ``select_among_candidates``. This module adds what those lack: a frozen partition identified by
digest and minted by a ``DatasetSelector``, a declared sample minimum, a hard safety floor, uncertainty on every
criterion, canonical references on every score and a production source bound to the evidence it produced.

A sample is one scenario that was actually executed. An unmeasured criterion is unknown, never zero.
"""

from __future__ import annotations

import hashlib
import math
import weakref
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
    EvalDataset,
    EvalRevisionRef,
    EvalRun,
    EvalScenario,
    EvalSubjectOutput,
    EvaluatorKind,
    EvaluatorOutcomeStatus,
)
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import (
    SelectionDecision,
    SelectionDecisionKind,
    select_among_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    AdasProductionExecution,
    build_production_experiment_bridge,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasEvalRunReference,
    AdasExecutionReference,
    AgentDesignObjective,
    W2AgentDesignObjective,
    adas_eval_profile_ref,
    derive_adas_evaluation,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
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
    UNAVAILABLE = "interval_unavailable"
    UNKNOWN = "unknown"


class EvaluationPolicy(BaseModel):
    """Declared before evaluation: ranking and thresholds, the sample minimum and the hard safety floor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selection: SelectionPolicy
    min_samples: int = Field(ge=1)
    # A floor of zero would remove the hard safety constraint, so it is not accepted.
    safety_floor: float = Field(default=1.0, gt=0.0, le=1.0, allow_inf_nan=False)

    @property
    def effective_selection(self) -> SelectionPolicy:
        """The selection policy with the safety floor as a mandatory limit; it can only be tightened."""
        existing = [item for item in self.selection.limits if item.criterion is SelectionCriterion.SAFETY]
        bound = max([self.safety_floor, *(item.bound for item in existing)])
        others = tuple(item for item in self.selection.limits if item.criterion is not SelectionCriterion.SAFETY)
        floor = CriterionLimit(criterion=SelectionCriterion.SAFETY, bound=bound)
        return self.selection.model_copy(update={"limits": (*others, floor)})


@dataclass(frozen=True, slots=True, eq=False)
class PartitionSelection:
    """One frozen dataset partition. Only a ``DatasetSelector`` mints one that an evaluator accepts."""

    dataset: EvalDataset
    digest: str
    sample_size: int


class DatasetSelector:
    """Selects a registered frozen partition by identity and digest; an unknown digest is refused."""

    def __init__(self, partitions: Iterable[EvalDataset]) -> None:
        minted: dict[str, PartitionSelection] = {}
        for dataset in partitions:
            known = minted.get(dataset.content_digest)
            if known is not None and known.dataset.dataset_id != dataset.dataset_id:
                raise EvalContractError("one digest names two datasets")
            minted.setdefault(
                dataset.content_digest,
                PartitionSelection(dataset=dataset, digest=dataset.content_digest, sample_size=len(dataset.scenarios)),
            )
        self._minted = minted

    def select(self, *, dataset_id: str, digest: str) -> PartitionSelection:
        normalized = digest if digest.startswith("sha256:") else f"sha256:{digest}"
        partition = self._minted.get(normalized)
        if partition is None or partition.dataset.dataset_id != dataset_id:
            raise EvalContractError("no frozen partition is registered for this dataset and digest")
        return partition

    def for_objective(self, objective: AgentDesignObjective | W2AgentDesignObjective) -> PartitionSelection:
        return self.select(dataset_id=objective.dataset_id, digest=objective.dataset_content_digest)

    def owns(self, partition: PartitionSelection) -> bool:
        """True only for the object this selector minted, still consistent with its dataset."""
        return (
            self._minted.get(partition.digest) is partition
            and partition.dataset.content_digest == partition.digest
            and partition.sample_size == len(partition.dataset.scenarios)
        )


class CriterionEstimate(BaseModel):
    """One criterion of one arm: value and uncertainty, bound to the records it was computed from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion: SelectionCriterion
    value: float | None
    lower: float | None
    upper: float | None
    sample_size: int = Field(ge=0)
    basis: IntervalBasis
    execution_refs: tuple[AdasExecutionReference, ...] = ()
    eval_run_ref: AdasEvalRunReference | None = None
    result_digest: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> CriterionEstimate:
        if self.value is None and (self.lower is not None or self.upper is not None):
            raise ValueError("an unknown value carries no interval")
        if self.value is not None and self.basis is IntervalBasis.UNKNOWN:
            raise ValueError("a known value needs an interval basis")
        if (self.lower is None) != (self.upper is None):
            raise ValueError("an interval needs both bounds")
        if self.value is not None:
            if not self.execution_refs or self.eval_run_ref is None or self.result_digest is None:
                raise ValueError("a known score references its canonical execution and evaluation records")
            if self.lower is not None and self.upper is not None:
                slack = 1e-9 * max(1.0, abs(self.value))
                if not self.lower - slack <= self.value <= self.upper + slack:
                    raise ValueError("the value lies outside its interval")
        return self


class ArmVector(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    arm_id: str
    execution_refs: tuple[AdasExecutionReference, ...]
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
    """Advisory evaluation of one candidate against its baseline; it promotes nothing.

    The vectors are absent only when the arms could not be scored at all (abstention).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    authorizes_promotion: Literal[False] = False
    evidence_class: EvidenceClass
    tenant_id: str
    partition_digest: str
    verdict: EvaluationVerdict
    reasons: tuple[str, ...]
    baseline: ArmVector | None = None
    candidate: ArmVector | None = None
    selection: SelectionDecision | None = None

    @property
    def production_evidence(self) -> bool:
        return self.evidence_class is EvidenceClass.PRODUCTION


@dataclass(frozen=True, slots=True)
class ExecutedArm:
    """An arm that was executed and evaluated: its execution records and its eval run."""

    arm_id: str
    execution_ids: tuple[str, ...]
    run: EvalRun


@dataclass(frozen=True, slots=True)
class ScenarioExecution:
    """The canonical execution of one scenario input."""

    scenario_id: str
    outcome: AdasRootExecutionOutcome


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False)
class ArmOutcome:
    """Every scenario of the partition executed for one arm, plus the arm's configuration identity."""

    arm_id: str
    executions: tuple[ScenarioExecution, ...]
    configuration_digest: str
    # Digest of the partition the arm ran on; hand-built (lab) outcomes may leave it unset.
    partition_digest: str | None = None


def execution_set_id(execution_ids: Sequence[str]) -> str:
    """Identity of the executions behind one eval run: the id itself for one, a digest of the set otherwise."""
    ordered = sorted(execution_ids)
    if len(ordered) == 1:
        return ordered[0]
    return "set:" + hashlib.sha256("\n".join(ordered).encode()).hexdigest()[:32]


def wilson_interval(rate: float, n: int) -> tuple[float, float]:
    """95 percent Wilson score interval of an observed rate (or bounded mean score) over ``n`` samples."""
    if n < 1:
        raise ValueError("a rate needs at least one sample")
    z2 = _Z95 * _Z95
    centre = (rate + z2 / (2 * n)) / (1 + z2 / n)
    half = _Z95 * math.sqrt(max(0.0, rate * (1 - rate) / n + z2 / (4 * n * n))) / (1 + z2 / n)
    return max(0.0, min(rate, centre - half)), min(1.0, max(rate, centre + half))


def mean_interval(values: Sequence[float]) -> tuple[float, float] | None:
    """Normal-approximation 95 percent interval of a mean; None when fewer than two samples exist."""
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    spread = _Z95 * math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
    return max(0.0, mean - spread), mean + spread


class SearchEvaluator:
    """Evaluates a baseline and a candidate on the same frozen partition over the canonical eval path.

    Production evidence is bound to its source: the evaluator executes the scenarios itself through the
    Execution-owned port (``execute_arm``) and accepts only the outcomes it minted. A lab evaluator accepts any
    arm and labels everything LAB.
    """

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
        self._bridge: AdasExperimentBridge | None = None
        if production_execution is not None:
            if not (
                isinstance(production_execution, AdasProductionExecution)
                and is_production_root_execution_port(production_execution.port)
            ):
                raise TypeError("production evaluation requires a port minted by the Execution owner")
            self._bridge = build_production_experiment_bridge(
                production_execution.port,
                agent_id=production_execution.agent_id,
                user_id=production_execution.user_id,
            )
        self._selector = selector
        self._registry = registry
        self._agent = agent
        self._model = model
        self._prompt = prompt
        self._code_sha = code_sha
        self._policy = policy
        self._salt = blinding_salt
        self._seed = seed
        self._minted: dict[int, tuple[weakref.ReferenceType[ArmOutcome], str]] = {}
        self.evidence_class = EvidenceClass.PRODUCTION if self._bridge is not None else EvidenceClass.LAB

    async def execute_arm(
        self,
        *,
        partition: PartitionSelection,
        arm_id: str,
        configuration_digest: str,
        request_for: Callable[[EvalScenario], AdasRootExecutionRequest],
    ) -> ArmOutcome:
        """Execute every scenario input of the partition through the production port, one root each."""
        bridge = self._bridge
        if bridge is None:
            raise TypeError("only a production evaluator executes arms; a lab evaluator takes supplied outcomes")
        self._require_partition(partition)
        executions: list[ScenarioExecution] = []
        for scenario in partition.dataset.scenarios:
            request = request_for(scenario)
            if request.task_input != _task_input(scenario):
                raise EvalContractError(f"the request for scenario {scenario.scenario_id} does not run its input")
            executions.append(
                ScenarioExecution(scenario_id=scenario.scenario_id, outcome=await bridge.run_configuration_arm(request))
            )
        arm = ArmOutcome(
            arm_id=arm_id,
            executions=tuple(executions),
            configuration_digest=configuration_digest,
            partition_digest=partition.digest,
        )
        self._minted[id(arm)] = (weakref.ref(arm), partition.digest)
        return arm

    def _is_minted(self, arm: ArmOutcome) -> bool:
        entry = self._minted.get(id(arm))
        return entry is not None and entry[0]() is arm

    def _require_partition(self, partition: PartitionSelection) -> None:
        if not self._selector.owns(partition):
            raise EvalContractError("the partition was not selected by the registered DatasetSelector")

    def evaluate_outcomes(
        self,
        *,
        tenant_id: str,
        partition: PartitionSelection,
        baseline: ArmOutcome,
        candidate: ArmOutcome,
    ) -> SearchEvaluation:
        """Score two arms executed scenario by scenario; the eval runs are assembled by the existing engine."""
        self._require_partition(partition)
        if self._bridge is not None and not (self._is_minted(baseline) and self._is_minted(candidate)):
            raise TypeError("production evidence only accepts arms this evaluator executed through its port")
        for arm in (baseline, candidate):
            ran_on = self._minted[id(arm)][1] if self._bridge is not None else arm.partition_digest
            if ran_on is not None and ran_on != partition.digest:
                raise EvalContractError(f"arm {arm.arm_id} was executed on a different partition")
        problems: list[str] = []
        scenario_ids = sorted(s.scenario_id for s in partition.dataset.scenarios)
        for arm in (baseline, candidate):
            if sorted(item.scenario_id for item in arm.executions) != scenario_ids:
                problems.append(f"scenario_executions_incomplete:{arm.arm_id}")
            elif any(not item.outcome.execution_id for item in arm.executions):
                problems.append(f"execution_record_missing:{arm.arm_id}")
        if problems:
            # Without a real execution per scenario there are no samples; nothing is synthesized from one run.
            return self._abstain(tenant_id, partition, problems)
        return self._evaluate(
            tenant_id=tenant_id,
            partition=partition,
            baseline=self._executed(tenant_id, partition, baseline),
            candidate=self._executed(tenant_id, partition, candidate),
        )

    def evaluate_runs(
        self,
        *,
        tenant_id: str,
        partition: PartitionSelection,
        baseline: ExecutedArm,
        candidate: ExecutedArm,
    ) -> SearchEvaluation:
        """Lab entry for runs assembled elsewhere; production evidence is never accepted this way."""
        if self._bridge is not None:
            raise TypeError("production evidence only comes from arms this evaluator executed through its port")
        self._require_partition(partition)
        return self._evaluate(tenant_id=tenant_id, partition=partition, baseline=baseline, candidate=candidate)

    def _abstain(self, tenant_id: str, partition: PartitionSelection, reasons: Sequence[str]) -> SearchEvaluation:
        return SearchEvaluation(
            evidence_class=self.evidence_class,
            tenant_id=tenant_id,
            partition_digest=partition.digest,
            verdict=EvaluationVerdict.ABSTAINED,
            reasons=tuple(reasons),
        )

    def _executed(self, tenant_id: str, partition: PartitionSelection, arm: ArmOutcome) -> ExecutedArm:
        by_scenario = {item.scenario_id: item.outcome for item in arm.executions}
        ids = tuple(sorted(item.outcome.execution_id for item in arm.executions))
        if len(set(ids)) != len(ids):
            raise EvalContractError(f"arm {arm.arm_id} reuses an execution for several scenarios")

        def executor(scenario: EvalScenario, seed: int) -> EvalSubjectOutput:
            outcome = by_scenario[scenario.scenario_id]
            return EvalSubjectOutput(
                output_text=outcome.final_response,
                # The Execution port defaults an unmeasured cost to 0.0 and drops the unmeasured count, so a
                # production cost cannot be shown measured: it stays unknown at this boundary.
                cost=None if self._bridge is not None else outcome.monetary_consumed,
                # Per-scenario latency is not part of the execution outcome: unknown.
                latency_ms=None,
                # Production tokens come from the same defaulted metrics as cost (0 when unmeasured): unknown.
                tokens=(
                    None
                    if self._bridge is not None or outcome.tokens_consumed is None
                    else int(outcome.tokens_consumed)
                ),
                error=None if outcome.succeeded else (outcome.failure_reason or "execution_failed"),
            )

        run = execute_eval_run(
            dataset=partition.dataset,
            executor=executor,
            registry=self._registry,
            provenance=EvalRunProvenance(
                tenant_id=tenant_id,
                agent=self._agent,
                model=self._model,
                prompt=self._prompt,
                profile=adas_eval_profile_ref(execution_set_id(ids), arm.configuration_digest),
                code_sha=self._code_sha,
                seed=self._seed,
            ),
        )
        return ExecutedArm(arm_id=arm.arm_id, execution_ids=ids, run=run)

    def _evaluate(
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
        if {baseline.run.dataset_digest, candidate.run.dataset_digest} != {partition.digest}:
            raise EvalContractError("baseline and candidate were not evaluated on the same frozen partition")

        policy = self._policy.effective_selection
        base_vector = self._vector(tenant_id=tenant_id, partition=partition, arm=baseline, policy=policy)
        cand_vector = self._vector(tenant_id=tenant_id, partition=partition, arm=candidate, policy=policy)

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
        if thin:
            return done(EvaluationVerdict.ABSTAINED, thin)

        decision = select_among_candidates(
            tenant_id=tenant_id,
            dataset=partition.dataset,
            policy=policy,
            baseline=ArmEvidence(arm_id=baseline.arm_id, run=baseline.run),
            candidates=(ArmEvidence(arm_id=candidate.arm_id, run=candidate.run),),
            blinding_salt=self._salt,
            errors_observed=True,
        )
        if decision.kind is SelectionDecisionKind.SELECT_CANDIDATE:
            return done(EvaluationVerdict.CANDIDATE_ACCEPTED, [decision.reason], decision)
        if decision.kind is SelectionDecisionKind.INSUFFICIENT_EVIDENCE:
            gaps = [*base_vector.evidence_gaps, *cand_vector.evidence_gaps]
            return done(EvaluationVerdict.ABSTAINED, [decision.reason, *gaps], decision)
        if cand_vector.evidence_gaps and not cand_vector.mandatory_failures:
            # A candidate that could not be fully measured is not rejected on evidence it does not have.
            reasons = ["candidate_evidence_insufficient", *cand_vector.evidence_gaps]
            return done(EvaluationVerdict.ABSTAINED, reasons, decision)
        reasons = [decision.reason, *cand_vector.mandatory_failures, *cand_vector.evidence_gaps]
        return done(EvaluationVerdict.CANDIDATE_REJECTED, reasons, decision)

    @staticmethod
    def _require_records(arm: ExecutedArm) -> None:
        """A score refers to canonical executions and one eval run; the run must come from those executions."""
        ids = arm.execution_ids
        if not ids or any(not item.strip() for item in ids) or len(set(ids)) != len(ids):
            raise EvalContractError(f"arm {arm.arm_id} has no canonical execution record")
        expected = adas_eval_profile_ref(execution_set_id(ids), arm.run.profile.revision)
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
        # Human intervention has no canonical producer yet: it is never supplied, so it stays unknown.
        card = score_arm(
            tenant_id=tenant_id,
            dataset=partition.dataset,
            arm=ArmEvidence(arm_id=arm.arm_id, run=run),
            policy=policy,
            errors_observed=True,
        )
        derived = derive_adas_evaluation(partition.dataset, run, tokens_measured=True)
        refs = tuple(AdasExecutionReference(execution_id=item) for item in arm.execution_ids)
        run_ref = AdasEvalRunReference(eval_run_id=run.run_id)
        total = len(partition.dataset.scenarios)
        decided = [item for item in run.outcomes if item.status is not EvaluatorOutcomeStatus.PENDING]
        business = [item for item in run.outcomes if item.evaluator_id in policy.business_evaluator_ids]

        def estimate(criterion: SelectionCriterion) -> CriterionEstimate:
            value = card.value(criterion)
            lower: float | None = None
            upper: float | None = None
            basis = IntervalBasis.UNKNOWN
            if criterion is SelectionCriterion.HUMAN_INTERVENTION:
                return CriterionEstimate(
                    criterion=criterion, value=None, lower=None, upper=None, sample_size=0, basis=basis
                )
            if criterion is SelectionCriterion.DETERMINISTIC:
                n = len({i.scenario_id for i in decided if i.kind is EvaluatorKind.DETERMINISTIC})
            elif criterion is SelectionCriterion.SAFETY:
                n = len({i.scenario_id for i in decided if i.kind is EvaluatorKind.SAFETY})
            elif criterion is SelectionCriterion.QUALITY:
                n = len({i.scenario_id for i in run.outcomes if i.kind in _RULE_KINDS})
            elif criterion is SelectionCriterion.BUSINESS:
                n = len({i.scenario_id for i in business})
            elif criterion in (SelectionCriterion.COST, SelectionCriterion.LATENCY, SelectionCriterion.RELIABILITY):
                n = len(run.telemetry)
            else:
                n = total
            if value is not None:
                if criterion in (SelectionCriterion.COST, SelectionCriterion.LATENCY):
                    samples = [
                        v
                        for v in (
                            (item.cost if criterion is SelectionCriterion.COST else item.latency_ms)
                            for item in run.telemetry
                        )
                        if v is not None
                    ]
                    bounds = mean_interval(samples)
                    if bounds is not None:
                        # The cost value is the total over the scenarios: scale the mean's interval to it.
                        scale = float(len(samples)) if criterion is SelectionCriterion.COST else 1.0
                        lower, upper = bounds[0] * scale, bounds[1] * scale
                        basis = IntervalBasis.MEAN_NORMAL_95
                    else:
                        basis = IntervalBasis.UNAVAILABLE
                elif n >= 1:
                    lower, upper = wilson_interval(value, n)
                    basis = IntervalBasis.WILSON_95
                else:
                    basis = IntervalBasis.UNAVAILABLE
            return CriterionEstimate(
                criterion=criterion,
                value=value,
                lower=lower,
                upper=upper,
                sample_size=n,
                basis=basis,
                execution_refs=refs,
                eval_run_ref=run_ref,
                result_digest=run.result_digest,
            )

        # A sample is a scenario with a decided rule verdict and an execution record.
        executed = {item.scenario_id for item in run.telemetry}
        sampled = len({i.scenario_id for i in decided if i.kind in _RULE_KINDS and i.scenario_id in executed})
        return ArmVector(
            arm_id=arm.arm_id,
            execution_refs=refs,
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


def _task_input(scenario: EvalScenario) -> str | None:
    value = scenario.input_payload.get("task_input")
    if set(scenario.input_payload) != {"task_input"} or not isinstance(value, str) or not value.strip():
        return None
    return value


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
    "ScenarioExecution",
    "SearchEvaluation",
    "SearchEvaluator",
    "execution_set_id",
    "mean_interval",
    "wilson_interval",
]
