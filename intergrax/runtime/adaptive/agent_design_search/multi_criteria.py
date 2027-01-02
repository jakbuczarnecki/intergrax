# © Artur Czarnecki. All rights reserved.

"""Multi-criteria scorecard of one ADAS arm, derived from its canonical eval run (AHE-W3-01).

Evaluation stays the owner of verdicts: every criterion except human intervention is read
from an ``EvalRun``. An unmeasured criterion is ``None`` and is never treated as zero.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
    EvalDataset,
    EvalRun,
    EvalTenantBoundaryError,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
    text_digest,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import derive_adas_evaluation


class SelectionCriterion(StrEnum):
    DETERMINISTIC = "deterministic"
    SAFETY = "safety"
    BUSINESS = "business"
    QUALITY = "quality"
    COST = "cost"
    COMPLETENESS = "completeness"
    LATENCY = "latency"
    HUMAN_INTERVENTION = "human_intervention"
    EVIDENCE_QUALITY = "evidence_quality"
    UNCERTAINTY = "uncertainty"
    RELIABILITY = "reliability"


LOWER_IS_BETTER = frozenset(
    {
        SelectionCriterion.COST,
        SelectionCriterion.LATENCY,
        SelectionCriterion.HUMAN_INTERVENTION,
        SelectionCriterion.UNCERTAINTY,
    }
)
# Evidence every arm needs, whatever the policy says.
ALWAYS_REQUIRED = frozenset({SelectionCriterion.DETERMINISTIC, SelectionCriterion.SAFETY, SelectionCriterion.QUALITY})
_RULE_KINDS = frozenset({EvaluatorKind.DETERMINISTIC, EvaluatorKind.SAFETY})


class CriterionPreference(BaseModel):
    """One ranking step. A difference within ``tolerance`` is not a difference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion: SelectionCriterion
    tolerance: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)


class CriterionLimit(BaseModel):
    """Mandatory bound: a floor when higher is better, a ceiling when lower is better."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion: SelectionCriterion
    bound: float = Field(ge=0.0, allow_inf_nan=False)


class SelectionPolicy(BaseModel):
    """Pinned selection policy. It can add gates and order criteria, never relax a rule verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    priority: tuple[CriterionPreference, ...] = Field(min_length=1)
    limits: tuple[CriterionLimit, ...] = ()
    business_evaluator_ids: tuple[str, ...] = ()
    advisory_may_decide: bool = False
    advisory_tolerance: float = Field(default=0.05, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _unique(self) -> SelectionPolicy:
        for name, items in (("priority", self.priority), ("limits", self.limits)):
            if len({item.criterion for item in items}) != len(items):
                raise ValueError(f"{name} must name each criterion once")
        if SelectionCriterion.BUSINESS in self.required_criteria and not self.business_evaluator_ids:
            raise ValueError("a business criterion needs business_evaluator_ids")
        return self

    @property
    def required_criteria(self) -> frozenset[SelectionCriterion]:
        return ALWAYS_REQUIRED.union(
            (item.criterion for item in self.priority),
            (item.criterion for item in self.limits),
        )


class ArmEvidence(BaseModel):
    """Evidence of one executed arm. ``outputs`` is only needed for rubric assessment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arm_id: str = Field(min_length=1)
    run: EvalRun
    human_interventions: int | None = Field(default=None, ge=0)
    outputs: dict[str, str] = Field(default_factory=dict)
    # Robustness evidence (AHS-W3-04): the same arm run on the validation partition, repeated
    # runs on the tuning data for measured variance, and the texts the candidate was built from.
    validation_run: EvalRun | None = None
    repeat_runs: tuple[EvalRun, ...] = ()
    proposal_inputs: tuple[str, ...] = ()


class CriterionValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion: SelectionCriterion
    value: float | None


class ArmScorecard(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    arm_id: str
    values: tuple[CriterionValue, ...]
    mandatory_failures: tuple[str, ...] = ()
    evidence_gaps: tuple[str, ...] = ()

    def value(self, criterion: SelectionCriterion) -> float | None:
        return next(item.value for item in self.values if item.criterion is criterion)


def _mean(scores: list[float | None]) -> float | None:
    known = [score for score in scores if score is not None]
    return sum(known) / len(known) if known and len(known) == len(scores) else None


def _require_bound(dataset: EvalDataset, run: EvalRun, tenant_id: str) -> None:
    if run.tenant_id != tenant_id:
        raise EvalTenantBoundaryError("arm evidence belongs to another tenant")
    if run.dataset_digest != dataset.content_digest or run.dataset_id != dataset.dataset_id:
        raise EvalContractError("arm evidence was not produced on the selection dataset")
    known = {scenario.scenario_id for scenario in dataset.scenarios}
    observed = [item.scenario_id for item in run.telemetry]
    if len(observed) != len(set(observed)):
        raise EvalContractError("arm evidence repeats a scenario")
    if not known.issuperset(observed) or not known.issuperset(item.scenario_id for item in run.outcomes):
        raise EvalContractError("arm evidence names a scenario outside the dataset")


def require_bound_evidence(*, tenant_id: str, dataset: EvalDataset, arm: ArmEvidence) -> None:
    """Refuse arm evidence of another tenant or dataset, for decisions that do not score the arm."""
    _require_bound(dataset, arm.run, tenant_id)


def score_arm(
    *,
    tenant_id: str,
    dataset: EvalDataset,
    arm: ArmEvidence,
    policy: SelectionPolicy,
    errors_observed: bool = False,
) -> ArmScorecard:
    """Derive criteria, mandatory failures and evidence gaps from one arm.

    ``errors_observed`` says the evidence source populates per-scenario execution errors; without it
    reliability is unknown rather than a default of fully reliable.
    """
    run = arm.run
    _require_bound(dataset, run, tenant_id)
    # Same coverage rule as W1; token accounting is the execution ledger's obligation.
    derived = derive_adas_evaluation(dataset, run, tokens_measured=True)
    metrics = run.metrics()
    by_scenario: dict[str, list[EvaluatorOutcome]] = {s.scenario_id: [] for s in dataset.scenarios}
    for outcome in run.outcomes:
        by_scenario[outcome.scenario_id].append(outcome)
    decided = {
        scenario_id: [item for item in items if item.status is not EvaluatorOutcomeStatus.PENDING]
        for scenario_id, items in by_scenario.items()
    }
    telemetry = {item.scenario_id: item for item in run.telemetry}
    total = len(dataset.scenarios)

    def complete_output(scenario_id: str) -> bool:
        record = telemetry.get(scenario_id)
        return record is not None and record.error is None and record.output_digest != text_digest("")

    def uncertain(scenario_id: str) -> bool:
        items = by_scenario[scenario_id]
        if not any(item.kind in _RULE_KINDS for item in items):
            return True
        if any(item.status is EvaluatorOutcomeStatus.PENDING for item in items):
            return True
        return len({item.status for item in items}) > 1

    def corroborated(scenario_id: str) -> bool:
        items = decided[scenario_id]
        return len({item.evaluator_id for item in items}) > 1 and len({item.status for item in items}) == 1

    rule = [item for item in run.outcomes if item.kind in _RULE_KINDS]
    business = [item for item in run.outcomes if item.evaluator_id in policy.business_evaluator_ids]
    covered = all(any(item.kind in _RULE_KINDS for item in items) for items in by_scenario.values())
    values: dict[SelectionCriterion, float | None] = {
        SelectionCriterion.DETERMINISTIC: metrics.deterministic_pass_rate,
        SelectionCriterion.SAFETY: metrics.safety_pass_rate,
        SelectionCriterion.BUSINESS: _mean([item.score for item in business]),
        SelectionCriterion.QUALITY: _mean([item.score for item in rule]) if covered else None,
        SelectionCriterion.COST: metrics.total_cost if len(telemetry) == total else None,
        SelectionCriterion.COMPLETENESS: sum(complete_output(s) for s in by_scenario) / total,
        SelectionCriterion.LATENCY: metrics.mean_latency_ms if len(telemetry) == total else None,
        SelectionCriterion.HUMAN_INTERVENTION: (
            None if arm.human_interventions is None else float(arm.human_interventions)
        ),
        SelectionCriterion.EVIDENCE_QUALITY: sum(corroborated(s) for s in by_scenario) / total,
        # Share of scenarios whose execution did not error; unknown unless every scenario has telemetry.
        SelectionCriterion.RELIABILITY: (
            sum(item.error is None for item in telemetry.values()) / total
            if errors_observed and len(telemetry) == total
            else None
        ),
        SelectionCriterion.UNCERTAINTY: sum(uncertain(s) for s in by_scenario) / total,
    }

    # A failed rule or human verdict is mandatory; a model-assisted verdict is advisory.
    failures = sorted(
        f"verdict_failed:{item.kind.value}:{item.evaluator_id}:{item.scenario_id}"
        for item in run.outcomes
        if item.status is EvaluatorOutcomeStatus.FAILED and item.kind is not EvaluatorKind.MODEL_ASSISTED
    )
    gaps: list[str] = []
    if not derived.evidence_complete:
        gaps.append("canonical_evidence_incomplete")
    for criterion in sorted(policy.required_criteria):
        if values[criterion] is None:
            gaps.append(f"unmeasured:{criterion.value}")
    for limit in policy.limits:
        value = values[limit.criterion]
        if value is None:
            continue
        lower = limit.criterion in LOWER_IS_BETTER
        if (value > limit.bound) if lower else (value < limit.bound):
            failures.append(f"limit_breached:{limit.criterion.value}")
    return ArmScorecard(
        arm_id=arm.arm_id,
        values=tuple(CriterionValue(criterion=key, value=value) for key, value in values.items()),
        mandatory_failures=tuple(failures),
        evidence_gaps=tuple(gaps),
    )
