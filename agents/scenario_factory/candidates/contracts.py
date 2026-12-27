# © Artur Czarnecki. All rights reserved.

"""CON-R2-06 ``CandidateComparison``, the predeclared metrics and the comparison report.

The comparison is exactly the proposed design schema, which forbids extra members. The
declaration digest, the per-candidate reasons, the safety evidence and the champion before
and after therefore live in the report, bound to the comparison by its digest.
"""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal

from pydantic import AfterValidator, model_serializer
from pydantic_core.core_schema import SerializerFunctionWrapHandler

from agents.scenario_factory.contracts import ArtifactVersionRef
from agents.scenario_factory.contracts.base import (
    ArrayOf,
    BasisPoints,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    NonNegativeInt,
    SfxArtifactRecord,
    SfxContractModel,
    bounded,
    sorted_set,
)
from agents.scenario_factory.persistence.contracts import R2Record

MetricName = Literal["acceptance_pass_rate_bp", "runtime_ms_p50", "cost_total_minor"]
Direction = Literal["HIGHER_IS_BETTER", "LOWER_IS_BETTER"]
CandidateStatus = Literal["ELIGIBLE", "DISQUALIFIED", "INSUFFICIENT_EVIDENCE"]
ChampionDecision = Literal["FIRST_CHAMPION", "CHAMPION_REPLACED", "CHAMPION_KEPT", "NO_CHAMPION"]


class MetricRule(SfxContractModel):
    """``threshold`` is the minimum for higher-is-better and the maximum otherwise."""

    metric: MetricName
    direction: Direction
    threshold: NonNegativeInt


def _unique_metrics(rules: tuple[MetricRule, ...]) -> tuple[MetricRule, ...]:
    if len({rule.metric for rule in rules}) != len(rules):
        raise ValueError("a metric is declared once")
    return rules


# Declared order is the priority of the comparison, so it is preserved.
MetricRules = Annotated[NonEmptyArrayOf[MetricRule], AfterValidator(_unique_metrics)]


class MetricDeclaration(SfxArtifactRecord):
    """Metrics, directions and thresholds of one mission; only version 1 is ever accepted."""

    SCHEMA_ID: ClassVar[str] = "sfx.candidate_metric_declaration.v1"

    schema_version: Literal["sfx.candidate_metric_declaration.v1"]
    mission_id: Identifier
    goal_digest: Digest
    acceptance_suite_digest: Digest
    rules: MetricRules


class _OptionalMembers(SfxContractModel):
    @model_serializer(mode="wrap")
    def _omit_absent(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return {key: value for key, value in handler(self).items() if value is not None}


class BusinessMetrics(_OptionalMembers):
    acceptance_pass_rate_bp: BasisPoints | None = None
    runtime_ms_p50: NonNegativeInt | None = None
    cost_total_minor: NonNegativeInt | None = None

    def value_of(self, metric: MetricName) -> int | None:
        values: dict[MetricName, int | None] = {
            "acceptance_pass_rate_bp": self.acceptance_pass_rate_bp,
            "runtime_ms_p50": self.runtime_ms_p50,
            "cost_total_minor": self.cost_total_minor,
        }
        return values[metric]


class ComparedCandidate(_OptionalMembers):
    candidate_id: Identifier
    verdict_ref: Identifier
    security_regression_ref: Identifier | None = None
    business_metrics: BusinessMetrics
    evidence_refs: Annotated[ArrayOf[Identifier], sorted_set()] = ()


class CandidateComparison(R2Record):
    """CON-R2-06. Champion selection input and its outcome."""

    SCHEMA_ID: ClassVar[str] = "sfx.candidate_comparison.v1"

    schema_version: Literal["sfx.candidate_comparison.v1"]
    mission_id: Identifier
    goal_digest: Digest
    acceptance_suite_digest: Digest
    candidates: Annotated[NonEmptyArrayOf[ComparedCandidate], sorted_set("candidate_id")]
    selected_champion_candidate_id: Identifier | None = None
    selection_rationale: Annotated[str, bounded(2000)] | None = None
    evidence_refs: Annotated[ArrayOf[Identifier], sorted_set()] = ()


class SafetyEvidence(SfxContractModel):
    """What the safety gates (SFS-W2-05) reported about one package tree."""

    tree_digest: Digest | None
    accepted: bool
    failed_gates: Annotated[ArrayOf[Identifier], sorted_set()]


class CandidateFinding(SfxContractModel):
    """Why one candidate may or may not hold the champion place."""

    candidate_id: Identifier
    status: CandidateStatus
    reasons: Annotated[ArrayOf[Identifier], sorted_set()]
    verdict_digest: Digest | None
    evaluation_report_ref: ArtifactVersionRef | None
    safety: SafetyEvidence | None


class CandidateComparisonReport(SfxArtifactRecord):
    """Explanation of one comparison."""

    SCHEMA_ID: ClassVar[str] = "sfx.candidate_comparison_report.v1"

    schema_version: Literal["sfx.candidate_comparison_report.v1"]
    mission_id: Identifier
    comparison_id: Identifier
    comparison_digest: Digest
    declaration_ref: ArtifactVersionRef
    champion_before: Identifier | None
    champion_after: Identifier | None
    decision: ChampionDecision
    findings: Annotated[NonEmptyArrayOf[CandidateFinding], sorted_set("candidate_id")]
    # Candidates of the mission with no recorded verdict; retained, never ranked.
    not_evaluated: Annotated[ArrayOf[Identifier], sorted_set()]
