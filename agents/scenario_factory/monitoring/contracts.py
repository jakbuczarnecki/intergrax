# © Artur Czarnecki. All rights reserved.

"""``ProductionEvaluationRecord`` (CON-P-17), the declared limits and the alert record (SFP-S11-04)."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts import PrincipalRef
from ..contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    BasisPoints,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    NonNegativeInt,
    PackageIdentity,
    PositiveInt,
    SfxArtifactRecord,
    SfxContractModel,
    SignedInt,
    Timestamp,
    bounded,
    sorted_set,
)

IndicatorKind = Literal["TECHNICAL", "BUSINESS"]
Bound = Literal["AT_MOST", "AT_LEAST"]
AlertCause = Literal["LIMIT_BREACHED", "INDICATOR_MISSING", "INDICATOR_STALE", "INDICATOR_UNREADABLE"]
IndicatorStatus = Literal["WITHIN"] | AlertCause
Verdict = Literal["PASS", "FAIL", "NOT_JUDGED"]
#: The subject name of the alert about the sampled evaluation; no declared indicator may take it.
SAMPLE_SUBJECT = "sample-evaluation"


class DeclaredIndicator(SfxContractModel):
    indicator_id: Identifier
    kind: IndicatorKind
    bound: Bound
    limit: SignedInt
    unit: Annotated[str, bounded(32)]
    max_age_seconds: PositiveInt


class ModelInstruction(SfxContractModel):
    """A model together with the instruction it works under; that pair is the author or the judge."""

    model_id: Identifier
    instruction_digest: Digest


class SamplingPlan(SfxContractModel):
    size: PositiveInt
    seed: Identifier
    min_pass: BasisPoints


class ProductionIndicatorPlan(SfxArtifactRecord):
    """The declared limits of one deployed version and how its work is sampled."""

    SCHEMA_ID: ClassVar[str] = "sfx.production_indicator_plan.v1"

    schema_version: Literal["sfx.production_indicator_plan.v1"]
    deployment_id: Identifier
    package: PackageIdentity
    indicators: Annotated[NonEmptyArrayOf[DeclaredIndicator], sorted_set("indicator_id")]
    detect_within_seconds: PositiveInt
    sampling: SamplingPlan
    #: Every model and instruction that took part in writing the scenario.
    authoring_models: Annotated[ArrayOf[ModelInstruction], sorted_set("model_id", "instruction_digest")]

    @model_validator(mode="after")
    def _technical_and_business(self) -> Self:
        if {item.kind for item in self.indicators} != {"TECHNICAL", "BUSINESS"}:
            raise ValueError("declare at least one technical and one business indicator")
        if any(item.indicator_id == SAMPLE_SUBJECT for item in self.indicators):
            raise ValueError(f"{SAMPLE_SUBJECT} is reserved for the sampled evaluation")
        return self


class EvaluatorIdentity(SfxContractModel):
    """A person, or an agent with its model and instruction."""

    principal: PrincipalRef
    model: ModelInstruction | None

    @model_validator(mode="after")
    def _a_model_names_its_instruction(self) -> Self:
        if (self.principal.actor_kind == "HUMAN") != (self.model is None):
            raise ValueError("a person has no model; any other evaluator names its model and instruction")
        return self


class IndicatorResult(SfxContractModel):
    indicator_id: Identifier
    kind: IndicatorKind
    bound: Bound
    limit: SignedInt
    status: IndicatorStatus
    #: ``None`` means not measured.
    value: SignedInt | None
    measured_at: Timestamp | None
    evidence_digest: Digest | None


class SampleJudgement(SfxContractModel):
    sample_id: Identifier
    verdict: Verdict
    evidence_digest: Digest | None


class SampleEvaluationResult(SfxContractModel):
    evaluator: EvaluatorIdentity
    seed: Identifier
    declared_size: PositiveInt
    population_size: NonNegativeInt
    sample_size: NonNegativeInt
    judgements: ArrayOf[SampleJudgement]
    #: ``None`` unless every drawn sample was judged.
    pass_rate: BasisPoints | None
    min_pass: BasisPoints
    status: IndicatorStatus


class ProductionAlert(SfxArtifactRecord):
    """One cause that holds for one subject; a later episode after recovery is a newer version."""

    SCHEMA_ID: ClassVar[str] = "sfx.production_alert.v1"

    schema_version: Literal["sfx.production_alert.v1"]
    deployment_id: Identifier
    package: PackageIdentity
    plan_ref: ArtifactVersionRef
    subject: Identifier
    cause: AlertCause
    #: When the condition began, where a measurement says so; otherwise the delay is not measured.
    condition_began_at: Timestamp | None
    detection_seconds: NonNegativeInt | None
    detect_within_seconds: PositiveInt
    within_declared_time: bool | None
    evidence_digests: Annotated[ArrayOf[Digest], sorted_set()]


class ProductionEvaluationRecord(SfxArtifactRecord):
    """CON-P-17. A laboratory observation on synthetic runs; it proves nothing about production."""

    SCHEMA_ID: ClassVar[str] = "sfx.production_evaluation_record.v1"

    schema_version: Literal["sfx.production_evaluation_record.v1"]
    deployment_id: Identifier
    package: PackageIdentity
    plan_ref: ArtifactVersionRef
    environment_class: Literal["LAB"]
    data_origin: Literal["SYNTHETIC"]
    production_proof: Literal["NONE"]
    indicators: ArrayOf[IndicatorResult]
    sample: SampleEvaluationResult
    alert_refs: ArrayOf[ArtifactVersionRef]
