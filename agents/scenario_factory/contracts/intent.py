# © Artur Czarnecki. All rights reserved.

"""SFX-CON-01..03: business problem, discovery and business specification."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, get_args

from pydantic import SerializerFunctionWrapHandler, WithJsonSchema, model_serializer, model_validator

from .base import (
    ArrayOf,
    ArtifactVersionRef,
    AuthorityLevel,
    BasisPoints,
    DataClassification,
    Door,
    Identifier,
    NonEmptyArrayOf,
    NonNegativeInt,
    PositiveInt,
    PrincipalRef,
    ScenarioType,
    SfxArtifactRecord,
    SfxContractModel,
    Slug,
    bounded,
    is_read_only_type,
    matching,
    sorted_set,
)


class Stakeholder(SfxContractModel):
    role: Annotated[str, bounded(200)]
    concern: Annotated[str, bounded(1000)]


class SuccessCriterion(SfxContractModel):
    criterion_id: Identifier
    statement: Annotated[str, bounded(1000)]


class BusinessProblemStatement(SfxArtifactRecord):
    """SFX-CON-01. The business problem as stated, before discovery."""

    SCHEMA_ID: ClassVar[str] = "sfx.business_problem_statement.v1"

    schema_version: Literal["sfx.business_problem_statement.v1"]
    problem_text_untrusted: Annotated[str, bounded(20000)]
    language: Annotated[str, matching(r"^[a-z]{2,3}(-[A-Z]{2})?$")]
    domain: Annotated[str, bounded(200)]
    business_objective: Annotated[str, bounded(2000)]
    stakeholders: Annotated[ArrayOf[Stakeholder], sorted_set("role")] = ()
    constraints: ArrayOf[Annotated[str, bounded(1000)]] = ()
    success_criteria: Annotated[ArrayOf[SuccessCriterion], sorted_set("criterion_id")] = ()
    data_classification: DataClassification
    source_door: Door


#: Why a provider call failed; no text of the provider is kept.
ModelFailure = Literal[
    "KEY_MISSING",
    "DEPENDENCY_MISSING",
    "AUTHENTICATION",
    "PERMISSION",
    "MODEL_NOT_FOUND",
    "CONNECTION",
    "TIMEOUT",
    "RATE_LIMIT",
    "QUOTA_EXHAUSTED",
    "OVERLOADED",
    "SERVER_ERROR",
    "INVALID_REQUEST",
    "UNKNOWN",
]


class DiscoveryModelUse(SfxContractModel):
    """The model asked for assumptions from one answer, and what came of it."""

    provider: Annotated[str, bounded(200)]
    model: Annotated[str, bounded(200)]
    #: ``PROPOSED`` also when the model proposed nothing; otherwise the turn holds no assumption.
    outcome: Literal["PROPOSED", "INVALID_REPLY", "FAILED"]
    #: Version of the workspace's model configuration that chose the model; ``None``: the host's own setting.
    configuration_version: PositiveInt | None = None
    #: The cause of ``FAILED`` of a configured model.
    failure: ModelFailure | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler):
        # A use recorded without these members keeps the canonical digest it had before them.
        data = handler(self)
        if self.configuration_version is None:
            data.pop("configuration_version", None)
        if self.failure is None:
            data.pop("failure", None)
        return data


class DiscoveryTurn(SfxContractModel):
    turn_index: NonNegativeInt
    question_id: Identifier
    question_text: Annotated[str, bounded(4000)]
    answer_text_untrusted: Annotated[str, bounded(20000)] | None
    answered_by: PrincipalRef | None
    answer_kind: Literal["ANSWERED", "SKIPPED", "INFERRED_CONFIRMED", "INFERRED_UNCONFIRMED"]
    #: ``None``: no model was asked in this turn.
    model_use: DiscoveryModelUse | None = None

    # No return annotation: it would replace the published JSON schema of the model.
    @model_serializer(mode="wrap")
    def _omit_no_model(self, handler: SerializerFunctionWrapHandler):
        # A turn without a model keeps the canonical digest it had before this member.
        data = handler(self)
        if self.model_use is None:
            data.pop("model_use", None)
        return data


class InferredFact(SfxContractModel):
    fact_id: Identifier
    statement: Annotated[str, bounded(2000)]
    source: Literal["ANSWERED", "INFERRED", "DOCUMENT"]
    confidence_bp: BasisPoints


class DiscoveryRecord(SfxArtifactRecord):
    """SFX-CON-02. Discovery interview; LLM turns are recorded for replay."""

    SCHEMA_ID: ClassVar[str] = "sfx.discovery_record.v1"

    schema_version: Literal["sfx.discovery_record.v1"]
    problem_statement_ref: ArtifactVersionRef
    turns: ArrayOf[DiscoveryTurn]
    inferred_facts: Annotated[ArrayOf[InferredFact], sorted_set("fact_id")]
    open_questions: ArrayOf[Annotated[str, bounded(2000)]]
    completeness_bp: BasisPoints
    turn_recording_ref: Identifier | None

    @model_validator(mode="after")
    def _turns_are_ordered(self) -> DiscoveryRecord:
        indexes = [turn.turn_index for turn in self.turns]
        if any(later <= earlier for earlier, later in zip(indexes, indexes[1:])):
            raise ValueError("turns must have strictly increasing turn_index")
        return self


class Actor(SfxContractModel):
    actor_id: Identifier
    role: Annotated[str, bounded(200)]
    kind: Literal["HUMAN", "SYSTEM", "AGENT"]


class SpecificationInput(SfxContractModel):
    input_id: Identifier
    description: Annotated[str, bounded(1000)]
    data_classification: DataClassification


class SpecificationOutput(SfxContractModel):
    output_id: Identifier
    description: Annotated[str, bounded(1000)]


class BusinessRule(SfxContractModel):
    rule_id: Identifier
    statement: Annotated[str, bounded(2000)]
    deterministic: bool


class DecisionPoint(SfxContractModel):
    decision_id: Identifier
    description: Annotated[str, bounded(1000)]
    requires_human_approval: bool


class RequiredIntegration(SfxContractModel):
    integration_id: Identifier
    purpose: Annotated[str, bounded(1000)]
    direction: Literal["INBOUND", "OUTBOUND", "BIDIRECTIONAL"]


class NonFunctionalTargets(SfxContractModel):
    latency_p95_target_ms: PositiveInt | None
    volume_per_day: NonNegativeInt | None


class AcceptanceCriterion(SfxContractModel):
    criterion_id: Identifier
    statement: Annotated[str, bounded(2000)]
    measured_by: Annotated[str, bounded(500)]


FieldProvenance = Literal["ANSWERED", "INFERRED", "DEFAULT", "MANUAL_EDIT"]
_FIELD_NAME_PATTERN = r"^[a-z][a-z0-9_]*$"


class BusinessScenarioSpecification(SfxArtifactRecord):
    """SFX-CON-03. Validated business specification with measurable acceptance."""

    SCHEMA_ID: ClassVar[str] = "sfx.business_scenario_specification.v1"

    schema_version: Literal["sfx.business_scenario_specification.v1"]
    discovery_record_ref: ArtifactVersionRef
    scenario_slug: Slug
    title: Annotated[str, bounded(200)]
    objective: Annotated[str, bounded(2000)]
    actors: Annotated[ArrayOf[Actor], sorted_set("actor_id")]
    inputs: Annotated[ArrayOf[SpecificationInput], sorted_set("input_id")]
    outputs: Annotated[ArrayOf[SpecificationOutput], sorted_set("output_id")]
    business_rules: Annotated[ArrayOf[BusinessRule], sorted_set("rule_id")]
    decision_points: Annotated[ArrayOf[DecisionPoint], sorted_set("decision_id")]
    integrations_required: Annotated[ArrayOf[RequiredIntegration], sorted_set("integration_id")]
    non_functional: NonFunctionalTargets
    acceptance_criteria: Annotated[
        NonEmptyArrayOf[AcceptanceCriterion],
        sorted_set("criterion_id"),
    ]
    field_provenance: Annotated[
        dict[Annotated[str, matching(_FIELD_NAME_PATTERN)], FieldProvenance],
        WithJsonSchema(
            {
                "type": "object",
                "propertyNames": {"pattern": _FIELD_NAME_PATTERN},
                "additionalProperties": {"enum": list(get_args(FieldProvenance))},
            }
        ),
    ]
    authority_level_requested: AuthorityLevel
    scenario_type: ScenarioType | None = None

    @model_validator(mode="after")
    def _diagnostic_only_reads(self) -> BusinessScenarioSpecification:
        if is_read_only_type(self.scenario_type) and any(
            item.direction != "INBOUND" for item in self.integrations_required
        ):
            raise ValueError(
                f"sfx.spec.{self.scenario_type}_writes: "
                f"a {self.scenario_type} scenario declares INBOUND integrations only"
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_no_scenario_type(self, handler: SerializerFunctionWrapHandler):
        # A record of the process type keeps the canonical bytes it had before the type existed.
        data = handler(self)
        if self.scenario_type is None:
            data.pop("scenario_type", None)
        return data
