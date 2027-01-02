# © Artur Czarnecki. All rights reserved.

"""SFX-CON-11..14: catalog entry, session state, approval view and lifecycle event."""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from .base import (
    ID_PATTERN,
    ArrayOf,
    ArtifactVersionRef,
    AuthorityLevel,
    Digest,
    Door,
    Identifier,
    LifecycleState,
    PositiveInt,
    PrincipalRef,
    SemVer,
    SfxArtifactRecord,
    SfxContractModel,
    SfxRecord,
    Timestamp,
    bounded,
    matching,
    schema_extra,
    sorted_set,
)


class Deprecation(SfxContractModel):
    reason: Annotated[str, bounded(1000)]
    replacement_package_id: Identifier | None


CatalogTags = Annotated[
    ArrayOf[Annotated[str, matching(r"^[a-z][a-z0-9-]*$")]],
    sorted_set(),
    Field(json_schema_extra=schema_extra({"uniqueItems": True})),
]


class ScenarioCatalogEntry(SfxArtifactRecord):
    """SFX-CON-11. Catalog sidecar of one package version; not an admission."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_catalog_entry.v1"

    schema_version: Literal["sfx.scenario_catalog_entry.v1"]
    #: Work item of the scenario itself; ``work_item_id`` is the one of the catalog.
    scenario_work_item_id: Identifier
    package_id: Identifier
    package_version: SemVer
    package_checksum: Digest
    listing_state: Literal["listed", "deprecated", "retired"]
    title: Annotated[str, bounded(200)]
    summary: Annotated[str, bounded(2000)]
    tags: CatalogTags
    blueprint_ref: ArtifactVersionRef
    qualification_record_ref: ArtifactVersionRef | None
    max_authority_level: AuthorityLevel
    certification_scope: Literal["SANDBOX_ONLY"]
    deprecation: Deprecation | None


SfxStage = Literal[
    "DESCRIBE",
    "DISCOVER",
    "UNDERSTAND",
    "DESIGN",
    "CONFIGURE",
    "APPROVE",
    "BUILD",
    "TEST",
    "RUN",
    "PRESENT",
    "IMPROVE",
]


class SfxSessionState(SfxArtifactRecord):
    """SFX-CON-12. Resume state of one session; the conversation stays in SessionStorage."""

    SCHEMA_ID: ClassVar[str] = "sfx.sfx_session_state.v1"

    schema_version: Literal["sfx.sfx_session_state.v1"]
    chat_session_id: Identifier
    door: Door
    current_stage: SfxStage
    lifecycle_state_snapshot: LifecycleState
    active_artifact_refs: Annotated[ArrayOf[ArtifactVersionRef], sorted_set("schema_id", "artifact_id")]
    pending_question_ids: Annotated[ArrayOf[Identifier], sorted_set()]
    resume_cursor: Identifier | None


ApprovalKind = Literal[
    "BLUEPRINT_APPROVAL",
    "SANDBOX_CERTIFICATION",
    "DOSSIER_EXPORT",
    "SEMANTIC_MAPPING_APPROVAL",
    "MEASUREMENT_PLAN_APPROVAL",
]


class WorkArtifactVersionLocator(SfxContractModel):
    work_artifact_id: Identifier
    work_artifact_version_id: Identifier


class DecisionProposalLocator(SfxContractModel):
    decision_id: Identifier
    lineage_version: Identifier
    branch_id: Identifier


class HumanApprover(SfxContractModel):
    principal_id: Identifier
    actor_kind: Literal["HUMAN"]


class ScenarioApprovalRef(SfxRecord):
    """SFX-CON-13. View of one collaborative decision binding; not an authority."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_approval_ref.v1"

    schema_version: Literal["sfx.scenario_approval_ref.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    work_item_id: Identifier
    binding_id: Identifier
    approval_kind: ApprovalKind
    work_artifact_version_ref: WorkArtifactVersionLocator
    approved_artifact_digest: Digest
    decision_proposal_ref: DecisionProposalLocator
    approver: HumanApprover
    created_at: Timestamp


LIFECYCLE_TRANSITIONS: frozenset[tuple[str | None, str]] = frozenset(
    {
        (None, "DRAFT"),
        ("DRAFT", "DISCOVERED"),
        ("DISCOVERED", "SPECIFIED"),
        ("SPECIFIED", "BLUEPRINTED"),
        ("BLUEPRINTED", "APPROVED"),
        ("APPROVED", "BUILDING"),
        ("BUILDING", "BUILT"),
        ("BUILDING", "APPROVED"),
        ("BUILT", "SANDBOX_TESTED"),
        ("SANDBOX_TESTED", "SANDBOX_CERTIFIED"),
        ("SANDBOX_CERTIFIED", "ADMISSION_DOSSIER_READY"),
        ("SANDBOX_TESTED", "BLUEPRINTED"),
    }
)
GATED_LIFECYCLE_STATES: tuple[str, ...] = ("APPROVED", "SANDBOX_CERTIFIED")


def _state_schema(state: str | None) -> dict[str, Any]:
    return {"type": "null"} if state is None else {"const": state}


def _lifecycle_rules(schema: dict[str, Any]) -> None:
    order = [None, *LifecycleState.__args__]
    pairs = sorted(LIFECYCLE_TRANSITIONS, key=lambda pair: (order.index(pair[0]), order.index(pair[1])))
    identifier = {"type": "string", "minLength": 1, "maxLength": 256, "pattern": ID_PATTERN}
    reference = schema["properties"]["subject_artifact_ref"]["anyOf"][0]
    schema["allOf"] = [
        {
            "if": {
                "properties": {"event_kind": {"const": "TRANSITION"}},
                "required": ["event_kind"],
            },
            "then": {"anyOf": [{"properties": {"from": _state_schema(a), "to": _state_schema(b)}} for a, b in pairs]},
        },
        {
            "if": {
                "properties": {
                    "event_kind": {"const": "TRANSITION"},
                    "to": {"enum": list(GATED_LIFECYCLE_STATES)},
                },
                "required": ["event_kind", "to"],
                "not": {"properties": {"from": {"const": "BUILDING"}}, "required": ["from"]},
            },
            "then": {
                "properties": {
                    "decision_binding_ref": identifier,
                    "actor": {"properties": {"actor_kind": {"const": "HUMAN"}}},
                }
            },
        },
        {
            "if": {
                "properties": {"event_kind": {"const": "ARTIFACT_REVISION"}},
                "required": ["event_kind"],
            },
            "then": {"properties": {"subject_artifact_ref": reference}},
        },
    ]


class ScenarioLifecycleRecord(SfxArtifactRecord):
    """SFX-CON-14. One event of the append-only lifecycle stream of a scenario."""

    model_config = ConfigDict(json_schema_extra=_lifecycle_rules)
    SCHEMA_ID: ClassVar[str] = "sfx.scenario_lifecycle_record.v1"

    schema_version: Literal["sfx.scenario_lifecycle_record.v1"]
    event_kind: Literal["TRANSITION", "ARTIFACT_REVISION"]
    sequence: PositiveInt
    previous_record_digest: Digest | None
    from_state: LifecycleState | None = Field(alias="from")
    to: LifecycleState
    actor: PrincipalRef
    intervention_class: Literal["DESIGNED_ANSWER", "DESIGNED_APPROVAL", "MANUAL_EDIT", "AUTOMATED"]
    subject_artifact_ref: ArtifactVersionRef | None
    evidence_refs: Annotated[ArrayOf[Identifier], sorted_set()]
    decision_binding_ref: Identifier | None
    engineering_job_ref: ArtifactVersionRef | None
    legacy_lifecycle_projection: (
        Literal[
            "DESIGN",
            "ACCEPTED_FOR_IMPLEMENTATION",
            "IMPLEMENTATION_INITIALIZED",
            "EXECUTABLE",
            "VERIFIED",
        ]
        | None
    )
    reason: Annotated[str, bounded(2000)] | None
    #: The door the request came through; absent where no request caused the event.
    door: Door | None = None

    # No return annotation: it would replace the published JSON schema of the model.
    @model_serializer(mode="wrap")
    def _omit_no_door(self, handler: SerializerFunctionWrapHandler):
        # An event without a door keeps the canonical digest it had before the member.
        data = handler(self)
        if self.door is None:
            data.pop("door", None)
        return data

    @model_validator(mode="after")
    def _rules(self) -> ScenarioLifecycleRecord:
        if self.sequence != self.version:
            raise ValueError("sequence must equal version")
        if self.event_kind == "ARTIFACT_REVISION":
            if self.from_state != self.to:
                raise ValueError("an ARTIFACT_REVISION keeps from == to")
            if self.subject_artifact_ref is None:
                raise ValueError("an ARTIFACT_REVISION requires subject_artifact_ref")
            return self
        if (self.from_state, self.to) not in LIFECYCLE_TRANSITIONS:
            raise ValueError(f"transition {self.from_state} -> {self.to} is not allowed")
        if self.to in GATED_LIFECYCLE_STATES and self.from_state != "BUILDING":
            if self.decision_binding_ref is None or self.actor.actor_kind != "HUMAN":
                raise ValueError(f"{self.to} requires a human actor and a decision binding")
        return self
