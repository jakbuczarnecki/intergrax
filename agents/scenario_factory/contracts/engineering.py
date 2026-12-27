# © Artur Czarnecki. All rights reserved.

"""SFX-CON-08 and SFX-CON-15: engineering handoff request and job record."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import ConfigDict, model_validator

from .base import (
    ArtifactVersionRef,
    Digest,
    EngineeringMode,
    Identifier,
    NonNegativeInt,
    PackageIdentity,
    PositiveInt,
    SfxArtifactRecord,
    SfxContractModel,
    Timestamp,
    bounded,
    matching,
)
from .design import WorkspacePath


class SefIntentDraft(SfxContractModel):
    """Draft of a SEF-X EngineeringIntent; only a human submits it (HO-2)."""

    intent_id: Identifier
    text_untrusted: Annotated[str, bounded(200000)]
    operator_id: Identifier
    created_at: Timestamp


class EngineeringHandoffRequest(SfxArtifactRecord):
    """SFX-CON-08. Request to build the approved blueprint."""

    model_config = ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "properties": {"mode": {"const": "AGENTIC_ENGINEERING"}},
                        "required": ["mode"],
                    },
                    "then": {"properties": {"sef_intent_draft": {"type": "object"}}},
                    "else": {"properties": {"sef_intent_draft": {"type": "null"}}},
                }
            ]
        }
    )
    SCHEMA_ID: ClassVar[str] = "sfx.engineering_handoff_request.v1"

    schema_version: Literal["sfx.engineering_handoff_request.v1"]
    blueprint_ref: ArtifactVersionRef
    blueprint_digest: Digest
    approval_ref: Identifier
    mode: EngineeringMode
    workspace_path: WorkspacePath
    sef_intent_draft: SefIntentDraft | None

    @model_validator(mode="after")
    def _rules(self) -> EngineeringHandoffRequest:
        if (self.mode == "AGENTIC_ENGINEERING") != (self.sef_intent_draft is not None):
            raise ValueError("sef_intent_draft is required for AGENTIC_ENGINEERING only")
        if self.blueprint_digest != self.blueprint_ref.canonical_digest:
            raise ValueError("blueprint_digest must equal blueprint_ref.canonical_digest")
        return self


class TaskCheckpointRef(SfxContractModel):
    task_id: Identifier
    checkpoint_id: Identifier
    revision: NonNegativeInt


class SefJobRef(SfxContractModel):
    """Reference to the SEF execution record; the SEF state machine is not copied."""

    job_id: Identifier
    intent_id: Identifier
    execution_record_digest: Digest | None


class EngineeringJobOutput(SfxContractModel):
    package: PackageIdentity
    generated_tree_digest: Digest
    delivery_manifest_digest: Digest | None
    evidence_bundle_digest: Digest | None


class EngineeringJobFailure(SfxContractModel):
    code: Annotated[str, matching(r"^sfx\.[a-z_.]+$")]
    message: Annotated[str, bounded(2000)]


class EngineeringJobRecord(SfxArtifactRecord):
    """SFX-CON-15. SFX view of one engineering job."""

    model_config = ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "properties": {"mode": {"const": "DETERMINISTIC_SCAFFOLD"}},
                        "required": ["mode"],
                    },
                    "then": {"properties": {"sef_job_ref": {"type": "null"}}},
                    "else": {"properties": {"task_checkpoint_ref": {"type": "null"}}},
                }
            ]
        }
    )
    SCHEMA_ID: ClassVar[str] = "sfx.engineering_job_record.v1"

    schema_version: Literal["sfx.engineering_job_record.v1"]
    handoff_request_ref: ArtifactVersionRef
    mode: EngineeringMode
    job_state: Literal["QUEUED", "RUNNING", "WAITING", "SUCCEEDED", "FAILED", "DEAD_LETTERED"]
    assignment_id: Identifier
    execution_link_id: Identifier | None
    task_checkpoint_ref: TaskCheckpointRef | None
    sef_job_ref: SefJobRef | None
    attempt: PositiveInt
    max_attempts: PositiveInt
    output: EngineeringJobOutput | None
    failure: EngineeringJobFailure | None

    @model_validator(mode="after")
    def _mode_references(self) -> EngineeringJobRecord:
        if self.mode == "DETERMINISTIC_SCAFFOLD":
            if self.sef_job_ref is not None:
                raise ValueError("a scaffold job has no sef_job_ref")
        elif self.task_checkpoint_ref is not None:
            raise ValueError("an agentic job has no task_checkpoint_ref")
        return self
