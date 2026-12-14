# © Artur Czarnecki. All rights reserved.

"""Structured Agent Design Search events (AHI-ADAS-50, architecture section 17)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from intergrax.contracts.execution_identity import EventId, validate_event_id


class AgentDesignEventType(StrEnum):
    SEARCH_STARTED = "agent_design.search.started"
    SEARCH_COMPLETED = "agent_design.search.completed"
    SEARCH_STOPPED = "agent_design.search.stopped"
    CANDIDATE_GENERATED = "agent_design.candidate.generated"
    CANDIDATE_SCAFFOLDED = "agent_design.candidate.scaffolded"
    CANDIDATE_STATIC_GATE_PASSED = "agent_design.candidate.static_gate.passed"
    CANDIDATE_STATIC_GATE_FAILED = "agent_design.candidate.static_gate.failed"
    CANDIDATE_EVALUATION_STARTED = "agent_design.candidate.evaluation.started"
    CANDIDATE_EVALUATION_COMPLETED = "agent_design.candidate.evaluation.completed"
    CANDIDATE_ARCHIVED = "agent_design.candidate.archived"
    CANDIDATE_REJECTED = "agent_design.candidate.rejected"
    CANDIDATE_RANKED = "agent_design.candidate.ranked"
    PROMOTION_SHADOW_REQUESTED = "agent_design.promotion.shadow.requested"
    PROMOTION_SHADOW_STARTED = "agent_design.promotion.shadow.started"
    PROMOTION_CANARY_REQUESTED = "agent_design.promotion.canary.requested"
    PROMOTION_CANARY_STARTED = "agent_design.promotion.canary.started"
    PROMOTION_PRODUCTION_REQUESTED = "agent_design.promotion.production.requested"
    PROMOTION_PRODUCTION_APPROVED = "agent_design.promotion.production.approved"
    PROMOTION_PRODUCTION_REJECTED = "agent_design.promotion.production.rejected"
    VERIFICATION_STARTED = "agent_design.verification.started"
    VERIFICATION_PASSED = "agent_design.verification.passed"
    VERIFICATION_FAILED = "agent_design.verification.failed"
    ROLLBACK_REQUESTED = "agent_design.rollback.requested"
    ROLLBACK_COMPLETED = "agent_design.rollback.completed"

    # Stage lifecycle events (AHS-W4-01): one started and one completed or stopped per stage of
    # delivery specification section 1.2.
    STAGE_BASELINE_RESOLUTION_STARTED = "agent_design.stage.baseline_resolution.started"
    STAGE_BASELINE_RESOLUTION_COMPLETED = "agent_design.stage.baseline_resolution.completed"
    STAGE_BASELINE_RESOLUTION_STOPPED = "agent_design.stage.baseline_resolution.stopped"
    STAGE_EXPERIENCE_RETRIEVAL_STARTED = "agent_design.stage.experience_retrieval.started"
    STAGE_EXPERIENCE_RETRIEVAL_COMPLETED = "agent_design.stage.experience_retrieval.completed"
    STAGE_EXPERIENCE_RETRIEVAL_STOPPED = "agent_design.stage.experience_retrieval.stopped"
    STAGE_BASELINE_EXECUTION_STARTED = "agent_design.stage.baseline_execution.started"
    STAGE_BASELINE_EXECUTION_COMPLETED = "agent_design.stage.baseline_execution.completed"
    STAGE_BASELINE_EXECUTION_STOPPED = "agent_design.stage.baseline_execution.stopped"
    STAGE_DIAGNOSIS_STARTED = "agent_design.stage.diagnosis.started"
    STAGE_DIAGNOSIS_COMPLETED = "agent_design.stage.diagnosis.completed"
    STAGE_DIAGNOSIS_STOPPED = "agent_design.stage.diagnosis.stopped"
    STAGE_CANDIDATE_PROPOSAL_STARTED = "agent_design.stage.candidate_proposal.started"
    STAGE_CANDIDATE_PROPOSAL_COMPLETED = "agent_design.stage.candidate_proposal.completed"
    STAGE_CANDIDATE_PROPOSAL_STOPPED = "agent_design.stage.candidate_proposal.stopped"
    STAGE_CANDIDATE_VALIDATION_STARTED = "agent_design.stage.candidate_validation.started"
    STAGE_CANDIDATE_VALIDATION_COMPLETED = "agent_design.stage.candidate_validation.completed"
    STAGE_CANDIDATE_VALIDATION_STOPPED = "agent_design.stage.candidate_validation.stopped"
    STAGE_EXPERIMENTAL_EXECUTION_STARTED = "agent_design.stage.experimental_execution.started"
    STAGE_EXPERIMENTAL_EXECUTION_COMPLETED = "agent_design.stage.experimental_execution.completed"
    STAGE_EXPERIMENTAL_EXECUTION_STOPPED = "agent_design.stage.experimental_execution.stopped"
    STAGE_EVALUATION_STARTED = "agent_design.stage.evaluation.started"
    STAGE_EVALUATION_COMPLETED = "agent_design.stage.evaluation.completed"
    STAGE_EVALUATION_STOPPED = "agent_design.stage.evaluation.stopped"
    STAGE_COMPOSITION_STARTED = "agent_design.stage.composition.started"
    STAGE_COMPOSITION_COMPLETED = "agent_design.stage.composition.completed"
    STAGE_COMPOSITION_STOPPED = "agent_design.stage.composition.stopped"
    STAGE_COMPOSITE_REEVALUATION_STARTED = "agent_design.stage.composite_reevaluation.started"
    STAGE_COMPOSITE_REEVALUATION_COMPLETED = "agent_design.stage.composite_reevaluation.completed"
    STAGE_COMPOSITE_REEVALUATION_STOPPED = "agent_design.stage.composite_reevaluation.stopped"
    STAGE_SELECTION_STARTED = "agent_design.stage.selection.started"
    STAGE_SELECTION_COMPLETED = "agent_design.stage.selection.completed"
    STAGE_SELECTION_STOPPED = "agent_design.stage.selection.stopped"
    STAGE_EVIDENCE_ARCHIVAL_STARTED = "agent_design.stage.evidence_archival.started"
    STAGE_EVIDENCE_ARCHIVAL_COMPLETED = "agent_design.stage.evidence_archival.completed"
    STAGE_EVIDENCE_ARCHIVAL_STOPPED = "agent_design.stage.evidence_archival.stopped"
    STAGE_EXPERIENCE_QUALIFICATION_STARTED = "agent_design.stage.experience_qualification.started"
    STAGE_EXPERIENCE_QUALIFICATION_COMPLETED = "agent_design.stage.experience_qualification.completed"
    STAGE_EXPERIENCE_QUALIFICATION_STOPPED = "agent_design.stage.experience_qualification.stopped"
    STAGE_EXPERIENCE_PUBLICATION_STARTED = "agent_design.stage.experience_publication.started"
    STAGE_EXPERIENCE_PUBLICATION_COMPLETED = "agent_design.stage.experience_publication.completed"
    STAGE_EXPERIENCE_PUBLICATION_STOPPED = "agent_design.stage.experience_publication.stopped"
    STAGE_PROMOTION_STARTED = "agent_design.stage.promotion.started"
    STAGE_PROMOTION_COMPLETED = "agent_design.stage.promotion.completed"
    STAGE_PROMOTION_STOPPED = "agent_design.stage.promotion.stopped"
    STAGE_VERIFICATION_AND_ROLLBACK_STARTED = "agent_design.stage.verification_and_rollback.started"
    STAGE_VERIFICATION_AND_ROLLBACK_COMPLETED = "agent_design.stage.verification_and_rollback.completed"
    STAGE_VERIFICATION_AND_ROLLBACK_STOPPED = "agent_design.stage.verification_and_rollback.stopped"


_SEARCH_LEVEL_EVENT_TYPES = frozenset(
    {
        AgentDesignEventType.SEARCH_STARTED,
        AgentDesignEventType.SEARCH_COMPLETED,
        AgentDesignEventType.SEARCH_STOPPED,
    }
) | frozenset(member for member in AgentDesignEventType if member.value.startswith("agent_design.stage."))

_REFERENCE = re.compile(r"[A-Za-z0-9_.:\-/]{1,200}")
_REASON_CODE = re.compile(r"[a-z0-9_.\-]{1,64}")
_MAX_REFERENCES = 64


class AgentDesignEvent(BaseModel):
    """One immutable ADAS event; every identity and scope field is explicit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_type: AgentDesignEventType
    event_id: EventId
    timestamp: datetime
    tenant_id: str
    objective_id: str
    search_run_id: str
    candidate_id: str | None
    baseline_agent_id: str
    task_class: str
    correlation_id: str
    trace_id: str
    actor: str
    # References only (ids, digests); an event never carries a payload.
    references: tuple[str, ...] = ()
    reason_code: str | None = None

    @field_validator("event_id")
    @classmethod
    def _event_id(cls, value: str) -> EventId:
        return validate_event_id(value)

    @field_validator("references")
    @classmethod
    def _references(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) > _MAX_REFERENCES:
            raise ValueError("too many references")
        if any(not _REFERENCE.fullmatch(item) for item in value):
            raise ValueError("references must be short identifiers, not payloads")
        return value

    @field_validator("reason_code")
    @classmethod
    def _reason_code(cls, value: str | None) -> str | None:
        if value is not None and not _REASON_CODE.fullmatch(value):
            raise ValueError("reason_code must match [a-z0-9_.-]{1,64}")
        return value

    @field_validator(
        "tenant_id",
        "objective_id",
        "search_run_id",
        "candidate_id",
        "baseline_agent_id",
        "task_class",
        "correlation_id",
        "trace_id",
        "actor",
    )
    @classmethod
    def _identifiers(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("identifier must not be blank")
        return normalized

    @field_validator("timestamp")
    @classmethod
    def _timestamp(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _candidate_binding(self) -> Self:
        if self.candidate_id is None and self.event_type not in _SEARCH_LEVEL_EVENT_TYPES:
            raise ValueError(f"candidate_id is required for {self.event_type.value}")
        return self
