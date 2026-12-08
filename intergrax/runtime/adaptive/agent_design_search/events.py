# © Artur Czarnecki. All rights reserved.

"""Structured Agent Design Search events (AHI-ADAS-50, architecture section 17)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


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


_SEARCH_LEVEL_EVENT_TYPES = frozenset(
    {
        AgentDesignEventType.SEARCH_STARTED,
        AgentDesignEventType.SEARCH_COMPLETED,
        AgentDesignEventType.SEARCH_STOPPED,
    }
)


class AgentDesignEvent(BaseModel):
    """One immutable ADAS event; every identity and scope field is explicit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_type: AgentDesignEventType
    event_id: str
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

    @field_validator(
        "event_id",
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
