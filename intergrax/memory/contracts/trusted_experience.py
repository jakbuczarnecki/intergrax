# © Artur Czarnecki. All rights reserved.

"""Memory-owned port for trusted harness experience (AHS-XP-03).

Memory owns publication authorization, scoped retrieval, trust, freshness, retention, legal hold
and deletion of experience records. Consumers (ADAS) hold references only. Experience never grants
execution permission and never crosses a tenant or workspace boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol

__all__ = [
    "ExperienceAuthorizationDenied",
    "ExperienceMemoryError",
    "ExperienceOutcomeKind",
    "ExperiencePublicationConflict",
    "ExperiencePublicationRequest",
    "ExperienceRecordStatus",
    "ExperienceReference",
    "ExperienceRetrievalQuery",
    "ExperienceScope",
    "PublicationAuthorization",
    "TrustedExperiencePort",
    "TrustedExperienceRecord",
]


class ExperienceMemoryError(ValueError):
    """Base error of the Memory experience port."""


class ExperienceAuthorizationDenied(ExperienceMemoryError):
    """The publisher is not authorized to publish in the requested scope; nothing was stored."""


class ExperiencePublicationConflict(ExperienceMemoryError):
    """The experience id already exists (any state, deleted included); nothing was changed.

    Memory defines no versioning: an id is published once. A republication never alters a legal
    hold, resurrects a deleted record or resets trust.
    """


class ExperienceOutcomeKind(StrEnum):
    VERIFIED_IMPROVEMENT = "verified_improvement"
    COUNTEREXAMPLE = "counterexample"


class ExperienceRecordStatus(StrEnum):
    TRUSTED = "trusted"
    LEGAL_HOLD = "legal_hold"
    DELETED = "deleted"


@dataclass(frozen=True, slots=True)
class ExperienceScope:
    tenant_id: str
    workspace_id: str

    def __post_init__(self) -> None:
        if not self.tenant_id.strip() or not self.workspace_id.strip():
            raise ExperienceMemoryError("tenant and workspace scope are required")


@dataclass(frozen=True, slots=True)
class ExperiencePublicationRequest:
    """RM 7.4 fields of one experience. Evidence is referenced, never embedded."""

    scope: ExperienceScope
    publisher_id: str
    experience_id: str
    task_class: str
    domain: str
    baseline_version: str
    candidate_version: str
    change_summary: str
    applicable_conditions: tuple[str, ...]
    outcome: ExperienceOutcomeKind
    evaluation_refs: tuple[str, ...]
    failure_modes: tuple[str, ...]
    provenance_ref: str
    observed_at: datetime
    confidence: float
    limitations: tuple[str, ...]
    retention: timedelta
    deletion_requirement: str = "delete_on_request"
    # LAB-only experience is published under a LAB consent; Memory publishes and returns it in LAB only.
    lab_only: bool = False


@dataclass(frozen=True, slots=True)
class PublicationAuthorization:
    """Durable record that one publisher was admitted to publish in one scope."""

    authorization_id: str
    scope: ExperienceScope
    publisher_id: str
    experience_id: str
    granted_at: datetime
    # True when Memory stored the record but quarantined it: it is never retrieved.
    quarantined: bool = False


@dataclass(frozen=True, slots=True)
class TrustedExperienceRecord:
    request: ExperiencePublicationRequest
    authorization_id: str
    status: ExperienceRecordStatus
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class ExperienceReference:
    """What a consumer may keep: identity and evidence references, no knowledge payload."""

    experience_id: str
    scope: ExperienceScope
    outcome: ExperienceOutcomeKind
    confidence: float
    observed_at: datetime
    evaluation_refs: tuple[str, ...]
    provenance_ref: str
    applicable_conditions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExperienceRetrievalQuery:
    scope: ExperienceScope
    task_class: str
    domain: str
    reference_time: datetime
    max_age: timedelta = timedelta(days=30)
    min_confidence: float = 0.5
    limit: int = 50


class TrustedExperiencePort(Protocol):
    def publish(self, request: ExperiencePublicationRequest) -> PublicationAuthorization: ...

    def retrieve(self, query: ExperienceRetrievalQuery) -> tuple[ExperienceReference, ...]: ...

    def delete(self, scope: ExperienceScope, experience_id: str, *, at: datetime) -> bool: ...

    def place_legal_hold(self, scope: ExperienceScope, experience_id: str) -> bool: ...

    def release_legal_hold(self, scope: ExperienceScope, experience_id: str) -> bool: ...
