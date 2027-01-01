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
from typing import Final, Protocol

__all__ = [
    "ExperienceAuthorizationDenied",
    "ExperienceMemoryError",
    "ExperienceOutcomeKind",
    "ExperiencePermission",
    "ExperiencePublicationConflict",
    "ExperiencePublicationRequest",
    "ExperienceRecordStatus",
    "ExperienceReference",
    "ExperienceRetrievalQuery",
    "ExperienceScope",
    "PublicationAuthorization",
    "TRUSTED_EXPERIENCE_PORT_CONTRACT_VERSION",
    "TrustedExperiencePort",
    "TrustedExperienceRecord",
    "require_caller",
]


TRUSTED_EXPERIENCE_PORT_CONTRACT_VERSION: Final = "trusted_experience_port.v2"


class ExperienceMemoryError(ValueError):
    """Base error of the Memory experience port."""


class ExperienceAuthorizationDenied(ExperienceMemoryError):
    """The caller holds no grant for the operation in the requested scope; nothing was read or changed.

    It is raised, never answered with an empty result, so a refusal is distinguishable from "no records".
    """


class ExperiencePermission(StrEnum):
    """Typed permission of one grant: one principal in one tenant and workspace."""

    PUBLISH = "publish"
    #: Retrieval and inspection of quality state.
    READ = "read"
    #: Delete, quarantine, demote, legal hold and release, compaction and purge.
    ADMINISTER = "administer"


def require_caller(caller_id: str) -> str:
    """A blank or missing identity is refused; it never stands for an anonymous or default caller."""
    if not isinstance(caller_id, str) or not caller_id.strip():
        raise ExperienceAuthorizationDenied("a caller identity is required")
    return caller_id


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
    """``publish`` is authorized by ``request.publisher_id``; every other operation names its ``caller_id``.

    Version ``TRUSTED_EXPERIENCE_PORT_CONTRACT_VERSION``. Incompatible with the previous, unversioned port,
    and no shim is provided. A caller passes ``caller_id`` to ``retrieve``, ``delete``, ``place_legal_hold``
    and ``release_legal_hold``, and that principal holds the Memory grant in the scope (``read`` to retrieve,
    ``administer`` for the others). An implementer accepts ``caller_id`` and refuses a caller without the grant.
    """

    def publish(self, request: ExperiencePublicationRequest) -> PublicationAuthorization: ...

    def retrieve(self, query: ExperienceRetrievalQuery, *, caller_id: str) -> tuple[ExperienceReference, ...]: ...

    def delete(self, scope: ExperienceScope, experience_id: str, *, at: datetime, caller_id: str) -> bool: ...

    def place_legal_hold(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> bool: ...

    def release_legal_hold(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> bool: ...
