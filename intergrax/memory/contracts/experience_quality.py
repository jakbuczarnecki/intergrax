# © Artur Czarnecki. All rights reserved.

"""Memory-owned knowledge quality controls of trusted experience (AHS-W4-05).

Additive extension of :mod:`intergrax.memory.contracts.trusted_experience`: quarantine, demotion,
contradiction, retention per objective, compaction, provenance verification and the policy-bounded
ranker and safety evaluator hooks. Quality state is kept beside the record, so legal hold and
deletion semantics of the record itself are unchanged and a held or deleted record never becomes
trusted again through a quality operation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol

from intergrax.memory.contracts.trusted_experience import (
    ExperienceMemoryError,
    ExperiencePublicationRequest,
    ExperienceReference,
    ExperienceRetrievalQuery,
    ExperienceScope,
)

__all__ = [
    "DEFAULT_MAX_RANKER_ADJUSTMENT",
    "AuthorizedExperienceQualityPort",
    "ExperienceCompactionReport",
    "ExperienceContradiction",
    "ExperienceDemotion",
    "ExperienceEvaluation",
    "ExperienceProvenanceUnverifiable",
    "ExperienceProvenanceVerifier",
    "ExperienceQualityEvent",
    "ExperienceQualityEventKind",
    "ExperienceQualityPort",
    "ExperienceQualityState",
    "ExperienceRanker",
    "ExperienceRetentionPolicy",
    "ExperienceSafetyEvaluator",
    "ExperienceWriteFailed",
]

# Largest score change a custom ranker may apply to one record (scores are confidences in 0..1).
DEFAULT_MAX_RANKER_ADJUSTMENT = 0.1


class ExperienceProvenanceUnverifiable(ExperienceMemoryError):
    """The provenance of a publication cannot be verified; nothing was stored."""


class ExperienceWriteFailed(ExperienceMemoryError):
    """The backing store did not complete a write; the caller must not assume the change happened."""


class ExperienceQualityEventKind(StrEnum):
    QUARANTINE = "quarantine"
    DEMOTION = "demotion"
    ANNOTATION = "annotation"


@dataclass(frozen=True, slots=True)
class ExperienceQualityEvent:
    """Append-only quality fact about one record. Holds codes and references, never payload."""

    kind: ExperienceQualityEventKind
    reason_code: str
    at: datetime
    evidence_ref: str = ""
    confidence_ceiling: float | None = None


@dataclass(frozen=True, slots=True)
class ExperienceQualityState:
    quarantine_reasons: tuple[str, ...] = ()
    confidence_ceiling: float | None = None
    annotations: tuple[str, ...] = ()

    @property
    def quarantined(self) -> bool:
        return bool(self.quarantine_reasons)


@dataclass(frozen=True, slots=True)
class ExperienceDemotion:
    """A later regression linked to an experience: its effective confidence is capped from now on.

    A ceiling below the retrieval threshold stops retrieval. A demotion is never lifted here and a
    later demotion can only lower the ceiling.
    """

    reason_code: str
    evidence_ref: str
    at: datetime
    confidence_ceiling: float = 0.0

    def __post_init__(self) -> None:
        if not self.reason_code.strip() or not self.evidence_ref.strip():
            raise ExperienceMemoryError("a demotion needs a reason code and an evidence reference")
        if not 0.0 <= self.confidence_ceiling <= 1.0:
            raise ExperienceMemoryError("confidence ceiling must be within 0..1")


@dataclass(frozen=True, slots=True)
class ExperienceEvaluation:
    """Verdict of a custom evaluator. It can only add findings: ``safe=True`` never clears a built-in one."""

    safe: bool
    annotations: tuple[str, ...] = ()


class ExperienceSafetyEvaluator(Protocol):
    def evaluate(self, request: ExperiencePublicationRequest) -> ExperienceEvaluation: ...


class ExperienceRanker(Protocol):
    """Score adjustment of an already admissible record.

    Memory clamps the value to the policy bound and calls it only for records that passed every
    filter, so a ranker can neither add, revive nor unblock a record.
    """

    def adjust(self, query: ExperienceRetrievalQuery, reference: ExperienceReference) -> float: ...


class ExperienceProvenanceVerifier(Protocol):
    def verify(self, request: ExperiencePublicationRequest) -> bool: ...


@dataclass(frozen=True, slots=True)
class ExperienceRetentionPolicy:
    """Retention per objective, keyed by ``(task_class, domain)``. It only shortens a requested retention."""

    by_objective: Mapping[tuple[str, str], timedelta] = field(default_factory=dict)
    default_maximum: timedelta | None = None

    def __post_init__(self) -> None:
        limits = (*self.by_objective.values(), *((self.default_maximum,) if self.default_maximum else ()))
        if any(limit <= timedelta(0) for limit in limits):
            raise ExperienceMemoryError("retention limits must be positive")

    def effective(self, request: ExperiencePublicationRequest) -> timedelta:
        limit = self.by_objective.get((request.task_class, request.domain), self.default_maximum)
        return request.retention if limit is None else min(request.retention, limit)


@dataclass(frozen=True, slots=True)
class ExperienceContradiction:
    """A verified improvement and a counterexample that speak about the same change."""

    improvement_id: str
    counterexample_id: str


@dataclass(frozen=True, slots=True)
class ExperienceCompactionReport:
    removed_ids: tuple[str, ...] = ()
    held_ids: tuple[str, ...] = ()


class AuthorizedExperienceQualityPort(Protocol):
    """Quality operations of the Memory service. Every call names its caller.

    Inspection needs the ``read`` grant, every change the ``administer`` grant.
    """

    def quarantine(self, scope: ExperienceScope, experience_id: str, *, reason_code: str, caller_id: str) -> bool: ...

    def demote(
        self, scope: ExperienceScope, experience_id: str, demotion: ExperienceDemotion, *, caller_id: str
    ) -> bool: ...

    def quality_of(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> ExperienceQualityState: ...

    def contradictions(self, scope: ExperienceScope, *, caller_id: str) -> tuple[ExperienceContradiction, ...]: ...

    def compact(self, scope: ExperienceScope, *, caller_id: str) -> ExperienceCompactionReport: ...

    def purge_scope(self, scope: ExperienceScope, *, caller_id: str) -> ExperienceCompactionReport: ...


class ExperienceQualityPort(Protocol):
    """The quality operations of one already named caller (see ``CallerBoundExperienceQuality``)."""

    def quarantine(self, scope: ExperienceScope, experience_id: str, *, reason_code: str) -> bool: ...

    def demote(self, scope: ExperienceScope, experience_id: str, demotion: ExperienceDemotion) -> bool: ...

    def quality_of(self, scope: ExperienceScope, experience_id: str) -> ExperienceQualityState: ...

    def contradictions(self, scope: ExperienceScope) -> tuple[ExperienceContradiction, ...]: ...

    def compact(self, scope: ExperienceScope) -> ExperienceCompactionReport: ...

    def purge_scope(self, scope: ExperienceScope) -> ExperienceCompactionReport: ...
