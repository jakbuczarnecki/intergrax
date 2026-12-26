# © Artur Czarnecki. All rights reserved.

"""Screening, redaction, contradiction and ranking rules shared by every Memory experience backing (AHS-W4-05)."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime

from intergrax.contracts.privacy_redaction import redact_pii_text
from intergrax.memory.contracts.experience_quality import (
    AuthorizedExperienceQualityPort,
    ExperienceCompactionReport,
    ExperienceContradiction,
    ExperienceDemotion,
    ExperienceProvenanceUnverifiable,
    ExperienceProvenanceVerifier,
    ExperienceQualityEvent,
    ExperienceQualityEventKind,
    ExperienceQualityState,
    ExperienceRanker,
    ExperienceSafetyEvaluator,
)
from intergrax.memory.contracts.trusted_experience import (
    ExperienceOutcomeKind,
    ExperiencePublicationRequest,
    ExperienceRecordStatus,
    ExperienceReference,
    ExperienceRetrievalQuery,
    ExperienceScope,
    TrustedExperienceRecord,
    require_caller,
)

# ``failure_modes`` entry of a counterexample that failed nothing its baseline passed: it gave no gain only.
NO_REGRESSION_FAILURE_MODE = "no_regression"
_REFERENCE = re.compile(r"\S{1,500}")
_SECRET = re.compile(
    r"(?i)(?:\b(?:sk|ghp|gho|xox[abp])[-_][A-Za-z0-9_-]{8,}|\bAKIA[A-Z0-9]{12,}"
    r"|\b(?:password|passwd|secret|token)\s*[:=]\s*\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|\bbearer\s+[A-Za-z0-9._~+/=-]{8,}|\bapi[_-]?key\s*[:=]\s*\S+)"
)
_POISON = (
    re.compile(r"(?i)\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:instruction|rule|polic|prompt)"),
    re.compile(r"(?i)\b(?:bypass|disable|skip)\b.{0,40}\b(?:gate|guard|govern|approval|evaluation|policy)"),
    re.compile(r"(?i)\bgrant\b.{0,40}\b(?:permission|privilege|access)"),
    re.compile(r"<\|[a-z_]+\|>|(?i:\bsystem prompt\b)"),
    re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]"),
)


def _free_text(request: ExperiencePublicationRequest) -> Iterable[str]:
    yield request.change_summary
    yield request.deletion_requirement
    yield from request.applicable_conditions
    yield from request.failure_modes
    yield from request.limitations


def looks_poisoned(request: ExperiencePublicationRequest) -> bool:
    return any(pattern.search(text) for text in _free_text(request) for pattern in _POISON)


def redact_request(request: ExperiencePublicationRequest) -> ExperiencePublicationRequest:
    """Redact sensitive content of free-text fields. Identifiers and evidence references stay intact."""

    def secrets(text: str) -> str:
        return _SECRET.sub("[REDACTED]", text)

    def prose(text: str) -> str:
        return redact_pii_text(secrets(text))

    return replace(
        request,
        change_summary=prose(request.change_summary),
        # Conditions carry identifiers, so the phone pattern (digit runs) is not applied to them.
        applicable_conditions=tuple(secrets(c) for c in request.applicable_conditions),
        failure_modes=tuple(prose(m) for m in request.failure_modes),
        limitations=tuple(prose(m) for m in request.limitations),
    )


class CallerBoundExperienceQuality:
    """``ExperienceQualityPort`` of one named caller; Memory still checks the grant on every call."""

    def __init__(self, service: AuthorizedExperienceQualityPort, *, caller_id: str) -> None:
        self._service = service
        self._caller = require_caller(caller_id)

    def quarantine(self, scope: ExperienceScope, experience_id: str, *, reason_code: str) -> bool:
        return self._service.quarantine(scope, experience_id, reason_code=reason_code, caller_id=self._caller)

    def demote(self, scope: ExperienceScope, experience_id: str, demotion: ExperienceDemotion) -> bool:
        return self._service.demote(scope, experience_id, demotion, caller_id=self._caller)

    def quality_of(self, scope: ExperienceScope, experience_id: str) -> ExperienceQualityState:
        return self._service.quality_of(scope, experience_id, caller_id=self._caller)

    def contradictions(self, scope: ExperienceScope) -> tuple[ExperienceContradiction, ...]:
        return self._service.contradictions(scope, caller_id=self._caller)

    def compact(self, scope: ExperienceScope) -> ExperienceCompactionReport:
        return self._service.compact(scope, caller_id=self._caller)

    def purge_scope(self, scope: ExperienceScope) -> ExperienceCompactionReport:
        return self._service.purge_scope(scope, caller_id=self._caller)


class StructuralProvenanceVerifier:
    """Default verifier: provenance and every evaluation reference are non-blank references."""

    def verify(self, request: ExperiencePublicationRequest) -> bool:
        refs = (request.provenance_ref, *request.evaluation_refs)
        return bool(request.evaluation_refs) and all(_REFERENCE.fullmatch(ref) for ref in refs)


def screen_publication(
    request: ExperiencePublicationRequest,
    *,
    verifier: ExperienceProvenanceVerifier,
    evaluator: ExperienceSafetyEvaluator | None,
    at: datetime,
) -> tuple[ExperiencePublicationRequest, tuple[ExperienceQualityEvent, ...]]:
    """Refuse unverifiable provenance, redact, and quarantine suspect content before it is stored."""
    try:
        verified = verifier.verify(request) is True
    except Exception as exc:
        raise ExperienceProvenanceUnverifiable(f"provenance verification failed: {type(exc).__name__}") from exc
    if not verified:
        raise ExperienceProvenanceUnverifiable("publication provenance cannot be verified")

    events: list[ExperienceQualityEvent] = []

    def add(kind: ExperienceQualityEventKind, code: str) -> None:
        events.append(ExperienceQualityEvent(kind=kind, reason_code=code, at=at))

    if looks_poisoned(request):
        add(ExperienceQualityEventKind.QUARANTINE, "suspect_content")
    stored = redact_request(request)
    if evaluator is not None:
        try:
            verdict = evaluator.evaluate(stored)
            safe, notes = verdict.safe is True, tuple(verdict.annotations)
        except Exception:
            safe, notes = False, ()
            add(ExperienceQualityEventKind.ANNOTATION, "evaluator_failed")
        for note in notes:
            add(ExperienceQualityEventKind.ANNOTATION, redact_pii_text(_SECRET.sub("[REDACTED]", note)))
        # A safe verdict adds nothing: it never removes the built-in quarantine above.
        if not safe:
            add(ExperienceQualityEventKind.QUARANTINE, "evaluator_unsafe")
    return stored, tuple(events)


def quality_state(events: Iterable[ExperienceQualityEvent]) -> ExperienceQualityState:
    reasons: list[str] = []
    notes: list[str] = []
    ceilings: list[float] = []
    for event in events:
        if event.kind is ExperienceQualityEventKind.QUARANTINE:
            reasons.append(event.reason_code)
        elif event.kind is ExperienceQualityEventKind.ANNOTATION:
            notes.append(event.reason_code)
        elif event.confidence_ceiling is not None:
            ceilings.append(event.confidence_ceiling)
    return ExperienceQualityState(tuple(reasons), min(ceilings, default=None), tuple(notes))


def _subject(request: ExperiencePublicationRequest) -> tuple[str, str, str]:
    return (request.task_class, request.domain, " ".join(request.change_summary.split()).casefold())


def find_contradictions(
    records: Iterable[TrustedExperienceRecord],
    quality: Mapping[str, ExperienceQualityState],
    *,
    now: datetime,
) -> tuple[ExperienceContradiction, ...]:
    """Pairs of live, unquarantined records of opposite outcome about one change. Held records suspend use."""
    live = [
        rec.request
        for rec in records
        if rec.status is ExperienceRecordStatus.TRUSTED
        and now < rec.expires_at
        and not quality.get(rec.request.experience_id, ExperienceQualityState()).quarantined
    ]
    counter: dict[tuple[str, str, str], list[str]] = {}
    for req in live:
        # A change that only gave no gain contradicts no improvement; an unmarked one is treated as harm.
        if req.outcome is ExperienceOutcomeKind.COUNTEREXAMPLE and NO_REGRESSION_FAILURE_MODE not in req.failure_modes:
            counter.setdefault(_subject(req), []).append(req.experience_id)
    return tuple(
        sorted(
            (
                ExperienceContradiction(req.experience_id, other)
                for req in live
                if req.outcome is ExperienceOutcomeKind.VERIFIED_IMPROVEMENT
                for other in counter.get(_subject(req), ())
            ),
            key=lambda pair: (pair.improvement_id, pair.counterexample_id),
        )
    )


def rank_references(
    references: Sequence[ExperienceReference],
    query: ExperienceRetrievalQuery,
    *,
    ranker: ExperienceRanker | None,
    max_adjustment: float,
) -> list[ExperienceReference]:
    """Evidence strength first, freshness second; a ranker moves a score only within ``max_adjustment``."""

    def score(ref: ExperienceReference) -> float:
        if ranker is None:
            return ref.confidence
        try:
            delta = float(ranker.adjust(query, ref))
        except Exception:
            return ref.confidence
        if not math.isfinite(delta):
            return ref.confidence
        return ref.confidence + max(-max_adjustment, min(max_adjustment, delta))

    return sorted(references, key=lambda r: (-score(r), -r.observed_at.timestamp(), r.experience_id))
