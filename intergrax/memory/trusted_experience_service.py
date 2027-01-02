# © Artur Czarnecki. All rights reserved.

"""Reference implementation of the Memory-owned trusted experience port (AHS-XP-03).

Deny by default: every operation needs a typed grant (publish, read, administer) of the caller in the
exact scope; a refused operation raises and reads or changes nothing. Retrieval is bounded to the exact
tenant and workspace and applies trust, freshness and retention. Legal hold suspends use and blocks
deletion; deletion removes the record.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import UTC, datetime

from intergrax.memory.contracts.experience_consent import ExperienceEnvironment, experience_environment_from_env
from intergrax.memory.contracts.experience_quality import (
    DEFAULT_MAX_RANKER_ADJUSTMENT,
    ExperienceCompactionReport,
    ExperienceContradiction,
    ExperienceDemotion,
    ExperienceProvenanceVerifier,
    ExperienceQualityEvent,
    ExperienceQualityEventKind,
    ExperienceQualityState,
    ExperienceRanker,
    ExperienceRetentionPolicy,
    ExperienceSafetyEvaluator,
)
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceMemoryError,
    ExperiencePermission,
    ExperiencePublicationConflict,
    ExperiencePublicationRequest,
    ExperienceRecordStatus,
    ExperienceReference,
    ExperienceRetrievalQuery,
    ExperienceScope,
    PublicationAuthorization,
    TrustedExperienceRecord,
    require_caller,
)
from intergrax.memory.experience_quality import (
    StructuralProvenanceVerifier,
    find_contradictions,
    looks_poisoned,
    quality_state,
    rank_references,
    screen_publication,
)

_Key = tuple[str, str, str]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def select_references(
    records: Iterable[TrustedExperienceRecord],
    query: ExperienceRetrievalQuery,
    *,
    environment: ExperienceEnvironment,
    now: datetime,
    quality: Mapping[str, ExperienceQualityState] | None = None,
    ranker: ExperienceRanker | None = None,
    max_ranker_adjustment: float = DEFAULT_MAX_RANKER_ADJUSTMENT,
) -> tuple[ExperienceReference, ...]:
    """Scope, environment, trust, freshness, retention and confidence selection shared by every Memory backing.

    ``environment`` is Memory's own deployment marker, never a consumer claim: LAB-only records are
    returned in the LAB environment only. ``now`` is Memory's own clock: retention expiry never depends on
    the consumer-supplied ``reference_time``, so an earlier time cannot revive an expired record.

    Quarantined and poisoned records are never returned, a demotion caps the confidence, an improvement
    contradicted by a counterexample is not returned as trusted (the counterexample is), and ``ranker``
    only reorders what passed, within ``max_ranker_adjustment``.
    """
    states = quality or {}
    records = [r for r in records if r.request.scope == query.scope]
    if environment is not ExperienceEnvironment.LAB:
        records = [r for r in records if not r.request.lab_only]
    records = [r for r in records if not looks_poisoned(r.request)]
    contradicted = {pair.improvement_id for pair in find_contradictions(records, states, now=now)}
    found: list[ExperienceReference] = []
    for rec in records:
        req = rec.request
        state = states.get(req.experience_id, ExperienceQualityState())
        if rec.status is not ExperienceRecordStatus.TRUSTED or state.quarantined:
            continue
        if req.experience_id in contradicted:
            continue
        if (req.task_class, req.domain) != (query.task_class, query.domain):
            continue
        age = query.reference_time - req.observed_at
        if (
            age.total_seconds() < 0
            or age > query.max_age
            or query.reference_time >= rec.expires_at
            or now >= rec.expires_at
        ):
            continue
        confidence = req.confidence
        if state.confidence_ceiling is not None:
            confidence = min(confidence, state.confidence_ceiling)
        if confidence < query.min_confidence:
            continue
        found.append(
            ExperienceReference(
                experience_id=req.experience_id,
                scope=req.scope,
                outcome=req.outcome,
                confidence=confidence,
                observed_at=req.observed_at,
                evaluation_refs=req.evaluation_refs,
                provenance_ref=req.provenance_ref,
                applicable_conditions=req.applicable_conditions,
            )
        )
    found = rank_references(found, query, ranker=ranker, max_adjustment=max_ranker_adjustment)
    return tuple(found[: max(query.limit, 0)])


def validate_publication(request: ExperiencePublicationRequest, *, environment: ExperienceEnvironment) -> None:
    if request.lab_only and environment is not ExperienceEnvironment.LAB:
        raise ExperienceAuthorizationDenied("LAB-only experience is published in the LAB environment only")
    if request.retention.total_seconds() <= 0:
        raise ExperienceMemoryError("retention must be positive")
    if not 0.0 <= request.confidence <= 1.0:
        raise ExperienceMemoryError("confidence must be within 0..1")
    if not request.evaluation_refs or not request.provenance_ref.strip():
        raise ExperienceMemoryError("evaluation references and provenance are required")


def authorization_for(request: ExperiencePublicationRequest, *, granted_at: datetime) -> PublicationAuthorization:
    digest = hashlib.sha256(
        f"{request.scope.tenant_id}|{request.scope.workspace_id}|{request.publisher_id}|{request.experience_id}".encode()
    ).hexdigest()[:24]
    return PublicationAuthorization(
        authorization_id=f"pub-{digest}",
        scope=request.scope,
        publisher_id=request.publisher_id,
        experience_id=request.experience_id,
        granted_at=granted_at,
    )


class InMemoryTrustedExperienceService:
    def __init__(
        self,
        *,
        authorized_publishers: dict[ExperienceScope, frozenset[str]] | None = None,
        clock: Callable[[], datetime] = _utc_now,
        environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
        provenance_verifier: ExperienceProvenanceVerifier | None = None,
        evaluator: ExperienceSafetyEvaluator | None = None,
        ranker: ExperienceRanker | None = None,
        retention_policy: ExperienceRetentionPolicy | None = None,
    ) -> None:
        self._clock = clock
        self._environment = environment
        self._verifier = provenance_verifier or StructuralProvenanceVerifier()
        self._evaluator = evaluator
        self._ranker = ranker
        self._retention = retention_policy or ExperienceRetentionPolicy()
        self._events: dict[_Key, list[ExperienceQualityEvent]] = {}
        # ``authorized_publishers`` grants publication only.
        self._grants: dict[tuple[ExperienceScope, str], set[ExperiencePermission]] = {
            (scope, publisher): {ExperiencePermission.PUBLISH}
            for scope, publishers in (authorized_publishers or {}).items()
            for publisher in publishers
        }
        self._records: dict[_Key, TrustedExperienceRecord] = {}
        self._deleted: set[_Key] = set()  # tombstones: a deleted id is never republished
        self._authorizations: list[PublicationAuthorization] = []
        self._lock = threading.Lock()

    @property
    def provenance_verifier(self) -> ExperienceProvenanceVerifier:
        """The verifier every publication is checked with; a composition may refuse a weaker one."""
        return self._verifier

    @property
    def authorizations(self) -> tuple[PublicationAuthorization, ...]:
        return tuple(self._authorizations)

    def grant(self, scope: ExperienceScope, principal_id: str, permission: ExperiencePermission) -> None:
        with self._lock:
            self._grants.setdefault((scope, require_caller(principal_id)), set()).add(permission)

    def grant_publisher(self, scope: ExperienceScope, publisher_id: str) -> None:
        self.grant(scope, publisher_id, ExperiencePermission.PUBLISH)

    def revoke(self, scope: ExperienceScope, principal_id: str, permission: ExperiencePermission) -> bool:
        with self._lock:
            held = self._grants.get((scope, principal_id))
            if held is None or permission not in held:
                return False
            held.discard(permission)
            return True

    def _require_locked(self, scope: ExperienceScope, caller_id: str, permission: ExperiencePermission) -> None:
        if permission not in self._grants.get((scope, require_caller(caller_id)), ()):
            raise ExperienceAuthorizationDenied(
                f"caller holds no {permission.value} grant for this tenant and workspace"
            )

    def _require(self, scope: ExperienceScope, caller_id: str, permission: ExperiencePermission) -> None:
        with self._lock:
            self._require_locked(scope, caller_id, permission)

    def publish(self, request: ExperiencePublicationRequest) -> PublicationAuthorization:
        self._require(request.scope, request.publisher_id, ExperiencePermission.PUBLISH)
        validate_publication(request, environment=self._environment())
        stored, events = screen_publication(
            request, verifier=self._verifier, evaluator=self._evaluator, at=self._clock()
        )
        auth = replace(
            authorization_for(stored, granted_at=self._clock()),
            quarantined=quality_state(events).quarantined,
        )
        with self._lock:
            # Checked again with the write: a grant revoked meanwhile stores nothing.
            self._require_locked(request.scope, request.publisher_id, ExperiencePermission.PUBLISH)
            key = self._key(request.scope, request.experience_id)
            if key in self._records or key in self._deleted:
                raise ExperiencePublicationConflict("experience id already exists in this scope; publication refused")
            self._records[key] = TrustedExperienceRecord(
                request=stored,
                authorization_id=auth.authorization_id,
                status=ExperienceRecordStatus.TRUSTED,
                expires_at=stored.observed_at + self._retention.effective(stored),
            )
            self._events[key] = list(events)
            self._authorizations.append(auth)
        return auth

    def retrieve(self, query: ExperienceRetrievalQuery, *, caller_id: str) -> tuple[ExperienceReference, ...]:
        self._require(query.scope, caller_id, ExperiencePermission.READ)
        records, quality = self._snapshot(query.scope)
        return select_references(
            records,
            query,
            environment=self._environment(),
            now=self._clock(),
            quality=quality,
            ranker=self._ranker,
        )

    def quarantine(self, scope: ExperienceScope, experience_id: str, *, reason_code: str, caller_id: str) -> bool:
        self._require(scope, caller_id, ExperiencePermission.ADMINISTER)
        if not reason_code.strip():
            raise ExperienceMemoryError("a quarantine needs a reason code")
        return self._append_event(
            scope,
            experience_id,
            ExperienceQualityEvent(ExperienceQualityEventKind.QUARANTINE, reason_code, self._clock()),
        )

    def demote(
        self, scope: ExperienceScope, experience_id: str, demotion: ExperienceDemotion, *, caller_id: str
    ) -> bool:
        self._require(scope, caller_id, ExperiencePermission.ADMINISTER)
        return self._append_event(
            scope,
            experience_id,
            ExperienceQualityEvent(
                ExperienceQualityEventKind.DEMOTION,
                demotion.reason_code,
                demotion.at,
                demotion.evidence_ref,
                demotion.confidence_ceiling,
            ),
        )

    def quality_of(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> ExperienceQualityState:
        with self._lock:
            self._require_locked(scope, caller_id, ExperiencePermission.READ)
            return quality_state(self._events.get(self._key(scope, experience_id), ()))

    def contradictions(self, scope: ExperienceScope, *, caller_id: str) -> tuple[ExperienceContradiction, ...]:
        self._require(scope, caller_id, ExperiencePermission.READ)
        records, quality = self._snapshot(scope)
        return find_contradictions(records, quality, now=self._clock())

    def compact(self, scope: ExperienceScope, *, caller_id: str) -> ExperienceCompactionReport:
        """Remove records past retention (Memory's clock); a held record is kept and reported."""
        self._require(scope, caller_id, ExperiencePermission.ADMINISTER)
        now = self._clock()
        return self._remove(scope, lambda rec: now >= rec.expires_at)

    def purge_scope(self, scope: ExperienceScope, *, caller_id: str) -> ExperienceCompactionReport:
        """Tenant/workspace deletion workflow: everything not on legal hold is deleted, quality data included.

        Publication authorizations and tombstones are kept on purpose as the audit trail: they hold
        identifiers (scope, publisher, experience id, time) and no experience content.
        """
        self._require(scope, caller_id, ExperiencePermission.ADMINISTER)
        return self._remove(scope, lambda rec: True)

    def _remove(
        self, scope: ExperienceScope, selected: Callable[[TrustedExperienceRecord], bool]
    ) -> ExperienceCompactionReport:
        removed: list[str] = []
        held: list[str] = []
        with self._lock:
            for key, rec in list(self._records.items()):
                if rec.request.scope != scope or not selected(rec):
                    continue
                if rec.status is ExperienceRecordStatus.LEGAL_HOLD:
                    held.append(key[2])
                    continue
                del self._records[key]
                self._events.pop(key, None)
                self._deleted.add(key)
                removed.append(key[2])
        return ExperienceCompactionReport(tuple(sorted(removed)), tuple(sorted(held)))

    def _snapshot(
        self, scope: ExperienceScope
    ) -> tuple[list[TrustedExperienceRecord], dict[str, ExperienceQualityState]]:
        with self._lock:
            records = [r for r in self._records.values() if r.request.scope == scope]
            quality = {
                key[2]: quality_state(events)
                for key, events in self._events.items()
                if key[:2] == (scope.tenant_id, scope.workspace_id)
            }
        return records, quality

    def _append_event(self, scope: ExperienceScope, experience_id: str, event: ExperienceQualityEvent) -> bool:
        with self._lock:
            key = self._key(scope, experience_id)
            if key not in self._records:
                return False
            self._events.setdefault(key, []).append(event)
            return True

    def delete(self, scope: ExperienceScope, experience_id: str, *, at: datetime, caller_id: str) -> bool:
        with self._lock:
            self._require_locked(scope, caller_id, ExperiencePermission.ADMINISTER)
            key = self._key(scope, experience_id)
            rec = self._records.get(key)
            if rec is None or rec.status is not ExperienceRecordStatus.TRUSTED:
                return False
            del self._records[key]
            self._events.pop(key, None)
            self._deleted.add(key)
            return True

    def place_legal_hold(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> bool:
        self._require(scope, caller_id, ExperiencePermission.ADMINISTER)
        return self._set_status(scope, experience_id, ExperienceRecordStatus.TRUSTED, ExperienceRecordStatus.LEGAL_HOLD)

    def release_legal_hold(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> bool:
        self._require(scope, caller_id, ExperiencePermission.ADMINISTER)
        return self._set_status(scope, experience_id, ExperienceRecordStatus.LEGAL_HOLD, ExperienceRecordStatus.TRUSTED)

    def status_of(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> ExperienceRecordStatus:
        self._require(scope, caller_id, ExperiencePermission.READ)
        rec = self._records.get(self._key(scope, experience_id))
        return rec.status if rec else ExperienceRecordStatus.DELETED

    def _set_status(
        self,
        scope: ExperienceScope,
        experience_id: str,
        expected: ExperienceRecordStatus,
        new: ExperienceRecordStatus,
    ) -> bool:
        with self._lock:
            key = self._key(scope, experience_id)
            rec = self._records.get(key)
            if rec is None or rec.status is not expected:
                return False
            self._records[key] = replace(rec, status=new)
            return True

    @staticmethod
    def _key(scope: ExperienceScope, experience_id: str) -> _Key:
        return (scope.tenant_id, scope.workspace_id, experience_id)
