# © Artur Czarnecki. All rights reserved.

"""Reference implementation of the Memory-owned trusted experience port (AHS-XP-03).

Deny by default: only publishers granted for a scope may publish; a refused publication stores
nothing. Retrieval is bounded to the exact tenant and workspace and applies trust, freshness
and retention. Legal hold suspends use and blocks deletion; deletion removes the record.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import UTC, datetime

from intergrax.memory.contracts.experience_consent import ExperienceEnvironment, experience_environment_from_env
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceMemoryError,
    ExperiencePublicationConflict,
    ExperiencePublicationRequest,
    ExperienceRecordStatus,
    ExperienceReference,
    ExperienceRetrievalQuery,
    ExperienceScope,
    PublicationAuthorization,
    TrustedExperienceRecord,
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
) -> tuple[ExperienceReference, ...]:
    """Scope, environment, trust, freshness, retention and confidence selection shared by every Memory backing.

    ``environment`` is Memory's own deployment marker, never a consumer claim: LAB-only records are
    returned in the LAB environment only. ``now`` is Memory's own clock: retention expiry never depends on
    the consumer-supplied ``reference_time``, so an earlier time cannot revive an expired record.
    """
    found: list[ExperienceReference] = []
    for rec in records:
        req = rec.request
        if req.scope != query.scope or rec.status is not ExperienceRecordStatus.TRUSTED:
            continue
        if req.lab_only and environment is not ExperienceEnvironment.LAB:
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
        if req.confidence < query.min_confidence:
            continue
        found.append(
            ExperienceReference(
                experience_id=req.experience_id,
                scope=req.scope,
                outcome=req.outcome,
                confidence=req.confidence,
                observed_at=req.observed_at,
                evaluation_refs=req.evaluation_refs,
                provenance_ref=req.provenance_ref,
                applicable_conditions=req.applicable_conditions,
            )
        )
    found.sort(key=lambda r: (-r.confidence, -r.observed_at.timestamp(), r.experience_id))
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
    ) -> None:
        self._clock = clock
        self._environment = environment
        self._grants = dict(authorized_publishers or {})
        self._records: dict[_Key, TrustedExperienceRecord] = {}
        self._deleted: set[_Key] = set()  # tombstones: a deleted id is never republished
        self._authorizations: list[PublicationAuthorization] = []
        self._lock = threading.Lock()

    @property
    def authorizations(self) -> tuple[PublicationAuthorization, ...]:
        return tuple(self._authorizations)

    def publish(self, request: ExperiencePublicationRequest) -> PublicationAuthorization:
        if request.publisher_id not in self._grants.get(request.scope, frozenset()):
            raise ExperienceAuthorizationDenied("publisher is not authorized for this tenant and workspace")
        validate_publication(request, environment=self._environment())
        auth = authorization_for(request, granted_at=self._clock())
        with self._lock:
            key = self._key(request.scope, request.experience_id)
            if key in self._records or key in self._deleted:
                raise ExperiencePublicationConflict("experience id already exists in this scope; publication refused")
            self._records[key] = TrustedExperienceRecord(
                request=request,
                authorization_id=auth.authorization_id,
                status=ExperienceRecordStatus.TRUSTED,
                expires_at=request.observed_at + request.retention,
            )
            self._authorizations.append(auth)
        return auth

    def retrieve(self, query: ExperienceRetrievalQuery) -> tuple[ExperienceReference, ...]:
        with self._lock:
            records = list(self._records.values())
        return select_references(records, query, environment=self._environment(), now=self._clock())

    def delete(self, scope: ExperienceScope, experience_id: str, *, at: datetime) -> bool:
        with self._lock:
            key = self._key(scope, experience_id)
            rec = self._records.get(key)
            if rec is None or rec.status is not ExperienceRecordStatus.TRUSTED:
                return False
            del self._records[key]
            self._deleted.add(key)
            return True

    def place_legal_hold(self, scope: ExperienceScope, experience_id: str) -> bool:
        return self._set_status(scope, experience_id, ExperienceRecordStatus.TRUSTED, ExperienceRecordStatus.LEGAL_HOLD)

    def release_legal_hold(self, scope: ExperienceScope, experience_id: str) -> bool:
        return self._set_status(scope, experience_id, ExperienceRecordStatus.LEGAL_HOLD, ExperienceRecordStatus.TRUSTED)

    def status_of(self, scope: ExperienceScope, experience_id: str) -> ExperienceRecordStatus:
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
