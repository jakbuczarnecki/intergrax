# © Artur Czarnecki. All rights reserved.

"""Memory-owned consent registry contract for LAB experience publication (AHS-XP-03, W7D-7).

The Operator consent covers limited use and publication of qualified experience only in the isolated
LAB environment. A consent is a recorded fact owned by Memory: it is identified by ``consent_ref``,
bound to one tenant and workspace, revocable, and valid only while the process runs in the LAB
environment. A ``ExperiencePublicationGrant`` is the only proof a publisher may hold; registries are
its only issuers, and every use re-checks the record, so a revoked consent refuses further publication.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from intergrax.memory.contracts.trusted_experience import ExperienceMemoryError, ExperienceScope

__all__ = [
    "LAB_ENVIRONMENT_MARKER",
    "LAB_ENVIRONMENT_VALUE",
    "LAB_ISOLATION_MARKER",
    "LAB_ISOLATION_VALUE",
    "ExperienceConsentDenied",
    "ExperienceConsentRecord",
    "ExperienceConsentRegistryBase",
    "ExperienceConsentRegistryPort",
    "ExperienceEnvironment",
    "ExperiencePublicationGrant",
    "experience_environment_from_env",
]

# ``INTERGRAX_ENV=dev`` is the platform default (scaffold, compose, settings loader), so it alone does not
# make an isolated LAB. LAB needs the dedicated marker ``INTERGRAX_ADAS_LAB=1`` together with
# ``INTERGRAX_ENV=dev``; every other combination (unset, ``stage``, ``prod``, marker only) fails closed.
LAB_ENVIRONMENT_MARKER = "INTERGRAX_ENV"
LAB_ENVIRONMENT_VALUE = "dev"
LAB_ISOLATION_MARKER = "INTERGRAX_ADAS_LAB"
LAB_ISOLATION_VALUE = "1"


class ExperienceEnvironment(StrEnum):
    LAB = "lab"
    PRODUCTION = "production"


def experience_environment_from_env(environ: Mapping[str, str] | None = None) -> ExperienceEnvironment:
    source = os.environ if environ is None else environ
    env = (source.get(LAB_ENVIRONMENT_MARKER) or "").strip().lower()
    isolated = (source.get(LAB_ISOLATION_MARKER) or "").strip()
    lab = env == LAB_ENVIRONMENT_VALUE and isolated == LAB_ISOLATION_VALUE
    return ExperienceEnvironment.LAB if lab else ExperienceEnvironment.PRODUCTION


class ExperienceConsentDenied(ExperienceMemoryError):
    """No active LAB consent covers this publication; nothing was published."""


@dataclass(frozen=True, slots=True)
class ExperienceConsentRecord:
    consent_ref: str
    scope: ExperienceScope
    granted_by: str
    granted_at: datetime
    revoked_at: datetime | None = None


_ISSUER = object()


class ExperiencePublicationGrant:
    """Proof of an active LAB consent for one scope. Issued by a registry only; re-checked on every use."""

    __slots__ = ("_verify", "consent_ref", "scope")

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("a publication grant cannot be subclassed")

    def __init__(
        self,
        *,
        consent_ref: str,
        scope: ExperienceScope,
        verify: Callable[[str, ExperienceScope], None],
        issuer: object = None,
    ) -> None:
        if issuer is not _ISSUER:
            raise ExperienceConsentDenied("a publication grant is issued by a consent registry only")
        object.__setattr__(self, "consent_ref", consent_ref)
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "_verify", verify)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("a publication grant is immutable")

    def assert_active(self, scope: ExperienceScope) -> None:
        """Raise unless the consent is still active, recorded for exactly ``scope``, and the LAB marker holds."""
        if scope != self.scope:
            raise ExperienceConsentDenied("publication scope differs from the consent tenant and workspace")
        self._verify(self.consent_ref, scope)


class ExperienceConsentRegistryPort(Protocol):
    def record_consent(
        self, consent_ref: str, scope: ExperienceScope, *, granted_by: str
    ) -> ExperienceConsentRecord: ...

    def revoke(self, consent_ref: str, scope: ExperienceScope) -> bool: ...

    def authorize(self, consent_ref: str, scope: ExperienceScope) -> ExperiencePublicationGrant: ...


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ExperienceConsentRegistryBase(ABC):
    """Consent rules shared by every Memory backing; a backing supplies only storage."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
    ) -> None:
        self._clock = clock or _utc_now
        self._environment = environment

    @abstractmethod
    def _insert(self, record: ExperienceConsentRecord) -> bool:
        """Store a new record; False when the consent_ref exists (any state)."""

    @abstractmethod
    def _fetch(self, consent_ref: str) -> ExperienceConsentRecord | None: ...

    @abstractmethod
    def _mark_revoked(self, consent_ref: str, scope: ExperienceScope, at: datetime) -> bool:
        """Revoke an active record of exactly this scope; False when none."""

    def record_consent(self, consent_ref: str, scope: ExperienceScope, *, granted_by: str) -> ExperienceConsentRecord:
        if not consent_ref.strip() or not granted_by.strip():
            raise ExperienceConsentDenied("a consent needs a reference and the granting Operator")
        if self._environment() is not ExperienceEnvironment.LAB:
            raise ExperienceConsentDenied("a consent is recorded only in the LAB environment")
        record = ExperienceConsentRecord(consent_ref.strip(), scope, granted_by.strip(), self._clock())
        if not self._insert(record):
            raise ExperienceConsentDenied("consent reference already recorded; a revoked consent is not reinstated")
        return record

    def revoke(self, consent_ref: str, scope: ExperienceScope) -> bool:
        return self._mark_revoked(consent_ref.strip(), scope, self._clock())

    def authorize(self, consent_ref: str, scope: ExperienceScope) -> ExperiencePublicationGrant:
        ref = consent_ref.strip()
        self._verify(ref, scope)
        return ExperiencePublicationGrant(consent_ref=ref, scope=scope, verify=self._verify, issuer=_ISSUER)

    def _verify(self, consent_ref: str, scope: ExperienceScope) -> None:
        if self._environment() is not ExperienceEnvironment.LAB:
            raise ExperienceConsentDenied("experience publication is allowed only in the LAB environment")
        record = self._fetch(consent_ref)
        if record is None:
            raise ExperienceConsentDenied("no recorded Operator consent for this reference")
        if record.scope != scope:
            raise ExperienceConsentDenied("consent is recorded for another tenant or workspace")
        if record.revoked_at is not None:
            raise ExperienceConsentDenied("consent was revoked")
