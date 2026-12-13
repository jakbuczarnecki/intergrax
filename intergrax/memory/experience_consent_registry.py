# © Artur Czarnecki. All rights reserved.

"""In-memory Memory-owned registry of Operator consents for LAB experience publication (AHS-XP-03)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime

from intergrax.memory.contracts.experience_consent import (
    ExperienceConsentRecord,
    ExperienceConsentRegistryBase,
    ExperienceEnvironment,
    experience_environment_from_env,
)
from intergrax.memory.contracts.trusted_experience import ExperienceScope

__all__ = ["InMemoryExperienceConsentRegistry"]


class InMemoryExperienceConsentRegistry(ExperienceConsentRegistryBase):
    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
    ) -> None:
        super().__init__(clock=clock, environment=environment)
        self._records: dict[str, ExperienceConsentRecord] = {}
        self._lock = threading.Lock()

    def _insert(self, record: ExperienceConsentRecord) -> bool:
        with self._lock:
            if record.consent_ref in self._records:
                return False
            self._records[record.consent_ref] = record
            return True

    def _fetch(self, consent_ref: str) -> ExperienceConsentRecord | None:
        with self._lock:
            return self._records.get(consent_ref)

    def _mark_revoked(self, consent_ref: str, scope: ExperienceScope, at: datetime) -> bool:
        with self._lock:
            record = self._records.get(consent_ref)
            if record is None or record.scope != scope or record.revoked_at is not None:
                return False
            self._records[consent_ref] = replace(record, revoked_at=at)
            return True
