# © Artur Czarnecki. All rights reserved.

"""SQLite-backed Memory registry of Operator consents for LAB experience publication (AHS-XP-03).

Same Memory persistence mechanism as the other ``sqlite_*`` stores (stdlib ``sqlite3``). Consents and
their revocations survive a new instance; the shared connection is guarded by one lock.
``build_experience_consent_registry`` is the owner factory.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from intergrax.memory.contracts.experience_consent import (
    ExperienceConsentRecord,
    ExperienceConsentRegistryBase,
    ExperienceEnvironment,
    experience_environment_from_env,
)
from intergrax.memory.contracts.trusted_experience import ExperienceScope
from intergrax.memory.experience_consent_registry import InMemoryExperienceConsentRegistry

__all__ = [
    "SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION",
    "SQLiteExperienceConsentRegistry",
    "build_experience_consent_registry",
]

# Store container version kept in ``PRAGMA user_version``. A database created before the version existed reports 0
# and has the same table shape; it is adopted as version 1. Any other value is refused.
SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experience_consents (
    consent_ref TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL,
    granted_by TEXT NOT NULL, granted_at TEXT NOT NULL, revoked_at TEXT
);
"""


class SQLiteExperienceConsentRegistry(ExperienceConsentRegistryBase):
    def __init__(
        self,
        db_path: str,
        *,
        clock: Callable[[], datetime] | None = None,
        environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
    ) -> None:
        super().__init__(clock=clock, environment=environment)
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        with self._lock:
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION):
                self._conn.close()
                raise ValueError(
                    f"unsupported experience consent store version {version!r}; "
                    f"expected {SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION!r}"
                )
            self._conn.executescript(_SCHEMA)
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION}")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _insert(self, record: ExperienceConsentRecord) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO experience_consents VALUES (?, ?, ?, ?, ?, NULL)",
                (
                    record.consent_ref,
                    record.scope.tenant_id,
                    record.scope.workspace_id,
                    record.granted_by,
                    record.granted_at.isoformat(),
                ),
            )
        return cur.rowcount == 1

    def _fetch(self, consent_ref: str) -> ExperienceConsentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT tenant_id, workspace_id, granted_by, granted_at, revoked_at FROM experience_consents "
                "WHERE consent_ref=?",
                (consent_ref,),
            ).fetchone()
        if row is None:
            return None
        tenant, workspace, by, granted, revoked = row
        return ExperienceConsentRecord(
            consent_ref=consent_ref,
            scope=ExperienceScope(tenant, workspace),
            granted_by=by,
            granted_at=datetime.fromisoformat(granted),
            revoked_at=None if revoked is None else datetime.fromisoformat(revoked),
        )

    def _mark_revoked(self, consent_ref: str, scope: ExperienceScope, at: datetime) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE experience_consents SET revoked_at=? WHERE consent_ref=? AND tenant_id=? "
                "AND workspace_id=? AND revoked_at IS NULL",
                (at.isoformat(), consent_ref, scope.tenant_id, scope.workspace_id),
            )
        return cur.rowcount > 0


def build_experience_consent_registry(
    db_path: str | None = None,
    *,
    clock: Callable[[], datetime] | None = None,
    environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
) -> ExperienceConsentRegistryBase:
    """Owner factory: durable when ``db_path`` is given, else in memory."""
    if db_path is None:
        return InMemoryExperienceConsentRegistry(clock=clock, environment=environment)
    return SQLiteExperienceConsentRegistry(db_path, clock=clock, environment=environment)
