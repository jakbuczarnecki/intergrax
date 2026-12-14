# © Artur Czarnecki. All rights reserved.

"""SQLite-backed Memory persistence for trusted experience (AHS-XP-03).

Same Memory persistence mechanism as the other ``sqlite_*`` stores (stdlib ``sqlite3``). Records,
publication authorizations, publisher grants, legal holds and deletions survive a new instance.
Every statement is keyed by tenant and workspace.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from intergrax.memory.contracts.experience_consent import ExperienceEnvironment, experience_environment_from_env
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceOutcomeKind,
    ExperiencePublicationConflict,
    ExperiencePublicationRequest,
    ExperienceRecordStatus,
    ExperienceReference,
    ExperienceRetrievalQuery,
    ExperienceScope,
    PublicationAuthorization,
    TrustedExperienceRecord,
)
from intergrax.memory.trusted_experience_service import (
    authorization_for,
    select_references,
    validate_publication,
)

# Version of the ``payload_json`` column of ``trusted_experience``. Rows written before the version existed carry no
# ``schema_version`` key and are read as this version. They also predate the ``lab_only`` field (added after this
# store arrived), so the field shape is NOT the same: a payload without ``lab_only`` is read as LAB-only (see
# ``_decode``). Any other schema version value is refused.
SCHEMA_TRUSTED_EXPERIENCE_V1 = "trusted_experience.v1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trusted_experience (
    tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, experience_id TEXT NOT NULL,
    status TEXT NOT NULL, authorization_id TEXT NOT NULL, expires_at TEXT NOT NULL, payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, experience_id)
);
CREATE TABLE IF NOT EXISTS trusted_experience_tombstones (
    tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, experience_id TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, experience_id)
);
CREATE TABLE IF NOT EXISTS trusted_experience_grants (
    tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, publisher_id TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, publisher_id)
);
CREATE TABLE IF NOT EXISTS trusted_experience_authorizations (
    authorization_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL,
    publisher_id TEXT NOT NULL, experience_id TEXT NOT NULL, granted_at TEXT NOT NULL
);
"""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _encode(request: ExperiencePublicationRequest) -> str:
    data: dict[str, Any] = asdict(request)
    data["schema_version"] = SCHEMA_TRUSTED_EXPERIENCE_V1
    data["observed_at"] = request.observed_at.isoformat()
    data["retention"] = request.retention.total_seconds()
    data["outcome"] = request.outcome.value
    return json.dumps(data, sort_keys=True)


def _decode(payload: str) -> ExperiencePublicationRequest:
    d = json.loads(payload)
    if "schema_version" in d:
        version = d.pop("schema_version")
        if version != SCHEMA_TRUSTED_EXPERIENCE_V1:
            raise ValueError(
                f"unsupported trusted experience schema version {version!r}; expected {SCHEMA_TRUSTED_EXPERIENCE_V1!r}"
            )
    # Fail closed: a row without ``lab_only`` predates the field and its consent is unknown, so it must never take
    # the contract default False (that would return LAB evidence in PRODUCTION). LAB-only is read in LAB only.
    d.setdefault("lab_only", True)
    scope = ExperienceScope(**d.pop("scope"))
    for key in ("applicable_conditions", "evaluation_refs", "failure_modes", "limitations"):
        d[key] = tuple(d[key])
    d["observed_at"] = datetime.fromisoformat(d["observed_at"])
    d["retention"] = timedelta(seconds=d["retention"])
    d["outcome"] = ExperienceOutcomeKind(d["outcome"])
    return ExperiencePublicationRequest(scope=scope, **d)


class SQLiteTrustedExperienceService:
    """Memory-owned durable implementation of ``TrustedExperiencePort``."""

    def __init__(
        self,
        db_path: str,
        *,
        clock: Callable[[], datetime] = _utc_now,
        environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
    ) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._environment = environment
        # One connection is shared across threads (check_same_thread=False); every use holds this lock.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def grant_publisher(self, scope: ExperienceScope, publisher_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO trusted_experience_grants VALUES (?, ?, ?)",
                (scope.tenant_id, scope.workspace_id, publisher_id),
            )

    def publish(self, request: ExperiencePublicationRequest) -> PublicationAuthorization:
        with self._lock:
            return self._publish_locked(request)

    def _publish_locked(self, request: ExperiencePublicationRequest) -> PublicationAuthorization:
        granted = self._conn.execute(
            "SELECT 1 FROM trusted_experience_grants WHERE tenant_id=? AND workspace_id=? AND publisher_id=?",
            (request.scope.tenant_id, request.scope.workspace_id, request.publisher_id),
        ).fetchone()
        if granted is None:
            raise ExperienceAuthorizationDenied("publisher is not authorized for this tenant and workspace")
        validate_publication(request, environment=self._environment())
        auth = authorization_for(request, granted_at=self._clock())
        try:
            with self._conn:
                # One statement: refused when the id exists or was deleted; never replaces a record.
                cur = self._conn.execute(
                    "INSERT INTO trusted_experience SELECT ?, ?, ?, ?, ?, ?, ? WHERE NOT EXISTS ("
                    "SELECT 1 FROM trusted_experience_tombstones "
                    "WHERE tenant_id=? AND workspace_id=? AND experience_id=?)",
                    (
                        request.scope.tenant_id,
                        request.scope.workspace_id,
                        request.experience_id,
                        ExperienceRecordStatus.TRUSTED.value,
                        auth.authorization_id,
                        (request.observed_at + request.retention).isoformat(),
                        _encode(request),
                        request.scope.tenant_id,
                        request.scope.workspace_id,
                        request.experience_id,
                    ),
                )
                if cur.rowcount != 1:
                    raise ExperiencePublicationConflict("experience id was deleted in this scope; publication refused")
                self._conn.execute(
                    "INSERT OR IGNORE INTO trusted_experience_authorizations VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        auth.authorization_id,
                        auth.scope.tenant_id,
                        auth.scope.workspace_id,
                        auth.publisher_id,
                        auth.experience_id,
                        auth.granted_at.isoformat(),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ExperiencePublicationConflict(
                "experience id already exists in this scope; publication refused"
            ) from exc
        return auth

    def retrieve(self, query: ExperienceRetrievalQuery) -> tuple[ExperienceReference, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, authorization_id, expires_at, payload_json FROM trusted_experience "
                "WHERE tenant_id=? AND workspace_id=?",
                (query.scope.tenant_id, query.scope.workspace_id),
            ).fetchall()
        records = [
            TrustedExperienceRecord(
                request=_decode(payload),
                authorization_id=auth_id,
                status=ExperienceRecordStatus(status),
                expires_at=datetime.fromisoformat(expires),
            )
            for status, auth_id, expires, payload in rows
        ]
        return select_references(records, query, environment=self._environment(), now=self._clock())

    def delete(self, scope: ExperienceScope, experience_id: str, *, at: datetime) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM trusted_experience WHERE tenant_id=? AND workspace_id=? AND experience_id=? AND status=?",
                (scope.tenant_id, scope.workspace_id, experience_id, ExperienceRecordStatus.TRUSTED.value),
            )
            if cur.rowcount > 0:
                self._conn.execute(
                    "INSERT OR IGNORE INTO trusted_experience_tombstones VALUES (?, ?, ?)",
                    (scope.tenant_id, scope.workspace_id, experience_id),
                )
        return cur.rowcount > 0

    def place_legal_hold(self, scope: ExperienceScope, experience_id: str) -> bool:
        return self._set_status(scope, experience_id, ExperienceRecordStatus.TRUSTED, ExperienceRecordStatus.LEGAL_HOLD)

    def release_legal_hold(self, scope: ExperienceScope, experience_id: str) -> bool:
        return self._set_status(scope, experience_id, ExperienceRecordStatus.LEGAL_HOLD, ExperienceRecordStatus.TRUSTED)

    def _set_status(
        self, scope: ExperienceScope, experience_id: str, expected: ExperienceRecordStatus, new: ExperienceRecordStatus
    ) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE trusted_experience SET status=? WHERE tenant_id=? AND workspace_id=? "
                "AND experience_id=? AND status=?",
                (new.value, scope.tenant_id, scope.workspace_id, experience_id, expected.value),
            )
        return cur.rowcount > 0
