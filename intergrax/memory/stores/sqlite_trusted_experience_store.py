# © Artur Czarnecki. All rights reserved.

"""SQLite-backed Memory persistence for trusted experience (AHS-XP-03).

Same Memory persistence mechanism as the other ``sqlite_*`` stores (stdlib ``sqlite3``). Records,
publication authorizations, publisher grants, legal holds and deletions survive a new instance.
Every statement is keyed by tenant and workspace.

Rollback safety: records and typed permissions live in ``trusted_experience_records`` and
``trusted_experience_permissions``. Code older than typed permissions reads only ``trusted_experience`` and
``trusted_experience_grants``, which every open empties, so rolled-back code finds no grant and no record
(it denies; restore a backup to get the old data back). Rows it writes there are carried over at the next
open, and what is already held here wins: a record id is never overwritten, and a principal that has a
permission row, revoked ones included, gains nothing.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from intergrax.memory.contracts.experience_consent import ExperienceEnvironment, experience_environment_from_env
from intergrax.memory.contracts.experience_quality import (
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
    ExperienceWriteFailed,
)
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperienceMemoryError,
    ExperienceOutcomeKind,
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
    quality_state,
    screen_publication,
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
# Version of one row of the append-only ``trusted_experience_quality`` table; any other value is refused.
SCHEMA_TRUSTED_EXPERIENCE_QUALITY_V1 = "trusted_experience_quality.v1"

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
CREATE TABLE IF NOT EXISTS trusted_experience_records (
    tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, experience_id TEXT NOT NULL,
    status TEXT NOT NULL, authorization_id TEXT NOT NULL, expires_at TEXT NOT NULL, payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, experience_id)
);
CREATE TABLE IF NOT EXISTS trusted_experience_grants (
    tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, publisher_id TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, publisher_id)
);
CREATE TABLE IF NOT EXISTS trusted_experience_permissions (
    tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, principal_id TEXT NOT NULL,
    may_publish INTEGER NOT NULL, may_read INTEGER NOT NULL, may_administer INTEGER NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, principal_id)
);
CREATE TABLE IF NOT EXISTS trusted_experience_authorizations (
    authorization_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL,
    publisher_id TEXT NOT NULL, experience_id TEXT NOT NULL, granted_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trusted_experience_quality (
    tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, experience_id TEXT NOT NULL,
    schema_version TEXT NOT NULL, kind TEXT NOT NULL, reason_code TEXT NOT NULL, evidence_ref TEXT NOT NULL,
    confidence_ceiling REAL, at TEXT NOT NULL
);
"""


_PERMISSION_COLUMN = {
    ExperiencePermission.PUBLISH: "may_publish",
    ExperiencePermission.READ: "may_read",
    ExperiencePermission.ADMINISTER: "may_administer",
}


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
        provenance_verifier: ExperienceProvenanceVerifier | None = None,
        evaluator: ExperienceSafetyEvaluator | None = None,
        ranker: ExperienceRanker | None = None,
        retention_policy: ExperienceRetentionPolicy | None = None,
    ) -> None:
        self._verifier = provenance_verifier or StructuralProvenanceVerifier()
        self._evaluator = evaluator
        self._ranker = ranker
        self._retention = retention_policy or ExperienceRetentionPolicy()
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
        self._carry_over_legacy_rows()

    @property
    def provenance_verifier(self) -> ExperienceProvenanceVerifier:
        """The verifier every publication is checked with; a composition may refuse a weaker one."""
        return self._verifier

    def _carry_over_legacy_rows(self) -> None:
        """Move rows of the tables older code reads into the current ones, atomically and repeatably."""
        with self._write():
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(trusted_experience_grants)")}
            # A legacy row without permission columns means publish only.
            typed = "may_publish" in columns
            flags = "may_publish, may_read, may_administer" if typed else "1, 0, 0"
            self._conn.execute(
                "INSERT OR IGNORE INTO trusted_experience_permissions "
                f"SELECT tenant_id, workspace_id, publisher_id, {flags} FROM trusted_experience_grants"
            )
            self._conn.execute("INSERT OR IGNORE INTO trusted_experience_records SELECT * FROM trusted_experience")
            self._conn.execute("DELETE FROM trusted_experience")
            self._conn.execute("DELETE FROM trusted_experience_grants")
            if typed:
                # Restore the three-column shape, so that rolled-back code can still write its own grants.
                for column in ("may_publish", "may_read", "may_administer"):
                    self._conn.execute(f"ALTER TABLE trusted_experience_grants DROP COLUMN {column}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _write(self) -> Iterator[None]:
        """One locked write transaction; a failed write is reported as ``ExperienceWriteFailed``.

        The write lock is taken up front, so what a block reads cannot be changed by another
        connection before the block writes.
        """
        try:
            with self._lock, self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                yield
        except sqlite3.IntegrityError:
            raise
        except sqlite3.Error as exc:
            raise ExperienceWriteFailed(f"experience write failed: {type(exc).__name__}") from exc

    def grant(self, scope: ExperienceScope, principal_id: str, permission: ExperiencePermission) -> None:
        key = (scope.tenant_id, scope.workspace_id, require_caller(principal_id))
        column = _PERMISSION_COLUMN[permission]
        with self._write():
            self._conn.execute(
                "INSERT OR IGNORE INTO trusted_experience_permissions "
                "(tenant_id, workspace_id, principal_id, may_publish, may_read, may_administer) "
                "VALUES (?, ?, ?, 0, 0, 0)",
                key,
            )
            self._conn.execute(
                f"UPDATE trusted_experience_permissions SET {column}=1 "
                "WHERE tenant_id=? AND workspace_id=? AND principal_id=?",
                key,
            )

    def grant_publisher(self, scope: ExperienceScope, publisher_id: str) -> None:
        self.grant(scope, publisher_id, ExperiencePermission.PUBLISH)

    def revoke(self, scope: ExperienceScope, principal_id: str, permission: ExperiencePermission) -> bool:
        column = _PERMISSION_COLUMN[permission]
        with self._write():
            cur = self._conn.execute(
                f"UPDATE trusted_experience_permissions SET {column}=0 "
                f"WHERE tenant_id=? AND workspace_id=? AND principal_id=? AND {column}=1",
                (scope.tenant_id, scope.workspace_id, principal_id),
            )
        return cur.rowcount > 0

    def _require_locked(self, scope: ExperienceScope, caller_id: str, permission: ExperiencePermission) -> None:
        caller = require_caller(caller_id)
        granted = self._conn.execute(
            "SELECT 1 FROM trusted_experience_permissions "
            f"WHERE tenant_id=? AND workspace_id=? AND principal_id=? AND {_PERMISSION_COLUMN[permission]}=1",
            (scope.tenant_id, scope.workspace_id, caller),
        ).fetchone()
        if granted is None:
            raise ExperienceAuthorizationDenied(
                f"caller holds no {permission.value} grant for this tenant and workspace"
            )

    def _require(self, scope: ExperienceScope, caller_id: str, permission: ExperiencePermission) -> None:
        try:
            with self._lock:
                self._require_locked(scope, caller_id, permission)
        except sqlite3.Error as exc:
            raise ExperienceMemoryError(f"experience grant read failed: {type(exc).__name__}") from exc

    def publish(self, request: ExperiencePublicationRequest) -> PublicationAuthorization:
        try:
            with self._lock:
                return self._publish_locked(request)
        except sqlite3.Error as exc:
            raise ExperienceWriteFailed(f"experience write failed: {type(exc).__name__}") from exc

    def _publish_locked(self, request: ExperiencePublicationRequest) -> PublicationAuthorization:
        self._require_locked(request.scope, request.publisher_id, ExperiencePermission.PUBLISH)
        validate_publication(request, environment=self._environment())
        stored, events = screen_publication(
            request, verifier=self._verifier, evaluator=self._evaluator, at=self._clock()
        )
        auth = replace(
            authorization_for(stored, granted_at=self._clock()),
            quarantined=quality_state(events).quarantined,
        )
        try:
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                # Checked again with the write: a grant revoked by another connection stores nothing.
                self._require_locked(request.scope, request.publisher_id, ExperiencePermission.PUBLISH)
                # One statement: refused when the id exists or was deleted; never replaces a record.
                cur = self._conn.execute(
                    "INSERT INTO trusted_experience_records SELECT ?, ?, ?, ?, ?, ?, ? WHERE NOT EXISTS ("
                    "SELECT 1 FROM trusted_experience_tombstones "
                    "WHERE tenant_id=? AND workspace_id=? AND experience_id=?)",
                    (
                        request.scope.tenant_id,
                        request.scope.workspace_id,
                        request.experience_id,
                        ExperienceRecordStatus.TRUSTED.value,
                        auth.authorization_id,
                        (stored.observed_at + self._retention.effective(stored)).isoformat(),
                        _encode(stored),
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
                for event in events:
                    self._insert_event(stored.scope, stored.experience_id, event)
        except sqlite3.IntegrityError as exc:
            raise ExperiencePublicationConflict(
                "experience id already exists in this scope; publication refused"
            ) from exc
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

    def delete(self, scope: ExperienceScope, experience_id: str, *, at: datetime, caller_id: str) -> bool:
        with self._write():
            self._require_locked(scope, caller_id, ExperiencePermission.ADMINISTER)
            return self._delete_locked(scope, experience_id)

    def quarantine(self, scope: ExperienceScope, experience_id: str, *, reason_code: str, caller_id: str) -> bool:
        self._require(scope, caller_id, ExperiencePermission.ADMINISTER)
        if not reason_code.strip():
            raise ExperienceMemoryError("a quarantine needs a reason code")
        return self._append_event(
            scope,
            experience_id,
            ExperienceQualityEvent(ExperienceQualityEventKind.QUARANTINE, reason_code, self._clock()),
            caller_id=caller_id,
        )

    def demote(
        self, scope: ExperienceScope, experience_id: str, demotion: ExperienceDemotion, *, caller_id: str
    ) -> bool:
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
            caller_id=caller_id,
        )

    def quality_of(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> ExperienceQualityState:
        self._require(scope, caller_id, ExperiencePermission.READ)
        return self._snapshot(scope)[1].get(experience_id, ExperienceQualityState())

    def contradictions(self, scope: ExperienceScope, *, caller_id: str) -> tuple[ExperienceContradiction, ...]:
        self._require(scope, caller_id, ExperiencePermission.READ)
        records, quality = self._snapshot(scope)
        return find_contradictions(records, quality, now=self._clock())

    def compact(self, scope: ExperienceScope, *, caller_id: str) -> ExperienceCompactionReport:
        """Remove records past retention (Memory's clock); a held record is kept and reported."""
        now = self._clock()
        return self._remove(scope, lambda expires_at: now >= expires_at, caller_id=caller_id)

    def purge_scope(self, scope: ExperienceScope, *, caller_id: str) -> ExperienceCompactionReport:
        """Tenant/workspace deletion workflow: everything not on legal hold is deleted, quality data included.

        Publication authorizations and tombstones are kept on purpose as the audit trail: they hold
        identifiers (scope, publisher, experience id, time) and no experience content.
        """
        return self._remove(scope, lambda expires_at: True, caller_id=caller_id)

    def _remove(
        self, scope: ExperienceScope, selected: Callable[[datetime], bool], *, caller_id: str
    ) -> ExperienceCompactionReport:
        """Select by expiry and delete in one write transaction."""
        removed: list[str] = []
        held: list[str] = []
        with self._write():
            self._require_locked(scope, caller_id, ExperiencePermission.ADMINISTER)
            rows = self._conn.execute(
                "SELECT experience_id, expires_at FROM trusted_experience_records WHERE tenant_id=? AND workspace_id=?",
                (scope.tenant_id, scope.workspace_id),
            ).fetchall()
            for eid, expires in rows:
                if not selected(datetime.fromisoformat(expires)):
                    continue
                if self._delete_locked(scope, eid):
                    removed.append(eid)
                else:
                    held.append(eid)
        return ExperienceCompactionReport(tuple(sorted(removed)), tuple(sorted(held)))

    def _delete_locked(self, scope: ExperienceScope, experience_id: str) -> bool:
        cur = self._conn.execute(
            "DELETE FROM trusted_experience_records "
            "WHERE tenant_id=? AND workspace_id=? AND experience_id=? AND status=?",
            (scope.tenant_id, scope.workspace_id, experience_id, ExperienceRecordStatus.TRUSTED.value),
        )
        if cur.rowcount > 0:
            self._conn.execute(
                "INSERT OR IGNORE INTO trusted_experience_tombstones VALUES (?, ?, ?)",
                (scope.tenant_id, scope.workspace_id, experience_id),
            )
            self._conn.execute(
                "DELETE FROM trusted_experience_quality WHERE tenant_id=? AND workspace_id=? AND experience_id=?",
                (scope.tenant_id, scope.workspace_id, experience_id),
            )
        return cur.rowcount > 0

    def _snapshot(
        self, scope: ExperienceScope
    ) -> tuple[list[TrustedExperienceRecord], dict[str, ExperienceQualityState]]:
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT status, authorization_id, expires_at, payload_json FROM trusted_experience_records "
                    "WHERE tenant_id=? AND workspace_id=?",
                    (scope.tenant_id, scope.workspace_id),
                ).fetchall()
                event_rows = self._conn.execute(
                    "SELECT experience_id, schema_version, kind, reason_code, evidence_ref, confidence_ceiling, at "
                    "FROM trusted_experience_quality WHERE tenant_id=? AND workspace_id=? ORDER BY rowid",
                    (scope.tenant_id, scope.workspace_id),
                ).fetchall()
        except sqlite3.Error as exc:
            raise ExperienceMemoryError(f"experience read failed: {type(exc).__name__}") from exc
        records = [
            TrustedExperienceRecord(
                request=_decode(payload),
                authorization_id=auth_id,
                status=ExperienceRecordStatus(status),
                expires_at=datetime.fromisoformat(expires),
            )
            for status, auth_id, expires, payload in rows
        ]
        events: dict[str, list[ExperienceQualityEvent]] = {}
        for eid, version, kind, reason, evidence, ceiling, at in event_rows:
            if version != SCHEMA_TRUSTED_EXPERIENCE_QUALITY_V1:
                raise ExperienceMemoryError(f"unsupported experience quality schema version {version!r}")
            events.setdefault(eid, []).append(
                ExperienceQualityEvent(
                    ExperienceQualityEventKind(kind), reason, datetime.fromisoformat(at), evidence, ceiling
                )
            )
        return records, {eid: quality_state(items) for eid, items in events.items()}

    def _append_event(
        self, scope: ExperienceScope, experience_id: str, event: ExperienceQualityEvent, *, caller_id: str
    ) -> bool:
        with self._write():
            self._require_locked(scope, caller_id, ExperiencePermission.ADMINISTER)
            known = self._conn.execute(
                "SELECT 1 FROM trusted_experience_records WHERE tenant_id=? AND workspace_id=? AND experience_id=?",
                (scope.tenant_id, scope.workspace_id, experience_id),
            ).fetchone()
            if known is None:
                return False
            self._insert_event(scope, experience_id, event)
        return True

    def _insert_event(self, scope: ExperienceScope, experience_id: str, event: ExperienceQualityEvent) -> None:
        self._conn.execute(
            "INSERT INTO trusted_experience_quality VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                scope.tenant_id,
                scope.workspace_id,
                experience_id,
                SCHEMA_TRUSTED_EXPERIENCE_QUALITY_V1,
                event.kind.value,
                event.reason_code,
                event.evidence_ref,
                event.confidence_ceiling,
                event.at.isoformat(),
            ),
        )

    def place_legal_hold(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> bool:
        return self._set_status(
            scope, experience_id, ExperienceRecordStatus.TRUSTED, ExperienceRecordStatus.LEGAL_HOLD, caller_id=caller_id
        )

    def release_legal_hold(self, scope: ExperienceScope, experience_id: str, *, caller_id: str) -> bool:
        return self._set_status(
            scope, experience_id, ExperienceRecordStatus.LEGAL_HOLD, ExperienceRecordStatus.TRUSTED, caller_id=caller_id
        )

    def _set_status(
        self,
        scope: ExperienceScope,
        experience_id: str,
        expected: ExperienceRecordStatus,
        new: ExperienceRecordStatus,
        *,
        caller_id: str,
    ) -> bool:
        with self._write():
            self._require_locked(scope, caller_id, ExperiencePermission.ADMINISTER)
            cur = self._conn.execute(
                "UPDATE trusted_experience_records SET status=? WHERE tenant_id=? AND workspace_id=? "
                "AND experience_id=? AND status=?",
                (new.value, scope.tenant_id, scope.workspace_id, experience_id, expected.value),
            )
        return cur.rowcount > 0
