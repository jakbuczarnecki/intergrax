# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Durable SQLite implementation of the Governance stage approval store (AHS-XP-07).

Only a hash of the reference is stored. A reference without a stored record, in another scope,
past its timeout or revoked is refused; a restart (new instance over the same file) keeps records.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta

from intergrax.runtime.governance.contracts.stage_approval import (
    StageApproval,
    StageApprovalError,
    StageApprovalGrant,
    StageApprovalRefusal,
    StageApprovalRefusedError,
    StageApprovalScope,
    StageApprovalStage,
    StageApprovalStorePort,
)


def _same_person(first: str, second: str) -> bool:
    """Identity comparison for the self-approval refusal only (trim, NFKC, casefold).

    It can only refuse more than an exact comparison; stored identities stay as given.
    """

    def _fold(value: str) -> str:
        return unicodedata.normalize("NFKC", value).strip().casefold()

    return _fold(first) == _fold(second)


DEFAULT_APPROVAL_TIMEOUT = timedelta(hours=24)
MAX_APPROVAL_TIMEOUT = timedelta(days=7)

_COLUMNS = (
    "tenant_id, workspace_id, artifact_id, version_id, stage, "
    "approver_id, requested_by, granted_at, expires_at, revoked"
)


def _digest(reference: str) -> str:
    return hashlib.sha256(reference.encode("utf-8")).hexdigest()


class SQLiteStageApprovalStore(StageApprovalStorePort):
    def __init__(self, db_path: str) -> None:
        path = db_path.strip()
        if not path or path == ":memory:" or path.lower().startswith("file:"):
            raise ValueError("db_path must be an explicit on-disk database file path")
        self._db_path = db_path
        with self._connection() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS governance_stage_approvals ("
                "reference_digest TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, "
                "workspace_id TEXT NOT NULL, artifact_id TEXT NOT NULL, version_id TEXT NOT NULL, "
                "stage TEXT NOT NULL, approver_id TEXT NOT NULL, requested_by TEXT NOT NULL, "
                "granted_at TEXT NOT NULL, expires_at TEXT NOT NULL, "
                "revoked INTEGER NOT NULL DEFAULT 0)"
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._db_path)) as conn:
            conn.execute("PRAGMA synchronous=FULL;")
            with conn:
                yield conn

    def grant(
        self,
        scope: StageApprovalScope,
        *,
        approver_id: str,
        requested_by: str,
        timeout: timedelta | None = None,
        now: datetime | None = None,
    ) -> StageApprovalGrant:
        if not approver_id.strip() or not requested_by.strip():
            raise StageApprovalError("approver and requester must be non-empty")
        if approver_id == requested_by or _same_person(approver_id, requested_by):
            raise StageApprovalError("self-approval is not allowed")
        effective = DEFAULT_APPROVAL_TIMEOUT if timeout is None else timeout
        if effective <= timedelta(0) or effective > MAX_APPROVAL_TIMEOUT:
            raise StageApprovalError("approval timeout must be positive and within the maximum")
        granted_at = now or datetime.now(UTC)
        approval = StageApproval(
            scope=scope,
            approver_id=approver_id,
            requested_by=requested_by,
            granted_at=granted_at,
            expires_at=granted_at + effective,
        )
        reference = secrets.token_urlsafe(32)
        with self._connection() as conn:
            conn.execute(
                f"INSERT INTO governance_stage_approvals (reference_digest, {_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (
                    _digest(reference),
                    scope.tenant_id,
                    scope.workspace_id,
                    scope.artifact_id,
                    scope.version_id,
                    scope.stage.value,
                    approver_id,
                    requested_by,
                    approval.granted_at.isoformat(),
                    approval.expires_at.isoformat(),
                ),
            )
        return StageApprovalGrant(reference=reference, approval=approval)

    def _load(self, reference: str) -> tuple[StageApproval, bool] | None:
        with self._connection() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM governance_stage_approvals WHERE reference_digest = ?",
                (_digest(reference),),
            ).fetchone()
        if row is None:
            return None
        scope = StageApprovalScope(
            tenant_id=row[0],
            workspace_id=row[1],
            artifact_id=row[2],
            version_id=row[3],
            stage=StageApprovalStage(row[4]),
        )
        approval = StageApproval(
            scope=scope,
            approver_id=row[5],
            requested_by=row[6],
            granted_at=datetime.fromisoformat(row[7]),
            expires_at=datetime.fromisoformat(row[8]),
        )
        return approval, bool(row[9])

    def verify(
        self,
        reference: str,
        scope: StageApprovalScope,
        *,
        now: datetime | None = None,
    ) -> StageApproval:
        loaded = self._load(reference) if reference else None
        if loaded is None:
            raise StageApprovalRefusedError(StageApprovalRefusal.UNKNOWN_REFERENCE)
        approval, revoked = loaded
        if approval.scope != scope:
            raise StageApprovalRefusedError(StageApprovalRefusal.SCOPE_MISMATCH)
        if revoked:
            raise StageApprovalRefusedError(StageApprovalRefusal.REVOKED)
        if (now or datetime.now(UTC)) >= approval.expires_at:
            raise StageApprovalRefusedError(StageApprovalRefusal.EXPIRED)
        return approval

    def revoke(self, reference: str, scope: StageApprovalScope) -> None:
        loaded = self._load(reference) if reference else None
        if loaded is None:
            raise StageApprovalRefusedError(StageApprovalRefusal.UNKNOWN_REFERENCE)
        if loaded[0].scope != scope:
            raise StageApprovalRefusedError(StageApprovalRefusal.SCOPE_MISMATCH)
        with self._connection() as conn:
            conn.execute(
                "UPDATE governance_stage_approvals SET revoked = 1 WHERE reference_digest = ?",
                (_digest(reference),),
            )
