# © Artur Czarnecki. All rights reserved.

"""Durable record of Governance promotion decisions (AHE-W6-01).

Only a Governance adapter writes here; ADAS reads through ``PromotionAuthorityPort``. Records are
immutable and revocation is permanent, so a restart never revives a withdrawn approval.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
    PromotionApproval,
    PromotionApprovalError,
    PromotionAuthorityPort,
)

SCHEMA_ADAS_PROMOTION_APPROVAL_V1 = "adas_promotion_approval.v1"


def _encode(model: PromotionApproval) -> str:
    """Stored form: the record body plus the ``schema_version`` key."""
    return json.dumps({"schema_version": SCHEMA_ADAS_PROMOTION_APPROVAL_V1, **json.loads(model.model_dump_json())})


def _decode(payload: str) -> PromotionApproval:
    """A row without the ``schema_version`` key was written before versioning and is read as it is."""
    data = json.loads(payload)
    if isinstance(data, dict) and "schema_version" in data:
        version = data.pop("schema_version")
        if version != SCHEMA_ADAS_PROMOTION_APPROVAL_V1:
            raise PromotionApprovalError(
                f"unsupported promotion approval schema version {version!r}; "
                f"expected {SCHEMA_ADAS_PROMOTION_APPROVAL_V1!r}"
            )
        payload = json.dumps(data)
    return PromotionApproval.model_validate_json(payload)


class PromotionApprovalRecordPort(PromotionAuthorityPort, Protocol):
    """Typed port of a Governance adapter."""

    def record(self, approval: PromotionApproval) -> None: ...

    def revoke(self, approval_id: str, *, tenant_id: str, workspace_id: str) -> None: ...


class SQLitePromotionApprovalStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS adas_promotion_approvals ("
                "tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, approval_id TEXT NOT NULL, "
                "operation_id TEXT NOT NULL, payload_json TEXT NOT NULL, "
                "revoked INTEGER NOT NULL DEFAULT 0, "
                "PRIMARY KEY (tenant_id, workspace_id, approval_id))"
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def record(self, approval: PromotionApproval) -> None:
        key = (approval.tenant_id, approval.workspace_id, approval.approval_id)
        with self._connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO adas_promotion_approvals "
                "(tenant_id, workspace_id, approval_id, operation_id, payload_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (*key, approval.operation_id, _encode(approval)),
            )
            stored = conn.execute(
                "SELECT payload_json FROM adas_promotion_approvals "
                "WHERE tenant_id = ? AND workspace_id = ? AND approval_id = ?",
                key,
            ).fetchone()
        if _decode(stored[0]) != approval:
            raise PromotionApprovalError("approval identity reused with different content")

    def revoke(self, approval_id: str, *, tenant_id: str, workspace_id: str) -> None:
        with self._connection() as conn:
            changed = conn.execute(
                "UPDATE adas_promotion_approvals SET revoked = 1 "
                "WHERE tenant_id = ? AND workspace_id = ? AND approval_id = ?",
                (tenant_id, workspace_id, approval_id),
            )
        if changed.rowcount == 0:
            raise PromotionApprovalError("no approval to revoke in this scope")

    def approval_for(self, request: AgentCandidatePromotionRequest) -> PromotionApproval | None:
        """The unrevoked approval of exactly this request that expires last.

        Expiry is checked by the promotion bridge.
        """
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM adas_promotion_approvals "
                "WHERE tenant_id = ? AND workspace_id = ? AND operation_id = ? AND revoked = 0",
                (request.tenant_id, request.workspace_id, request.operation_id),
            ).fetchall()
        approvals = [_decode(row[0]) for row in rows]
        return max(approvals, key=lambda item: item.expires_at, default=None)
