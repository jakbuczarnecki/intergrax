# © Artur Czarnecki. All rights reserved.

"""Operation identity journal for ADAS promotion and rollback (AHE-W6-04, W6-05)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionConflictError,
    PromotionOperation,
    PromotionOperationState,
)


class PromotionOperationJournal(Protocol):
    def get(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation | None: ...

    def begin(self, operation: PromotionOperation) -> PromotionOperation:
        """Record a pending operation.

        A committed replay returns the stored record. A pending one has had no confirmed effect,
        so it takes the authority of the current attempt.
        """
        ...

    def commit(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation: ...


def _require_same_intent(stored: PromotionOperation, incoming: PromotionOperation) -> PromotionOperation:
    if (stored.request, stored.rollback_of) != (incoming.request, incoming.rollback_of):
        raise PromotionConflictError("operation identity reused with a different intent")
    return stored


def _committed(operation: PromotionOperation | None) -> PromotionOperation:
    if operation is None:
        raise PromotionConflictError("no operation to commit in this scope")
    return operation.model_copy(update={"state": PromotionOperationState.COMMITTED})


class InMemoryPromotionOperationJournal:
    def __init__(self) -> None:
        self._operations: dict[tuple[str, str, str], PromotionOperation] = {}

    def get(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation | None:
        return self._operations.get((tenant_id, workspace_id, operation_id))

    def begin(self, operation: PromotionOperation) -> PromotionOperation:
        key = (operation.request.tenant_id, operation.request.workspace_id, operation.operation_id)
        stored = _require_same_intent(self._operations.get(key, operation), operation)
        if stored.state is PromotionOperationState.PENDING:
            self._operations[key] = operation
        return self._operations[key]

    def commit(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation:
        committed = _committed(self.get(operation_id, tenant_id=tenant_id, workspace_id=workspace_id))
        self._operations[(tenant_id, workspace_id, operation_id)] = committed
        return committed


class SQLitePromotionOperationJournal:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS adas_promotion_operations ("
                "tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, operation_id TEXT NOT NULL, "
                "payload_json TEXT NOT NULL, PRIMARY KEY (tenant_id, workspace_id, operation_id))"
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def get(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM adas_promotion_operations "
                "WHERE tenant_id = ? AND workspace_id = ? AND operation_id = ?",
                (tenant_id, workspace_id, operation_id),
            ).fetchone()
        return None if row is None else PromotionOperation.model_validate_json(row[0])

    def begin(self, operation: PromotionOperation) -> PromotionOperation:
        scope = {"tenant_id": operation.request.tenant_id, "workspace_id": operation.request.workspace_id}
        with self._connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO adas_promotion_operations VALUES (?, ?, ?, ?)",
                (*scope.values(), operation.operation_id, operation.model_dump_json()),
            )
        stored = self.get(operation.operation_id, **scope)
        assert stored is not None  # inserted above or already present
        if _require_same_intent(stored, operation).state is not PromotionOperationState.PENDING:
            return stored
        with self._connection() as conn:
            conn.execute(
                "UPDATE adas_promotion_operations SET payload_json = ? "
                "WHERE tenant_id = ? AND workspace_id = ? AND operation_id = ?",
                (operation.model_dump_json(), *scope.values(), operation.operation_id),
            )
        return operation

    def commit(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation:
        committed = _committed(self.get(operation_id, tenant_id=tenant_id, workspace_id=workspace_id))
        with self._connection() as conn:
            conn.execute(
                "UPDATE adas_promotion_operations SET payload_json = ? "
                "WHERE tenant_id = ? AND workspace_id = ? AND operation_id = ?",
                (committed.model_dump_json(), tenant_id, workspace_id, operation_id),
            )
        return committed
