# © Artur Czarnecki. All rights reserved.

"""Operation identity journal for ADAS promotion and rollback (AHE-W6-04, W6-05)."""

from __future__ import annotations

import json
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

SCHEMA_ADAS_PROMOTION_OPERATION_V1 = "adas_promotion_operation.v1"


def _encode(model: PromotionOperation) -> str:
    """Stored form: the record body plus the ``schema_version`` key."""
    return json.dumps({"schema_version": SCHEMA_ADAS_PROMOTION_OPERATION_V1, **json.loads(model.model_dump_json())})


def _decode(payload: str) -> PromotionOperation:
    """A row without the ``schema_version`` key was written before versioning and is read as it is."""
    data = json.loads(payload)
    if isinstance(data, dict) and "schema_version" in data:
        version = data.pop("schema_version")
        if version != SCHEMA_ADAS_PROMOTION_OPERATION_V1:
            raise PromotionConflictError(
                f"unsupported promotion operation schema version {version!r}; "
                f"expected {SCHEMA_ADAS_PROMOTION_OPERATION_V1!r}"
            )
        payload = json.dumps(data)
    return PromotionOperation.model_validate_json(payload)


class PromotionOperationJournal(Protocol):
    def get(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation | None: ...

    def begin(self, operation: PromotionOperation) -> PromotionOperation:
        """Record a pending operation.

        One operation owns one effect (stage of a candidate version, or rollback of an
        activation); a second operation id for the same effect is refused, so an applied effect
        is only ever reconciled by the operation that claimed it. A committed replay returns the
        stored record. A pending one has had no confirmed effect,
        so it takes the authority of the current attempt.
        """
        ...

    def commit(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation: ...


def _require_same_intent(stored: PromotionOperation, incoming: PromotionOperation) -> PromotionOperation:
    if (stored.request, stored.rollback_of) != (incoming.request, incoming.rollback_of):
        raise PromotionConflictError("operation identity reused with a different intent")
    return stored


def _effect_slot(operation: PromotionOperation) -> str:
    if operation.rollback_of is not None:
        return f"rollback:{operation.rollback_of}"
    return f"{operation.request.stage.value}:{operation.request.target_version_id}"


def _slot_taken() -> PromotionConflictError:
    return PromotionConflictError("another operation already owns this effect")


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
        if key not in self._operations and any(
            other[:2] == key[:2] and _effect_slot(held) == _effect_slot(operation)
            for other, held in self._operations.items()
        ):
            raise _slot_taken()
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
                "effect_slot TEXT NOT NULL, payload_json TEXT NOT NULL, "
                "PRIMARY KEY (tenant_id, workspace_id, operation_id), "
                "UNIQUE (tenant_id, workspace_id, effect_slot))"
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
        return None if row is None else _decode(row[0])

    def begin(self, operation: PromotionOperation) -> PromotionOperation:
        scope = {"tenant_id": operation.request.tenant_id, "workspace_id": operation.request.workspace_id}
        with self._connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO adas_promotion_operations VALUES (?, ?, ?, ?, ?)",
                (*scope.values(), operation.operation_id, _effect_slot(operation), _encode(operation)),
            )
        stored = self.get(operation.operation_id, **scope)
        if stored is None:
            raise _slot_taken()
        _require_same_intent(stored, operation)
        with self._connection() as conn:
            # Conditional: a concurrent commit is never overwritten with a pending record.
            conn.execute(
                "UPDATE adas_promotion_operations SET payload_json = ? "
                "WHERE tenant_id = ? AND workspace_id = ? AND operation_id = ? "
                "AND json_extract(payload_json, '$.state') = ?",
                (
                    _encode(operation),
                    *scope.values(),
                    operation.operation_id,
                    PromotionOperationState.PENDING.value,
                ),
            )
        current = self.get(operation.operation_id, **scope)
        assert current is not None  # read above and never deleted
        return current

    def commit(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation:
        committed = _committed(self.get(operation_id, tenant_id=tenant_id, workspace_id=workspace_id))
        with self._connection() as conn:
            conn.execute(
                "UPDATE adas_promotion_operations SET payload_json = ? "
                "WHERE tenant_id = ? AND workspace_id = ? AND operation_id = ?",
                (_encode(committed), tenant_id, workspace_id, operation_id),
            )
        return committed
