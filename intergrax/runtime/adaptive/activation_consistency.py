# © Artur Czarnecki. All rights reserved.

"""AHI activation consistency: operation identity, idempotency and restart reconciliation (AHS-XP-06).

An activation (apply or rollback) is recorded as an operation before the pointer swap and completed in
the same transaction as the swap. A repeated operation identity is idempotent; the same identity with
different parameters is refused; an operation left pending by a crash is reconciled against the active
pointer on restart. Stale expected versions stay refused by the pointer compare-and-set.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.profile_pointer_store import ProfileActivePointer


class ActivationOperationKind(StrEnum):
    APPLY = "apply"
    ROLLBACK = "rollback"


class ActivationOperationState(StrEnum):
    PENDING = "pending"
    COMMITTED = "committed"
    ABORTED = "aborted"


class ActivationOperationConflictError(Exception):
    """An operation identity was reused with different parameters, or is unknown (fail closed)."""


class ActivationOperation(BaseModel):
    """One recorded activation: identity, scope, expected and new version, state, result."""

    model_config = ConfigDict(extra="forbid")

    operation_id: str
    kind: ActivationOperationKind
    tenant_id: str
    task_class: str
    artifact_type: ProfileArtifactType
    target_version_id: str | None = None
    """New version for apply; ``None`` for rollback (the new version is the recorded previous one)."""
    expected_active_version_id: str | None = None
    state: ActivationOperationState = ActivationOperationState.PENDING
    result: ProfileActivePointer | None = None
    detail: str = ""

    def fingerprint(self) -> tuple[str, str, str, str, str | None, str | None]:
        return (
            self.kind.value,
            self.tenant_id,
            self.task_class,
            self.artifact_type.value,
            self.target_version_id,
            self.expected_active_version_id,
        )


class ActivationReconciliation(BaseModel):
    """Restart reconciliation outcome for one pending operation."""

    model_config = ConfigDict(extra="forbid")

    operation_id: str
    outcome: ActivationOperationState
    consistent: bool
    detail: str = ""


def validate_operation_id(operation_id: str) -> str:
    if not operation_id or not operation_id.strip():
        raise ActivationOperationConflictError("operation_id must be non-empty")
    return operation_id


def require_matching_operation(
    existing: ActivationOperation | None,
    *,
    operation_id: str,
    fingerprint: tuple[str, str, str, str, str | None, str | None],
) -> ActivationOperation:
    """Fail closed: the operation must have been begun and match the commit parameters."""
    if existing is None:
        raise ActivationOperationConflictError(f"Unknown activation operation: {operation_id!r}")
    if existing.fingerprint() != fingerprint:
        raise ActivationOperationConflictError(
            f"Activation operation {operation_id!r} reused with different parameters"
        )
    return existing


def begin_resolution(
    existing: ActivationOperation | None,
    operation: ActivationOperation,
) -> ActivationOperation:
    """Return the record to persist for ``begin``: new, replayed, or re-armed after an abort."""
    if existing is None:
        return operation.model_copy(update={"state": ActivationOperationState.PENDING, "result": None})
    if existing.fingerprint() != operation.fingerprint():
        raise ActivationOperationConflictError(
            f"Activation operation {operation.operation_id!r} reused with different parameters"
        )
    if existing.state == ActivationOperationState.ABORTED:
        return existing.model_copy(update={"state": ActivationOperationState.PENDING, "detail": ""})
    return existing


def reconcile_operation(
    operation: ActivationOperation,
    *,
    pointer: ProfileActivePointer | None,
    active_status_ok: bool,
    atomic_commit: bool = False,
) -> tuple[ActivationReconciliation, ActivationOperation]:
    """Resolve one pending operation against the active pointer after a restart.

    With ``atomic_commit`` (SQLite) the swap and the completion are one transaction, so a pending operation
    never swapped: it is aborted, or superseded when the pointer moved elsewhere. Without it, the pointer at
    the recorded new version (reached from the expected one) shows the swap happened (committed).
    """
    actual = pointer.active_version_id if pointer is not None else None
    # Both kinds require the pointer at the recorded new version, reached from the expected one. A rollback
    # target is recorded at begin, so a later activation cannot be mistaken for the rollback.
    swapped = (
        not atomic_commit
        and pointer is not None
        and actual == operation.target_version_id
        and pointer.previous_version_id == operation.expected_active_version_id
    )
    if swapped:
        state = ActivationOperationState.COMMITTED
        detail = "pointer already at the new version"
        resolved = operation.model_copy(update={"state": state, "result": pointer, "detail": detail})
        consistent = active_status_ok
    else:
        state = ActivationOperationState.ABORTED
        if actual == operation.expected_active_version_id:
            detail = "pointer still at the expected version; activation did not happen"
        else:
            detail = "pointer moved elsewhere; operation superseded"
        resolved = operation.model_copy(update={"state": state, "detail": detail})
        consistent = active_status_ok
    return (
        ActivationReconciliation(
            operation_id=operation.operation_id,
            outcome=state,
            consistent=consistent,
            detail=detail,
        ),
        resolved,
    )
