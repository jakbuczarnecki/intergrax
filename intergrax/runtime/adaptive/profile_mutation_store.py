# © Artur Czarnecki. All rights reserved.

"""Atomic AHI profile apply/rollback persistence (CLA-CPM-AHI Option A+)."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Protocol

from intergrax.runtime.adaptive.activation_consistency import (
    ActivationOperation,
    ActivationOperationConflictError,
    ActivationOperationKind,
    ActivationOperationState,
    ActivationReconciliation,
    begin_resolution,
    reconcile_operation,
    require_matching_operation,
    validate_operation_id,
)
from intergrax.runtime.adaptive.contracts import (
    ProfileArtifactType,
    ProfileVersionRecord,
    ProfileVersionStatus,
)
from intergrax.runtime.adaptive.profile_lifecycle import (
    validate_profile_transition,
)
from intergrax.runtime.adaptive.profile_pointer_store import (
    InMemoryProfileActivePointerStore,
    ProfileActivePointer,
    ProfileActivePointerConflictError,
    ensure_workspace_pointer_schema,
    read_workspace_pointer,
    write_workspace_pointer,
)
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore

_LOGGER = logging.getLogger(__name__)


def default_adaptive_profile_db_path(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parents[3]
    return root / "build" / "adaptive_harness" / "adaptive_harness.db"


class AdaptiveProfileMutationStore(Protocol):
    """Domain-local atomic mutation contract for profile lifecycle + active pointer."""

    def commit_apply(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        target_version_id: str,
        expected_active_version_id: str | None,
        operation_id: str | None = None,
    ) -> ProfileActivePointer: ...

    def commit_rollback(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> ProfileActivePointer: ...

    def begin_activation(self, operation: ActivationOperation) -> ActivationOperation:
        """Record an activation intent (idempotent per operation identity; refuses a changed replay)."""
        ...

    def get_activation(self, operation_id: str) -> ActivationOperation | None: ...

    def reconcile_activations(self) -> list[ActivationReconciliation]:
        """Resolve operations left pending by a crash against the active pointers (restart)."""
        ...

    def commit_workspace_apply(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        target_version_id: str,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> ProfileActivePointer:
        """Override one workspace; the expected version is the effective active one.

        Versions shared with the tenant or other workspaces are never retired. With ``operation_id``
        a repeat returns the recorded result and a changed repeat is refused.
        """
        ...

    def commit_workspace_rollback(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> ProfileActivePointer: ...


def _workspace_replay(
    recorded: ActivationOperation | None,
    *,
    operation_id: str,
    kind: ActivationOperationKind,
    tenant_id: str,
    workspace_id: str,
    task_class: str,
    artifact_type: ProfileArtifactType,
    target_version_id: str | None,
    expected_active_version_id: str,
) -> ProfileActivePointer | None:
    """The recorded result of a repeated workspace operation; ``None`` when the identity is new.

    A workspace operation is recorded only together with its effect, so it is never pending.
    """
    validate_operation_id(operation_id)
    if recorded is None:
        return None
    probe = ActivationOperation(
        operation_id=operation_id,
        kind=kind,
        tenant_id=tenant_id,
        task_class=task_class,
        artifact_type=artifact_type,
        # A rollback target is not a caller argument; it is what was recorded.
        target_version_id=recorded.target_version_id if kind == ActivationOperationKind.ROLLBACK else target_version_id,
        expected_active_version_id=expected_active_version_id,
    )
    if (
        recorded.fingerprint() != probe.fingerprint()
        or recorded.result is None
        or recorded.result.workspace_id != workspace_id
    ):
        raise ActivationOperationConflictError(
            f"Activation operation {operation_id!r} reused with different parameters"
        )
    return recorded.result


def _workspace_record(
    operation_id: str,
    kind: ActivationOperationKind,
    pointer: ProfileActivePointer,
    *,
    expected_active_version_id: str,
) -> ActivationOperation:
    return ActivationOperation(
        operation_id=operation_id,
        kind=kind,
        tenant_id=pointer.tenant_id,
        task_class=pointer.task_class,
        artifact_type=pointer.artifact_type,
        target_version_id=pointer.active_version_id,
        expected_active_version_id=expected_active_version_id,
        state=ActivationOperationState.COMMITTED,
        result=pointer,
    )


def _refuse_workspace_identity(recorded: ActivationOperation | None) -> None:
    """A tenant-wide commit never reuses the identity of a workspace operation."""
    if recorded is not None and recorded.result is not None and recorded.result.workspace_id is not None:
        raise ActivationOperationConflictError(f"Activation operation {recorded.operation_id!r} belongs to a workspace")


def _validate_scoped_version(
    record: ProfileVersionRecord,
    *,
    tenant_id: str,
    task_class: str,
    artifact_type: ProfileArtifactType,
) -> None:
    if record.tenant_id != tenant_id:
        raise ValueError(f"Profile version tenant mismatch: expected {tenant_id!r}, got {record.tenant_id!r}")
    if record.task_class != task_class:
        raise ValueError(f"Profile version task_class mismatch: expected {task_class!r}, got {record.task_class!r}")
    if record.artifact_type != artifact_type:
        raise ValueError(
            "Profile version artifact_type mismatch: "
            f"expected {artifact_type.value!r}, got {record.artifact_type.value!r}"
        )


def _plan_apply_status_transitions(
    target_status: ProfileVersionStatus,
) -> list[ProfileVersionStatus]:
    if target_status == ProfileVersionStatus.SHADOW:
        validate_profile_transition(
            current=ProfileVersionStatus.SHADOW,
            target=ProfileVersionStatus.CANARY,
        )
        validate_profile_transition(
            current=ProfileVersionStatus.CANARY,
            target=ProfileVersionStatus.ACTIVE,
        )
        return [ProfileVersionStatus.CANARY, ProfileVersionStatus.ACTIVE]
    if target_status == ProfileVersionStatus.CANARY:
        validate_profile_transition(
            current=ProfileVersionStatus.CANARY,
            target=ProfileVersionStatus.ACTIVE,
        )
        return [ProfileVersionStatus.ACTIVE]
    validate_profile_transition(
        current=target_status,
        target=ProfileVersionStatus.ACTIVE,
    )
    raise ValueError(f"Apply requires shadow or canary status, got {target_status.value}")


class InMemoryAdaptiveProfileMutationStore:
    """In-memory atomic mutation store for unit tests."""

    def __init__(
        self,
        *,
        version_store: InMemoryProfileVersionStore,
        pointer_store: InMemoryProfileActivePointerStore,
    ) -> None:
        self._version_store = version_store
        self._pointer_store = pointer_store
        self._operations: dict[str, ActivationOperation] = {}

    def begin_activation(self, operation: ActivationOperation) -> ActivationOperation:
        validate_operation_id(operation.operation_id)
        record = begin_resolution(self._operations.get(operation.operation_id), operation)
        self._operations[operation.operation_id] = record
        return record

    def get_activation(self, operation_id: str) -> ActivationOperation | None:
        return self._operations.get(operation_id)

    def reconcile_activations(self) -> list[ActivationReconciliation]:
        reports: list[ActivationReconciliation] = []
        for operation in list(self._operations.values()):
            if operation.state != ActivationOperationState.PENDING:
                continue
            pointer = self._pointer_store.get_pointer(
                tenant_id=operation.tenant_id,
                task_class=operation.task_class,
                artifact_type=operation.artifact_type,
            )
            active = self._version_store.get(pointer.active_version_id) if pointer is not None else None
            report, resolved = reconcile_operation(
                operation,
                pointer=pointer,
                active_status_ok=active is not None and active.status == ProfileVersionStatus.ACTIVE,
            )
            self._operations[operation.operation_id] = resolved
            reports.append(report)
        return reports

    def _claim_operation(
        self,
        operation_id: str | None,
        kind: ActivationOperationKind,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        target_version_id: str | None,
        expected_active_version_id: str | None,
    ) -> ProfileActivePointer | None:
        if operation_id is None:
            return None
        probe = ActivationOperation(
            operation_id=operation_id,
            kind=kind,
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
            target_version_id=target_version_id,
            expected_active_version_id=expected_active_version_id,
        )
        recorded = self._operations.get(operation_id)
        _refuse_workspace_identity(recorded)
        if kind == ActivationOperationKind.ROLLBACK and recorded is not None:
            probe = probe.model_copy(update={"target_version_id": recorded.target_version_id})
        existing = require_matching_operation(
            recorded,
            operation_id=operation_id,
            fingerprint=probe.fingerprint(),
        )
        if existing.state == ActivationOperationState.COMMITTED and existing.result is not None:
            return existing.result
        return None

    def _complete_operation(self, operation_id: str | None, result: ProfileActivePointer) -> None:
        if operation_id is None:
            return
        record = self._operations[operation_id]
        self._operations[operation_id] = record.model_copy(
            update={"state": ActivationOperationState.COMMITTED, "result": result}
        )

    def _abort_operation(self, operation_id: str | None, exc: Exception) -> None:
        if operation_id is None:
            return
        record = self._operations[operation_id]
        self._operations[operation_id] = record.model_copy(
            update={"state": ActivationOperationState.ABORTED, "detail": f"{type(exc).__name__}: {exc}"}
        )

    def commit_apply(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        target_version_id: str,
        expected_active_version_id: str | None,
        operation_id: str | None = None,
    ) -> ProfileActivePointer:
        replay = self._claim_operation(
            operation_id,
            ActivationOperationKind.APPLY,
            tenant_id,
            task_class,
            artifact_type,
            target_version_id,
            expected_active_version_id,
        )
        if replay is not None:
            return replay
        try:
            result = self._commit_apply_unrecorded(
                tenant_id=tenant_id,
                task_class=task_class,
                artifact_type=artifact_type,
                target_version_id=target_version_id,
                expected_active_version_id=expected_active_version_id,
            )
        except Exception as exc:
            self._abort_operation(operation_id, exc)
            raise
        self._complete_operation(operation_id, result)
        return result

    def _commit_apply_unrecorded(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        target_version_id: str,
        expected_active_version_id: str | None,
    ) -> ProfileActivePointer:
        pointer = self._pointer_store.get_pointer(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
        )
        actual_active = pointer.active_version_id if pointer is not None else None
        if actual_active != expected_active_version_id:
            raise ProfileActivePointerConflictError("active profile pointer changed before mutation")

        target = self._version_store.get(target_version_id)
        if target is None:
            raise ValueError(f"Unknown profile version: {target_version_id}")
        _validate_scoped_version(
            target,
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
        )
        transitions = _plan_apply_status_transitions(target.status)

        retire_version_id: str | None = None
        if actual_active is not None and actual_active != target_version_id:
            previous = self._version_store.get(actual_active)
            if previous is not None and previous.status == ProfileVersionStatus.ACTIVE:
                validate_profile_transition(
                    current=ProfileVersionStatus.ACTIVE,
                    target=ProfileVersionStatus.RETIRED,
                )
                retire_version_id = previous.version_id

        current = target
        for next_status in transitions:
            validate_profile_transition(current=current.status, target=next_status)
            current = self._version_store.save_status(current.model_copy(update={"status": next_status}))

        if retire_version_id is not None:
            previous = self._version_store.get(retire_version_id)
            if previous is not None:
                self._version_store.save_status(previous.model_copy(update={"status": ProfileVersionStatus.RETIRED}))

        return self._pointer_store.swap_active(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
            new_active_version_id=current.version_id,
            expected_active_version_id=expected_active_version_id,
        )

    def commit_rollback(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> ProfileActivePointer:
        replay = self._claim_operation(
            operation_id,
            ActivationOperationKind.ROLLBACK,
            tenant_id,
            task_class,
            artifact_type,
            None,
            expected_active_version_id,
        )
        if replay is not None:
            return replay
        try:
            result = self._commit_rollback_unrecorded(
                tenant_id=tenant_id,
                task_class=task_class,
                artifact_type=artifact_type,
                expected_active_version_id=expected_active_version_id,
                recorded_target_version_id=(
                    self._operations[operation_id].target_version_id if operation_id is not None else None
                ),
            )
        except Exception as exc:
            self._abort_operation(operation_id, exc)
            raise
        self._complete_operation(operation_id, result)
        return result

    def _commit_rollback_unrecorded(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        expected_active_version_id: str,
        recorded_target_version_id: str | None = None,
    ) -> ProfileActivePointer:
        pointer = self._pointer_store.get_pointer(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
        )
        if pointer is None or pointer.previous_version_id is None:
            raise ValueError("No rollback pointer available for active profile version")
        if pointer.active_version_id != expected_active_version_id:
            raise ProfileActivePointerConflictError("active profile pointer changed before rollback")
        if recorded_target_version_id is not None and pointer.previous_version_id != recorded_target_version_id:
            raise ProfileActivePointerConflictError("rollback target changed before rollback")

        current = self._version_store.get(pointer.active_version_id)
        previous = self._version_store.get(pointer.previous_version_id)
        if current is None or previous is None:
            raise ValueError("Rollback requires both current and previous profile versions")

        if current.status == ProfileVersionStatus.ACTIVE:
            validate_profile_transition(
                current=ProfileVersionStatus.ACTIVE,
                target=ProfileVersionStatus.DRAFT,
            )
        # A workspace rollback may have reactivated the previous version already.
        if previous.status != ProfileVersionStatus.ACTIVE:
            validate_profile_transition(
                current=previous.status,
                target=ProfileVersionStatus.ACTIVE,
            )

        if current.status == ProfileVersionStatus.ACTIVE:
            self._version_store.save_status(current.model_copy(update={"status": ProfileVersionStatus.DRAFT}))
        restored = self._version_store.save_status(previous.model_copy(update={"status": ProfileVersionStatus.ACTIVE}))
        return self._pointer_store.swap_active(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
            new_active_version_id=restored.version_id,
            expected_active_version_id=expected_active_version_id,
        )

    def commit_workspace_apply(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        target_version_id: str,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> ProfileActivePointer:
        scope = {"tenant_id": tenant_id, "task_class": task_class, "artifact_type": artifact_type}
        if operation_id is not None:
            replay = _workspace_replay(
                self._operations.get(operation_id),
                operation_id=operation_id,
                kind=ActivationOperationKind.APPLY,
                workspace_id=workspace_id,
                target_version_id=target_version_id,
                expected_active_version_id=expected_active_version_id,
                **scope,
            )
            if replay is not None:
                return replay
        override = self._pointer_store.get_pointer(**scope, workspace_id=workspace_id)
        effective = override or self._pointer_store.get_pointer(**scope)
        if effective is None or effective.active_version_id != expected_active_version_id:
            raise ProfileActivePointerConflictError("active profile pointer changed before mutation")
        target = self._version_store.get(target_version_id)
        if target is None:
            raise ValueError(f"Unknown profile version: {target_version_id}")
        _validate_scoped_version(target, **scope)
        for next_status in _plan_apply_status_transitions(target.status):
            target = self._version_store.save_status(target.model_copy(update={"status": next_status}))
        pointer = ProfileActivePointer(
            **scope,
            workspace_id=workspace_id,
            active_version_id=target_version_id,
            previous_version_id=expected_active_version_id,
        )
        self._pointer_store.put_workspace_pointer(pointer)
        if operation_id is not None:
            self._operations[operation_id] = _workspace_record(
                operation_id,
                ActivationOperationKind.APPLY,
                pointer,
                expected_active_version_id=expected_active_version_id,
            )
        return pointer

    def commit_workspace_rollback(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> ProfileActivePointer:
        scope = {"tenant_id": tenant_id, "task_class": task_class, "artifact_type": artifact_type}
        if operation_id is not None:
            replay = _workspace_replay(
                self._operations.get(operation_id),
                operation_id=operation_id,
                kind=ActivationOperationKind.ROLLBACK,
                workspace_id=workspace_id,
                target_version_id=None,
                expected_active_version_id=expected_active_version_id,
                **scope,
            )
            if replay is not None:
                return replay
        override = self._pointer_store.get_pointer(**scope, workspace_id=workspace_id)
        if override is None or override.previous_version_id is None:
            raise ValueError("No rollback pointer available for active profile version")
        if override.active_version_id != expected_active_version_id:
            raise ProfileActivePointerConflictError("active profile pointer changed before rollback")
        current = self._version_store.get(expected_active_version_id)
        if current is None:
            raise ValueError("Rollback requires the current profile version")
        tenant_wide = self._pointer_store.get_pointer(**scope)
        if current.status == ProfileVersionStatus.ACTIVE and (
            tenant_wide is None or tenant_wide.active_version_id != current.version_id
        ):
            self._version_store.save_status(current.model_copy(update={"status": ProfileVersionStatus.DRAFT}))
        previous = self._version_store.get(override.previous_version_id)
        if previous is not None and previous.status == ProfileVersionStatus.RETIRED:
            self._version_store.save_status(previous.model_copy(update={"status": ProfileVersionStatus.ACTIVE}))
        restored = self._pointer_store.swap_active(
            **scope,
            workspace_id=workspace_id,
            new_active_version_id=override.previous_version_id,
            expected_active_version_id=expected_active_version_id,
        )
        if operation_id is not None:
            self._operations[operation_id] = _workspace_record(
                operation_id,
                ActivationOperationKind.ROLLBACK,
                restored,
                expected_active_version_id=expected_active_version_id,
            )
        return restored


class SQLiteAdaptiveProfileMutationStore:
    """SQLite-backed atomic mutation store on unified adaptive profile database."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = db_path or default_adaptive_profile_db_path()
        self._ensure_schema()

    def _connection(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profile_versions (
                    version_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    task_class TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profile_active_pointers (
                    tenant_id TEXT NOT NULL,
                    task_class TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, task_class, artifact_type)
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profile_activation_operations (
                    operation_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def _read_operation(self, conn: sqlite3.Connection, operation_id: str) -> ActivationOperation | None:
        row = conn.execute(
            "SELECT payload_json FROM profile_activation_operations WHERE operation_id = ?",
            (operation_id,),
        ).fetchone()
        if row is None:
            return None
        return ActivationOperation.model_validate_json(row["payload_json"])

    def _write_operation(self, conn: sqlite3.Connection, operation: ActivationOperation) -> None:
        conn.execute(
            """
            INSERT INTO profile_activation_operations (operation_id, state, payload_json)
            VALUES (?, ?, ?)
            ON CONFLICT(operation_id) DO UPDATE SET state = excluded.state, payload_json = excluded.payload_json
            """,
            (operation.operation_id, operation.state.value, operation.model_dump_json()),
        )

    def begin_activation(self, operation: ActivationOperation) -> ActivationOperation:
        validate_operation_id(operation.operation_id)
        conn = self._connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            record = begin_resolution(self._read_operation(conn, operation.operation_id), operation)
            self._write_operation(conn, record)
            conn.execute("COMMIT")
            return record
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def get_activation(self, operation_id: str) -> ActivationOperation | None:
        conn = self._connection()
        try:
            return self._read_operation(conn, operation_id)
        finally:
            conn.close()

    def reconcile_activations(self) -> list[ActivationReconciliation]:
        conn = self._connection()
        reports: list[ActivationReconciliation] = []
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT payload_json FROM profile_activation_operations WHERE state = ? ORDER BY operation_id",
                (ActivationOperationState.PENDING.value,),
            ).fetchall()
            for row in rows:
                operation = ActivationOperation.model_validate_json(row["payload_json"])
                pointer = self._read_pointer(
                    conn,
                    tenant_id=operation.tenant_id,
                    task_class=operation.task_class,
                    artifact_type=operation.artifact_type,
                )
                active = self._read_version(conn, pointer.active_version_id) if pointer is not None else None
                report, resolved = reconcile_operation(
                    operation,
                    pointer=pointer,
                    active_status_ok=active is not None and active.status == ProfileVersionStatus.ACTIVE,
                    atomic_commit=True,
                )
                self._write_operation(conn, resolved)
                reports.append(report)
            conn.execute("COMMIT")
            return reports
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _claim_operation(
        self,
        conn: sqlite3.Connection,
        operation_id: str | None,
        kind: ActivationOperationKind,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        target_version_id: str | None,
        expected_active_version_id: str | None,
    ) -> ProfileActivePointer | None:
        """Inside the commit transaction: fail closed on unknown or changed identity; replay if committed."""
        if operation_id is None:
            return None
        probe = ActivationOperation(
            operation_id=operation_id,
            kind=kind,
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
            target_version_id=target_version_id,
            expected_active_version_id=expected_active_version_id,
        )
        recorded = self._read_operation(conn, operation_id)
        _refuse_workspace_identity(recorded)
        if kind == ActivationOperationKind.ROLLBACK and recorded is not None:
            probe = probe.model_copy(update={"target_version_id": recorded.target_version_id})
        existing = require_matching_operation(
            recorded,
            operation_id=operation_id,
            fingerprint=probe.fingerprint(),
        )
        if existing.state == ActivationOperationState.COMMITTED and existing.result is not None:
            return existing.result
        return None

    def _complete_operation(
        self,
        conn: sqlite3.Connection,
        operation_id: str | None,
        result: ProfileActivePointer,
    ) -> None:
        if operation_id is None:
            return
        record = self._read_operation(conn, operation_id)
        if record is None:
            raise ActivationOperationConflictError(f"Unknown activation operation: {operation_id!r}")
        self._write_operation(
            conn,
            record.model_copy(update={"state": ActivationOperationState.COMMITTED, "result": result}),
        )

    def _abort_operation(self, operation_id: str | None, exc: Exception) -> None:
        if operation_id is None or isinstance(exc, ActivationOperationConflictError):
            return
        conn = self._connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            record = self._read_operation(conn, operation_id)
            if record is not None and record.state == ActivationOperationState.PENDING:
                self._write_operation(
                    conn,
                    record.model_copy(
                        update={
                            "state": ActivationOperationState.ABORTED,
                            "detail": f"{type(exc).__name__}: {exc}",
                        }
                    ),
                )
            conn.execute("COMMIT")
        except Exception:
            # The caller re-raises the original error; the failed abort record is logged, never silent.
            _LOGGER.exception("Could not record aborted activation operation %r", operation_id)
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        finally:
            conn.close()

    def _read_pointer(
        self,
        conn: sqlite3.Connection,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
    ) -> ProfileActivePointer | None:
        row = conn.execute(
            """
            SELECT payload_json FROM profile_active_pointers
            WHERE tenant_id = ? AND task_class = ? AND artifact_type = ?
            """,
            (tenant_id, task_class, artifact_type.value),
        ).fetchone()
        if row is None:
            return None
        return ProfileActivePointer.model_validate_json(row["payload_json"])

    def _read_version(
        self,
        conn: sqlite3.Connection,
        version_id: str,
    ) -> ProfileVersionRecord | None:
        row = conn.execute(
            "SELECT payload_json FROM profile_versions WHERE version_id = ?",
            (version_id,),
        ).fetchone()
        if row is None:
            return None
        return ProfileVersionRecord.model_validate_json(row["payload_json"])

    def _update_version_status(
        self,
        conn: sqlite3.Connection,
        version_id: str,
        target: ProfileVersionStatus,
    ) -> ProfileVersionRecord:
        record = self._read_version(conn, version_id)
        if record is None:
            raise ValueError(f"Unknown profile version: {version_id}")
        validate_profile_transition(current=record.status, target=target)
        updated = record.model_copy(update={"status": target})
        conn.execute(
            """
            UPDATE profile_versions
            SET status = ?, payload_json = ?
            WHERE version_id = ?
            """,
            (target.value, updated.model_dump_json(), version_id),
        )
        return updated

    def _write_pointer(
        self,
        conn: sqlite3.Connection,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        new_active_version_id: str,
        expected_active_version_id: str | None,
    ) -> ProfileActivePointer:
        pointer = ProfileActivePointer(
            tenant_id=tenant_id,
            task_class=task_class,
            artifact_type=artifact_type,
            active_version_id=new_active_version_id,
            previous_version_id=expected_active_version_id,
        )
        payload = pointer.model_dump_json(exclude_none=True)
        if expected_active_version_id is None:
            inserted = conn.execute(
                """
                INSERT INTO profile_active_pointers (
                    tenant_id, task_class, artifact_type, payload_json
                )
                SELECT ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM profile_active_pointers
                    WHERE tenant_id = ? AND task_class = ? AND artifact_type = ?
                )
                """,
                (
                    tenant_id,
                    task_class,
                    artifact_type.value,
                    payload,
                    tenant_id,
                    task_class,
                    artifact_type.value,
                ),
            )
            if inserted.rowcount == 0:
                raise ProfileActivePointerConflictError("active profile pointer already exists")
            return pointer

        updated = conn.execute(
            """
            UPDATE profile_active_pointers
            SET payload_json = ?
            WHERE tenant_id = ? AND task_class = ? AND artifact_type = ?
              AND json_extract(payload_json, '$.active_version_id') = ?
            """,
            (
                payload,
                tenant_id,
                task_class,
                artifact_type.value,
                expected_active_version_id,
            ),
        )
        if updated.rowcount == 0:
            raise ProfileActivePointerConflictError("active profile pointer changed before swap")
        return pointer

    def commit_apply(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        target_version_id: str,
        expected_active_version_id: str | None,
        operation_id: str | None = None,
    ) -> ProfileActivePointer:
        conn = self._connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            replay = self._claim_operation(
                conn,
                operation_id,
                ActivationOperationKind.APPLY,
                tenant_id,
                task_class,
                artifact_type,
                target_version_id,
                expected_active_version_id,
            )
            if replay is not None:
                conn.execute("COMMIT")
                return replay
            pointer = self._read_pointer(
                conn,
                tenant_id=tenant_id,
                task_class=task_class,
                artifact_type=artifact_type,
            )
            actual_active = pointer.active_version_id if pointer is not None else None
            if actual_active != expected_active_version_id:
                raise ProfileActivePointerConflictError("active profile pointer changed before mutation")

            target = self._read_version(conn, target_version_id)
            if target is None:
                raise ValueError(f"Unknown profile version: {target_version_id}")
            _validate_scoped_version(
                target,
                tenant_id=tenant_id,
                task_class=task_class,
                artifact_type=artifact_type,
            )
            transitions = _plan_apply_status_transitions(target.status)

            retire_version_id: str | None = None
            if actual_active is not None and actual_active != target_version_id:
                previous = self._read_version(conn, actual_active)
                if previous is not None and previous.status == ProfileVersionStatus.ACTIVE:
                    validate_profile_transition(
                        current=ProfileVersionStatus.ACTIVE,
                        target=ProfileVersionStatus.RETIRED,
                    )
                    retire_version_id = previous.version_id

            active_version_id = target_version_id
            for next_status in transitions:
                updated = self._update_version_status(conn, active_version_id, next_status)
                active_version_id = updated.version_id

            if retire_version_id is not None:
                self._update_version_status(
                    conn,
                    retire_version_id,
                    ProfileVersionStatus.RETIRED,
                )

            result = self._write_pointer(
                conn,
                tenant_id=tenant_id,
                task_class=task_class,
                artifact_type=artifact_type,
                new_active_version_id=active_version_id,
                expected_active_version_id=expected_active_version_id,
            )
            self._complete_operation(conn, operation_id, result)
            conn.execute("COMMIT")
            return result
        except Exception as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            self._abort_operation(operation_id, exc)
            raise
        finally:
            conn.close()

    def commit_rollback(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> ProfileActivePointer:
        conn = self._connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            replay = self._claim_operation(
                conn,
                operation_id,
                ActivationOperationKind.ROLLBACK,
                tenant_id,
                task_class,
                artifact_type,
                None,
                expected_active_version_id,
            )
            if replay is not None:
                conn.execute("COMMIT")
                return replay
            pointer = self._read_pointer(
                conn,
                tenant_id=tenant_id,
                task_class=task_class,
                artifact_type=artifact_type,
            )
            if pointer is None or pointer.previous_version_id is None:
                raise ValueError("No rollback pointer available for active profile version")
            if pointer.active_version_id != expected_active_version_id:
                raise ProfileActivePointerConflictError("active profile pointer changed before rollback")
            if operation_id is not None:
                recorded_op = self._read_operation(conn, operation_id)
                if recorded_op is not None and recorded_op.target_version_id != pointer.previous_version_id:
                    raise ProfileActivePointerConflictError("rollback target changed before rollback")

            current = self._read_version(conn, pointer.active_version_id)
            previous = self._read_version(conn, pointer.previous_version_id)
            if current is None or previous is None:
                raise ValueError("Rollback requires both current and previous profile versions")

            if current.status == ProfileVersionStatus.ACTIVE:
                validate_profile_transition(
                    current=ProfileVersionStatus.ACTIVE,
                    target=ProfileVersionStatus.DRAFT,
                )
            # A workspace rollback may have reactivated the previous version already.
            if previous.status != ProfileVersionStatus.ACTIVE:
                validate_profile_transition(
                    current=previous.status,
                    target=ProfileVersionStatus.ACTIVE,
                )

            if current.status == ProfileVersionStatus.ACTIVE:
                self._update_version_status(
                    conn,
                    current.version_id,
                    ProfileVersionStatus.DRAFT,
                )
            restored = (
                previous
                if previous.status == ProfileVersionStatus.ACTIVE
                else self._update_version_status(conn, previous.version_id, ProfileVersionStatus.ACTIVE)
            )
            result = self._write_pointer(
                conn,
                tenant_id=tenant_id,
                task_class=task_class,
                artifact_type=artifact_type,
                new_active_version_id=restored.version_id,
                expected_active_version_id=expected_active_version_id,
            )
            self._complete_operation(conn, operation_id, result)
            conn.execute("COMMIT")
            return result
        except Exception as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            self._abort_operation(operation_id, exc)
            raise
        finally:
            conn.close()

    def commit_workspace_apply(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        target_version_id: str,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> ProfileActivePointer:
        scope = {"tenant_id": tenant_id, "task_class": task_class, "artifact_type": artifact_type}
        conn = self._connection()
        try:
            ensure_workspace_pointer_schema(conn)
            conn.execute("BEGIN IMMEDIATE")
            if operation_id is not None:
                replay = _workspace_replay(
                    self._read_operation(conn, operation_id),
                    operation_id=operation_id,
                    kind=ActivationOperationKind.APPLY,
                    workspace_id=workspace_id,
                    target_version_id=target_version_id,
                    expected_active_version_id=expected_active_version_id,
                    **scope,
                )
                if replay is not None:
                    conn.execute("COMMIT")
                    return replay
            override = read_workspace_pointer(conn, workspace_id=workspace_id, **scope)
            effective = override or self._read_pointer(conn, **scope)
            if effective is None or effective.active_version_id != expected_active_version_id:
                raise ProfileActivePointerConflictError("active profile pointer changed before mutation")
            target = self._read_version(conn, target_version_id)
            if target is None:
                raise ValueError(f"Unknown profile version: {target_version_id}")
            _validate_scoped_version(target, **scope)
            for next_status in _plan_apply_status_transitions(target.status):
                self._update_version_status(conn, target_version_id, next_status)
            pointer = ProfileActivePointer(
                **scope,
                workspace_id=workspace_id,
                active_version_id=target_version_id,
                previous_version_id=expected_active_version_id,
            )
            write_workspace_pointer(
                conn,
                pointer,
                expected_active_version_id=None if override is None else expected_active_version_id,
            )
            if operation_id is not None:
                self._write_operation(
                    conn,
                    _workspace_record(
                        operation_id,
                        ActivationOperationKind.APPLY,
                        pointer,
                        expected_active_version_id=expected_active_version_id,
                    ),
                )
            conn.execute("COMMIT")
            return pointer
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def commit_workspace_rollback(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        expected_active_version_id: str,
        operation_id: str | None = None,
    ) -> ProfileActivePointer:
        scope = {"tenant_id": tenant_id, "task_class": task_class, "artifact_type": artifact_type}
        conn = self._connection()
        try:
            ensure_workspace_pointer_schema(conn)
            conn.execute("BEGIN IMMEDIATE")
            if operation_id is not None:
                replay = _workspace_replay(
                    self._read_operation(conn, operation_id),
                    operation_id=operation_id,
                    kind=ActivationOperationKind.ROLLBACK,
                    workspace_id=workspace_id,
                    target_version_id=None,
                    expected_active_version_id=expected_active_version_id,
                    **scope,
                )
                if replay is not None:
                    conn.execute("COMMIT")
                    return replay
            override = read_workspace_pointer(conn, workspace_id=workspace_id, **scope)
            if override is None or override.previous_version_id is None:
                raise ValueError("No rollback pointer available for active profile version")
            if override.active_version_id != expected_active_version_id:
                raise ProfileActivePointerConflictError("active profile pointer changed before rollback")
            current = self._read_version(conn, expected_active_version_id)
            if current is None:
                raise ValueError("Rollback requires the current profile version")
            tenant_wide = self._read_pointer(conn, **scope)
            if current.status == ProfileVersionStatus.ACTIVE and (
                tenant_wide is None or tenant_wide.active_version_id != current.version_id
            ):
                self._update_version_status(conn, current.version_id, ProfileVersionStatus.DRAFT)
            previous = self._read_version(conn, override.previous_version_id)
            if previous is not None and previous.status == ProfileVersionStatus.RETIRED:
                self._update_version_status(conn, previous.version_id, ProfileVersionStatus.ACTIVE)
            pointer = ProfileActivePointer(
                **scope,
                workspace_id=workspace_id,
                active_version_id=override.previous_version_id,
                previous_version_id=expected_active_version_id,
            )
            write_workspace_pointer(conn, pointer, expected_active_version_id=expected_active_version_id)
            if operation_id is not None:
                self._write_operation(
                    conn,
                    _workspace_record(
                        operation_id,
                        ActivationOperationKind.ROLLBACK,
                        pointer,
                        expected_active_version_id=expected_active_version_id,
                    ),
                )
            conn.execute("COMMIT")
            return pointer
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
