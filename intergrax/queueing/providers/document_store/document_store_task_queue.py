# © Artur Czarnecki. All rights reserved.

"""Durable TaskQueue backed by the provider-neutral DocumentStore contract.

Solves single-host product failure where HTTP-owned ``asyncio.create_task`` work
is lost on process restart. Reuses DocumentStore (MongoDB / in-memory / …) rather
than inventing an application-specific queue. Belongs below Tier-3 because any
product host can enqueue through the shared MessageBus / TaskQueue contract.

Concurrency: over a ``ConditionalDocumentStore`` every state transition is a
compare-and-set (``replace_if_match``), so several queue instances (or hosts) sharing one
store never claim a task twice. An idempotency key is bound to one task id with
``put_if_absent`` and the task row of a keyed request is also created with ``put_if_absent``
under that id, so one key yields one task row whatever the number of instances. Over a plain
``DocumentStore`` the per-instance lock is the only exclusion: that mode is single-instance
by contract, for claims and for keys.
Terminal states (``SUCCEEDED``, ``FAILED``, ``DEAD_LETTERED``) are sticky.
"""

from __future__ import annotations

import base64
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId, TaskId, validate_run_id
from intergrax.contracts.execution_terminal import (
    ExecutionTerminalConflictError,
    ExecutionTerminalError,
    ExecutionTerminalOutcome,
)
from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    IdempotencyStore,
    InvocationClaim,
)
from intergrax.contracts.lease_claim import LeaseOwnership, StaleClaimError
from intergrax.integrations.contracts.document_store import (
    ConditionalDocumentStore,
    DocumentRecord,
    DocumentStore,
)
from intergrax.queueing.contracts.task_queue import (
    DeadLetterReason,
    DeadLetterRecord,
    TaskExecutionIdentity,
    TaskHandle,
    TaskQueue,
    TaskRequest,
    TaskResult,
    TaskStatus,
    TaskSummary,
    is_terminal_task_status,
)
from intergrax.queueing.providers.document_store.task_row_lease import (
    invocation_claim_for_new_attempt,
    invocation_claim_from_row,
    read_claim_from_row,
    renew_claim_in_row,
    row_claim_is_live,
    row_claim_matches,
    task_row_ledger_key,
    write_claim_to_row,
)
from intergrax.queueing.worker.retry_backoff import calculate_retry_countdown
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.queue_lifecycle import record_queue_lifecycle_event
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.execution.execution_terminal.persistence import validate_terminal_run_id_consistency
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService

DOCUMENT_STORE_TASK_QUEUE_PROVIDER = "document_store"
_PARTITION_PREFIX = "intergrax.task_queue.v1"
_PENDING_INDEX_PARTITION = f"{_PARTITION_PREFIX}:__pending_index__"
_RUNNING_INDEX_PARTITION = f"{_PARTITION_PREFIX}:__running_index__"
# Retry back-off rows wait in two indexes keyed by availability time, so they never hide fresh work (F-D7-08):
# one per tenant for bound claims and one over all tenants for unbound ones. Neither name can equal a
# tenant's task partition (``<prefix>:<tenant>``).
_DELAYED_ALL_PARTITION = f"{_PARTITION_PREFIX}.delayed_all"
_DELAYED_TENANT_PREFIX = f"{_PARTITION_PREFIX}.delayed"
# The index all tenants shared before; its rows are moved into the two above when a claim meets them.
_SHARED_DELAYED_PARTITION = f"{_PARTITION_PREFIX}:__delayed_index__"
# A tenant of that very name keeps its task rows in the same partition: only index row keys are moved.
_DELAYED_ROW_KEY = re.compile(r"\d+\.\d{6}\|")
_IDEMPOTENCY_PREFIX = "idempotency:"
_CAS_ATTEMPTS = 8
# An index row whose task row is missing is dropped only after this age: the enqueuing process writes
# the index row first and the task row right after, and may be paused between the two writes.
_ORPHAN_INDEX_GRACE_SECONDS = 300.0
_PENDING_SCAN_PAGES = 32  # upper bound of one claim call: pages x max(4 * limit, 32) index rows

logger = logging.getLogger(__name__)


def _partition(tenant_id: str) -> str:
    return f"{_PARTITION_PREFIX}:{tenant_id}"


def _delayed_partition(tenant_id: str) -> str:
    return f"{_DELAYED_TENANT_PREFIX}:{tenant_id}"


def _index_row(tenant_id: str, task_id: str) -> str:
    return f"{tenant_id}:{task_id}"


def _int_field(row: dict[str, object], key: str) -> int:
    value = row.get(key)
    return int(value) if isinstance(value, int | float | str) and value else 0


def _float_field(row: dict[str, object], key: str) -> float:
    value = row.get(key)
    return float(value) if isinstance(value, int | float | str) and value else 0.0


def _delayed_row(available_at: float, tenant_id: str, task_id: str) -> str:
    # Zero-padded so that the lexicographic row-key order is the availability order.
    return f"{available_at:017.6f}|{tenant_id}:{task_id}"


@dataclass(frozen=True)
class _CasResult:
    kind: Literal["missing", "rejected", "applied"]
    previous: dict[str, object] | None = None
    updated: dict[str, object] | None = None


@dataclass(frozen=True)
class TaskRowClaimContext:
    """Fencing context applied during ``claim_pending`` (existing idempotency ledger)."""

    owner_id: str
    lease_seconds: int = 300


@dataclass(frozen=True)
class DocumentStoreWakeClaim:
    """Successful durable-row claim for a targeted Celery wake delivery."""

    request: TaskRequest
    presented_claim: LeaseOwnership


class DocumentStoreWakeClaimNotGrantedError(RuntimeError):
    """The wake target row could not be claimed; the broker message must not be acknowledged."""


class TaskDeliveryMismatchError(ValueError):
    """Delivery tenant or identity does not match the durable task row."""


def _identity_has_present_fields(identity: TaskExecutionIdentity) -> bool:
    return any(
        (
            identity.task_id,
            identity.run_id,
            identity.attempt_id,
            identity.execution_id,
            identity.principal_id,
            identity.trace_id,
        )
    )


def _assert_identity_authority_between(
    *,
    row: dict[str, object],
    claimed_identity: TaskExecutionIdentity | None,
) -> None:
    raw = row.get("identity")
    if raw is not None and not isinstance(raw, dict):
        raise TaskDeliveryMismatchError("stored task identity is malformed")
    if raw is None:
        if claimed_identity is not None and _identity_has_present_fields(claimed_identity):
            raise TaskDeliveryMismatchError("injected identity on identity-absent row")
        return
    try:
        stored = TaskExecutionIdentity.from_dict(raw)
    except ValueError as exc:
        raise TaskDeliveryMismatchError("stored task identity is malformed") from exc
    if not _identity_has_present_fields(stored):
        if claimed_identity is not None and _identity_has_present_fields(claimed_identity):
            raise TaskDeliveryMismatchError("injected identity on identity-absent row")
        return
    if claimed_identity is None:
        raise TaskDeliveryMismatchError("claimed request missing identity required by durable row")
    if stored.has_canonical_execution_ids():
        if not claimed_identity.has_canonical_execution_ids():
            raise TaskDeliveryMismatchError("claimed request missing full identity required by durable row")
        if stored != claimed_identity:
            raise TaskDeliveryMismatchError("claimed identity does not match authoritative row identity")
        return
    for stored_value, claimed_value in (
        (stored.task_id, claimed_identity.task_id),
        (stored.run_id, claimed_identity.run_id),
        (stored.attempt_id, claimed_identity.attempt_id),
        (stored.execution_id, claimed_identity.execution_id),
    ):
        if stored_value is None:
            continue
        if claimed_value != stored_value:
            raise TaskDeliveryMismatchError("claimed identity does not match partial row identity")
    for stored_value, claimed_value in (
        (stored.principal_id, claimed_identity.principal_id),
        (stored.trace_id, claimed_identity.trace_id),
    ):
        if stored_value is None and claimed_value is not None:
            raise TaskDeliveryMismatchError("claimed identity injects optional field absent on row")
        if stored_value is not None and claimed_value != stored_value:
            raise TaskDeliveryMismatchError("claimed identity does not match partial row identity")


def _assert_delivery_matches_row(
    row: dict[str, object],
    *,
    tenant_id: str,
    identity: TaskExecutionIdentity | None,
) -> None:
    row_tenant = str(row.get("tenant_id") or "").strip()
    if row_tenant != tenant_id:
        raise TaskDeliveryMismatchError(
            f"delivery tenant {tenant_id!r} does not match row tenant {row_tenant!r}",
        )
    if identity is None:
        return
    raw_identity = row.get("identity")
    if not isinstance(raw_identity, dict):
        return
    row_identity = TaskExecutionIdentity.from_dict(raw_identity)
    for field, delivered, stored in (
        ("task_id", identity.task_id, row_identity.task_id),
        ("run_id", identity.run_id, row_identity.run_id),
        ("attempt_id", identity.attempt_id, row_identity.attempt_id),
        ("execution_id", identity.execution_id, row_identity.execution_id),
    ):
        if delivered is not None and stored is not None and delivered != stored:
            raise TaskDeliveryMismatchError(
                f"delivery identity field {field} does not match stored row",
            )


def _delivery_idempotency_key(idempotency_key: str | None) -> str | None:
    if idempotency_key is None or idempotency_key == "":
        return None
    return idempotency_key


def _stored_idempotency_key(row: dict[str, object]) -> str | None:
    raw = row.get("idempotency_key")
    if not raw:
        return None
    return str(raw)


def _row_idempotency_key(row: dict[str, object]) -> str | None:
    return _stored_idempotency_key(row)


def _assert_wake_envelope_matches_row(
    row: dict[str, object],
    *,
    tenant_id: str,
    logical_task_name: str,
    transport_run_id: str,
    payload: bytes,
    idempotency_key: str | None,
    identity: TaskExecutionIdentity | None,
) -> None:
    _assert_delivery_matches_row(row, tenant_id=tenant_id, identity=identity)
    stored_name = str(row.get("task_name") or "")
    if stored_name != logical_task_name:
        raise TaskDeliveryMismatchError(
            f"delivery logical task name {logical_task_name!r} does not match row {stored_name!r}",
        )
    stored_run = str(row.get("run_id") or "")
    if stored_run != transport_run_id:
        raise TaskDeliveryMismatchError(
            f"delivery transport run_id {transport_run_id!r} does not match row {stored_run!r}",
        )
    stored_payload = base64.b64decode(str(row["payload_base64"]).encode("ascii"))
    if stored_payload != payload:
        raise TaskDeliveryMismatchError("delivery payload does not match stored row payload bytes")
    if _stored_idempotency_key(row) != _delivery_idempotency_key(idempotency_key):
        raise TaskDeliveryMismatchError("delivery idempotency_key does not match stored row")


def _assert_claimed_request_matches_wake_envelope(
    request: TaskRequest,
    *,
    logical_task_name: str,
    transport_run_id: str,
    payload: bytes,
    idempotency_key: str | None,
) -> None:
    if (
        request.task_name != logical_task_name
        or request.run_id != transport_run_id
        or request.payload != payload
        or _delivery_idempotency_key(request.idempotency_key) != _delivery_idempotency_key(idempotency_key)
    ):
        raise TaskDeliveryMismatchError("claimed durable request does not match validated wake envelope")


def _require_live_row_claim(
    row: dict[str, object],
    *,
    presented: LeaseOwnership | None,
) -> InvocationClaim:
    parsed = read_claim_from_row(row)
    if parsed is None:
        raise StaleClaimError("task row has no active claim fence")
    if presented is None or not row_claim_matches(row, presented):
        raise StaleClaimError("task row claim fence does not match presented ownership")
    if not row_claim_is_live(row):
        raise StaleClaimError("task row claim lease expired")
    tenant_id = str(row.get("tenant_id") or "").strip()
    claim = invocation_claim_from_row(row, tenant_id=tenant_id)
    if claim is None:
        raise StaleClaimError("task row claim could not be decoded")
    return claim


class DocumentStoreTaskQueue(TaskQueue):
    """Crash-safe local MessageBus using DocumentStore as the durable log."""

    def __init__(
        self,
        document_store: DocumentStore,
        *,
        idempotency_store: IdempotencyStore | None = None,
        default_lease_seconds: int = 300,
        runtime_event_bus: RuntimeEventBus | None = None,
    ) -> None:
        self._store = document_store
        self._idempotency_store = idempotency_store
        self._default_lease_seconds = default_lease_seconds
        self._runtime_event_bus = runtime_event_bus
        self._lock = threading.RLock()
        self._conditional: ConditionalDocumentStore | None = (
            document_store if isinstance(document_store, ConditionalDocumentStore) else None
        )

    def assert_delivery_matches(
        self,
        handle: TaskHandle,
        *,
        tenant_id: str,
        identity: TaskExecutionIdentity | None,
    ) -> None:
        row = self._load(handle)
        if row is None:
            raise TaskDeliveryMismatchError(f"task row {handle.task_id!r} is missing")
        _assert_delivery_matches_row(row, tenant_id=tenant_id, identity=identity)

    def assert_wake_envelope_matches(
        self,
        handle: TaskHandle,
        *,
        tenant_id: str,
        logical_task_name: str,
        transport_run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        identity: TaskExecutionIdentity | None = None,
    ) -> TaskRequest:
        """Validate a Celery wake envelope against the durable row before claim or terminal ack."""
        row = self._load(handle)
        if row is None:
            raise TaskDeliveryMismatchError(f"task row {handle.task_id!r} is missing")
        _assert_wake_envelope_matches_row(
            row,
            tenant_id=tenant_id,
            logical_task_name=logical_task_name,
            transport_run_id=transport_run_id,
            payload=payload,
            idempotency_key=idempotency_key,
            identity=identity,
        )
        return self._request_from_row(tenant_id, row)

    def assert_claimed_request_matches_wake_envelope(
        self,
        request: TaskRequest,
        *,
        logical_task_name: str,
        transport_run_id: str,
        payload: bytes,
        idempotency_key: str | None,
    ) -> None:
        _assert_claimed_request_matches_wake_envelope(
            request,
            logical_task_name=logical_task_name,
            transport_run_id=transport_run_id,
            payload=payload,
            idempotency_key=idempotency_key,
        )

    def assert_authoritative_claimed_request(
        self,
        handle: TaskHandle,
        request: TaskRequest,
        *,
        presented_claim: LeaseOwnership | None = None,
    ) -> None:
        """Fail closed when a claimed worker request does not match the durable row authority."""
        row = self._load(handle)
        if row is None:
            raise TaskDeliveryMismatchError(f"task row {handle.task_id!r} is missing")
        row_tenant = str(row.get("tenant_id") or "").strip()
        if row_tenant != request.tenant_id:
            raise TaskDeliveryMismatchError(
                f"claimed tenant {request.tenant_id!r} does not match row tenant {row_tenant!r}",
            )
        row_task_id = str(row.get("task_id") or "").strip()
        if row_task_id != handle.task_id:
            raise TaskDeliveryMismatchError("claimed task id does not match durable row task id")
        if TaskStatus(str(row["status"])) is not TaskStatus.RUNNING:
            raise TaskDeliveryMismatchError("authoritative claim validation requires a RUNNING row")
        if read_claim_from_row(row) is not None:
            _require_live_row_claim(row, presented=presented_claim)
        authoritative = self._request_from_row(request.tenant_id, row)
        if (
            authoritative.task_name != request.task_name
            or authoritative.run_id != request.run_id
            or authoritative.payload != request.payload
            or _delivery_idempotency_key(authoritative.idempotency_key)
            != _delivery_idempotency_key(request.idempotency_key)
        ):
            raise TaskDeliveryMismatchError("claimed durable request does not match authoritative row fields")
        _assert_identity_authority_between(row=row, claimed_identity=request.identity)

    def settle_running_row_for_recorded_terminal(
        self,
        handle: TaskHandle,
        *,
        execution_terminal: ExecutionTerminalService,
        tenant_id: str,
        task_id: str,
        run_id: str | None,
        presented_claim: LeaseOwnership | None,
    ) -> None:
        """Reconcile a claimed RUNNING row with durable terminal authority without fabricating success."""
        try:
            record = execution_terminal.get_terminal_record(tenant_id=tenant_id, task_id=task_id)
        except ExecutionTerminalError as exc:
            raise TaskDeliveryMismatchError(str(exc)) from exc
        if record is None:
            raise TaskDeliveryMismatchError("missing execution terminal record for recorded terminal reentry")
        incoming = validate_run_id(run_id) if run_id is not None else None
        try:
            validate_terminal_run_id_consistency(record, incoming)
        except ExecutionTerminalConflictError as exc:
            raise TaskDeliveryMismatchError(str(exc)) from exc

        if record.outcome in (
            ExecutionTerminalOutcome.FAILED,
            ExecutionTerminalOutcome.CANCELLED,
        ):
            reason = f"terminal_outcome:{record.outcome.value}"
            if record.reason:
                reason = f"{reason}:{record.reason[:400]}"
            self.mark_failed(
                handle,
                error_message=reason[:500],
                presented_claim=presented_claim,
            )
            settled = self.get_result(handle)
            if settled is None or settled.status is not TaskStatus.FAILED:
                raise TaskDeliveryMismatchError("terminal failure settlement unconfirmed")
            return

        if record.outcome is ExecutionTerminalOutcome.COMPLETED:
            row = self._load(handle)
            if row is None:
                raise TaskDeliveryMismatchError("missing row for completed terminal reconciliation")
            encoded = row.get("output_base64")
            if not isinstance(encoded, str) or not encoded:
                raise TaskDeliveryMismatchError(
                    "completed terminal without authoritative queue result",
                )
            output = base64.b64decode(encoded.encode("ascii"))
            self.mark_succeeded(handle, output=output, presented_claim=presented_claim)
            settled = self.get_result(handle)
            if settled is None or settled.status is not TaskStatus.SUCCEEDED:
                raise TaskDeliveryMismatchError("terminal duplicate settlement unconfirmed")
            return

        raise TaskDeliveryMismatchError(f"unsupported terminal outcome {record.outcome!r}")

    @property
    def document_store(self) -> DocumentStore:
        return self._store

    @staticmethod
    def _canonical_identity_from_row(row: dict[str, object]) -> TaskExecutionIdentity | None:
        raw_identity = row.get("identity")
        if not isinstance(raw_identity, dict):
            return None
        try:
            identity = TaskExecutionIdentity.from_dict(raw_identity)
        except ValueError:
            return None
        if not identity.has_canonical_execution_ids():
            return None
        return identity

    def _emit_queue_lifecycle_event(
        self,
        row: dict[str, object],
        *,
        event_type: RuntimeEventType,
    ) -> None:
        bus = self._runtime_event_bus
        if bus is None:
            return
        identity = self._canonical_identity_from_row(row)
        if identity is None:
            return
        tenant_id = str(row.get("tenant_id") or "").strip()
        document_task_id = str(row.get("task_id") or "").strip()
        if not tenant_id or not document_task_id:
            return
        if identity.task_id is None or identity.run_id is None:
            return
        if identity.attempt_id is None or identity.execution_id is None:
            return
        record_queue_lifecycle_event(
            bus,
            tenant_id=tenant_id,
            task_id=TaskId(identity.task_id),
            run_id=RunId(identity.run_id),
            attempt_id=AttemptId(identity.attempt_id),
            execution_id=ExecutionId(identity.execution_id),
            document_task_id=document_task_id,
            event_type=event_type,
        )

    def enqueue(self, request: TaskRequest) -> TaskHandle:
        # One spelling per tenant: claim_pending strips the id and would never serve another
        # spelling (only a wake claim takes it as given).
        if not request.tenant_id:
            raise ValueError("document_store_task_queue_tenant_required")
        if request.tenant_id != request.tenant_id.strip():
            raise ValueError("document_store_task_queue_tenant_padded")
        with self._lock:
            task_id = f"dstq_{uuid.uuid4().hex}"
            conditional = self._conditional if request.idempotency_key else None
            if request.idempotency_key:
                if conditional is None:
                    bound_id = self._lookup_idempotency(
                        tenant_id=request.tenant_id, idempotency_key=request.idempotency_key
                    )
                else:
                    task_id = self._bind_idempotency_key(conditional, request, task_id)
                    bound_id = task_id if self._store.get(_partition(request.tenant_id), task_id) else None
                if bound_id is not None:
                    # A crash between the row and its index row (enqueue before this order) left a
                    # PENDING row nobody polls: the repeated enqueue repairs the index.
                    self._reindex_pending(request.tenant_id, bound_id)
                    return TaskHandle(
                        task_id=bound_id,
                        provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER,
                        tenant_id=request.tenant_id,
                    )

            now = time.time()
            payload = {
                "task_id": task_id,
                "tenant_id": request.tenant_id,
                "run_id": request.run_id,
                "task_name": request.task_name,
                "payload_base64": base64.b64encode(request.payload).decode("ascii"),
                "idempotency_key": request.idempotency_key,
                "status": TaskStatus.PENDING.value,
                "attempts": 0,
                "created_at_epoch": now,
                "updated_at_epoch": now,
                "available_at_epoch": now,
                "error_message": None,
                "output_base64": None,
                "identity": (request.identity.to_dict() if request.identity is not None else None),
                "dead_letter": None,
            }
            # Index first: a crash after it leaves an index row without a task row, which the claim
            # drops; the reverse order would leave a PENDING row that is never polled.
            self._put_index(_PENDING_INDEX_PARTITION, request.tenant_id, task_id)
            task_row = DocumentRecord(
                partition_key=_partition(request.tenant_id),
                row_key=task_id,
                data=payload,
            )
            if conditional is None:
                self._store.put(task_row)
            elif not conditional.put_if_absent(task_row):
                # Another enqueue of this key wrote the row first; it may already be claimed, so it
                # is never overwritten.
                self._reindex_pending(request.tenant_id, task_id)
            if request.idempotency_key and self._conditional is None:
                self._store.put(
                    DocumentRecord(
                        partition_key=_partition(request.tenant_id),
                        row_key=f"{_IDEMPOTENCY_PREFIX}{request.idempotency_key}",
                        data={"task_id": task_id},
                    )
                )
            return TaskHandle(
                task_id=task_id,
                provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER,
                tenant_id=request.tenant_id,
            )

    def _put_index(self, partition: str, tenant_id: str, task_id: str) -> None:
        """Write an index row stamped with its write time and a unique token.

        The stamp lets a reader tell an enqueue in flight from an orphan; the token changes on every
        write, so a conditional delete of a row read earlier never removes a row written since.
        """
        self._store.put(
            DocumentRecord(
                partition_key=partition,
                row_key=_index_row(tenant_id, task_id),
                data={
                    "tenant_id": tenant_id,
                    "task_id": task_id,
                    "indexed_at_epoch": time.time(),
                    "index_token": uuid.uuid4().hex,
                },
            )
        )

    def _delete_index_row_read(self, doc: DocumentRecord) -> None:
        """Delete an index row only if it still equals the row that was read (plain store: unconditional)."""
        conditional = self._conditional
        if conditional is None:
            self._store.delete(doc.partition_key, doc.row_key)
        else:
            conditional.delete_if_match(expected=doc)

    def _drop_orphan_index(self, doc: DocumentRecord) -> None:
        """Handle a pending-index row whose task row does not load.

        A fresh row belongs to an enqueue that has not written its task row yet and is kept. An old
        row is dropped. A row without a stamp (written before stamping) is stamped now and judged on
        a later scan, never dropped on first sight.
        """
        indexed_at = _float_field(dict(doc.data), "indexed_at_epoch")
        now = time.time()
        if indexed_at <= 0.0:
            self._store.put(
                DocumentRecord(
                    partition_key=doc.partition_key,
                    row_key=doc.row_key,
                    data={**doc.data, "indexed_at_epoch": now, "index_token": uuid.uuid4().hex},
                )
            )
            return
        if now - indexed_at >= _ORPHAN_INDEX_GRACE_SECONDS:
            self._delete_index_row_read(doc)

    def _drop_stale_pending_index(self, doc: DocumentRecord, tenant_id: str, task_id: str) -> None:
        """Drop a pending-index row read next to a row that was not PENDING, without losing a re-queue.

        The row may have been settled back to PENDING (which re-writes the index row) after it was
        read: the conditional delete then does not match; on a plain store the row is re-checked and
        the index row re-created.
        """
        self._delete_index_row_read(doc)
        self._reindex_pending(tenant_id, task_id)

    def _drop_running_index(self, tenant_id: str, task_id: str) -> None:
        """Drop the running-index row of a settled row unless a claim took the row again meanwhile."""
        self._store.delete(_RUNNING_INDEX_PARTITION, _index_row(tenant_id, task_id))
        row = self._load(TaskHandle(task_id=task_id, provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER, tenant_id=tenant_id))
        if row is not None and TaskStatus(str(row["status"])) is TaskStatus.RUNNING:
            self._put_index(_RUNNING_INDEX_PARTITION, tenant_id, task_id)

    def _reindex_pending(self, tenant_id: str, task_id: str) -> None:
        """Re-create the pending index row of a PENDING task row (idempotent; claim stays a compare-and-set)."""
        row = self._load(TaskHandle(task_id=task_id, provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER, tenant_id=tenant_id))
        if row is not None and TaskStatus(str(row["status"])) is TaskStatus.PENDING:
            self._put_index(_PENDING_INDEX_PARTITION, tenant_id, task_id)

    def _bind_idempotency_key(
        self,
        conditional: ConditionalDocumentStore,
        request: TaskRequest,
        task_id: str,
    ) -> str:
        """Return the one task id the key is bound to, binding it to ``task_id`` when it is free.

        The binding is written before the task row and is never taken over: an enqueue that finds a
        bound id without a task row (a writer in flight, or one that crashed) creates the row under
        that same id, so no time stamp or grace period is needed. Only a binding that names no task
        id is replaced.
        """
        binding = DocumentRecord(
            partition_key=_partition(request.tenant_id),
            row_key=f"{_IDEMPOTENCY_PREFIX}{request.idempotency_key}",
            data={"task_id": task_id},
        )
        for _ in range(_CAS_ATTEMPTS):
            if conditional.put_if_absent(binding):
                return task_id
            current = self._store.get(binding.partition_key, binding.row_key)
            if current is None:
                continue  # released between the two calls: try to bind again
            owner = str(current.data.get("task_id") or "").strip()
            if owner:
                return owner
            if conditional.replace_if_match(expected=current, replacement=binding):
                logger.warning("repaired empty idempotency binding for tenant=%s", request.tenant_id)
                return task_id
        raise RuntimeError("document_store_task_queue_idempotency_contention")

    def get_status(self, handle: TaskHandle) -> TaskStatus:
        record = self._load(handle)
        if record is None:
            return TaskStatus.PENDING
        return TaskStatus(str(record["status"]))

    def get_status_if_present(self, handle: TaskHandle) -> TaskStatus | None:
        record = self._load(handle)
        if record is None:
            return None
        return TaskStatus(str(record["status"]))

    def get_result(self, handle: TaskHandle) -> TaskResult | None:
        record = self._load(handle)
        if record is None:
            return None
        status = TaskStatus(str(record["status"]))
        if not is_terminal_task_status(status):
            return None
        output: bytes | None = None
        encoded = record.get("output_base64")
        if isinstance(encoded, str) and encoded:
            output = base64.b64decode(encoded.encode("ascii"))
        error = record.get("error_message")
        dead_letter: DeadLetterRecord | None = None
        raw_dead_letter = record.get("dead_letter")
        if status is TaskStatus.DEAD_LETTERED and isinstance(raw_dead_letter, dict):
            dead_letter = DeadLetterRecord.from_dict(raw_dead_letter)
        return TaskResult(
            status=status,
            output=output,
            error_message=str(error) if error else None,
            attempts=int(record.get("attempts") or 0),
            dead_letter=dead_letter,
        )

    def list_tasks(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
        status_filter: TaskStatus | None = None,
    ) -> list[TaskSummary]:
        rows = self._list_task_rows(tenant_id=tenant_id, limit=max(limit * 2, 100))
        summaries: list[TaskSummary] = []
        for row in rows:
            status = TaskStatus(str(row["status"]))
            if status_filter is not None and status is not status_filter:
                continue
            summaries.append(
                TaskSummary(
                    task_id=str(row["task_id"]),
                    tenant_id=tenant_id,
                    task_name=str(row["task_name"]),
                    status=status,
                    provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER,
                )
            )
            if len(summaries) >= limit:
                break
        return summaries

    def cancel(self, handle: TaskHandle) -> bool:
        with self._lock:
            tenant_id = handle.tenant_id or ""

            def _cancel(row: dict[str, object]) -> dict[str, object] | None:
                if TaskStatus(str(row["status"])) is not TaskStatus.PENDING:
                    return None
                row["status"] = TaskStatus.FAILED.value
                row["error_message"] = "cancelled"
                row["updated_at_epoch"] = time.time()
                return row

            if not tenant_id or self._cas_update(tenant_id, handle.task_id, _cancel).kind != "applied":
                return False
            self._drop_indexes(tenant_id, handle.task_id)
            return True

    def _index_pages(
        self,
        partition: str,
        *,
        page_size: int,
        max_pages: int,
        tenant_id: str | None,
        row_key_prefix: str | None = None,
        row_key_upper_bound: str | None = None,
    ) -> Iterator[tuple[DocumentRecord, ...]]:
        """Cursor pages of an index partition; bound to a tenant, only its own rows.

        Unbound reads at most ``max_pages`` pages. Bound reads until it has seen that many pages
        worth of own rows: foreign rows do not count (the prefix ``a:`` also matches tenant ``a:b``).
        It also ends at the partition end, and bound when a page does not advance.
        """
        cursor: str | None = None
        last_row_key = ""
        pages = own_rows = 0
        while pages < max_pages if tenant_id is None else own_rows < max_pages * page_size:
            page = self._store.query(
                partition,
                limit=page_size,
                cursor=cursor,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
            )
            documents = page.documents
            if tenant_id is not None:
                documents = tuple(doc for doc in documents if str(doc.data.get("tenant_id") or "").strip() == tenant_id)
            yield documents
            cursor = page.next_cursor
            if not cursor:
                return
            if tenant_id is not None:
                if not page.documents or page.documents[-1].row_key <= last_row_key:
                    return
                last_row_key = page.documents[-1].row_key
            pages += 1
            own_rows += len(documents)

    def claim_pending(
        self,
        *,
        tenant_id: str | None = None,
        limit: int = 8,
        claim_context: TaskRowClaimContext | None = None,
    ) -> list[tuple[TaskHandle, TaskRequest]]:
        """Atomically transition PENDING → RUNNING and return claimed work.

        Rows whose retry back-off has not elapsed live in the delayed index and are promoted
        when due, so they never hide fresh work. Pending-index rows written before that split
        (back-off rows that are not due) are relocated to the delayed index on the way.
        """
        with self._lock:
            claimed: list[tuple[TaskHandle, TaskRequest]] = []
            self._promote_due_delayed(limit, tenant_id=tenant_id)
            # Row keys are ``<tenant>:<task>``: the prefix narrows a tenant claim to its rows.
            for page in self._index_pages(
                _PENDING_INDEX_PARTITION,
                page_size=max(limit * 4, 32),
                max_pages=_PENDING_SCAN_PAGES,
                tenant_id=tenant_id,
                row_key_prefix=None if tenant_id is None else f"{tenant_id}:",
            ):
                for doc in page:
                    tid = str(doc.data.get("tenant_id") or "").strip()
                    task_id = str(doc.data.get("task_id") or "").strip()
                    if not tid or not task_id:
                        continue
                    row = self._load(
                        TaskHandle(task_id=task_id, provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER, tenant_id=tid)
                    )
                    if row is None:
                        self._drop_orphan_index(doc)
                        continue
                    if TaskStatus(str(row["status"])) is not TaskStatus.PENDING:
                        self._drop_stale_pending_index(doc, tid, task_id)
                        continue
                    available_at = _float_field(row, "available_at_epoch")
                    if available_at > time.time():
                        self._relocate_to_delayed(tid, task_id, available_at)
                        continue
                    ledger_claim: InvocationClaim | None = None
                    if claim_context is not None and self._idempotency_store is not None:
                        request_probe = self._request_from_row(tid, row)
                        ledger_key = task_row_ledger_key(
                            logical_task_name=request_probe.task_name,
                            idempotency_key=request_probe.idempotency_key,
                            task_id=task_id,
                        )
                        claim_result = self._idempotency_store.claim(
                            tenant_id=tid,
                            key=ledger_key,
                            owner_id=claim_context.owner_id,
                            lease_seconds=claim_context.lease_seconds,
                        )
                        if claim_result.outcome is ClaimOutcome.BLOCKED_ACTIVE:
                            continue
                        if claim_result.outcome in (ClaimOutcome.UNCERTAIN, ClaimOutcome.REPLAY_COMPLETED):
                            # Row-local claim: execution replays the recorded result or refuses the unknown one.
                            ledger_claim = None
                        else:
                            ledger_claim = claim_result.claim
                            if ledger_claim is None:
                                continue

                    def _claim(row: dict[str, object]) -> dict[str, object] | None:
                        updated = DocumentStoreTaskQueue._claim_mutation(row)
                        if updated is None:
                            return None
                        if claim_context is not None:
                            ledger_key = task_row_ledger_key(
                                logical_task_name=str(row["task_name"]),
                                idempotency_key=(str(row["idempotency_key"]) if row.get("idempotency_key") else None),
                                task_id=task_id,
                            )
                            claim_to_write = ledger_claim or invocation_claim_for_new_attempt(
                                updated,
                                tenant_id=tid,
                                owner_id=claim_context.owner_id,
                                lease_seconds=claim_context.lease_seconds,
                                ledger_key=ledger_key,
                            )
                            write_claim_to_row(updated, claim=claim_to_write, ledger_key=ledger_key)
                        return updated

                    # Running index first: a crash after the status change must stay recoverable.
                    self._put_index(_RUNNING_INDEX_PARTITION, tid, task_id)
                    result = self._cas_update(tid, task_id, _claim)
                    if result.kind != "applied" or result.updated is None:
                        if ledger_claim is not None:
                            self._release_claim_of_refused_row(row_read=row, refusal=result, claim=ledger_claim)
                        continue  # another instance won the compare-and-set
                    # Re-assert the running index (a settle of a previous attempt may have dropped it).
                    self._put_index(_RUNNING_INDEX_PARTITION, tid, task_id)
                    # A claimer paused past its lease must not delete the pending index row that a
                    # recovery wrote meanwhile: conditional delete of the row read, then a re-check.
                    self._drop_stale_pending_index(doc, tid, task_id)
                    handle = TaskHandle(
                        task_id=task_id,
                        provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER,
                        tenant_id=tid,
                    )
                    self._emit_queue_lifecycle_event(result.updated, event_type=RuntimeEventType.TASK_PROGRESS)
                    claimed.append((handle, self._request_from_row(tid, result.updated)))
                    if len(claimed) >= limit:
                        return claimed
            return claimed

    def pending_wake_candidates(
        self,
        *,
        min_age_seconds: float = 0.0,
        limit: int = 100,
    ) -> list[tuple[TaskHandle, TaskRequest]]:
        """PENDING rows that are due and untouched for ``min_age_seconds``; nothing is claimed.

        Used to republish the wake of a row whose broker publish failed or whose enqueuing process
        died before publishing. A republished wake is harmless for a row another delivery already
        claimed: the claim stays a compare-and-set.
        """
        with self._lock:
            found: list[tuple[TaskHandle, TaskRequest]] = []
            self._promote_due_delayed(limit)
            now = time.time()
            cursor: str | None = None
            for _ in range(_PENDING_SCAN_PAGES):
                page = self._store.query(_PENDING_INDEX_PARTITION, limit=max(limit * 4, 32), cursor=cursor)
                for doc in page.documents:
                    tid = str(doc.data.get("tenant_id") or "").strip()
                    task_id = str(doc.data.get("task_id") or "").strip()
                    if not tid or not task_id:
                        continue
                    handle = TaskHandle(task_id=task_id, provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER, tenant_id=tid)
                    row = self._load(handle)
                    if row is None or TaskStatus(str(row["status"])) is not TaskStatus.PENDING:
                        continue
                    if _float_field(row, "available_at_epoch") > now:
                        continue
                    if now - _float_field(row, "updated_at_epoch") < min_age_seconds:
                        continue
                    found.append((handle, self._request_from_row(tid, row)))
                    if len(found) >= limit:
                        return found
                cursor = page.next_cursor
                if not cursor:
                    break
            return found

    def claim_task_for_wake(
        self,
        handle: TaskHandle,
        *,
        claim_context: TaskRowClaimContext,
    ) -> DocumentStoreWakeClaim | None:
        """Transition one pending row to running for a targeted Celery wake."""
        with self._lock:
            tenant_id = handle.tenant_id or ""
            task_id = handle.task_id
            row = self._load(handle)
            if row is None:
                return None
            if TaskStatus(str(row["status"])) is not TaskStatus.PENDING:
                return None
            if _float_field(row, "available_at_epoch") > time.time():
                return None
            ledger_claim: InvocationClaim | None = None
            if self._idempotency_store is not None:
                request_probe = self._request_from_row(tenant_id, row)
                ledger_key = task_row_ledger_key(
                    logical_task_name=request_probe.task_name,
                    idempotency_key=request_probe.idempotency_key,
                    task_id=task_id,
                )
                claim_result = self._idempotency_store.claim(
                    tenant_id=tenant_id,
                    key=ledger_key,
                    owner_id=claim_context.owner_id,
                    lease_seconds=claim_context.lease_seconds,
                )
                if claim_result.outcome is ClaimOutcome.BLOCKED_ACTIVE:
                    return None
                if claim_result.outcome in (ClaimOutcome.UNCERTAIN, ClaimOutcome.REPLAY_COMPLETED):
                    # Row-local claim: execution replays the recorded result or refuses the unknown one.
                    ledger_claim = None
                else:
                    ledger_claim = claim_result.claim
                    if ledger_claim is None:
                        return None

            def _claim(row: dict[str, object]) -> dict[str, object] | None:
                updated = DocumentStoreTaskQueue._claim_mutation(row)
                if updated is None:
                    return None
                ledger_key = task_row_ledger_key(
                    logical_task_name=str(row["task_name"]),
                    idempotency_key=(str(row["idempotency_key"]) if row.get("idempotency_key") else None),
                    task_id=task_id,
                )
                claim_to_write = ledger_claim or invocation_claim_for_new_attempt(
                    updated,
                    tenant_id=tenant_id,
                    owner_id=claim_context.owner_id,
                    lease_seconds=claim_context.lease_seconds,
                    ledger_key=ledger_key,
                )
                write_claim_to_row(updated, claim=claim_to_write, ledger_key=ledger_key)
                return updated

            # Running index first: a crash after the status change must stay recoverable.
            self._put_index(_RUNNING_INDEX_PARTITION, tenant_id, task_id)
            result = self._cas_update(tenant_id, task_id, _claim)
            if result.kind != "applied" or result.updated is None:
                if ledger_claim is not None:
                    self._release_claim_of_refused_row(row_read=row, refusal=result, claim=ledger_claim)
                return None
            self._put_index(_RUNNING_INDEX_PARTITION, tenant_id, task_id)
            self._store.delete(_PENDING_INDEX_PARTITION, _index_row(tenant_id, task_id))
            self._reindex_pending(tenant_id, task_id)
            request = self._request_from_row(tenant_id, result.updated)
            self._emit_queue_lifecycle_event(result.updated, event_type=RuntimeEventType.TASK_PROGRESS)
            row_claim = invocation_claim_from_row(result.updated, tenant_id=tenant_id)
            if row_claim is None:
                return None
            presented = LeaseOwnership(
                owner_id=row_claim.owner_id,
                lease_expires_at=row_claim.lease_expires_at,
                fence=row_claim.fence,
            )
            return DocumentStoreWakeClaim(request=request, presented_claim=presented)

    def _release_claim_of_refused_row(
        self,
        *,
        row_read: dict[str, object],
        refusal: _CasResult,
        claim: InvocationClaim,
    ) -> None:
        """Release the ledger claim of a claimer whose row transition was refused, unless it is a peer's.

        The ledger re-grants a live claim to an equal owner id, so this claim may be the one a peer
        holds. ``row_read`` is the row read before the ledger claim; ``refusal.previous`` is the row
        re-read by the refused transition (None when the row is gone). When that row records this
        owner id and more attempts than ``row_read``, a claimer with this owner id has taken the row
        since, and the entry is left to it (or to its lease). A failed re-read raises before this
        call, which also leaves the entry to its lease.
        """
        if self._idempotency_store is None:
            return
        row_now = refusal.previous
        if row_now is not None and _int_field(row_now, "attempts") > _int_field(row_read, "attempts"):
            recorded = read_claim_from_row(row_now)
            if recorded is not None and recorded[0].owner_id == claim.owner_id:
                return
        try:
            self._idempotency_store.abandon_pre_effect_with_claim(
                tenant_id=claim.tenant_id,
                key=claim.key,
                claim=claim,
            )
        except StaleClaimError:
            pass

    @staticmethod
    def _claim_mutation(row: dict[str, object]) -> dict[str, object] | None:
        if TaskStatus(str(row["status"])) is not TaskStatus.PENDING:
            return None
        if _float_field(row, "available_at_epoch") > time.time():
            return None
        row["status"] = TaskStatus.RUNNING.value
        row["attempts"] = _int_field(row, "attempts") + 1
        row["updated_at_epoch"] = time.time()
        return row

    def _promote_due_delayed(self, limit: int, *, tenant_id: str | None = None) -> None:
        page_size = max(limit * 4, 32)
        self._move_shared_delayed_rows(page_size)
        for page in self._index_pages(
            _DELAYED_ALL_PARTITION if tenant_id is None else _delayed_partition(tenant_id),
            page_size=page_size,
            max_pages=1,
            tenant_id=tenant_id,
            row_key_upper_bound=f"{time.time():017.6f}|\U0010ffff",
        ):
            for doc in page:
                tid = str(doc.data.get("tenant_id"))
                self._store.put(
                    DocumentRecord(
                        partition_key=_PENDING_INDEX_PARTITION,
                        row_key=_index_row(tid, str(doc.data.get("task_id"))),
                        data={"tenant_id": doc.data.get("tenant_id"), "task_id": doc.data.get("task_id")},
                    )
                )
                self._store.delete(_delayed_partition(tid), doc.row_key)
                self._store.delete(_DELAYED_ALL_PARTITION, doc.row_key)

    def _move_shared_delayed_rows(self, page_size: int) -> None:
        """Move one page of the shared index, so each of its rows is read once by a bound claim."""
        for doc in self._store.query(_SHARED_DELAYED_PARTITION, limit=page_size).documents:
            if not _DELAYED_ROW_KEY.match(doc.row_key):
                return
            self._write_delayed(doc.row_key, dict(doc.data))
            self._store.delete(_SHARED_DELAYED_PARTITION, doc.row_key)

    def _put_delayed(self, tenant_id: str, task_id: str, available_at: float) -> None:
        self._write_delayed(
            _delayed_row(available_at, tenant_id, task_id), {"tenant_id": tenant_id, "task_id": task_id}
        )

    def _write_delayed(self, row_key: str, data: dict[str, object]) -> None:
        for partition in (_delayed_partition(str(data.get("tenant_id"))), _DELAYED_ALL_PARTITION):
            self._store.put(DocumentRecord(partition_key=partition, row_key=row_key, data=data))

    def _relocate_to_delayed(self, tenant_id: str, task_id: str, available_at: float) -> None:
        self._put_delayed(tenant_id, task_id, available_at)
        self._store.delete(_PENDING_INDEX_PARTITION, _index_row(tenant_id, task_id))

    def renew_row_claim(
        self,
        handle: TaskHandle,
        *,
        presented_claim: LeaseOwnership,
        lease_seconds: int,
    ) -> LeaseOwnership:
        """Fenced lease renewal of a RUNNING row: compare-and-set on the presented claim.

        Moves only the lease end (owner and fence stay). A row that is missing, no longer
        ``RUNNING``, claimed by another owner or fence, or whose lease has already ended is
        never renewed or resurrected: ``StaleClaimError`` is raised and the row is untouched.
        Returns the ownership to present for every later settlement of the row.
        """
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")

        def _renew(row: dict[str, object]) -> dict[str, object] | None:
            if TaskStatus(str(row["status"])) is not TaskStatus.RUNNING:
                raise StaleClaimError("task row is not RUNNING; claim cannot be renewed")
            _require_live_row_claim(row, presented=presented_claim)
            renew_claim_in_row(row, lease_expires_at=datetime.now(UTC) + timedelta(seconds=lease_seconds))
            return row

        with self._lock:
            result = self._cas_update(handle.tenant_id or "", handle.task_id, _renew)
        if result.kind != "applied" or result.updated is None:
            raise StaleClaimError("task row is missing; claim cannot be renewed")
        parsed = read_claim_from_row(result.updated)
        if parsed is None:
            raise StaleClaimError("task row claim could not be decoded after renewal")
        return parsed[0]

    def mark_succeeded(
        self,
        handle: TaskHandle,
        *,
        output: bytes | None = None,
        presented_claim: LeaseOwnership | None = None,
    ) -> None:
        def _succeed(row: dict[str, object]) -> dict[str, object] | None:
            if self._standing_terminal(handle, row, "mark_succeeded"):
                return None
            if TaskStatus(str(row["status"])) is not TaskStatus.RUNNING:
                return None
            if read_claim_from_row(row) is not None:
                _require_live_row_claim(row, presented=presented_claim)
            row["status"] = TaskStatus.SUCCEEDED.value
            row["output_base64"] = base64.b64encode(output).decode("ascii") if output else None
            row["error_message"] = None
            row["updated_at_epoch"] = time.time()
            return row

        with self._lock:
            tenant_id = handle.tenant_id or ""
            result = self._cas_update(tenant_id, handle.task_id, _succeed)
            if result.kind == "applied":
                self._drop_indexes(tenant_id, handle.task_id)
                if result.updated is not None:
                    self._emit_queue_lifecycle_event(
                        result.updated,
                        event_type=RuntimeEventType.TASK_COMPLETED,
                    )

    def mark_failed(
        self,
        handle: TaskHandle,
        *,
        error_message: str,
        presented_claim: LeaseOwnership | None = None,
    ) -> None:
        def _fail(row: dict[str, object]) -> dict[str, object] | None:
            if self._standing_terminal(handle, row, "mark_failed"):
                return None
            if TaskStatus(str(row["status"])) is not TaskStatus.RUNNING:
                return None
            if read_claim_from_row(row) is not None:
                _require_live_row_claim(row, presented=presented_claim)
            row["status"] = TaskStatus.FAILED.value
            row["error_message"] = error_message[:500]
            row["updated_at_epoch"] = time.time()
            return row

        with self._lock:
            tenant_id = handle.tenant_id or ""
            result = self._cas_update(tenant_id, handle.task_id, _fail)
            if result.kind == "applied":
                self._drop_indexes(tenant_id, handle.task_id)
                if result.updated is not None:
                    self._emit_queue_lifecycle_event(
                        result.updated,
                        event_type=RuntimeEventType.TASK_FAILED,
                    )

    def mark_dead_lettered(
        self,
        handle: TaskHandle,
        *,
        reason: DeadLetterReason,
        error_message: str,
    ) -> None:
        """Move a task to the terminal ``DEAD_LETTERED`` state with a typed reason."""

        def _dead_letter(row: dict[str, object]) -> dict[str, object] | None:
            if self._standing_terminal(handle, row, "mark_dead_lettered"):
                return None
            return self._dead_letter_fields(row, reason=reason, error_message=error_message)

        with self._lock:
            tenant_id = handle.tenant_id or ""
            result = self._cas_update(tenant_id, handle.task_id, _dead_letter)
            if result.kind == "applied":
                self._drop_indexes(tenant_id, handle.task_id)
                if result.updated is not None:
                    self._emit_queue_lifecycle_event(
                        result.updated,
                        event_type=RuntimeEventType.TASK_FAILED,
                    )

    def retry_or_dead_letter(
        self,
        handle: TaskHandle,
        *,
        error_message: str,
        retry_policy: RetryPolicy,
        presented_claim: LeaseOwnership | None = None,
    ) -> TaskStatus:
        """Settle a failed delivery against the retry budget.

        ``attempts`` counts deliveries (incremented at claim). While
        ``attempts <= max_retries`` the task returns to ``PENDING`` after the policy
        back-off; once the budget is spent it becomes terminal ``DEAD_LETTERED``. A task
        that already reached a terminal status keeps it (the standing status is returned).
        """

        def _settle(row: dict[str, object]) -> dict[str, object] | None:
            if self._standing_terminal(handle, row, "retry_or_dead_letter"):
                return None
            if TaskStatus(str(row["status"])) is not TaskStatus.RUNNING:
                return None
            if read_claim_from_row(row) is not None:
                _require_live_row_claim(row, presented=presented_claim)
            return self._settled_fields(
                row,
                error_message=error_message,
                max_retries=retry_policy.max_retries,
                retry_policy=retry_policy,
            )

        with self._lock:
            tenant_id = handle.tenant_id or ""
            result = self._cas_update(tenant_id, handle.task_id, _settle)
            if result.kind == "missing":
                return TaskStatus.PENDING
            if result.kind == "rejected" and result.previous is not None:
                return TaskStatus(str(result.previous["status"]))
            assert result.updated is not None
            status = self._after_settle(tenant_id, result.updated)
            if status is TaskStatus.DEAD_LETTERED:
                self._emit_queue_lifecycle_event(
                    result.updated,
                    event_type=RuntimeEventType.TASK_FAILED,
                )
            return status

    @staticmethod
    def _standing_terminal(handle: TaskHandle, row: dict[str, object], operation: str) -> bool:
        """True (and logged) when the row already holds a terminal status: terminal is sticky."""
        status = TaskStatus(str(row["status"]))
        if is_terminal_task_status(status):
            logger.warning(
                "%s ignored for task %s: already terminal (%s)",
                operation,
                handle.task_id,
                status.value,
            )
            return True
        return False

    def _settled_fields(
        self,
        record: dict[str, object],
        *,
        error_message: str,
        max_retries: int,
        retry_policy: RetryPolicy | None,
    ) -> dict[str, object]:
        attempts = _int_field(record, "attempts")
        if attempts > max_retries:
            return self._dead_letter_fields(
                record,
                reason=DeadLetterReason.RETRY_BUDGET_EXHAUSTED,
                error_message=error_message,
            )
        countdown = (
            calculate_retry_countdown(
                policy=retry_policy,
                current_retries=max(attempts - 1, 0),
            )
            if retry_policy is not None
            else 0.0
        )
        now = time.time()
        record["status"] = TaskStatus.PENDING.value
        record["error_message"] = error_message[:500]
        record["updated_at_epoch"] = now
        record["available_at_epoch"] = now + countdown
        return record

    def _after_settle(self, tenant_id: str, record: dict[str, object]) -> TaskStatus:
        """Index maintenance after a settle was applied; returns the new status."""
        task_id = str(record["task_id"])
        status = TaskStatus(str(record["status"]))
        if status is TaskStatus.DEAD_LETTERED:
            self._drop_indexes(tenant_id, task_id)
            return status
        # Destination index first, then drop the running index: a crash in between leaves both, and a
        # crash before leaves the running index, from which recovery rebuilds the pending index.
        available_at = _float_field(record, "available_at_epoch")
        if available_at > time.time():
            self._put_delayed(tenant_id, task_id, available_at)
        else:
            self._put_index(_PENDING_INDEX_PARTITION, tenant_id, task_id)
        self._drop_running_index(tenant_id, task_id)
        return TaskStatus.PENDING

    @staticmethod
    def _dead_letter_fields(
        record: dict[str, object],
        *,
        reason: DeadLetterReason,
        error_message: str,
    ) -> dict[str, object]:
        message = error_message[:500]
        record["status"] = TaskStatus.DEAD_LETTERED.value
        record["error_message"] = message
        record["dead_letter"] = DeadLetterRecord(
            reason=reason,
            attempts=_int_field(record, "attempts"),
            last_error=message,
        ).to_dict()
        record["updated_at_epoch"] = time.time()
        return record

    def _cas_update(
        self,
        tenant_id: str,
        task_id: str,
        mutate: Callable[[dict[str, object]], dict[str, object] | None],
    ) -> _CasResult:
        """Read-modify-write one task row; a compare-and-set on a conditional store.

        ``mutate`` returns the new row, or None to reject the transition (the row is left
        untouched). A lost compare-and-set re-reads and re-evaluates, so a rejected
        transition is decided on the freshest row.
        """
        if not tenant_id:
            return _CasResult("missing")
        partition = _partition(tenant_id)
        for _ in range(_CAS_ATTEMPTS):
            record = self._store.get(partition, task_id)
            if record is None:
                return _CasResult("missing")
            previous = dict(record.data)
            updated = mutate(dict(previous))
            if updated is None:
                return _CasResult("rejected", previous=previous)
            replacement = DocumentRecord(partition_key=partition, row_key=task_id, data=updated)
            conditional = self._conditional
            if conditional is None:
                self._store.put(replacement)
                return _CasResult("applied", previous=previous, updated=updated)
            if conditional.replace_if_match(expected=record, replacement=replacement):
                return _CasResult("applied", previous=previous, updated=updated)
        raise RuntimeError("document_store_task_queue_cas_contention")

    def recover_interrupted_running(
        self,
        *,
        error_message: str = "interrupted_by_host_restart",
        max_retries: int | None = None,
        tenant_id: str | None = None,
    ) -> list[tuple[TaskHandle, TaskRequest]]:
        """Fail-closed recovery: RUNNING messages cannot remain permanently running.

        Returns the interrupted requests so product workers can update domain state.
        With ``tenant_id`` only that tenant's rows are read; other tenants' rows are not touched.

        With ``max_retries=None`` (default) interrupted tasks become ``FAILED``. With a
        budget, a crash-looping (poison) task is redelivered until the budget is spent
        and then dead-lettered instead of being retried forever.

        Each row is settled by one compare-and-set against the row read in the same attempt
        (EX-L-03): a row that is no longer ``RUNNING`` (finished by a concurrent writer, or
        already recovered by another instance) is left untouched and not reported. Over a
        plain ``DocumentStore`` the write is an unconditional ``put`` and this stays the
        single-instance mode of the module docstring. Without a worker lease a crash and a
        slow writer that is still running are not told apart: this prevents the overwrite of
        a settled row, it does not fence a live one.
        """

        with self._lock:
            interrupted: list[tuple[TaskHandle, TaskRequest]] = []
            for page in self._index_pages(
                _RUNNING_INDEX_PARTITION,
                page_size=500,
                max_pages=1,
                tenant_id=tenant_id,
                row_key_prefix=None if tenant_id is None else f"{tenant_id}:",
            ):
                for doc in page:
                    tid = str(doc.data.get("tenant_id") or "").strip()
                    task_id = str(doc.data.get("task_id") or "").strip()
                    if not tid or not task_id:
                        continue
                    handle = TaskHandle(
                        task_id=task_id,
                        provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER,
                        tenant_id=tid,
                    )
                    previous = self._settle_interrupted_row(
                        tid,
                        task_id,
                        error_message=error_message,
                        max_retries=max_retries,
                    )
                    if previous is not None:
                        interrupted.append((handle, self._request_from_row(tid, previous)))
                    if previous is None and not self._running_index_is_stale(tid, task_id):
                        continue
                    self._store.delete(_RUNNING_INDEX_PARTITION, _index_row(tid, task_id))
            return interrupted

    def _running_index_is_stale(self, tenant_id: str, task_id: str) -> bool:
        """Decide a running-index row whose row recovery did not settle.

        A RUNNING row with a live lease keeps its index row, so a later recovery still finds it.
        A PENDING row is mid-claim or was settled for retry by a crashed writer: its pending index
        row is rebuilt and the running index row stays (dropped by the next claim and settle).
        A missing or terminal row leaves nothing to recover.
        """
        row = self._load(TaskHandle(task_id=task_id, provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER, tenant_id=tenant_id))
        if row is None:
            return True
        status = TaskStatus(str(row["status"]))
        if status is TaskStatus.PENDING:
            self._put_index(_PENDING_INDEX_PARTITION, tenant_id, task_id)
            return False
        return status is not TaskStatus.RUNNING

    def recover_interrupted_wake(
        self,
        handle: TaskHandle,
        *,
        error_message: str = "interrupted_by_host_restart",
        max_retries: int | None = None,
    ) -> bool:
        """``recover_interrupted_running`` for the one row a redelivered wake names.

        A row whose lease is still live is left alone. Returns True when the row was settled.
        """
        with self._lock:
            previous = self._settle_interrupted_row(
                handle.tenant_id or "",
                handle.task_id,
                error_message=error_message,
                max_retries=max_retries,
            )
            return previous is not None

    def seconds_until_wake_claimable(self, handle: TaskHandle) -> float | None:
        """Remaining row lease or retry back-off; None when the row itself does not say when."""
        row = self._load(handle)
        if row is None:
            return None
        status = TaskStatus(str(row["status"]))
        if status is TaskStatus.RUNNING:
            parsed = read_claim_from_row(row)
            if parsed is None:
                return None
            remaining = parsed[0].lease_expires_at.timestamp() - time.time()
        else:
            remaining = _float_field(row, "available_at_epoch") - time.time()
        return remaining if remaining > 0 else None

    def _settle_interrupted_row(
        self,
        tenant_id: str,
        task_id: str,
        *,
        error_message: str,
        max_retries: int | None,
    ) -> dict[str, object] | None:
        """Settle a RUNNING row without a live lease; returns the row as it was before."""

        def _settle(row: dict[str, object]) -> dict[str, object] | None:
            if TaskStatus(str(row["status"])) is not TaskStatus.RUNNING:
                return None
            if row_claim_is_live(row):
                return None
            if max_retries is not None:
                return self._settled_fields(
                    row,
                    error_message=error_message,
                    max_retries=max_retries,
                    retry_policy=None,
                )
            row["status"] = TaskStatus.FAILED.value
            row["error_message"] = error_message
            row["updated_at_epoch"] = time.time()
            return row

        result = self._cas_update(tenant_id, task_id, _settle)
        if result.kind != "applied" or result.previous is None or result.updated is None:
            return None
        if max_retries is not None:
            self._after_settle(tenant_id, result.updated)
        else:
            self._store.delete(_RUNNING_INDEX_PARTITION, _index_row(tenant_id, task_id))
        return result.previous

    @staticmethod
    def _request_from_row(tenant_id: str, row: dict[str, object]) -> TaskRequest:
        payload = base64.b64decode(str(row["payload_base64"]).encode("ascii"))
        raw_identity = row.get("identity")
        return TaskRequest(
            tenant_id=tenant_id,
            run_id=str(row["run_id"]),
            task_name=str(row["task_name"]),
            payload=payload,
            idempotency_key=(str(row["idempotency_key"]) if row.get("idempotency_key") else None),
            identity=(TaskExecutionIdentity.from_dict(raw_identity) if isinstance(raw_identity, dict) else None),
        )

    def _drop_indexes(self, tenant_id: str, task_id: str) -> None:
        self._store.delete(_PENDING_INDEX_PARTITION, _index_row(tenant_id, task_id))
        self._store.delete(_RUNNING_INDEX_PARTITION, _index_row(tenant_id, task_id))

    def _lookup_idempotency(self, *, tenant_id: str, idempotency_key: str) -> str | None:
        record = self._store.get(
            _partition(tenant_id),
            f"{_IDEMPOTENCY_PREFIX}{idempotency_key}",
        )
        if record is None:
            return None
        task_id = str(record.data.get("task_id") or "").strip()
        return task_id or None

    def _load(self, handle: TaskHandle) -> dict[str, object] | None:
        tenant_id = handle.tenant_id
        if not tenant_id:
            return None
        record = self._store.get(_partition(tenant_id), handle.task_id)
        if record is None:
            return None
        return dict(record.data)

    def _list_task_rows(self, *, tenant_id: str, limit: int) -> list[dict[str, object]]:
        result = self._store.query(_partition(tenant_id), limit=limit)
        rows: list[dict[str, object]] = []
        for doc in result.documents:
            if str(doc.row_key).startswith(_IDEMPOTENCY_PREFIX):
                continue
            if "task_id" not in doc.data or "task_name" not in doc.data:
                continue
            rows.append(dict(doc.data))
        rows.sort(key=lambda item: float(item.get("created_at_epoch") or 0.0))
        return rows

    def health(self):  # type: ignore[override]
        from intergrax.integrations.contracts.base import HealthStatus

        return HealthStatus(healthy=True, detail="document_store_task_queue")
