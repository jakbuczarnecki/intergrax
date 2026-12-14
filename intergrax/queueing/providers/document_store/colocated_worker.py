# © Artur Czarnecki. All rights reserved.

"""Co-located worker that drains DocumentStoreTaskQueue via TaskExecutionRegistry."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from datetime import UTC, datetime

from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.contracts.lease_claim import LeaseOwnership, StaleClaimError
from intergrax.queueing.contracts.task_queue import (
    TaskExecutionIdentity,
    TaskHandle,
    TaskRequest,
    TaskStatus,
)
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
    TaskDeliveryMismatchError,
    TaskRowClaimContext,
)
from intergrax.queueing.providers.document_store.task_row_lease import invocation_claim_from_row
from intergrax.queueing.worker.execution import (
    IdempotencyLockConflictError,
    RetryableHandlerError,
    execute_logical_task,
)
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.queueing.worker.result_codec import encode_logical_task_result
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.background_execution.identity_persistence import (
    BackgroundExecutionIdentityPersistence,
)
from intergrax.runtime.background_execution.identity_types import (
    PersistedBackgroundExecutionIdentity,
)
from intergrax.runtime.background_execution.reentry_admission import (
    BackgroundExecutionReentryDisposition,
    admit_background_execution_reentry,
)
from intergrax.runtime.background_execution.required_audit_evidence import (
    admit_background_execution_handler,
)
from intergrax.runtime.background_execution.transport_ref import (
    BackgroundTransportExecutionRef,
)
from intergrax.runtime.execution.attempt_lifecycle.service import AttemptLifecycleService
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.execution.identity_authority import BackgroundTransportIdentity
from intergrax.runtime.observability.causal_evidence_persistence import (
    CausalEvidencePersistence,
)

logger = logging.getLogger(__name__)

InterruptedHandler = Callable[[TaskHandle, TaskRequest], None]
TerminalFailureHandler = Callable[[TaskHandle, TaskRequest], None]


_CLAIM_LEASE_SECONDS = 300
_HEARTBEAT_JOIN_SECONDS = 30.0


def _utc_now() -> datetime:
    return datetime.now(UTC)


def lease_expired_during_handler(lease_expires_at: datetime, *, now: datetime) -> bool:
    """True when the claim lease ended before the handler returned (the row may have been reclaimed)."""
    return lease_expires_at.astimezone(UTC) <= now.astimezone(UTC)


class _LeaseHeartbeat:
    """Renews the fenced row lease while one handler runs (V2-QW-2).

    One daemon thread per running handler, started by ``start`` and always ended by ``stop`` (called in a
    ``finally`` around the handler, so a raising handler is covered). The first renewal happens one
    interval after the start: a handler that returns sooner causes no extra write. A lost claim
    (``StaleClaimError``) ends the beat for good and is logged once; any other renewal error is logged
    and retried at the next interval. ``stop`` returns the ownership to present for settlement.
    """

    def __init__(
        self,
        queue: DocumentStoreTaskQueue,
        handle: TaskHandle,
        ownership: LeaseOwnership,
        *,
        lease_seconds: int,
        interval_seconds: float,
        join_seconds: float = _HEARTBEAT_JOIN_SECONDS,
    ) -> None:
        self._queue = queue
        self._handle = handle
        self._ownership = ownership
        self._lease_seconds = lease_seconds
        self._interval_seconds = interval_seconds
        self._stopped = threading.Event()
        self._join_seconds = join_seconds
        self._thread = threading.Thread(
            target=self._run,
            name="intergrax-document-store-task-lease-heartbeat",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> LeaseOwnership:
        """End the beat (before settlement) and return the latest ownership.

        Only the heartbeat thread assigns ``_ownership`` (one reference assignment). If a renewal hangs
        past the join timeout, the last known ownership is returned and a warning is logged; a renewal
        that lands later moves the row's lease end, so settlement with the older ownership no longer
        matches the claim and ends in ``StaleClaimError`` (fenced, never an overwrite).
        """
        self._stopped.set()
        self._thread.join(timeout=self._join_seconds)
        if self._thread.is_alive():
            logger.warning(
                "document_store_task_worker_lease_heartbeat_join_timeout task_id=%s: "
                "a renewal is still in flight; settling with the last known ownership (fenced)",
                self._handle.task_id,
            )
        return self._ownership

    def _run(self) -> None:
        while not self._stopped.wait(self._interval_seconds):
            try:
                self._ownership = self._queue.renew_row_claim(
                    self._handle,
                    presented_claim=self._ownership,
                    lease_seconds=self._lease_seconds,
                )
            except StaleClaimError:
                logger.warning(
                    "document_store_task_worker_lease_renewal_lost task_id=%s: "
                    "the claim is gone; settlement stays fenced",
                    self._handle.task_id,
                )
                return
            except Exception:  # noqa: BLE001 - the next interval retries; settlement stays fenced
                logger.exception(
                    "document_store_task_worker_lease_renewal_failed task_id=%s",
                    self._handle.task_id,
                )


class DocumentStoreTaskWorkerStillRunning(RuntimeError):
    """``start()`` refused: the consumer of an earlier run has not ended after ``stop()`` (EX-L-06)."""


class DocumentStoreTaskWorker:
    """Platform consumer for durable DocumentStore-backed MessageBus tasks.

    Lease bound (V2-QW-2): while a handler runs, a heartbeat thread renews the fenced lease of the
    task row (``DocumentStoreTaskQueue.renew_row_claim``, a compare-and-set on the current claim)
    every third of the lease; it ends before settlement on every exit path. A handler that outlives
    the lease therefore keeps its row, as long as its claim is intact. A dead worker stops renewing,
    so its row is reclaimed once the lease ends. A renewal that fails (claim lost or reclaimed) is
    logged and never resurrects the row: every settlement stays fenced (``StaleClaimError`` ends
    it), and a lease overrun is logged when the last lease ended before the handler returned. The
    idempotency-store ledger claim (granted for the same lease) is renewed by its own heartbeat inside
    ``execute_logical_task`` (``IdempotencyStore.renew_lease_with_claim``, every third of the lease, ended
    before settlement), so a keyed handler running past the lease can still complete its ledger entry;
    the row heartbeat renews only the task row, the ledger heartbeat only the ledger entry. Limit: tool
    invocations through the runtime tool invoker claim the same ledger and are not renewed (a tool that
    outlives the lease of its claim still ends UNCERTAIN). Only a delivery refused BEFORE
    reentry admission (request does not match its row, bootstrap identity conflict) is settled
    ``FAILED`` (fenced), and only if no canonical terminal may stand; a refusal AFTER reentry
    (reentry identity mismatch, refused terminal settlement) writes nothing, logs a warning and
    leaves the row to its lease (AF-0007 R02/R04). Handlers that can exceed the lease should be
    idempotent.
    """

    def __init__(
        self,
        queue: DocumentStoreTaskQueue,
        registry: TaskExecutionRegistry,
        *,
        poll_interval_seconds: float = 0.25,
        claim_limit: int = 4,
        on_interrupted: InterruptedHandler | None = None,
        on_terminal_failure: TerminalFailureHandler | None = None,
        identity_persistence: BackgroundExecutionIdentityPersistence,
        causal_evidence_persistence: CausalEvidencePersistence,
        attempt_lifecycle: AttemptLifecycleService,
        execution_terminal: ExecutionTerminalService,
        retry_policy: RetryPolicy | None = None,
        idempotency_store: IdempotencyStore | None = None,
        lease_heartbeat_interval_seconds: float | None = None,
    ) -> None:
        if retry_policy is not None:
            retry_policy.validate()
        self._retry_policy = retry_policy
        self._queue = queue
        self._registry = registry
        self._poll_interval_seconds = poll_interval_seconds
        self._claim_limit = claim_limit
        self._on_interrupted = on_interrupted
        self._on_terminal_failure = on_terminal_failure
        self._identity_persistence = identity_persistence
        self._causal_evidence_persistence = causal_evidence_persistence
        self._attempt_lifecycle = attempt_lifecycle
        self._execution_terminal = execution_terminal
        self._idempotency_store = idempotency_store
        self._lease_heartbeat_interval_seconds = lease_heartbeat_interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._in_flight = 0
        self._idle = threading.Condition()

    def start(self) -> None:
        """Recover interrupted rows, then start one consumer thread.

        A no-op while the current consumer runs. Raises ``DocumentStoreTaskWorkerStillRunning`` when a
        previous ``stop()`` timed out and its consumer is still inside a handler (EX-L-06): starting
        another consumer next to it would run two consumers over one queue.
        """
        thread = self._thread
        if thread is not None and thread.is_alive():
            if not self._stop.is_set():
                return
            raise DocumentStoreTaskWorkerStillRunning(
                "document_store_task_worker_still_running: the previous consumer has not ended after stop()",
            )
        self._thread = None
        recovery_budget = self._retry_policy.max_retries if self._retry_policy is not None else None
        for handle, request in self._queue.recover_interrupted_running(
            max_retries=recovery_budget,
        ):
            if self._on_interrupted is not None:
                try:
                    self._on_interrupted(handle, request)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "document_store_task_worker_interrupt_hook_failed task_id=%s",
                        handle.task_id,
                    )
        # A fresh event per run: a late consumer of an earlier run can never observe a cleared event.
        stop_event = threading.Event()
        self._stop = stop_event
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(stop_event,),
            name="intergrax-document-store-task-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout_seconds: float = 10.0) -> bool:
        """Close intake and join the consumer; True when it has ended.

        When the join times out the consumer is still referenced (False is returned), so a later
        ``start()`` refuses instead of starting a second consumer next to it.
        """
        self.stop_intake()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_seconds)
        if thread is not None and thread.is_alive():
            return False
        self._thread = None
        return True

    def stop_intake(self) -> None:
        """Stop claiming new rows without joining; rows already claimed are still handled."""
        with self._idle:
            self._stop.set()

    def in_flight_count(self) -> int:
        """Claimed rows not settled yet, plus a claim of the consumer loop that is in progress."""
        with self._idle:
            return self._in_flight

    def wait_idle(self, timeout_seconds: float) -> bool:
        """Wait until no claimed row is being handled; True when idle within the timeout."""
        with self._idle:
            return self._idle.wait_for(lambda: self._in_flight == 0, timeout=timeout_seconds)

    def drain_once(self) -> int:
        return self._drain(claim_slot_held=False)

    def _drain(self, *, claim_slot_held: bool) -> int:
        """Claim and handle one batch; a claim slot held by the caller is handed over to the claimed rows."""
        owner_id = f"document-worker-{os.getpid()}"
        try:
            claimed = self._queue.claim_pending(
                limit=self._claim_limit,
                claim_context=TaskRowClaimContext(
                    owner_id=owner_id,
                    lease_seconds=_CLAIM_LEASE_SECONDS,
                )
                if self._queue._idempotency_store is not None
                else None,
            )
            # One running row counts once: the rows replace the claim slot in one step.
            with self._idle:
                self._in_flight += len(claimed)
            if claim_slot_held:
                claim_slot_held = False
                self._settle_in_flight()
        finally:
            if claim_slot_held:
                self._settle_in_flight()
        remaining = len(claimed)
        try:
            for handle, request in claimed:
                try:
                    try:
                        presented: LeaseOwnership | None = None
                        transport_ref = BackgroundTransportExecutionRef(
                            tenant_id=request.tenant_id,
                            provider=handle.provider,
                            transport_task_id=handle.task_id,
                        )
                        row = self._queue._load(handle)
                        row_claim = (
                            invocation_claim_from_row(row, tenant_id=request.tenant_id) if row is not None else None
                        )
                        if row_claim is not None:
                            presented = LeaseOwnership(
                                owner_id=row_claim.owner_id,
                                lease_expires_at=row_claim.lease_expires_at,
                                fence=row_claim.fence,
                            )
                        try:
                            self._queue.assert_authoritative_claimed_request(
                                handle,
                                request,
                                presented_claim=presented,
                            )
                        except TaskDeliveryMismatchError as mismatch:
                            self._settle_delivery_mismatch(
                                handle,
                                mismatch,
                                presented_claim=presented,
                                transport_ref=transport_ref,
                                request=request,
                            )
                            continue
                        carried = request.identity
                        if carried is not None and carried.has_canonical_execution_ids():
                            try:
                                self._bind_carried_bootstrap_identity(transport_ref, carried)
                            except TaskDeliveryMismatchError as mismatch:
                                self._settle_delivery_mismatch(
                                    handle,
                                    mismatch,
                                    presented_claim=presented,
                                    transport_ref=transport_ref,
                                    request=request,
                                )
                                continue
                        reentry = admit_background_execution_reentry(
                            transport_ref=transport_ref,
                            identity_persistence=self._identity_persistence,
                            attempt_lifecycle=self._attempt_lifecycle,
                            execution_terminal=self._execution_terminal,
                        )
                        execution_identity = reentry.identity
                        if carried is not None and carried.has_canonical_execution_ids():
                            if not self._reentry_matches_carried_row(
                                carried=carried,
                                tenant_id=request.tenant_id,
                                execution_identity=execution_identity,
                            ):
                                # After reentry the canonical terminal may already be recorded:
                                # fail closed, write nothing, leave the row to its lease (AF-0007 R02).
                                logger.warning(
                                    "document_store_task_worker_reentry_identity_refused task_id=%s "
                                    "reason=reentry identity does not match the carried row identity "
                                    "(row left to its lease)",
                                    handle.task_id,
                                )
                                continue
                        if reentry.disposition is BackgroundExecutionReentryDisposition.TERMINAL_ALREADY_RECORDED:
                            try:
                                self._queue.settle_running_row_for_recorded_terminal(
                                    handle,
                                    execution_terminal=self._execution_terminal,
                                    tenant_id=request.tenant_id,
                                    task_id=str(execution_identity.task_id),
                                    run_id=str(execution_identity.run_id),
                                    presented_claim=presented,
                                )
                            except TaskDeliveryMismatchError as mismatch:
                                # A refused terminal settlement never becomes a synthetic FAILED
                                # (AF-0007 R04): fail closed and leave the row to its lease.
                                logger.warning(
                                    "document_store_task_worker_terminal_settlement_refused task_id=%s "
                                    "reason=%s (row left to its lease)",
                                    handle.task_id,
                                    mismatch,
                                )
                                continue
                            continue
                        idem_store = self._idempotency_store or self._queue._idempotency_store
                        heartbeat = self._start_lease_heartbeat(handle, presented)
                        try:
                            result = admit_background_execution_handler(
                                transport_ref=transport_ref,
                                execution_identity=execution_identity,
                                causal_evidence_persistence=self._causal_evidence_persistence,
                                handler=lambda: execute_logical_task(
                                    registry=self._registry,
                                    logical_task_name=request.task_name,
                                    tenant_id=execution_identity.tenant_id,
                                    run_id=str(execution_identity.run_id),
                                    payload=request.payload,
                                    idempotency_key=request.idempotency_key,
                                    idempotency_store=idem_store,
                                    execution_identity=execution_identity,
                                    existing_claim=row_claim,
                                    lease_renewal_interval_seconds=self._lease_heartbeat_interval_seconds,
                                ),
                            )
                        finally:
                            # The beat ends before any settlement, also when the handler raised.
                            if heartbeat is not None:
                                presented = heartbeat.stop()
                        if presented is not None and lease_expired_during_handler(
                            presented.lease_expires_at, now=_utc_now()
                        ):
                            logger.warning(
                                "document_store_task_worker_lease_expired_during_handler task_id=%s task_name=%s: "
                                "the row may have been reclaimed; settlement is fenced",
                                handle.task_id,
                                request.task_name,
                            )
                        if result.success:
                            output = encode_logical_task_result(result)
                            self._queue.mark_succeeded(
                                handle,
                                output=output,
                                presented_claim=presented,
                            )
                        else:
                            message = result.error.error_message if result.error is not None else "handler_failed"
                            self._queue.mark_failed(
                                handle,
                                error_message=message,
                                presented_claim=presented,
                            )
                    except StaleClaimError:
                        continue
                    except Exception as exc:  # noqa: BLE001 - worker plane normalizes failures
                        logger.exception(
                            "document_store_task_worker_failed task_id=%s task_name=%s",
                            handle.task_id,
                            request.task_name,
                        )
                        self._settle_exception(handle, exc, presented_claim=presented)
                    finally:
                        self._notify_terminal_failure(handle, request)
                finally:
                    remaining -= 1
                    self._settle_in_flight(1)
        finally:
            # Rows not reached because a settlement raised are not handled here any more: never leak them.
            if remaining:
                self._settle_in_flight(remaining)
        return len(claimed)

    def _start_lease_heartbeat(
        self,
        handle: TaskHandle,
        presented: LeaseOwnership | None,
    ) -> _LeaseHeartbeat | None:
        """Start the lease heartbeat for a row that carries a claim; None for a row without one."""
        if presented is None:
            return None
        interval = self._lease_heartbeat_interval_seconds
        if interval is None:
            interval = _CLAIM_LEASE_SECONDS / 3
        heartbeat = _LeaseHeartbeat(
            self._queue,
            handle,
            presented,
            lease_seconds=_CLAIM_LEASE_SECONDS,
            interval_seconds=interval,
        )
        heartbeat.start()
        return heartbeat

    def _settle_delivery_mismatch(
        self,
        handle: TaskHandle,
        mismatch: TaskDeliveryMismatchError,
        *,
        presented_claim: LeaseOwnership | None,
        transport_ref: BackgroundTransportExecutionRef,
        request: TaskRequest,
    ) -> None:
        """Settle a delivery refused BEFORE reentry ``FAILED`` (fenced), unless a terminal may stand.

        Only the two refusals ahead of ``admit_background_execution_reentry``
        (authoritative-request check, bootstrap identity binding) settle here, and only when
        no canonical terminal is recorded for the persisted or carried task id; an unreadable
        terminal counts as recorded. Refusals after reentry never write FAILED.
        """
        if self._terminal_may_stand(transport_ref, request):
            logger.warning(
                "document_store_task_worker_delivery_mismatch_not_settled task_id=%s "
                "reason=%s (a canonical terminal may stand; row left to its lease)",
                handle.task_id,
                mismatch,
            )
            return
        try:
            self._queue.mark_failed(
                handle,
                error_message=f"delivery_mismatch: {mismatch}",
                presented_claim=presented_claim,
            )
        except StaleClaimError:
            # Not our row any more (lease lost or reclaimed): leave it to its current owner.
            pass
        except Exception:  # noqa: BLE001 - the row stays RUNNING under its lease (recoverable)
            logger.exception(
                "document_store_task_worker_mismatch_settlement_failed task_id=%s",
                handle.task_id,
            )

    def _terminal_may_stand(self, transport_ref: BackgroundTransportExecutionRef, request: TaskRequest) -> bool:
        """True if a canonical terminal is recorded (or cannot be ruled out) for this delivery."""
        try:
            task_ids: set[str] = set()
            persisted = self._identity_persistence.load(transport_ref)
            if persisted is not None:
                task_ids.add(str(persisted.task_id))
            if request.identity is not None and request.identity.task_id:
                task_ids.add(str(request.identity.task_id))
            return any(
                self._execution_terminal.get_terminal_record(tenant_id=request.tenant_id, task_id=task_id) is not None
                for task_id in task_ids
            )
        except Exception:  # noqa: BLE001 - unreadable authority: fail closed, write nothing
            return True

    def _notify_terminal_failure(self, handle: TaskHandle, request: TaskRequest) -> None:
        """Report a row that ended ``FAILED`` or ``DEAD_LETTERED``; a row awaiting retry is not reported."""
        if self._on_terminal_failure is None:
            return
        try:
            status = self._queue.get_status_if_present(handle)
            if status in (TaskStatus.FAILED, TaskStatus.DEAD_LETTERED):
                self._on_terminal_failure(handle, request)
        except Exception:  # noqa: BLE001 - a hook failure never stops the consumer
            logger.exception(
                "document_store_task_worker_terminal_failure_hook_failed task_id=%s",
                handle.task_id,
            )

    def _drain_if_open(self, stop_event: threading.Event) -> int:
        """One loop iteration; intake check and claim slot are taken under one lock (no drain race)."""
        with self._idle:
            if stop_event.is_set():
                return 0
            self._in_flight += 1  # the claim in progress counts as active work
        return self._drain(claim_slot_held=True)

    def _settle_in_flight(self, count: int = 1) -> None:
        with self._idle:
            self._in_flight -= count
            if self._in_flight == 0:
                self._idle.notify_all()

    @staticmethod
    def _carried_bootstrap_quadruple_matches(
        persisted: PersistedBackgroundExecutionIdentity,
        carried: TaskExecutionIdentity,
    ) -> bool:
        return (
            str(persisted.task_id) == carried.task_id
            and str(persisted.run_id) == carried.run_id
            and str(persisted.attempt_id) == carried.attempt_id
            and str(persisted.execution_id) == carried.execution_id
        )

    def _bind_carried_bootstrap_identity(
        self,
        transport_ref: BackgroundTransportExecutionRef,
        carried: TaskExecutionIdentity,
    ) -> None:
        """Adopt canonical identity carried on the envelope (PDC-D7-R016)."""
        persisted = self._identity_persistence.store_if_absent(
            transport_ref,
            BackgroundTransportIdentity(
                task_id=carried.task_id,
                run_id=carried.run_id,
                attempt_id=carried.attempt_id,
                execution_id=carried.execution_id,
            ),
        )
        if not self._carried_bootstrap_quadruple_matches(persisted, carried):
            raise TaskDeliveryMismatchError(
                "document worker refused: carried identity conflicts with existing bootstrap mapping",
            )

    @staticmethod
    def _reentry_matches_carried_row(
        *,
        carried: TaskExecutionIdentity,
        tenant_id: str,
        execution_identity,
    ) -> bool:
        if execution_identity.tenant_id != tenant_id:
            return False
        return (
            str(execution_identity.task_id) == carried.task_id
            and str(execution_identity.run_id) == carried.run_id
            and str(execution_identity.execution_id) == carried.execution_id
        )

    def _settle_exception(
        self,
        handle: TaskHandle,
        exc: Exception,
        *,
        presented_claim: LeaseOwnership | None = None,
    ) -> None:
        """Retryable errors consume the retry budget; exhaustion dead-letters."""
        policy = self._retry_policy
        if policy is not None and _is_retryable(policy, exc):
            self._queue.retry_or_dead_letter(
                handle,
                error_message=str(exc),
                retry_policy=policy,
                presented_claim=presented_claim,
            )
            return
        self._queue.mark_failed(handle, error_message=str(exc), presented_claim=presented_claim)

    def _run_loop(self, stop_event: threading.Event) -> None:
        delay_raw = (os.environ.get("INTERGRAX_DOCUMENT_STORE_TASK_WORKER_START_DELAY_SECONDS") or "").strip()
        if delay_raw:
            try:
                delay = float(delay_raw)
            except ValueError:
                delay = 0.0
            if delay > 0:
                if stop_event.wait(delay):
                    return
        consecutive_failures = 0
        while not stop_event.is_set():
            try:
                processed = self._drain_if_open(stop_event)
            except Exception:  # noqa: BLE001 - one failed iteration must not end the consumer thread
                # A claim error or a failed settlement leaves the row RUNNING under its lease (recoverable,
                # never marked succeeded, never re-run here); the in-flight count was settled by _drain.
                consecutive_failures += 1
                logger.exception(
                    "document_store_task_worker_iteration_failed consecutive_failures=%d",
                    consecutive_failures,
                )
                stop_event.wait(_failure_backoff_seconds(self._poll_interval_seconds, consecutive_failures))
                continue
            consecutive_failures = 0
            if processed == 0:
                stop_event.wait(self._poll_interval_seconds)


_MAX_FAILURE_BACKOFF_SECONDS = 30.0


def _failure_backoff_seconds(poll_interval_seconds: float, consecutive_failures: int) -> float:
    """Exponential backoff from the poll interval, capped; interruptible by the caller's stop event."""
    base = max(poll_interval_seconds, 0.05)
    exponent = min(max(consecutive_failures - 1, 0), 10)
    return min(base * (2**exponent), _MAX_FAILURE_BACKOFF_SECONDS)


def _is_retryable(policy: RetryPolicy, exc: Exception) -> bool:
    if isinstance(exc, IdempotencyLockConflictError):
        return policy.retry_on_lock_conflict
    if isinstance(exc, RetryableHandlerError):
        return policy.retry_on_handler_exception
    return False
