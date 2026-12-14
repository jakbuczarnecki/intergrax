# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import random
from collections.abc import Callable
from typing import TYPE_CHECKING

from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.contracts.lease_claim import LeaseOwnership, StaleClaimError
from intergrax.distributed.contracts.rate_limiter import (
    DistributedRateLimiter,
    RateLimitResult,
)
from intergrax.queueing.contracts.task_queue import (
    TaskExecutionIdentity,
    TaskHandle,
    TaskStatus,
    is_terminal_task_status,
)
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DOCUMENT_STORE_TASK_QUEUE_PROVIDER,
    DocumentStoreTaskQueue,
    DocumentStoreWakeClaimNotGrantedError,
    TaskDeliveryMismatchError,
    TaskRowClaimContext,
)
from intergrax.queueing.providers.document_store.lease_heartbeat import _LeaseHeartbeat
from intergrax.queueing.providers.document_store.task_row_lease import invocation_claim_from_row
from intergrax.queueing.worker.execution import (
    IdempotencyLockConflictError,
    RetryableHandlerError,
    execute_logical_task,
)
from intergrax.queueing.worker.rate_limit_event import RateLimitEvent
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.queueing.worker.result_codec import encode_logical_task_result
from intergrax.queueing.worker.retry_backoff import calculate_retry_countdown
from intergrax.queueing.worker.retry_event import RetryEvent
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

if TYPE_CHECKING:
    from celery import Celery


def _assert_durable_wake_mode_consistent(
    *,
    document_task_id: str | None,
    document_store_task_queue: DocumentStoreTaskQueue | None,
) -> None:
    has_queue = document_store_task_queue is not None
    if document_task_id == "":
        raise DocumentStoreWakeClaimNotGrantedError(
            "document store wake requires a non-empty durable task id",
        )
    has_row_ref = document_task_id is not None
    if has_row_ref != has_queue:
        raise DocumentStoreWakeClaimNotGrantedError(
            "durable wake binding mismatch: document_task_id and "
            "document_store_task_queue must both be present or both absent",
        )


def _durable_wake_terminal_ack() -> bytes:
    from pydantic import BaseModel

    from intergrax.tools.execution_models import ToolExecutionResult

    class _TerminalAck(BaseModel):
        terminal_duplicate: bool = True

    return encode_logical_task_result(ToolExecutionResult.ok(_TerminalAck()))


class _DurableWakeEndNotRecordedError(DocumentStoreWakeClaimNotGrantedError):
    """The task end is not durably recorded, so the wake message must not be acknowledged."""


class _DurableWakeDeferredError(DocumentStoreWakeClaimNotGrantedError):
    """The row is not terminal and cannot be claimed yet; the wake must be delivered again."""

    def __init__(self, message: str, *, countdown: float) -> None:
        super().__init__(message)
        self.countdown = countdown


def _verify_durable_wake_settlement(
    *,
    document_store_task_queue: DocumentStoreTaskQueue,
    handle: TaskHandle,
    result,
    encoded_success: bytes | None,
) -> bytes:
    """Fail closed when durable settlement does not match the handler outcome."""
    from intergrax.tools.execution_models import ToolExecutionResult

    durable = document_store_task_queue.get_result(handle)
    if durable is None:
        raise DocumentStoreWakeClaimNotGrantedError(
            "durable wake settlement unconfirmed: no terminal task result",
        )
    if result.success:
        if durable.status is not TaskStatus.SUCCEEDED:
            raise DocumentStoreWakeClaimNotGrantedError(
                f"durable wake settlement unconfirmed: expected SUCCEEDED got {durable.status.value}",
            )
        expected = encoded_success
        if expected is None:
            expected = encode_logical_task_result(result)
        if durable.output != expected:
            raise DocumentStoreWakeClaimNotGrantedError(
                "durable wake settlement unconfirmed: persisted output does not match encoded logical task result",
            )
        return expected
    expected_error = (result.error.error_message if result.error is not None else "handler_failed")[:500]
    if durable.status is not TaskStatus.FAILED:
        raise DocumentStoreWakeClaimNotGrantedError(
            f"durable wake settlement unconfirmed: expected FAILED got {durable.status.value}",
        )
    if (durable.error_message or "") != expected_error:
        raise DocumentStoreWakeClaimNotGrantedError(
            "durable wake settlement unconfirmed: persisted error does not match handler failure",
        )
    if not isinstance(result, ToolExecutionResult):
        raise DocumentStoreWakeClaimNotGrantedError(
            "durable wake settlement unconfirmed: unexpected handler result type",
        )
    return encode_logical_task_result(result)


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
    *,
    identity_persistence: BackgroundExecutionIdentityPersistence,
    transport_ref: BackgroundTransportExecutionRef,
    carried: TaskExecutionIdentity,
) -> None:
    persisted = identity_persistence.store_if_absent(
        transport_ref,
        BackgroundTransportIdentity(
            task_id=carried.task_id,
            run_id=carried.run_id,
            attempt_id=carried.attempt_id,
            execution_id=carried.execution_id,
        ),
    )
    if not _carried_bootstrap_quadruple_matches(persisted, carried):
        raise DocumentStoreWakeClaimNotGrantedError(
            "durable wake refused: carried identity conflicts with existing bootstrap mapping",
        )


def _assert_reentry_matches_carried_row(
    *,
    carried: TaskExecutionIdentity,
    tenant_id: str,
    execution_identity,
) -> None:
    if execution_identity.tenant_id != tenant_id:
        raise DocumentStoreWakeClaimNotGrantedError(
            "durable wake refused: reentry tenant does not match carried row tenant",
        )
    if (
        str(execution_identity.task_id) != carried.task_id
        or str(execution_identity.run_id) != carried.run_id
        or str(execution_identity.execution_id) != carried.execution_id
    ):
        raise DocumentStoreWakeClaimNotGrantedError(
            "durable wake refused: reentry identity does not match carried row identity",
        )


def _wake_error_is_retried(exc: Exception, retry_policy: RetryPolicy) -> bool:
    """True when the dispatcher retries this error through the retry policy (same rule as the retry branch)."""
    if isinstance(exc, IdempotencyLockConflictError):
        return retry_policy.retry_on_lock_conflict
    if isinstance(exc, RetryableHandlerError):
        return retry_policy.retry_on_handler_exception
    return False


def _execute_document_store_wake(
    *,
    self,
    document_store_task_queue: DocumentStoreTaskQueue,
    document_task_id: str,
    logical_task_name: str,
    tenant_id: str,
    run_id: str,
    payload: bytes,
    idempotency_key: str | None,
    registry: TaskExecutionRegistry,
    idempotency_store: IdempotencyStore | None,
    lock_ttl_seconds: int | None,
    completed_ttl_seconds: int | None,
    identity_persistence: BackgroundExecutionIdentityPersistence,
    causal_evidence_persistence: CausalEvidencePersistence,
    attempt_lifecycle: AttemptLifecycleService,
    execution_terminal: ExecutionTerminalService,
    max_retries: int | None,
    retry_policy: RetryPolicy | None = None,
    lease_heartbeat_interval_seconds: float | None = None,
) -> bytes:
    """Run one durable wake: claim the task row, run the handler, settle the row (fenced).

    While the handler runs, a ``_LeaseHeartbeat`` renews the row claim every third of the lease
    (``lease_heartbeat_interval_seconds`` overrides the interval for tests). The beat ends on every exit
    path before settlement and settlement presents the ownership returned by ``stop()`` (the lease end is
    part of the claim match). A lost claim stays fenced (``StaleClaimError``), a dead worker stops
    renewing so its row is reclaimable at lease end.
    """
    handle = TaskHandle(
        task_id=document_task_id,
        provider=DOCUMENT_STORE_TASK_QUEUE_PROVIDER,
        tenant_id=tenant_id,
    )
    try:
        document_store_task_queue.assert_wake_envelope_matches(
            handle,
            tenant_id=tenant_id,
            logical_task_name=logical_task_name,
            transport_run_id=run_id,
            payload=payload,
            idempotency_key=idempotency_key,
        )
    except TaskDeliveryMismatchError as exc:
        raise DocumentStoreWakeClaimNotGrantedError(str(exc)) from exc

    status = document_store_task_queue.get_status_if_present(handle)
    if status is not None and is_terminal_task_status(status):
        return _durable_wake_terminal_ack()

    lease_seconds = lock_ttl_seconds or document_store_task_queue._default_lease_seconds
    owner_id = f"celery-wake-{self.request.id}"
    claim_context = TaskRowClaimContext(owner_id=owner_id, lease_seconds=lease_seconds)
    wake_claim = document_store_task_queue.claim_task_for_wake(handle, claim_context=claim_context)
    if wake_claim is None and document_store_task_queue.recover_interrupted_wake(
        handle,
        max_retries=max_retries,
    ):
        wake_claim = document_store_task_queue.claim_task_for_wake(handle, claim_context=claim_context)
    if wake_claim is None:
        status = document_store_task_queue.get_status_if_present(handle)
        if status is not None and is_terminal_task_status(status):
            return _durable_wake_terminal_ack()
        message = f"document store wake could not claim task {document_task_id!r}"
        if status is None:
            raise DocumentStoreWakeClaimNotGrantedError(message)
        delay = document_store_task_queue.seconds_until_wake_claimable(handle)
        raise _DurableWakeDeferredError(message, countdown=delay or float(lease_seconds))

    presented: LeaseOwnership = wake_claim.presented_claim
    wake_request = wake_claim.request
    try:
        document_store_task_queue.assert_wake_envelope_matches(
            handle,
            tenant_id=tenant_id,
            logical_task_name=logical_task_name,
            transport_run_id=run_id,
            payload=payload,
            idempotency_key=idempotency_key,
            identity=wake_request.identity,
        )
        document_store_task_queue.assert_claimed_request_matches_wake_envelope(
            wake_request,
            logical_task_name=logical_task_name,
            transport_run_id=run_id,
            payload=payload,
            idempotency_key=idempotency_key,
        )
    except TaskDeliveryMismatchError as exc:
        raise DocumentStoreWakeClaimNotGrantedError(str(exc)) from exc

    try:
        document_store_task_queue.assert_authoritative_claimed_request(
            handle,
            wake_request,
            presented_claim=presented,
        )
    except TaskDeliveryMismatchError as exc:
        raise DocumentStoreWakeClaimNotGrantedError(str(exc)) from exc

    transport_ref = BackgroundTransportExecutionRef(
        tenant_id=tenant_id,
        provider="celery",
        transport_task_id=str(self.request.id),
    )
    carried = wake_request.identity
    if carried is not None and carried.has_canonical_execution_ids():
        _bind_carried_bootstrap_identity(
            identity_persistence=identity_persistence,
            transport_ref=transport_ref,
            carried=carried,
        )

    reentry = admit_background_execution_reentry(
        transport_ref=transport_ref,
        identity_persistence=identity_persistence,
        attempt_lifecycle=attempt_lifecycle,
        execution_terminal=execution_terminal,
    )
    execution_identity = reentry.identity
    if carried is not None and carried.has_canonical_execution_ids():
        _assert_reentry_matches_carried_row(
            carried=carried,
            tenant_id=wake_request.tenant_id,
            execution_identity=execution_identity,
        )
    if reentry.disposition is BackgroundExecutionReentryDisposition.TERMINAL_ALREADY_RECORDED:
        try:
            document_store_task_queue.settle_running_row_for_recorded_terminal(
                handle,
                execution_terminal=execution_terminal,
                tenant_id=tenant_id,
                task_id=str(execution_identity.task_id),
                run_id=str(execution_identity.run_id),
                presented_claim=presented,
            )
        except (TaskDeliveryMismatchError, StaleClaimError) as exc:
            raise DocumentStoreWakeClaimNotGrantedError(str(exc)) from exc
        return _durable_wake_terminal_ack()
    row = document_store_task_queue._load(handle)
    row_claim = invocation_claim_from_row(row, tenant_id=tenant_id) if row is not None else None

    beat_interval = lease_heartbeat_interval_seconds
    if beat_interval is None:
        beat_interval = lease_seconds / 3
    heartbeat = _LeaseHeartbeat(
        document_store_task_queue,
        handle,
        presented,
        lease_seconds=lease_seconds,
        interval_seconds=beat_interval,
    )
    heartbeat.start()
    try:
        result = admit_background_execution_handler(
            transport_ref=transport_ref,
            execution_identity=execution_identity,
            causal_evidence_persistence=causal_evidence_persistence,
            handler=lambda: execute_logical_task(
                registry=registry,
                logical_task_name=wake_request.task_name,
                tenant_id=execution_identity.tenant_id,
                run_id=str(execution_identity.run_id),
                payload=wake_request.payload,
                idempotency_key=wake_request.idempotency_key,
                idempotency_store=idempotency_store,
                lease_seconds=lock_ttl_seconds,
                completed_ttl_seconds=completed_ttl_seconds,
                execution_identity=execution_identity,
                existing_claim=row_claim,
                lease_renewal_interval_seconds=lease_heartbeat_interval_seconds,
            ),
        )
    except Exception as exc:
        presented = heartbeat.stop()
        try:
            if retry_policy is not None and _wake_error_is_retried(exc, retry_policy):
                # The redelivered wake must find a row the retry policy can still run: settle it
                # against the retry budget (back to PENDING, or dead-lettered once spent), not FAILED.
                document_store_task_queue.retry_or_dead_letter(
                    handle,
                    error_message=str(exc),
                    retry_policy=retry_policy,
                    presented_claim=presented,
                )
            else:
                document_store_task_queue.mark_failed(
                    handle,
                    error_message=str(exc),
                    presented_claim=presented,
                )
        except Exception as unrecorded:
            raise _DurableWakeEndNotRecordedError(str(unrecorded)) from unrecorded
        raise
    except BaseException:
        heartbeat.stop()
        raise
    presented = heartbeat.stop()

    encoded_success: bytes | None = None
    try:
        if result.success:
            encoded_success = encode_logical_task_result(result)
            document_store_task_queue.mark_succeeded(
                handle,
                output=encoded_success,
                presented_claim=presented,
            )
        else:
            message = result.error.error_message if result.error is not None else "handler_failed"
            document_store_task_queue.mark_failed(
                handle,
                error_message=message,
                presented_claim=presented,
            )
        return _verify_durable_wake_settlement(
            document_store_task_queue=document_store_task_queue,
            handle=handle,
            result=result,
            encoded_success=encoded_success,
        )
    except Exception as unrecorded:
        raise _DurableWakeEndNotRecordedError(str(unrecorded)) from unrecorded


def register_dispatcher_task(
    app: Celery,
    registry: TaskExecutionRegistry,
    idempotency_store: IdempotencyStore | None = None,
    rate_limiter: DistributedRateLimiter | None = None,
    *,
    lock_ttl_seconds: int | None = None,
    completed_ttl_seconds: int | None = None,
    retry_policy: RetryPolicy | None = None,
    on_retry_scheduled: Callable[[RetryEvent], None] | None = None,
    rate_limit_config: Callable[[str], tuple[int, float]] | None = None,
    on_rate_limited: Callable[[RateLimitEvent], None] | None = None,
    identity_persistence: BackgroundExecutionIdentityPersistence,
    causal_evidence_persistence: CausalEvidencePersistence,
    attempt_lifecycle: AttemptLifecycleService,
    execution_terminal: ExecutionTerminalService,
    document_store_task_queue: DocumentStoreTaskQueue | None = None,
) -> None:
    """
    Registers the generic execution task into Celery app.

    This must be called during worker composition phase.
    """

    if retry_policy is not None:
        retry_policy.validate()

    if rate_limiter is not None and retry_policy is None:
        raise ValueError("retry_policy must be provided when rate_limiter is enabled.")

    resolved_identity_persistence = identity_persistence
    resolved_causal_evidence_persistence = causal_evidence_persistence

    # Durable wake: the broker message stays unacknowledged until the task end is recorded.
    ack_after_settlement = document_store_task_queue is not None

    @app.task(
        name="intergrax.execute",
        bind=True,
        acks_late=ack_after_settlement,
        reject_on_worker_lost=ack_after_settlement,
    )
    def intergrax_execute(
        self,
        logical_task_name: str,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None = None,
        document_task_id: str | None = None,
    ) -> bytes:
        """
        Generic execution entrypoint.

        Dispatches execution to registered logical task handler.
        """

        _assert_durable_wake_mode_consistent(
            document_task_id=document_task_id,
            document_store_task_queue=document_store_task_queue,
        )

        # -------------------------
        # Tier-0: Distributed Rate Limiting
        # -------------------------
        if rate_limiter is not None:
            if rate_limit_config is None:
                raise ValueError("rate_limit_config must be provided when rate_limiter is enabled.")

            capacity, refill_rate_per_second = rate_limit_config(logical_task_name)

            result: RateLimitResult = rate_limiter.acquire(
                tenant_id=tenant_id,
                key=logical_task_name,
                capacity=int(capacity),
                refill_rate_per_second=float(refill_rate_per_second),
            )

            if not result.allowed:
                current_retries: int = self.request.retries

                if current_retries >= retry_policy.max_retries:
                    raise RuntimeError("rate_limited: max_retries reached")

                base_countdown: float = float(result.retry_after_seconds)

                # ---- RateLimit hook (attached to task, not closure) ----
                rate_limit_hook: Callable[[RateLimitEvent], None] | None = self.on_rate_limited  # type: ignore[attr-defined]

                if rate_limit_hook is not None:
                    rate_limit_event = RateLimitEvent(
                        logical_task_name=logical_task_name,
                        tenant_id=tenant_id,
                        retry_after_seconds=base_countdown,
                        remaining_tokens=result.remaining_tokens,
                        current_retries=current_retries,
                        max_retries=retry_policy.max_retries,
                    )
                    rate_limit_hook(rate_limit_event)

                # ---- Jitter (20%) ----
                jitter_window: float = base_countdown * 0.2
                jitter: float = random.uniform(0.0, jitter_window)
                countdown: float = base_countdown + jitter

                # ---- Retry hook ----
                retry_hook: Callable[[RetryEvent], None] | None = self.on_retry_scheduled  # type: ignore[attr-defined]

                if retry_hook is not None:
                    retry_event = RetryEvent(
                        logical_task_name=logical_task_name,
                        exception_type="RateLimited",
                        current_retries=current_retries,
                        max_retries=retry_policy.max_retries,
                        countdown_seconds=countdown,
                        reason="rate_limited",
                    )
                    retry_hook(retry_event)

                raise self.retry(
                    exc=RuntimeError("rate_limited"),
                    countdown=countdown,
                )

        # -------------------------
        # Core Execution
        # -------------------------
        try:
            if document_task_id is not None and document_store_task_queue is not None:
                return _execute_document_store_wake(
                    self=self,
                    document_store_task_queue=document_store_task_queue,
                    document_task_id=document_task_id,
                    logical_task_name=logical_task_name,
                    tenant_id=tenant_id,
                    run_id=run_id,
                    payload=payload,
                    idempotency_key=idempotency_key,
                    registry=registry,
                    idempotency_store=idempotency_store or document_store_task_queue._idempotency_store,
                    lock_ttl_seconds=lock_ttl_seconds,
                    completed_ttl_seconds=completed_ttl_seconds,
                    identity_persistence=resolved_identity_persistence,
                    causal_evidence_persistence=resolved_causal_evidence_persistence,
                    attempt_lifecycle=attempt_lifecycle,
                    execution_terminal=execution_terminal,
                    max_retries=retry_policy.max_retries if retry_policy is not None else None,
                    retry_policy=retry_policy,
                )
            transport_ref = BackgroundTransportExecutionRef(
                tenant_id=tenant_id,
                provider="celery",
                transport_task_id=str(self.request.id),
            )
            reentry = admit_background_execution_reentry(
                transport_ref=transport_ref,
                identity_persistence=resolved_identity_persistence,
                attempt_lifecycle=attempt_lifecycle,
                execution_terminal=execution_terminal,
            )
            if reentry.disposition is BackgroundExecutionReentryDisposition.TERMINAL_ALREADY_RECORDED:
                from pydantic import BaseModel

                from intergrax.tools.execution_models import ToolExecutionResult

                class _TerminalAck(BaseModel):
                    terminal_duplicate: bool = True

                return encode_logical_task_result(
                    ToolExecutionResult.ok(_TerminalAck()),
                )
            execution_identity = reentry.identity
            return encode_logical_task_result(
                admit_background_execution_handler(
                    transport_ref=transport_ref,
                    execution_identity=execution_identity,
                    causal_evidence_persistence=resolved_causal_evidence_persistence,
                    handler=lambda: execute_logical_task(
                        registry=registry,
                        logical_task_name=logical_task_name,
                        tenant_id=execution_identity.tenant_id,
                        run_id=str(execution_identity.run_id),
                        payload=payload,
                        idempotency_key=idempotency_key,
                        idempotency_store=idempotency_store,
                        lease_seconds=lock_ttl_seconds,
                        completed_ttl_seconds=completed_ttl_seconds,
                        execution_identity=execution_identity,
                    ),
                )
            )

        except _DurableWakeEndNotRecordedError as exc:
            if self.request.is_eager:
                raise
            from celery.exceptions import Reject

            raise Reject(str(exc), requeue=True) from exc
        except _DurableWakeDeferredError as exc:
            if self.request.is_eager:
                raise
            # Same transport task id, so the execution identity is unchanged. The deferral is not a
            # failed attempt, so the retry ceiling never drops the wake.
            raise self.retry(
                exc=exc,
                countdown=exc.countdown + 1.0,
                max_retries=self.request.retries + 1,
            ) from exc
        except (IdempotencyLockConflictError, RetryableHandlerError) as exc:
            if retry_policy is None:
                raise

            if isinstance(exc, IdempotencyLockConflictError):
                should_retry = retry_policy.retry_on_lock_conflict
                reason = "lock_conflict"
            else:
                should_retry = retry_policy.retry_on_handler_exception
                reason = "handler_transient"

            if not should_retry:
                raise

            current_retries: int = self.request.retries

            if current_retries >= retry_policy.max_retries:
                raise

            countdown: float = calculate_retry_countdown(
                policy=retry_policy,
                current_retries=current_retries,
            )

            retry_hook: Callable[[RetryEvent], None] | None = self.on_retry_scheduled  # type: ignore[attr-defined]

            if retry_hook is not None:
                retry_event = RetryEvent(
                    logical_task_name=logical_task_name,
                    exception_type=type(exc).__name__,
                    current_retries=current_retries,
                    max_retries=retry_policy.max_retries,
                    countdown_seconds=countdown,
                    reason=reason,
                )
                retry_hook(retry_event)

            raise self.retry(exc=exc, countdown=countdown)

    # ---------------------------------------------
    # Attach hooks to task instance (production-safe)
    # ---------------------------------------------
    intergrax_execute.on_rate_limited = on_rate_limited  # type: ignore[attr-defined]
    intergrax_execute.on_retry_scheduled = on_retry_scheduled  # type: ignore[attr-defined]
