# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel

from intergrax.contracts.background_egress_guard import refuse_outbound_egress
from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    IdempotencyStore,
    IdempotencyStoredRecordUnreadableError,
    InvocationClaim,
    InvocationStatus,
    InvocationUncertaintyError,
)
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.queueing.worker.registry import (
    BackgroundTaskHandler,
    TaskExecutionRegistry,
    assert_background_task_external_effects_use_runtime_tool_invoker,
    background_task_handler_declares_external_side_effects,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.background_execution.identity_admission import (
    assert_handler_run_id_matches_identity,
)
from intergrax.runtime.tools.ledger_claim_heartbeat import LedgerClaimHeartbeat
from intergrax.tools.execution_models import ToolExecutionError, ToolExecutionResult

_DEFAULT_LEASE_SECONDS = 300


class IdempotencyLockConflictError(RuntimeError):
    """
    Raised when idempotency ledger entry is currently STARTED by another execution.

    This is considered a retryable infrastructure-level exception.
    """

    pass


def _invoke_logical_task_handler(
    handler: BackgroundTaskHandler,
    *,
    tenant_id: str,
    run_id: str,
    payload: bytes,
    idempotency_key: str | None,
    execution_identity: BackgroundExecutionIdentity,
    on_handler_error: Callable[[Exception], None] | None,
    check_result_shape: bool,
) -> ToolExecutionResult[BaseModel]:
    try:
        try:
            result = _call_logical_task_handler(
                handler,
                tenant_id=tenant_id,
                run_id=run_id,
                payload=payload,
                idempotency_key=idempotency_key,
                execution_identity=execution_identity,
            )
        except asyncio.CancelledError as exc:
            if not check_result_shape:
                raise
            raise HandlerResultFaultError("handler result is missing: the handler was cancelled") from exc
        fault = _result_fault(result) if check_result_shape else None
        if fault is not None:
            raise HandlerResultFaultError(fault)
        return result
    except Exception as exc:
        if on_handler_error is not None:
            on_handler_error(exc)
        raise


def _call_logical_task_handler(
    handler: BackgroundTaskHandler,
    *,
    tenant_id: str,
    run_id: str,
    payload: bytes,
    idempotency_key: str | None,
    execution_identity: BackgroundExecutionIdentity,
) -> ToolExecutionResult[BaseModel]:
    assert_background_task_external_effects_use_runtime_tool_invoker(handler)
    if background_task_handler_declares_external_side_effects(handler):
        return handler(
            tenant_id=tenant_id,
            run_id=run_id,
            payload=payload,
            idempotency_key=idempotency_key,
            execution_identity=execution_identity,
        )
    # The declaration is self-attestation; the platform's outbound HTTP seam enforces it.
    with refuse_outbound_egress():
        return handler(
            tenant_id=tenant_id,
            run_id=run_id,
            payload=payload,
            idempotency_key=idempotency_key,
            execution_identity=execution_identity,
        )


class HandlerResultFaultError(TypeError):
    """The handler ran but gave no usable result."""


def _result_fault(result: object) -> str | None:
    if not isinstance(result, ToolExecutionResult):
        return f"handler result is not a ToolExecutionResult: {type(result).__name__}"
    if result.success:
        if result.output is not None and not isinstance(result.output, BaseModel):
            return f"handler result output is not a model: {type(result.output).__name__}"
    elif result.error is not None and not isinstance(result.error, ToolExecutionError):
        return f"handler result error is not a ToolExecutionError: {type(result.error).__name__}"
    return None


def _replayed(result: ToolExecutionResult[BaseModel], *, check_result_shape: bool) -> ToolExecutionResult[BaseModel]:
    fault = _result_fault(result) if check_result_shape else None
    if fault is not None:
        raise IdempotencyStoredRecordUnreadableError(f"Stored {fault}")
    return result


class RetryableHandlerError(RuntimeError):
    """
    Raised by logical task handler to indicate transient failure.

    This signals that the failure is retryable at the execution plane level.
    """

    pass


def _uncertain(ledger_key: str) -> InvocationUncertaintyError:
    return InvocationUncertaintyError(
        f"Invocation outcome uncertain for key '{ledger_key}'. Reconciliation required before retry.",
    )


def _completed_result(
    idempotency_store: IdempotencyStore,
    *,
    tenant_id: str,
    key: str,
) -> ToolExecutionResult[BaseModel]:
    cached = idempotency_store.get_completed_result(tenant_id=tenant_id, key=key)
    if cached is None:
        raise IdempotencyStoredRecordUnreadableError("Ledger inconsistency: COMPLETED without stored result.")
    return cached


def execute_logical_task(
    *,
    registry: TaskExecutionRegistry,
    logical_task_name: str,
    tenant_id: str,
    run_id: str,
    payload: bytes,
    idempotency_key: str | None,
    idempotency_store: IdempotencyStore | None,
    execution_identity: BackgroundExecutionIdentity,
    lease_seconds: int | None = None,
    completed_ttl_seconds: int | None = None,
    existing_claim: InvocationClaim | None = None,
    lease_renewal_interval_seconds: float | None = None,
    on_handler_error: Callable[[Exception], None] | None = None,
    check_result_shape: bool = False,
) -> ToolExecutionResult[BaseModel]:
    """
    Pure execution core for logical task dispatch.

    Ledger-based idempotency uses typed claim/owner/lease/fence semantics:
    - ``claim`` atomically acquires ownership or classifies existing state
    - COMPLETED results replay deterministically
    - UNCERTAIN outcomes require reconciliation (not safe blind retry), also when a
      re-claimed queue row brings its own ``existing_claim``; only a handler that declares
      no external side effects may run again
    - a handler that declares external side effects always runs under the ledger, keyed by
      its task and run when the request has no key; without a ledger it is refused
    - ``RetryableHandlerError`` releases the claim unless an external effect was admitted
    - while the handler runs, a heartbeat renews the ledger claim (``renew_lease_with_claim``) every third
      of its lease and ends before settlement on every exit path, so a handler that outlives the lease
      still settles its entry; a dead worker stops renewing and its claim expires into UNCERTAIN. This
      covers the claim this call took and a row's ``existing_claim`` alike: the row heartbeat of the
      colocated worker renews only the task ROW, never the ledger entry, so nothing renews it twice

    ``on_handler_error`` is told about an exception raised by the handler itself, before it
    propagates; ledger and admission errors are not reported to it.

    With ``check_result_shape`` a result that is not a ``ToolExecutionResult`` with a model
    output (or a ``CancelledError``) is a fault of the handler and is never stored. An effectful
    handler's claim is then marked UNCERTAIN, so its key never runs again; an unreadable stored
    result raises ``IdempotencyStoredRecordUnreadableError``.

    Does not depend on Celery.
    """

    handler = registry.get_handler(logical_task_name)
    assert_handler_run_id_matches_identity(
        handler_run_id=run_id,
        execution_identity=execution_identity,
    )
    resolved_tenant_id = execution_identity.tenant_id
    resolved_run_id = str(execution_identity.run_id)

    effectful = background_task_handler_declares_external_side_effects(handler)
    if effectful and idempotency_store is None:
        raise ValueError(
            "Background handlers with external side effects require an idempotency ledger. "
            "Configuration fault: this worker has no idempotency store."
        )

    if idempotency_store is None or (idempotency_key is None and not effectful):
        return _invoke_logical_task_handler(
            handler,
            tenant_id=resolved_tenant_id,
            run_id=resolved_run_id,
            payload=payload,
            idempotency_key=idempotency_key,
            execution_identity=execution_identity,
            on_handler_error=on_handler_error,
            check_result_shape=check_result_shape,
        )

    # A dead worker's unkeyed run must be found again as UNCERTAIN. The durable row keeps its
    # claim key whatever message wakes it; otherwise task and run survive a redelivery
    # (the execution id does not).
    unkeyed_ref = (
        existing_claim.key if existing_claim is not None else f"{execution_identity.task_id}:{resolved_run_id}"
    )
    ledger_key = (
        f"{logical_task_name}:{idempotency_key}"
        if idempotency_key is not None
        else f"{logical_task_name}#unkeyed:{unkeyed_ref}"
    )

    # The row claim of an unkeyed task is queue ownership, not an entry for this ledger key.
    if existing_claim is not None and idempotency_key is not None:
        if existing_claim.tenant_id != resolved_tenant_id or existing_claim.key != ledger_key:
            raise RuntimeError("existing_claim does not match logical task idempotency key")
        claim = existing_claim
        status = idempotency_store.get_status(resolved_tenant_id, ledger_key)
        if status is InvocationStatus.COMPLETED:
            return _replayed(
                _completed_result(idempotency_store, tenant_id=resolved_tenant_id, key=ledger_key),
                check_result_shape=check_result_shape,
            )
        if status is InvocationStatus.UNCERTAIN:
            if effectful:
                raise _uncertain(ledger_key)
            # The ledger keeps the unknown entry; the queue row records this run's end.
            return _invoke_logical_task_handler(
                handler,
                tenant_id=resolved_tenant_id,
                run_id=resolved_run_id,
                payload=payload,
                idempotency_key=idempotency_key,
                execution_identity=execution_identity,
                on_handler_error=on_handler_error,
                check_result_shape=check_result_shape,
            )
    else:
        owner_id = f"worker-attempt-{uuid4().hex}"
        lease = lease_seconds if lease_seconds is not None else _DEFAULT_LEASE_SECONDS

        claim_result = idempotency_store.claim(
            tenant_id=resolved_tenant_id,
            key=ledger_key,
            owner_id=owner_id,
            lease_seconds=lease,
        )

        if claim_result.outcome == ClaimOutcome.REPLAY_COMPLETED:
            cached = claim_result.completed_result
            if cached is None:
                cached = idempotency_store.get_completed_result(
                    tenant_id=resolved_tenant_id,
                    key=ledger_key,
                )
            if cached is None:
                raise IdempotencyStoredRecordUnreadableError(
                    "Ledger inconsistency: COMPLETED without stored result.",
                )
            return _replayed(cached, check_result_shape=check_result_shape)

        if claim_result.outcome == ClaimOutcome.BLOCKED_ACTIVE:
            raise IdempotencyLockConflictError(
                f"Invocation is already in progress for key '{ledger_key}'.",
            )

        if claim_result.outcome == ClaimOutcome.UNCERTAIN:
            raise _uncertain(ledger_key)

        claim = claim_result.claim
        if claim is None:
            raise RuntimeError("Ledger inconsistency: ACQUIRED without claim.")

    heartbeat = _start_claim_heartbeat(
        idempotency_store,
        claim,
        lease_seconds=lease_seconds,
        interval_seconds=lease_renewal_interval_seconds,
    )
    try:
        result: ToolExecutionResult[BaseModel] = _invoke_logical_task_handler(
            handler,
            tenant_id=resolved_tenant_id,
            run_id=resolved_run_id,
            payload=payload,
            idempotency_key=idempotency_key,
            execution_identity=execution_identity,
            on_handler_error=on_handler_error,
            check_result_shape=check_result_shape,
        )
    except RetryableHandlerError:
        claim = heartbeat.stop()
        try:
            idempotency_store.abandon_pre_effect_with_claim(
                tenant_id=resolved_tenant_id,
                key=ledger_key,
                claim=claim,
            )
        except StaleClaimError:
            pass  # expired or effect admitted: the ledger keeps the entry for reconciliation
        raise
    except HandlerResultFaultError as exc:
        claim = heartbeat.stop()
        settle = (
            idempotency_store.mark_uncertain_with_claim
            if effectful
            else idempotency_store.abandon_pre_effect_with_claim
        )
        try:
            settle(tenant_id=resolved_tenant_id, key=ledger_key, claim=claim)
        except StaleClaimError:
            pass  # expired: the ledger turns the entry into UNCERTAIN itself
        if effectful:
            raise InvocationUncertaintyError(
                f"Invocation outcome uncertain for key '{ledger_key}': {exc}",
            ) from exc
        raise
    finally:
        # The beat ends before any settlement, also when the handler raised (stop is idempotent).
        claim = heartbeat.stop()

    idempotency_store.complete_with_claim(
        tenant_id=resolved_tenant_id,
        key=ledger_key,
        claim=claim,
        result=result,
        completed_ttl_seconds=completed_ttl_seconds,
    )

    return result


def _start_claim_heartbeat(
    idempotency_store: IdempotencyStore,
    claim: InvocationClaim,
    *,
    lease_seconds: int | None,
    interval_seconds: float | None,
) -> LedgerClaimHeartbeat:
    """Start the ledger-claim heartbeat: renew for the claim's lease length, one beat per third of it."""
    if lease_seconds is not None:
        lease = lease_seconds
    else:
        remaining = (claim.lease_expires_at.astimezone(UTC) - datetime.now(UTC)).total_seconds()
        # A claim handed in by a queue row carries the lease its taker chose; keep that length.
        lease = max(1, math.ceil(remaining)) if remaining > 0 else _DEFAULT_LEASE_SECONDS
    heartbeat = LedgerClaimHeartbeat(
        idempotency_store,
        claim,
        lease_seconds=lease,
        interval_seconds=interval_seconds if interval_seconds is not None else lease / 3,
    )
    heartbeat.start()
    return heartbeat
