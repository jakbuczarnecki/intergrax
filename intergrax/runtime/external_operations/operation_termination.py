# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Observe provider termination and map to physical CAS (W4-D)."""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections.abc import Coroutine
from typing import Any

from intergrax.contracts.external_operation_cancellation import (
    ExternalOperationIntentState,
    ExternalOperationPhysicalState,
    ExternalOperationState,
)
from intergrax.contracts.external_operation_identity import ExternalOperationIdentity
from intergrax.contracts.external_operation_termination import (
    ExternalOperationCapabilities,
    ExternalOperationTerminationPort,
    TerminationOutcome,
    TerminationResult,
)
from intergrax.runtime.external_operations.external_operation_ownership import (
    ProcessLocalExternalOperationOwner,
    finalize_operation_intent,
    finalize_operation_intent_if_owner_matches,
    mark_physical_terminal,
    mark_physical_terminal_if_owner_matches,
    request_operation_cancellation,
)
from intergrax.runtime.external_operations.external_operation_state_store import (
    ExternalOperationStateStore,
)
from intergrax.utils.egress_http_clients import submit_in_context


def cancellation_physical_state_from_termination(
    result: TerminationResult,
) -> ExternalOperationPhysicalState:
    if result.outcome in (
        TerminationOutcome.PHYSICAL_STOP_CONFIRMED,
        TerminationOutcome.TRANSPORT_CLOSED,
    ):
        return ExternalOperationPhysicalState.CANCELLED
    return ExternalOperationPhysicalState.UNKNOWN


def _run_awaitable_sync(
    coro: Coroutine[Any, Any, TerminationResult],
) -> TerminationResult:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return submit_in_context(executor, asyncio.run, coro).result()


async def dispatch_provider_termination(
    identity: ExternalOperationIdentity,
    *,
    termination_port: ExternalOperationTerminationPort | None,
    capabilities: ExternalOperationCapabilities,
) -> TerminationResult:
    if termination_port is None:
        return TerminationResult.not_supported()
    if (
        not capabilities.supports_native_cancel
        and not capabilities.supports_stream_abort
        and not capabilities.supports_remote_termination
    ):
        return TerminationResult.not_supported()
    try:
        return await termination_port.terminate(identity)
    except BaseException:
        return TerminationResult.signal_failed()


def dispatch_provider_termination_sync(
    identity: ExternalOperationIdentity,
    *,
    termination_port: ExternalOperationTerminationPort | None,
    capabilities: ExternalOperationCapabilities,
) -> TerminationResult:
    coro = dispatch_provider_termination(
        identity,
        termination_port=termination_port,
        capabilities=capabilities,
    )
    return _run_awaitable_sync(coro)


def mark_observed_cancellation_terminal(
    store: ExternalOperationStateStore,
    *,
    tenant_id: str,
    operation_id: str,
    expected_revision: int,
    termination_result: TerminationResult,
    finalize_intent: bool = True,
    owner: ProcessLocalExternalOperationOwner | None = None,
) -> ExternalOperationState:
    physical = cancellation_physical_state_from_termination(termination_result)
    intent: ExternalOperationIntentState | None = None
    if physical is ExternalOperationPhysicalState.UNKNOWN:
        intent = ExternalOperationIntentState.TERMINATING
    if owner is not None:
        record = mark_physical_terminal_if_owner_matches(
            store,
            tenant_id=tenant_id,
            operation_id=operation_id,
            expected_revision=expected_revision,
            physical_state=physical,
            owner=owner,
            intent_state=intent,
        )
    else:
        record = mark_physical_terminal(
            store,
            tenant_id=tenant_id,
            operation_id=operation_id,
            expected_revision=expected_revision,
            physical_state=physical,
            intent_state=intent,
        )
    if finalize_intent and physical is ExternalOperationPhysicalState.CANCELLED:
        if owner is not None:
            return finalize_operation_intent_if_owner_matches(
                store,
                tenant_id=tenant_id,
                operation_id=operation_id,
                expected_revision=record.revision,
                owner=owner,
            )
        return finalize_operation_intent(
            store,
            tenant_id=tenant_id,
            operation_id=operation_id,
            expected_revision=record.revision,
        )
    return record


def request_cancel_dispatch_terminate_and_observe(
    store: ExternalOperationStateStore,
    identity: ExternalOperationIdentity,
    *,
    cancellation_port: object | None,
    termination_port: ExternalOperationTerminationPort | None,
    capabilities: ExternalOperationCapabilities,
) -> ExternalOperationState:
    tenant_id = identity.tenant_id
    """Intent CAS → optional cancel port → termination → physical CAS."""
    from intergrax.contracts.external_operation_cancellation import (
        ExternalOperationCancellationPort,
    )

    port: ExternalOperationCancellationPort | None = None
    if cancellation_port is not None:
        if not isinstance(cancellation_port, ExternalOperationCancellationPort):
            raise TypeError(
                "cancellation_port must implement ExternalOperationCancellationPort",
            )
        port = cancellation_port
    intent_record = request_operation_cancellation(
        store,
        tenant_id=tenant_id,
        operation_id=identity.operation_id,
        cancellation_port=port,
    )
    termination = dispatch_provider_termination_sync(
        identity,
        termination_port=termination_port,
        capabilities=capabilities,
    )
    return mark_observed_cancellation_terminal(
        store,
        tenant_id=tenant_id,
        operation_id=identity.operation_id,
        expected_revision=intent_record.revision,
        termination_result=termination,
    )


def timeout_physical_state(*, exceeded_deadline: bool) -> ExternalOperationPhysicalState:
    """Timeout is never cancellation — FAILED or UNKNOWN only."""
    if exceeded_deadline:
        return ExternalOperationPhysicalState.UNKNOWN
    return ExternalOperationPhysicalState.FAILED
