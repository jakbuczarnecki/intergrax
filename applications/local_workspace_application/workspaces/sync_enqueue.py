# © Artur Czarnecki. All rights reserved.

"""Enqueue managed workspace sync through the platform MessageBus contract."""

from __future__ import annotations

from intergrax.queueing.contracts.task_queue import TaskExecutionIdentity
from intergrax.tools.providers.message_bus.contracts import (
    MessageBusEnqueueInput,
    MessageBusEnqueueOutput,
)
from intergrax.tools.providers.message_bus.service import message_bus_enqueue
from intergrax.tools.registry.wiring import ToolWiringContext

from local_workspace_application.workspaces.request_principal import PRINCIPAL_REQUIRED_ERROR
from local_workspace_application.workspaces.sync_jobs import (
    LKW_MANAGED_WORKSPACE_SYNC_TASK_NAME,
    ManagedWorkspaceSyncJob,
    managed_workspace_sync_idempotency_key,
    managed_workspace_sync_payload_base64,
)


def build_managed_workspace_sync_enqueue_input(
    job: ManagedWorkspaceSyncJob,
    *,
    enqueue_generation: int | None = None,
) -> MessageBusEnqueueInput:
    return MessageBusEnqueueInput(
        tenant_id=job.tenant_id,
        run_id=job.operation_id,
        task_name=LKW_MANAGED_WORKSPACE_SYNC_TASK_NAME,
        payload_base64=managed_workspace_sync_payload_base64(job),
        idempotency_key=managed_workspace_sync_idempotency_key(
            job,
            enqueue_generation=enqueue_generation,
        ),
    )


def enqueue_managed_workspace_sync(
    ctx: ToolWiringContext,
    job: ManagedWorkspaceSyncJob,
    *,
    principal_id: str | None,
    enqueue_generation: int | None = None,
) -> MessageBusEnqueueOutput:
    """``principal_id`` is the persisted originating principal of the sync operation."""
    if not principal_id:
        raise RuntimeError(PRINCIPAL_REQUIRED_ERROR)
    return message_bus_enqueue(
        ctx,
        build_managed_workspace_sync_enqueue_input(job, enqueue_generation=enqueue_generation),
        identity=TaskExecutionIdentity(principal_id=principal_id),
    )
