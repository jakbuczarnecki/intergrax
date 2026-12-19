# © Artur Czarnecki. All rights reserved.

"""End the domain operation of a background task that the queue has given up on."""

from __future__ import annotations

from datetime import UTC, datetime

from intergrax.queueing.contracts.task_queue import TaskRequest

from local_workspace_application.workspaces.connected_source_source_projection import (
    repair_connected_source_source_projection,
)
from local_workspace_application.workspaces.knowledge_ingestion import (
    LKW_KNOWLEDGE_INGESTION_TASK_NAME,
    decode_knowledge_ingestion_job,
    knowledge_ingestion_idempotency_key,
)
from local_workspace_application.workspaces.models import (
    WorkspaceOperation,
    WorkspaceOperationStatus,
    WorkspaceOperationType,
    WorkspaceSourceStatus,
    WorkspaceSourceType,
)
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository
from local_workspace_application.workspaces.sync_jobs import (
    LKW_MANAGED_WORKSPACE_SYNC_TASK_NAME,
    decode_managed_workspace_sync_job,
    managed_workspace_sync_idempotency_key,
)

# Fixed code: the exception text stays in the queue row and logs, never in the domain record.
BACKGROUND_TASK_FAILED = "background_task_failed"


def fail_operation_of_failed_task(
    repository: ManagedWorkspaceRepository,
    request: TaskRequest,
) -> WorkspaceOperation | None:
    """Mark the operation of a terminally failed delivery ``FAILED``; return it when changed.

    Call only for a row the queue will not deliver again. The operation is read under the
    row tenant and must agree with the payload; a delivery that is not the current one for
    its operation (superseded enqueue generation) changes nothing.
    """
    if request.task_name == LKW_KNOWLEDGE_INGESTION_TASK_NAME:
        ingestion = decode_knowledge_ingestion_job(request.payload)
        if ingestion.tenant_id != request.tenant_id:
            return None
        if request.idempotency_key != knowledge_ingestion_idempotency_key(ingestion):
            return None
        operation = repository.get_operation(
            tenant_id=request.tenant_id,
            operation_id=ingestion.operation_id,
        )
        if (
            operation is None
            or operation.operation_type is not WorkspaceOperationType.KNOWLEDGE_INGESTION
            or operation.workspace_id != ingestion.workspace_id
            or operation.source_id != ingestion.source_id
            or operation.input_id != ingestion.input_id
        ):
            return None
    elif request.task_name == LKW_MANAGED_WORKSPACE_SYNC_TASK_NAME:
        sync = decode_managed_workspace_sync_job(request.payload)
        if sync.tenant_id != request.tenant_id:
            return None
        intent = repository.get_connected_source_sync_enqueue_intent(
            tenant_id=request.tenant_id,
            operation_id=sync.operation_id,
        )
        if request.idempotency_key != managed_workspace_sync_idempotency_key(
            sync,
            enqueue_generation=intent.enqueue_generation if intent is not None else None,
        ):
            return None
        operation = repository.get_operation(
            tenant_id=request.tenant_id,
            operation_id=sync.operation_id,
        )
        if (
            operation is None
            or operation.operation_type is not WorkspaceOperationType.SOURCE_SYNC
            or operation.workspace_id != sync.workspace_id
            or operation.source_id != sync.source_id
        ):
            return None
    else:
        return None

    if operation.status in {WorkspaceOperationStatus.COMPLETED, WorkspaceOperationStatus.FAILED}:
        return None

    now = datetime.now(UTC)
    failed = operation.model_copy(
        update={
            "status": WorkspaceOperationStatus.FAILED,
            "error_code": BACKGROUND_TASK_FAILED,
            "error": BACKGROUND_TASK_FAILED,
            "started_at": operation.started_at or now,
            "completed_at": now,
        }
    )
    repository.put_operation(failed)
    source = repository.get_source(
        tenant_id=failed.tenant_id,
        workspace_id=failed.workspace_id,
        source_id=failed.source_id,
    )
    if source is not None:
        if source.source_type is WorkspaceSourceType.CONNECTED_SOURCE:
            repair_connected_source_source_projection(
                repository=repository,
                tenant_id=failed.tenant_id,
                workspace_id=failed.workspace_id,
                source_id=failed.source_id,
            )
        else:
            repository.put_source(source.model_copy(update={"status": WorkspaceSourceStatus.ERROR}))
    if failed.operation_type is WorkspaceOperationType.KNOWLEDGE_INGESTION:
        repository.delete_active_ingestion_locator(failed.operation_id)
    return failed
