# © Artur Czarnecki. All rights reserved.

"""A background task the queue gives up on ends its domain operation as failed."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.queueing.contracts.task_queue import TaskExecutionIdentity, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import (
    DocumentStoreTaskQueue,
    DocumentStoreTaskWorker,
)
from intergrax.queueing.worker.execution import RetryableHandlerError
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.observability.document_store_causal_evidence_persistence import (
    wire_causal_evidence_persistence,
)
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

from local_workspace_application.workspaces.background_task_failure import (
    BACKGROUND_TASK_FAILED,
    fail_operation_of_failed_task,
)
from local_workspace_application.workspaces.knowledge_ingestion import (
    LKW_KNOWLEDGE_INGESTION_TASK_NAME,
    KnowledgeIngestionJob,
    encode_knowledge_ingestion_job,
    knowledge_ingestion_idempotency_key,
)
from local_workspace_application.workspaces.models import (
    WorkspaceOperation,
    WorkspaceOperationStatus,
    WorkspaceOperationType,
    WorkspaceSource,
    WorkspaceSourceStatus,
    WorkspaceSourceType,
)
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository
from local_workspace_application.workspaces.sync_jobs import (
    LKW_MANAGED_WORKSPACE_SYNC_TASK_NAME,
    ManagedWorkspaceSyncJob,
    encode_managed_workspace_sync_job,
    managed_workspace_sync_idempotency_key,
)
from local_workspace_application.workspaces.sync_runtime import (
    build_managed_workspace_sync_runtime,
)

TENANT = "tenant-a"
OTHER_TENANT = "tenant-b"
WORKSPACE = "ws-1"
SOURCE = "src-1"
OPERATION = "op-1"
INPUT = "input-1"
SECRET = "password=hunter2"


class _RaisingService:
    async def run_operation(self, *, tenant_id: str, operation_id: str) -> WorkspaceOperation:
        _ = (tenant_id, operation_id)
        raise RuntimeError(SECRET)


def _seed(
    repo: ManagedWorkspaceRepository,
    *,
    operation_type: WorkspaceOperationType,
    status: WorkspaceOperationStatus = WorkspaceOperationStatus.QUEUED,
) -> None:
    now = datetime.now(UTC)
    repo.put_source(
        WorkspaceSource(
            source_id=SOURCE,
            workspace_id=WORKSPACE,
            tenant_id=TENANT,
            source_type=WorkspaceSourceType.LOCAL_FOLDER,
            path="D:/docs",
            recursive=True,
            status=WorkspaceSourceStatus.REGISTERED,
            created_at=now,
        )
    )
    repo.put_operation(
        WorkspaceOperation(
            operation_id=OPERATION,
            tenant_id=TENANT,
            workspace_id=WORKSPACE,
            source_id=SOURCE,
            operation_type=operation_type,
            status=status,
            input_id=INPUT if operation_type is WorkspaceOperationType.KNOWLEDGE_INGESTION else None,
            originating_principal_id="user-test",
            created_at=now,
        )
    )


def _sync_request(*, tenant_id: str = TENANT, row_tenant_id: str | None = None) -> TaskRequest:
    job = ManagedWorkspaceSyncJob(
        tenant_id=tenant_id,
        workspace_id=WORKSPACE,
        source_id=SOURCE,
        operation_id=OPERATION,
    )
    return TaskRequest(
        tenant_id=row_tenant_id or tenant_id,
        run_id=OPERATION,
        task_name=LKW_MANAGED_WORKSPACE_SYNC_TASK_NAME,
        payload=encode_managed_workspace_sync_job(job),
        idempotency_key=managed_workspace_sync_idempotency_key(job),
        identity=TaskExecutionIdentity(principal_id="user-test"),
    )


def _ingestion_request() -> TaskRequest:
    job = KnowledgeIngestionJob(
        tenant_id=TENANT,
        workspace_id=WORKSPACE,
        input_id=INPUT,
        source_id=SOURCE,
        operation_id=OPERATION,
    )
    return TaskRequest(
        tenant_id=TENANT,
        run_id=OPERATION,
        task_name=LKW_KNOWLEDGE_INGESTION_TASK_NAME,
        payload=encode_knowledge_ingestion_job(job),
        idempotency_key=knowledge_ingestion_idempotency_key(job),
        identity=TaskExecutionIdentity(principal_id="user-test"),
    )


@pytest.mark.parametrize(
    ("operation_type", "request_factory"),
    [
        (WorkspaceOperationType.SOURCE_SYNC, _sync_request),
        (WorkspaceOperationType.KNOWLEDGE_INGESTION, _ingestion_request),
    ],
)
def test_raising_handler_ends_operation_failed_without_exception_text(
    operation_type: WorkspaceOperationType,
    request_factory,
) -> None:
    store = ProcessRestartQualificationDocumentStore()
    repo = ManagedWorkspaceRepository(store)
    _seed(repo, operation_type=operation_type)
    runtime = build_managed_workspace_sync_runtime(
        document_store=store,
        sync_service=_RaisingService(),  # type: ignore[arg-type]
        repository=repo,
    )
    runtime.register_knowledge_ingestion_service(_RaisingService())  # type: ignore[arg-type]
    queue = runtime.message_bus
    assert isinstance(queue, DocumentStoreTaskQueue)
    handle = queue.enqueue(request_factory())

    assert runtime.worker.drain_once() == 1

    assert queue.get_status(handle) is TaskStatus.FAILED
    operation = repo.get_operation(tenant_id=TENANT, operation_id=OPERATION)
    assert operation is not None
    assert operation.status is WorkspaceOperationStatus.FAILED
    assert operation.error == operation.error_code == BACKGROUND_TASK_FAILED
    assert operation.completed_at is not None
    assert SECRET not in operation.model_dump_json()
    source = repo.get_source(tenant_id=TENANT, workspace_id=WORKSPACE, source_id=SOURCE)
    assert source is not None
    assert source.status is WorkspaceSourceStatus.ERROR


def test_payload_tenant_differing_from_row_tenant_changes_nothing() -> None:
    repo = ManagedWorkspaceRepository(ProcessRestartQualificationDocumentStore())
    _seed(repo, operation_type=WorkspaceOperationType.SOURCE_SYNC)

    request = _sync_request(tenant_id=TENANT, row_tenant_id=OTHER_TENANT)

    assert fail_operation_of_failed_task(repo, request) is None
    operation = repo.get_operation(tenant_id=TENANT, operation_id=OPERATION)
    assert operation is not None
    assert operation.status is WorkspaceOperationStatus.QUEUED


def test_completed_operation_is_not_overwritten() -> None:
    repo = ManagedWorkspaceRepository(ProcessRestartQualificationDocumentStore())
    _seed(
        repo,
        operation_type=WorkspaceOperationType.SOURCE_SYNC,
        status=WorkspaceOperationStatus.COMPLETED,
    )

    assert fail_operation_of_failed_task(repo, _sync_request()) is None


def test_superseded_enqueue_generation_changes_nothing() -> None:
    repo = ManagedWorkspaceRepository(ProcessRestartQualificationDocumentStore())
    _seed(repo, operation_type=WorkspaceOperationType.SOURCE_SYNC)
    repo.allocate_connected_source_sync_enqueue_generation(
        tenant_id=TENANT,
        workspace_id=WORKSPACE,
        source_id=SOURCE,
        operation_id=OPERATION,
        indexed_source_binding_id=None,
        knowledge_source_binding_ref=None,
        max_attempts=3,
    )

    assert fail_operation_of_failed_task(repo, _sync_request()) is None


def test_terminal_failure_is_not_reported_while_the_queue_will_retry() -> None:
    store = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(store)
    registry = TaskExecutionRegistry()

    def handler(**_kwargs: object):
        raise RetryableHandlerError("transient")

    registry.register("retry.task", mark_background_task_without_external_side_effects(handler))
    admission = wire_background_execution_admission_dependencies(document_store=store)
    reported: list[str] = []
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        on_terminal_failure=lambda handle, _request: reported.append(handle.task_id),
        retry_policy=RetryPolicy(
            max_retries=1,
            initial_backoff_seconds=0.0,
            backoff_multiplier=1.0,
            max_backoff_seconds=None,
            jitter=False,
            retry_on_lock_conflict=True,
            retry_on_handler_exception=True,
        ),
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=store),
    )
    handle = queue.enqueue(
        TaskRequest(
            tenant_id=TENANT,
            run_id="run-1",
            task_name="retry.task",
            payload=b"{}",
            identity=TaskExecutionIdentity(principal_id="user-test"),
        )
    )

    assert worker.drain_once() == 1
    assert queue.get_status(handle) is TaskStatus.PENDING
    assert reported == []

    assert worker.drain_once() == 1
    assert queue.get_status(handle) is TaskStatus.DEAD_LETTERED
    assert reported == [handle.task_id]
