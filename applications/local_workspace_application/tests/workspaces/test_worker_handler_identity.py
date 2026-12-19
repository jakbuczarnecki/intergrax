# © Artur Czarnecki. All rights reserved.

"""LKW queue handlers admit a delivery only when tenant, run and operation bindings agree."""

from __future__ import annotations

import pytest
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity

from local_workspace_application.workspaces.knowledge_ingestion import (
    KnowledgeIngestionJob,
    encode_knowledge_ingestion_job,
    knowledge_ingestion_idempotency_key,
    make_knowledge_ingestion_worker_handler,
)
from local_workspace_application.workspaces.sync_jobs import (
    ManagedWorkspaceSyncJob,
    encode_managed_workspace_sync_job,
)
from local_workspace_application.workspaces.sync_worker import (
    make_managed_workspace_sync_worker_handler,
)

pytestmark = pytest.mark.unit

_TENANT = "tenant-a"


class _RecordingService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def run_operation(self, *, tenant_id: str, operation_id: str) -> None:
        self.calls.append((tenant_id, operation_id))


def _identity(tenant_id: str = _TENANT) -> BackgroundExecutionIdentity:
    return BackgroundExecutionIdentity(
        tenant_id=tenant_id,
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


_INGESTION_JOB = KnowledgeIngestionJob(
    tenant_id=_TENANT,
    workspace_id="ws",
    input_id="input",
    source_id="source",
    operation_id="operation",
)


@pytest.mark.parametrize(
    ("identity_tenant", "foreign_run_id", "idempotency_key", "admitted"),
    [
        (_TENANT, False, knowledge_ingestion_idempotency_key(_INGESTION_JOB), True),
        ("tenant-b", False, knowledge_ingestion_idempotency_key(_INGESTION_JOB), False),
        (_TENANT, True, knowledge_ingestion_idempotency_key(_INGESTION_JOB), False),
        (_TENANT, False, "lkw.knowledge_ingestion.v1:other-operation", False),
        (_TENANT, False, None, False),
    ],
)
def test_knowledge_ingestion_handler_admission(
    identity_tenant: str,
    foreign_run_id: bool,
    idempotency_key: str | None,
    admitted: bool,
) -> None:
    service = _RecordingService()
    identity = _identity(identity_tenant)

    make_knowledge_ingestion_worker_handler(service)(
        tenant_id=_TENANT,
        run_id=str(mint_run_id() if foreign_run_id else identity.run_id),
        payload=encode_knowledge_ingestion_job(_INGESTION_JOB),
        idempotency_key=idempotency_key,
        execution_identity=identity,
    )

    assert service.calls == ([(_TENANT, "operation")] if admitted else [])


@pytest.mark.parametrize(
    ("identity_tenant", "foreign_run_id", "admitted"),
    [(_TENANT, False, True), ("tenant-b", False, False), (_TENANT, True, False)],
)
def test_managed_sync_handler_admission(identity_tenant: str, foreign_run_id: bool, admitted: bool) -> None:
    service = _RecordingService()
    identity = _identity(identity_tenant)
    job = ManagedWorkspaceSyncJob(tenant_id=_TENANT, workspace_id="ws", source_id="source", operation_id="operation")

    make_managed_workspace_sync_worker_handler(service)(
        tenant_id=_TENANT,
        run_id=str(mint_run_id() if foreign_run_id else identity.run_id),
        payload=encode_managed_workspace_sync_job(job),
        execution_identity=identity,
    )

    assert service.calls == ([(_TENANT, "operation")] if admitted else [])
