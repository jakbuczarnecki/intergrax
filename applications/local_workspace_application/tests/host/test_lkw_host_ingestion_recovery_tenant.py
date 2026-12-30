# © Artur Czarnecki. All rights reserved.

"""Startup ingestion recovery of a tenant-bound LKW host leaves other tenants' rows alone."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentRecord

from local_workspace_application.host import factory
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (
    lkw_strict_host,
)
from local_workspace_application.workspaces.ingestion_recovery import KnowledgeIngestionRecoveryService
from local_workspace_application.workspaces.models import (
    ActiveKnowledgeIngestionLocator,
    WorkspaceOperation,
    WorkspaceOperationStatus,
)
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository

__all__ = ["lkw_strict_host"]

pytestmark = pytest.mark.unit

_PARTITION = "lkw.managed_workspace:active_knowledge_ingestion"


class _Intake:
    def __init__(self) -> None:
        self.reconciled: list[tuple[str, str]] = []

    def reconcile_workspace(self, *, tenant_id: str, workspace_id: str) -> int:
        self.reconciled.append((tenant_id, workspace_id))
        return 1


def _seed(
    repository: ManagedWorkspaceRepository,
    tenant_id: str,
    operation_id: str,
    status: WorkspaceOperationStatus = WorkspaceOperationStatus.PROCESSING,
) -> None:
    repository.put_operation(
        WorkspaceOperation(
            operation_id=operation_id,
            tenant_id=tenant_id,
            workspace_id=f"ws-{tenant_id}",
            source_id="src",
            status=status,
        )
    )
    repository.put_active_ingestion_locator(
        ActiveKnowledgeIngestionLocator(
            operation_id=operation_id,
            tenant_id=tenant_id,
            workspace_id=f"ws-{tenant_id}",
            created_at=datetime.now(UTC),
        )
    )


def _status(repository: ManagedWorkspaceRepository, tenant_id: str, operation_id: str) -> WorkspaceOperationStatus:
    operation = repository.get_operation(tenant_id=tenant_id, operation_id=operation_id)
    assert operation is not None
    return operation.status


def _rows(store: InMemoryDocumentStore) -> set[str]:
    return {doc.row_key for doc in store.query(_PARTITION, limit=100).documents}


def _put_malformed(store: InMemoryDocumentStore, row_key: str, data: dict[str, object]) -> None:
    store.put(DocumentRecord(partition_key=_PARTITION, row_key=row_key, data=data))


def test_fail_closed_host_start_recovers_only_its_own_operations(lkw_strict_host: str) -> None:
    settings = LocalWorkspaceBackendSettings.from_env()
    app = factory.create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(settings), settings=settings
    )
    runtime = app.state.lkw_managed_workspace_sync_runtime
    repository = runtime._recovery_service._repository
    _seed(repository, "another-tenant", "op-foreign")
    _seed(repository, lkw_strict_host, "op-own")

    runtime.start()
    runtime.stop()

    assert _status(repository, lkw_strict_host, "op-own") is WorkspaceOperationStatus.FAILED
    assert _status(repository, "another-tenant", "op-foreign") is WorkspaceOperationStatus.PROCESSING
    assert [row.operation_id for row in repository.list_active_ingestion_locators()] == ["op-foreign"]


def test_bound_recovery_requeues_and_removes_only_its_tenants_rows() -> None:
    store = InMemoryDocumentStore()
    repository = ManagedWorkspaceRepository(store)
    intake = _Intake()
    for tenant_id in ("tenant-a", "tenant-b"):
        _seed(repository, tenant_id, f"op-queued-{tenant_id}", WorkspaceOperationStatus.QUEUED)
        _seed(repository, tenant_id, f"op-done-{tenant_id}", WorkspaceOperationStatus.COMPLETED)
        _put_malformed(store, f"bad-{tenant_id}", {"tenant_id": tenant_id})
    _put_malformed(store, "bad-unreadable", {"tenant": 1})

    result = KnowledgeIngestionRecoveryService(
        repository,
        intake,  # type: ignore[arg-type]
        host_tenant_id="tenant-a",
    ).recover_all()

    assert intake.reconciled == [("tenant-a", "ws-tenant-a")]
    kept_foreign = {"op-queued-tenant-b", "op-done-tenant-b", "bad-tenant-b", "bad-unreadable"}
    assert _rows(store) == {"op-queued-tenant-a", *kept_foreign}
    assert (result.locators_seen, result.errors) == (2, 1)


def test_bound_scan_reaches_its_rows_behind_foreign_rows() -> None:
    repository = ManagedWorkspaceRepository(InMemoryDocumentStore())
    for index in range(5):
        _seed(repository, "tenant-b", f"a-{index}")
    _seed(repository, "tenant-a", "z-own")

    scan = repository.scan_active_ingestion_locators(tenant_id="tenant-a", limit=2)

    assert [row.operation_id for row in scan.locators] == ["z-own"]


def test_unbound_recovery_acts_on_every_tenant() -> None:
    store = InMemoryDocumentStore()
    repository = ManagedWorkspaceRepository(store)
    _seed(repository, "tenant-a", "op-a")
    _seed(repository, "tenant-b", "op-b")
    _put_malformed(store, "bad-unreadable", {"tenant": 1})

    KnowledgeIngestionRecoveryService(repository, _Intake()).recover_all()  # type: ignore[arg-type]

    assert _status(repository, "tenant-b", "op-b") is WorkspaceOperationStatus.FAILED
    assert _rows(store) == set()
