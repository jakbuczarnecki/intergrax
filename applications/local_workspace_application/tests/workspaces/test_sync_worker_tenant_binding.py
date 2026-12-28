# © Artur Czarnecki. All rights reserved.

"""The LKW sync worker claims only the host tenant's jobs, unless the host also recovers other tenants."""

from __future__ import annotations

import pytest
from intergrax.queueing.contracts.task_queue import TaskRequest
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository
from local_workspace_application.workspaces.sync_runtime import build_managed_workspace_sync_runtime

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("host_tenant_id", "recovery_tenant_ids", "claimed"),
    [
        ("tenant-a", (), 0),
        ("tenant-a", ("tenant-a",), 0),
        # Connected-source jobs of a recovered tenant run outside the host execution gate: claim as before.
        ("tenant-a", ("tenant-a", "tenant-b"), 1),
        (None, (), 1),
    ],
)
def test_claim_of_a_foreign_tenant_job(
    host_tenant_id: str | None,
    recovery_tenant_ids: tuple[str, ...],
    claimed: int,
) -> None:
    store = ProcessRestartQualificationDocumentStore()
    runtime = build_managed_workspace_sync_runtime(
        document_store=store,
        sync_service=object(),  # type: ignore[arg-type]  # no job reaches it
        repository=ManagedWorkspaceRepository(store),
        connected_source_recovery_tenant_ids=recovery_tenant_ids,
        host_tenant_id=host_tenant_id,
    )
    runtime.message_bus.enqueue(TaskRequest(tenant_id="tenant-b", run_id="r1", task_name="claim.check", payload=b"{}"))

    assert runtime.worker.drain_once() == claimed
