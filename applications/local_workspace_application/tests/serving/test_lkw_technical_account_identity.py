# © Artur Czarnecki. All rights reserved.

"""LKW host-owned jobs are service principals; a caller-supplied name never makes a run one."""

from __future__ import annotations

import pytest
from intergrax.contracts.agent_run import PrincipalType
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.queueing.contracts.task_queue import TaskRequest
from intergrax.tools.registry.wiring import ToolWiringContext  # noqa: F401 — primes import graph

from local_workspace_application.background_ingest.contracts import (
    LKW_BACKGROUND_INGEST_TASK_NAME,
    LkwBackgroundIngestJob,
    background_ingest_idempotency_key,
    encode_background_ingest_job,
)
from local_workspace_application.background_ingest.handler import build_background_ingest_runtime_task
from local_workspace_application.serving.tenant_authority import lkw_request_identity

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.mark.parametrize(
    "requested_by",
    ["background_ingest", "lkw.file_watcher", "lkw.background_task_proof", "alice"],
)
def test_a_background_ingest_job_is_a_service_principal(requested_by: str) -> None:
    job = LkwBackgroundIngestJob(
        tenant_id="tenant-a",
        workspace_id="workspace-a",
        collection_id="collection-a",
        source_paths=("/data/user_docs/proof.txt",),
        requested_by=requested_by,
    )
    request = TaskRequest(
        tenant_id="tenant-a",
        run_id="lkw.background_ingest.v1:abc",
        task_name=LKW_BACKGROUND_INGEST_TASK_NAME,
        payload=encode_background_ingest_job(job),
        idempotency_key=background_ingest_idempotency_key(job),
    )

    task = build_background_ingest_runtime_task(request, job, task_id=mint_task_id())

    identity = task.canonical_identity
    assert identity is not None
    assert (identity.tenant_id, identity.user_id, task.user_id) == ("tenant-a", requested_by, requested_by)
    assert identity.principal_type is PrincipalType.SERVICE


@pytest.mark.parametrize("user_id", ["alice", "lkw.managed_workspace", "background_ingest", None])
def test_a_run_request_user_stays_a_user_principal(user_id: str | None) -> None:
    assert lkw_request_identity("tenant-a", user_id).principal_type is PrincipalType.USER
