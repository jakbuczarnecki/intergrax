# © Artur Czarnecki. All rights reserved.

"""IIS-W4-03: a downstream agent of a hosted run reads the shared artifact from the real store."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.agent_runtime_governance import AgentIdentity
from intergrax.contracts.artifact_ref import ArtifactClass, ArtifactProvenance
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.task_metadata_keys import TaskMetadataKey
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.runtime.execution.agent_runtime_context import compose_worker_artifact_services
from intergrax.runtime.nexus.artifacts.execution_lineage import active_artifact_lineage
from intergrax.runtime.nexus.artifacts.governed_access import (
    ArtifactAccessContext,
    ArtifactNotFound,
    ArtifactReadRequest,
    GovernedArtifactReadPort,
)
from intergrax.runtime.nexus.artifacts.models import Artifact
from intergrax.runtime.nexus.artifacts.sqlite_artifact_store import SQLiteArtifactStore
from intergrax.runtime.nexus.context.shared_artifact_access import read_shared_artifact
from intergrax.runtime.nexus.context.shared_task_context import SharedArtifactRefusal, SharedArtifactRefused
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.application_environment_test_support import stub_environment_llm_adapter
from tests.qualification.pdc_x.d8._d8_support import make_governance, reader_grants
from tests.unit.applications.iis_hosted_run_support import ECHO, PROBE, TENANT, Visits, delegated_task, host

pytestmark = pytest.mark.unit

_LABEL = f"node_{ECHO}:ledger"


def _artifact(ctx: RuntimeExecutionContext, data: bytes) -> Artifact:
    assert ctx.request is not None
    return Artifact(
        tenant_id=TENANT,
        artifact_id="ledger",
        run_id=ctx.run_id,
        step_id=None,
        kind="tool_output",
        mime_type="text/plain",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        data=data,
        size_bytes=len(data),
        artifact_class=ArtifactClass.TOOL_OUTPUT,
        workspace_id="ws",
        producer=ArtifactProvenance(created_by_agent_id=ECHO, created_by_tool_id="report.build"),
        lineage=active_artifact_lineage(run_id=ctx.run_id, task_id=str(ctx.task_id)),
    )


def _port(store: SQLiteArtifactStore, tenant_id: str = TENANT) -> GovernedArtifactReadPort:
    """The production composition of the read port over the store; only ``signoff_probe`` holds the grant."""
    harness = make_governance(granted=reader_grants(tenant_id=tenant_id, agent_id=PROBE))
    port = compose_worker_artifact_services(
        TaskExecutionRegistry(), artifact_store=store, governance=harness.boundary, audit=harness.recorder
    ).read_port
    assert port is not None
    return port


def _access(ctx: RuntimeExecutionContext, *, agent_id: str = PROBE, tenant_id: str = TENANT) -> ArtifactAccessContext:
    return ArtifactAccessContext(
        agent=AgentIdentity(agent_id=agent_id, tenant_id=tenant_id),
        task_id=ctx.task_id,
        run_id=ctx.run_id,
        attempt_id=ctx.attempt_id,
        execution_id=ctx.execution_id,
    )


@pytest.mark.asyncio
async def test_the_delegate_reads_the_producers_artifact_and_bad_reads_are_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_environment_llm_adapter(monkeypatch)
    store = SQLiteArtifactStore(str(tmp_path / "artifacts.sqlite"))
    port, foreign_port = _port(store), _port(store, "tenant-b")
    visits = Visits()
    seen: dict[str, object] = {}

    async def produce(ctx: RuntimeExecutionContext) -> None:
        store.put(_artifact(ctx, b"ledger"))

    async def consume(ctx: RuntimeExecutionContext) -> None:
        assert ctx.request is not None
        task = Task(
            tenant_id=TENANT,
            user_id="user-1",
            message="read",
            task_id=ctx.task_id,
            context=TaskContext(),
            metadata={TaskMetadataKey.SHARED_TASK_CONTEXT: ctx.request.metadata[TaskMetadataKey.SHARED_TASK_CONTEXT]},
        )

        def refusal(context: ArtifactAccessContext) -> SharedArtifactRefusal:
            with pytest.raises(SharedArtifactRefused) as refused:
                read_shared_artifact(task, _LABEL, port=port, access_context=context, workspace_id="ws")
            return refused.value.reason

        entry, found = read_shared_artifact(task, _LABEL, port=port, access_context=_access(ctx), workspace_id="ws")
        seen["read"] = (found.content, entry.producer_agent_id, entry.execution_id)
        seen["unauthorized"] = refusal(_access(ctx, agent_id="intruder"))
        seen["foreign"] = refusal(_access(ctx, tenant_id="tenant-b"))
        # The store itself, asked directly by another tenant that holds the grant there.
        with pytest.raises(ArtifactNotFound):
            foreign_port.read(
                _access(ctx, tenant_id="tenant-b"),
                ArtifactReadRequest(
                    tenant_id="tenant-b",
                    artifact_class=ArtifactClass.TOOL_OUTPUT,
                    artifact_id="ledger",
                    workspace_id="ws",
                ),
            )
        store.put(_artifact(ctx, b"ledger, restated"))
        seen["stale"] = refusal(_access(ctx))

    visits.acts.update({ECHO: produce, PROBE: consume})
    hosted = host(tmp_path, visits=visits, delegates=True, artifact_store=store)
    try:
        await hosted.runtime.execution.execute(delegated_task())
    finally:
        hosted.runtime.close()

    assert seen == {
        "read": (b"ledger", ECHO, visits.of(ECHO).execution_id),
        "unauthorized": SharedArtifactRefusal.UNAUTHORIZED,
        "foreign": SharedArtifactRefusal.FOREIGN_TENANT,
        "stale": SharedArtifactRefusal.SUPERSEDED,
    }
