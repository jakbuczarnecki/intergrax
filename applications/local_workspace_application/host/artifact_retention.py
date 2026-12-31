# © Artur Czarnecki. All rights reserved.

"""LKW artifact retention (EX-D8-01): one artifact store, its audit trail and the periodic sweep.

The background worker is the retention authority: it registers the canonical sweep handler
(which writes the ``AUDIT_EVIDENCE`` receipt) and enqueues one sweep per covered tenant, so every
sweep is admitted like any other background task. Background ingest writes its report here with
the ephemeral TTL, and only for a covered tenant: an artifact nobody sweeps would never expire.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from typing import Protocol, runtime_checkable
from uuid import uuid4

from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.artifact_ref import ArtifactLineage, ArtifactProvenance
from intergrax.contracts.persistence_topology import PersistenceTopology
from intergrax.contracts.task_artifacts import ARTIFACT_RETENTION_SWEEP_TASK_NAME
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.queueing.contracts.task_queue import TaskQueue, TaskRequest
from intergrax.queueing.worker.registry import (
    BackgroundTaskHandler,
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.agent_governance.audit import GovernanceAuditRecorder
from intergrax.runtime.agent_governance.document_store_audit_sink import DocumentStoreGovernanceAuditSink
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.execution.agent_runtime_context import ArtifactStore, put_ephemeral_tool_output_artifact
from intergrax.runtime.persistence.sqlite_opens import open_artifact_store_at
from intergrax.runtime.task.worker_bootstrap import DEFAULT_ARTIFACT_SWEEP_INTERVAL_SECONDS
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel

from local_workspace_application.background_ingest.contracts import LKW_BACKGROUND_PROOF_TENANT_ID
from local_workspace_application.host.message_bus_wiring import local_workspace_message_bus_enabled
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings

logger = logging.getLogger(__name__)

_ARTIFACT_DB_NAME = "artifacts.db"
_STOP_TIMEOUT_SECONDS = 10.0
BACKGROUND_INGEST_REPORT_KIND = "lkw_background_ingest_report"


class LocalWorkspaceRetentionConfigurationError(ValueError):
    """The composed host cannot enforce artifact retention."""


class LocalWorkspaceRetentionCoverageError(ValueError):
    """The tenant has no retention sweep, so its artifacts must not be produced."""


@dataclass(frozen=True, slots=True)
class LocalWorkspaceArtifactRetention:
    artifact_store: ArtifactStore
    audit: GovernanceAuditRecorder
    tenant_ids: tuple[str, ...]

    def require_retention(self, tenant_id: str) -> None:
        if tenant_id not in self.tenant_ids:
            raise LocalWorkspaceRetentionCoverageError("tenant_not_covered_by_artifact_retention")

    def write_ingest_report(
        self,
        *,
        identity: BackgroundExecutionIdentity,
        workspace_id: str,
        agent_id: str,
        report: bytes,
    ) -> None:
        """Persist one ingest report under the execution identity's tenant with the ephemeral TTL."""
        self.require_retention(identity.tenant_id)
        put_ephemeral_tool_output_artifact(
            self.artifact_store,
            tenant_id=identity.tenant_id,
            artifact_id=f"lkw-ingest-report-{identity.run_id}-{identity.attempt_id}",
            kind=BACKGROUND_INGEST_REPORT_KIND,
            mime_type="application/json",
            data=report,
            producer=ArtifactProvenance(created_by_agent_id=agent_id),
            lineage=ArtifactLineage(
                run_id=str(identity.run_id),
                task_id=str(identity.task_id),
                attempt_id=str(identity.attempt_id),
                execution_id=str(identity.execution_id),
            ),
            workspace_id=workspace_id,
        )


def require_covered_retention_sweeps(
    registry: TaskExecutionRegistry,
    sweep_handler: BackgroundTaskHandler,
    retention: LocalWorkspaceArtifactRetention,
) -> None:
    """Replace the registered sweep with one that runs only for a tenant retention covers."""

    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[BaseModel]:
        try:
            retention.require_retention(execution_identity.tenant_id)
        except LocalWorkspaceRetentionCoverageError as exc:
            return ToolExecutionResult.fail(str(exc), str(exc))
        return sweep_handler(
            tenant_id=tenant_id,
            run_id=run_id,
            payload=payload,
            idempotency_key=idempotency_key,
            execution_identity=execution_identity,
        )

    registry.unregister(ARTIFACT_RETENTION_SWEEP_TASK_NAME)
    registry.register(ARTIFACT_RETENTION_SWEEP_TASK_NAME, mark_background_task_without_external_side_effects(handler))


def resolve_local_workspace_artifact_retention(
    settings: LocalWorkspaceBackendSettings,
    *,
    host_tenant_id: str,
    environment: ApplicationEnvironmentProfile,
    document_store: DocumentStore | None,
) -> LocalWorkspaceArtifactRetention:
    """Compose the store under the data home, audited on the host document store.

    Swept tenants are the host tenant authority, the tenants of the configured API keys, the
    enabled file watcher's tenant and, with the message bus on, the background proof tenant.
    """
    if environment.meta.required_persistence_topology is PersistenceTopology.SHARED_MULTI_HOST:
        raise LocalWorkspaceRetentionConfigurationError(
            "the SQLite artifact store is single-host and cannot satisfy a SHARED_MULTI_HOST environment"
        )
    if document_store is None:
        raise LocalWorkspaceRetentionConfigurationError(
            "artifact retention requires a document store for its audit trail"
        )
    if not host_tenant_id.strip():
        raise LocalWorkspaceRetentionConfigurationError("artifact retention requires a host tenant")
    configured = [host_tenant_id, *(identity.tenant_id for identity in settings.api_keys_map.values())]
    if settings.file_watcher_enabled:
        configured.append(settings.file_watcher_tenant_id)
    if local_workspace_message_bus_enabled():
        configured.append(LKW_BACKGROUND_PROOF_TENANT_ID)
    tenant_ids = tuple(dict.fromkeys(t.strip() for t in configured if t.strip()))
    return LocalWorkspaceArtifactRetention(
        artifact_store=open_artifact_store_at(Path(settings.sqlite_data_dir) / _ARTIFACT_DB_NAME),
        audit=GovernanceAuditRecorder(DocumentStoreGovernanceAuditSink(document_store)),
        tenant_ids=tenant_ids,
    )


@runtime_checkable
class _ClosableQueue(Protocol):
    def close(self) -> None: ...


class ArtifactRetentionSweepSchedule:
    """Enqueue one retention sweep per tenant at start and then once per interval."""

    def __init__(
        self,
        task_queue_factory: Callable[[], TaskQueue],
        *,
        tenant_ids: tuple[str, ...],
        interval_seconds: float = DEFAULT_ARTIFACT_SWEEP_INTERVAL_SECONDS,
    ) -> None:
        if not tenant_ids or any(not tenant.strip() for tenant in tenant_ids):
            raise ValueError("a retention sweep schedule needs non-blank tenant ids")
        if interval_seconds <= 0:
            raise ValueError("the retention sweep interval must be positive")
        self._task_queue_factory = task_queue_factory
        self._tenant_ids = tenant_ids
        self._interval_seconds = interval_seconds
        self._stop = Event()
        self._thread: Thread | None = None
        self._task_queue: TaskQueue | None = None

    def start(self) -> None:
        """Open the queue here, so a host that cannot schedule sweeps fails at start."""
        if self._thread is not None:
            raise RuntimeError("retention sweep schedule already started")
        self._task_queue = self._task_queue_factory()
        self._thread = Thread(target=self._run, args=(self._task_queue,), name="lkw-artifact-retention", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=_STOP_TIMEOUT_SECONDS)
        task_queue, self._task_queue = self._task_queue, None
        if isinstance(task_queue, _ClosableQueue):
            task_queue.close()

    def _run(self, task_queue: TaskQueue) -> None:
        while not self._stop.is_set():
            for tenant_id in self._tenant_ids:
                tick = f"artifact-retention-sweep:{tenant_id}:{uuid4().hex}"
                try:
                    task_queue.enqueue(
                        TaskRequest(
                            tenant_id=tenant_id,
                            run_id=tick,
                            task_name=ARTIFACT_RETENTION_SWEEP_TASK_NAME,
                            payload=b"",
                            idempotency_key=tick,
                        )
                    )
                except Exception:
                    # One failed publish must not end retention; the next interval retries.
                    logger.exception("artifact retention sweep could not be enqueued")
            self._stop.wait(self._interval_seconds)
