# © Artur Czarnecki. All rights reserved.

"""Background ingest writes its report with a TTL into the composed store (EX-D8-01, W-10)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from intergrax.applications._shared.host_queue_execution_wiring import HostQueueExecutionDependencies
from intergrax.contracts.artifact_ref import ArtifactClass, ArtifactRetentionClass
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id, mint_task_id
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.nexus.artifacts.retention import ARTIFACT_RETENTION_SWEEP_TASK_NAME
from intergrax.runtime.observability.causal_evidence_persistence import CausalEvidencePersistence
from intergrax.runtime.persistence.sqlite_opens import open_artifact_store_at
from intergrax.runtime.task.task import TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.utils.time_provider import SystemTimeProvider

from local_workspace_application.background_ingest.contracts import (
    LKW_BACKGROUND_INGEST_TASK_NAME,
    LKW_BACKGROUND_PROOF_TENANT_ID,
    encode_background_ingest_job,
)
from local_workspace_application.host.artifact_retention import (
    BACKGROUND_INGEST_REPORT_KIND,
    resolve_local_workspace_artifact_retention,
)
from local_workspace_application.host.background_worker_factory import (
    build_local_workspace_background_worker_wiring,
)
from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
)
from local_workspace_application.host.host_runtime_composition import build_local_workspace_host_environment
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.background_ingest.test_background_ingest_handler import _sample_job
from local_workspace_application.tests.lkw_test_composition import (
    LKW_TEST_HOST_TENANT_ID,
    lkw_admitting_trust_admission,  # noqa: F401
    lkw_strict_host,  # noqa: F401
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host", "lkw_admitting_trust_admission")]

_FACTORY = "local_workspace_application.host.background_worker_factory"
# Only the agent execution is replaced; the worker composition, handler, store and sweep are real.
_AGENT_RUN = f"{_FACTORY}._BackgroundIngestHostExecutionRunner.run_task"


class _Clock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_now = SystemTimeProvider.utc_now
        self.offset = timedelta()
        monkeypatch.setattr(SystemTimeProvider, "utc_now", classmethod(lambda cls: real_now() + self.offset))

    def now(self) -> datetime:
        return SystemTimeProvider.utc_now()


def _settings(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> LocalWorkspaceBackendSettings:
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "test-lkw-ingest-report-key")
    monkeypatch.setenv(
        "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET", "unit-test-diagnostic-problem-list-cursor-secret"
    )
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_KAFKA_MESSAGE_BUS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_REDIS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_DATA_HOME", str(data_dir))
    return LocalWorkspaceBackendSettings.from_env()


def _wiring(settings: LocalWorkspaceBackendSettings):
    _, projection = activate_local_workspace_reference_production_authority(settings)
    with (
        patch(
            f"{_FACTORY}.resolve_host_queue_execution_dependencies",
            return_value=HostQueueExecutionDependencies(
                kv_store=MagicMock(spec=DistributedKVStore),
                causal_evidence_persistence=MagicMock(spec=CausalEvidencePersistence),
            ),
        ),
        patch(f"{_FACTORY}.create_default_background_worker", return_value=MagicMock()),
    ):
        return build_local_workspace_background_worker_wiring(
            manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
            registry_projection=projection,
            settings=settings,
        )


def _identity(tenant_id: str) -> BackgroundExecutionIdentity:
    return BackgroundExecutionIdentity(
        tenant_id=tenant_id,
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _completed(identity: BackgroundExecutionIdentity) -> TaskResult:
    return TaskResult(
        task_id=identity.task_id,
        run_id=identity.run_id,
        state=TaskState.COMPLETED,
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        answer="indexed",
        agent_id="local_indexer",
        metadata={"ingest_summary": {"used": True, "reason": "ingest_complete"}},
    )


def _run(wiring, task_name: str, identity: BackgroundExecutionIdentity, payload: bytes):
    return wiring.registry.get_handler(task_name)(
        tenant_id=identity.tenant_id,
        run_id=str(identity.run_id),
        payload=payload,
        idempotency_key=None,
        execution_identity=identity,
    )


def test_ingest_report_is_tenant_bound_and_expires_through_the_composed_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock(monkeypatch)
    settings = _settings(monkeypatch, tmp_path)
    wiring = _wiring(settings)
    store = open_artifact_store_at(Path(settings.sqlite_data_dir) / "artifacts.db")
    job = _sample_job(tenant_id=LKW_TEST_HOST_TENANT_ID)
    identity = _identity(job.tenant_id)
    before = clock.now()

    with patch(_AGENT_RUN, new_callable=AsyncMock, return_value=_completed(identity)):
        result = _run(wiring, LKW_BACKGROUND_INGEST_TASK_NAME, identity, encode_background_ingest_job(job))

    assert result.success is True
    (artifact,) = store.list_for_run(job.tenant_id, str(identity.run_id))
    assert (artifact.kind, artifact.artifact_class, artifact.retention_class, artifact.workspace_id) == (
        BACKGROUND_INGEST_REPORT_KIND,
        ArtifactClass.TOOL_OUTPUT,
        ArtifactRetentionClass.EPHEMERAL,
        job.workspace_id,
    )
    assert json.loads(artifact.data)["answer"] == "indexed"
    assert artifact.created_at_utc >= before
    assert artifact.expires_at_utc == artifact.created_at_utc + timedelta(hours=1)
    assert list(store.list_for_run("another-tenant", str(identity.run_id))) == []

    sweep = _identity(job.tenant_id)
    assert _run(wiring, ARTIFACT_RETENTION_SWEEP_TASK_NAME, sweep, b"").success is True
    assert store.get(job.tenant_id, artifact.artifact_id).data == artifact.data

    clock.offset = timedelta(hours=2)
    assert _run(wiring, ARTIFACT_RETENTION_SWEEP_TASK_NAME, _identity(job.tenant_id), b"").success is True
    with pytest.raises(KeyError):
        store.get(job.tenant_id, artifact.artifact_id)


def test_ingest_for_a_tenant_without_retention_is_refused_before_any_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    wiring = _wiring(settings)
    store = open_artifact_store_at(Path(settings.sqlite_data_dir) / "artifacts.db")
    job = _sample_job(tenant_id="uncovered-tenant")
    identity = _identity(job.tenant_id)

    with patch(_AGENT_RUN, new_callable=AsyncMock, return_value=_completed(identity)) as agent_run:
        result = _run(wiring, LKW_BACKGROUND_INGEST_TASK_NAME, identity, encode_background_ingest_job(job))

    assert result.success is False
    assert result.error is not None
    assert "tenant_not_covered_by_artifact_retention" in result.error.error_message
    agent_run.assert_not_called()
    assert list(store.list_for_run(job.tenant_id, str(identity.run_id))) == []


def test_ingest_fails_when_its_report_cannot_be_stored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wiring = _wiring(_settings(monkeypatch, tmp_path))
    job = _sample_job(tenant_id=LKW_TEST_HOST_TENANT_ID)
    identity = _identity(job.tenant_id)

    with (
        patch(_AGENT_RUN, new_callable=AsyncMock, return_value=_completed(identity)),
        patch(
            "intergrax.runtime.nexus.artifacts.sqlite_artifact_store.SQLiteArtifactStore.put",
            side_effect=OSError("disk full"),
        ),
    ):
        result = _run(wiring, LKW_BACKGROUND_INGEST_TASK_NAME, identity, encode_background_ingest_job(job))

    assert result.success is False
    assert result.error is not None
    assert (result.error.error_code, result.error.error_message) == ("OSError", "disk full")


def test_retention_covers_the_tenants_the_host_ingests_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = replace(
        _settings(monkeypatch, tmp_path), file_watcher_enabled=True, file_watcher_tenant_id="watcher-tenant"
    )

    retention = resolve_local_workspace_artifact_retention(
        settings,
        host_tenant_id=LKW_TEST_HOST_TENANT_ID,
        environment=build_local_workspace_host_environment(settings),
        document_store=MagicMock(),
    )

    assert retention.tenant_ids == (LKW_TEST_HOST_TENANT_ID, "watcher-tenant", LKW_BACKGROUND_PROOF_TENANT_ID)
