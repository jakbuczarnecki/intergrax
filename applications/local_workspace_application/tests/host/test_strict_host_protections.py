# © Artur Czarnecki. All rights reserved.

"""The strict LKW host composes retention (EX-D8-01), pause/resume checkpoints and run tenant binding."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from secrets import token_hex
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared.host_queue_execution_wiring import HostQueueExecutionDependencies
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.contracts.artifact_ref import ArtifactClass, ArtifactRetentionClass
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id, mint_task_id
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.queueing.contracts.task_queue import TaskRequest
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.nexus.artifacts.models import Artifact
from intergrax.runtime.nexus.artifacts.retention import ARTIFACT_RETENTION_SWEEP_TASK_NAME, SWEEP_EVIDENCE_KIND
from intergrax.runtime.observability.causal_evidence_persistence import CausalEvidencePersistence
from intergrax.runtime.persistence.sqlite_opens import open_artifact_store_at
from testing_support.composed_trust_admission_stub import with_admitting_trust_admission

from local_workspace_application.host import (
    background_worker_constructor,
    background_worker_factory,
    background_worker_main,
    factory,
    host_runtime_composition,
)
from local_workspace_application.host.artifact_retention import (
    LocalWorkspaceRetentionConfigurationError,
    resolve_local_workspace_artifact_retention,
)
from local_workspace_application.host.background_worker_constructor import BlockingBackgroundWorker
from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
)
from local_workspace_application.host.continuation_state import main as initialize_continuation_state
from local_workspace_application.host.host_runtime_composition import (
    LocalWorkspaceHostRuntimeAuthorityError,
    build_local_workspace_harness_host_runtime,
    build_local_workspace_host_environment,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.tests.host.test_strict_host_boot import (
    _admission_threads,
    _boot,
    strict_configuration,
)

__all__ = ["strict_configuration"]

_TENANT = "lkw-boot-tenant"
_RUN_ROUTE = "/v1/local_workspace/run"


class _RecordingQueue:
    """Stands in for the Kafka transport only."""

    def __init__(self) -> None:
        self.requests: list[TaskRequest] = []
        self.enqueued = threading.Event()
        self.closes = 0

    def enqueue(self, request: TaskRequest) -> None:
        self.requests.append(request)
        self.enqueued.set()

    def close(self) -> None:
        self.closes += 1


def _expired_artifact(tenant_id: str) -> Artifact:
    past = datetime.now(UTC) - timedelta(days=2)
    return Artifact(
        tenant_id=tenant_id,
        artifact_id="expired-1",
        run_id="run-old",
        step_id=None,
        kind="scratch",
        mime_type="text/plain",
        created_at_utc=past,
        data=b"old",
        size_bytes=3,
        artifact_class=ArtifactClass.TOOL_OUTPUT,
        retention_class=ArtifactRetentionClass.EPHEMERAL,
        expires_at_utc=past + timedelta(hours=1),
    )


def test_strict_worker_sweeps_expired_artifacts_of_its_tenant_and_writes_audit_evidence(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "LOCAL_WORKSPACE_WORKER_CONTINUATION_STATE_FILE",
        str(strict_configuration / "continuation" / "worker.json"),
    )
    assert initialize_continuation_state(["worker"]) == 0
    settings = LocalWorkspaceBackendSettings.from_env()
    store = open_artifact_store_at(Path(settings.sqlite_data_dir) / "artifacts.db")
    store.put(_expired_artifact(_TENANT))
    store.put(_expired_artifact("another-tenant"))
    queue = _RecordingQueue()
    worker = MagicMock(spec=BlockingBackgroundWorker)
    identities: list[BackgroundExecutionIdentity] = []

    def _create_worker(*args: object, **kwargs: object) -> object:
        registry = kwargs["execution_registry"]

        def _consume() -> None:
            assert queue.enqueued.wait(timeout=10)
            request = queue.requests[0]
            identity = BackgroundExecutionIdentity(
                tenant_id=request.tenant_id,
                task_id=mint_task_id(),
                run_id=mint_run_id(),
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
            )
            registry.get_handler(request.task_name)(
                tenant_id=request.tenant_id,
                run_id=request.run_id,
                payload=request.payload,
                idempotency_key=request.idempotency_key,
                execution_identity=identity,
            )
            identities.append(identity)

        worker.start = _consume
        return worker

    # Only the external transport is replaced; the wiring runtime is the real one.
    monkeypatch.setattr(background_worker_main, "local_workspace_message_bus_enabled", lambda: True)
    monkeypatch.setattr(
        background_worker_factory,
        "resolve_host_queue_execution_dependencies",
        lambda *a, **k: HostQueueExecutionDependencies(
            kv_store=MagicMock(spec=DistributedKVStore),
            causal_evidence_persistence=MagicMock(spec=CausalEvidencePersistence),
        ),
    )
    monkeypatch.setattr(background_worker_constructor, "create_kafka_worker", _create_worker)
    monkeypatch.setattr(background_worker_factory, "create_local_workspace_kafka_message_bus", lambda **k: queue)
    before = _admission_threads()

    assert background_worker_main.main() == 0

    assert [(r.tenant_id, r.task_name) for r in queue.requests] == [(_TENANT, ARTIFACT_RETENTION_SWEEP_TASK_NAME)]
    with pytest.raises(KeyError):
        store.get(_TENANT, "expired-1")
    assert store.get("another-tenant", "expired-1").data == b"old"
    evidence = store.list_for_run(_TENANT, str(identities[0].run_id))
    assert [(a.kind, a.retention_class) for a in evidence] == [
        (SWEEP_EVIDENCE_KIND, ArtifactRetentionClass.AUDIT_EVIDENCE)
    ]
    assert queue.closes == 1
    assert _admission_threads() <= before
    assert "lkw-artifact-retention" not in {thread.name for thread in threading.enumerate()}


def test_retention_refuses_a_composition_without_an_audit_document_store(strict_configuration: Path) -> None:
    settings = LocalWorkspaceBackendSettings.from_env()

    with pytest.raises(LocalWorkspaceRetentionConfigurationError, match="document store"):
        resolve_local_workspace_artifact_retention(
            settings,
            host_tenant_id=_TENANT,
            environment=build_local_workspace_host_environment(settings),
            document_store=None,
        )


def test_strict_host_execution_and_scheduler_share_one_checkpoint_store(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert initialize_continuation_state(["api"]) == 0
    build_runtime = host_runtime_composition.build_harness_host_runtime
    received: list[object] = []

    def _build_runtime(*args: object, **kwargs: object) -> object:
        received.append(kwargs["checkpoint_store"])
        return build_runtime(*args, **kwargs)

    scheduler = MagicMock(wraps=factory.wire_harness_host_long_running_scheduler)
    monkeypatch.setattr(host_runtime_composition, "build_harness_host_runtime", _build_runtime)
    monkeypatch.setattr(factory, "wire_harness_host_long_running_scheduler", scheduler)

    with TestClient(_boot()):
        pass

    assert isinstance(received[0], TaskCheckpointPersistence)
    assert scheduler.call_args.kwargs["checkpoint_store"] is received[0]


def test_strict_host_refuses_without_a_task_checkpoint_store(strict_configuration: Path) -> None:
    assert initialize_continuation_state(["api"]) == 0
    settings = LocalWorkspaceBackendSettings.from_env()
    _, registry_projection = activate_local_workspace_reference_production_authority(settings)
    before = _admission_threads()

    with pytest.raises(LocalWorkspaceHostRuntimeAuthorityError, match="task_checkpoint_store_missing"):
        releases_resources_on_startup_failure(build_local_workspace_harness_host_runtime)(
            settings=settings,
            registry_projection=registry_projection,
            task_checkpoint_store_opener=lambda: None,
        )

    assert _admission_threads() <= before
    # The continuation single-writer file was released by the failed construction.
    with TestClient(_boot()):
        pass


def test_startup_failure_inside_the_app_factory_releases_the_registered_resources(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert initialize_continuation_state(["api"]) == 0
    before = _admission_threads()
    # Activation is not under test (reference trust admission is the W-09 residual): admit it as other host tests do.
    original_create = background_worker_main.create_reference_production_process_composition
    monkeypatch.setattr(
        background_worker_main,
        "create_reference_production_process_composition",
        lambda **kwargs: with_admitting_trust_admission(original_create(**kwargs)),
    )

    def _refuse(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("tenant authority refused")

    with monkeypatch.context() as scoped:
        scoped.setattr(factory, "build_lkw_tenant_authority", _refuse)
        with pytest.raises(RuntimeError, match="tenant authority refused"):
            _boot()

    assert _admission_threads() <= before
    # The runtime built before the failure released its continuation single-writer file.
    with TestClient(_boot()):
        pass


def test_tenant_authority_refuses_an_unbound_host_tenant_on_a_fail_closed_posture(
    strict_configuration: Path,
) -> None:
    env = build_local_workspace_host_environment(LocalWorkspaceBackendSettings.from_env())

    with pytest.raises(LocalWorkspaceHostRuntimeAuthorityError, match="host_tenant_binding_missing"):
        factory.build_lkw_tenant_authority(env, host_tenant_id=None, api_key_configured=False)
    assert factory.build_lkw_tenant_authority(env, host_tenant_id=_TENANT, api_key_configured=False)


def _run_body(**overrides: object) -> dict[str, object]:
    return {"tenant_id": _TENANT, "message": "hello", "capability": "local.workspace.search", **overrides}


def test_strict_run_route_refuses_a_tenant_other_than_the_host_tenant(strict_configuration: Path) -> None:
    assert initialize_continuation_state(["api"]) == 0

    with TestClient(_boot()) as client:
        for body in (_run_body(tenant_id="another-tenant"), _run_body(metadata={"tenant_id": "another-tenant"})):
            response = client.post(_RUN_ROUTE, json=body)
            assert response.status_code == 400
            assert "tenant_id_conflicts_with_authority" in response.text


def test_strict_run_route_with_api_keys_requires_and_binds_the_key_tenant(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = token_hex(16)
    monkeypatch.setenv("LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_API_KEY", api_key)
    monkeypatch.setenv("LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_TENANT_ID", _TENANT)
    monkeypatch.setenv("LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_USER_ID", "operator")
    assert initialize_continuation_state(["api"]) == 0

    with TestClient(_boot()) as client:
        anonymous = client.post(_RUN_ROUTE, json=_run_body())
        spoofed = client.post(_RUN_ROUTE, json=_run_body(tenant_id="another-tenant"), headers={"x-api-key": api_key})

    assert anonymous.status_code == 401
    assert spoofed.status_code == 400
    assert "tenant_id_conflicts_with_authority" in spoofed.text
