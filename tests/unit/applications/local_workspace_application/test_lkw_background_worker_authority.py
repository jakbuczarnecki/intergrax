# © Artur Czarnecki. All rights reserved.

"""LKW background worker production registry authority proofs."""

from __future__ import annotations

from pathlib import Path
from secrets import token_bytes
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from intergrax.applications._shared.harness_registry_authority import HarnessHostRegistryAuthorityError
from intergrax.applications._shared.host_queue_execution_wiring import HostQueueExecutionDependencies
from intergrax.applications._shared.production_host_composition import (
    bootstrap_production_registry_projection,
)
from intergrax.applications._shared.production_process_composition import (
    create_reference_production_process_composition,
)
from intergrax.applications._shared.reference_production_lifecycle import (
    ReferenceProductionLifecycleLauncher,
)
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.queueing.contracts.task_queue import TaskQueue
from intergrax.runtime.observability.causal_evidence_persistence import CausalEvidencePersistence
from testing_support.composed_trust_admission_stub import with_admitting_trust_admission
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore

from local_workspace_application.background_ingest.contracts import LKW_BACKGROUND_INGEST_TASK_NAME
from local_workspace_application.host.background_worker_constructor import BlockingBackgroundWorker
from local_workspace_application.host.background_worker_factory import (
    build_local_workspace_background_worker_wiring,
)
from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
    main,
)
from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.host.host_runtime_composition import (
    build_local_workspace_harness_host_runtime,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.lkw_test_composition import lkw_strict_host  # noqa: F401
from local_workspace_application.workspaces import document_store_factory

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.usefixtures("lkw_strict_host")]


@pytest.fixture(autouse=True)
def _durable_lkw_document_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict hosts derive profile revision and pinning durability from the real document store backend.

    The LKW factory resolves the in-memory reference store without MongoDB, which strict production
    composition correctly refuses; the tests hand a file-backed store through the same factory seam.
    """

    def _durable_store(*_args: object, **_kwargs: object) -> SqliteFileDocumentStore:
        return SqliteFileDocumentStore(tmp_path / f"documents-{uuid4().hex}.sqlite", cursor_secret=token_bytes(32))

    monkeypatch.setattr(document_store_factory, "resolve_managed_workspace_document_store", _durable_store)


def _blocking_worker_mock() -> MagicMock:
    worker = MagicMock(spec=BlockingBackgroundWorker)
    worker.start = MagicMock()
    return worker


def _settings(monkeypatch: pytest.MonkeyPatch) -> LocalWorkspaceBackendSettings:
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "test-lkw-worker-authority-key")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_KAFKA_MESSAGE_BUS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_REDIS", "true")
    return LocalWorkspaceBackendSettings.from_env()


def _production_worker_message_bus_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """PROD worker main path: bus on, durable auto store, indexed deps satisfied except Mongo."""
    monkeypatch.setenv("LOCAL_WORKSPACE_BACKEND_ENV", "prod")
    monkeypatch.setenv("LOCAL_WORKSPACE_DATA_HOME", "/var/lib/intergrax/lkw")
    monkeypatch.setenv("LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND", "auto")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_KAFKA_MESSAGE_BUS", "true")
    monkeypatch.setenv("INTERGRAX_QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv(
        "LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_API_KEY",
        "prod-worker-strict-admission-regression-key",
    )
    monkeypatch.setenv("LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_TENANT_ID", "tenant-prod-gate")
    monkeypatch.setenv("LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_USER_ID", "user-prod-gate")
    monkeypatch.delenv("INTERGRAX_MONGODB_URI", raising=False)


def _activated_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[object, MaterializedRegistryProjection]:
    settings = _settings(monkeypatch)
    composition, projection = activate_local_workspace_reference_production_authority(settings)
    return composition, projection


@pytest.fixture(autouse=True)
def _admitting_trust_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compose a stub trust admission: the reference launcher refuses NOT_COMPOSED (W-09)."""
    monkeypatch.setattr(
        "local_workspace_application.host.background_worker_main.create_reference_production_process_composition",
        lambda: with_admitting_trust_admission(create_reference_production_process_composition()),
    )


def test_activate_reference_production_authority_uses_one_composition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    composition, projection = activate_local_workspace_reference_production_authority(settings)
    env = build_local_workspace_environment_profile(settings)
    resolved = bootstrap_production_registry_projection(
        application_id=LOCAL_WORKSPACE_APPLICATION_MANIFEST.app_id,
        application_environment_id=env.profile_id,
        stores=composition.agent_platform_runtime.stores,
    )
    assert resolved.evidence.runtime_revision_id == projection.evidence.runtime_revision_id
    assert resolved.agent_registry.list_agent_ids() == projection.agent_registry.list_agent_ids()


def test_worker_wiring_receives_materialized_registry_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    _, projection = _activated_projection(monkeypatch)
    with (
        patch(
            "local_workspace_application.host.background_worker_factory.resolve_host_queue_execution_dependencies",
            return_value=HostQueueExecutionDependencies(
                kv_store=MagicMock(spec=DistributedKVStore),
                causal_evidence_persistence=MagicMock(spec=CausalEvidencePersistence),
            ),
        ),
        patch(
            "local_workspace_application.host.background_worker_constructor.create_kafka_worker",
            return_value=_blocking_worker_mock(),
        ),
    ):
        wiring = build_local_workspace_background_worker_wiring(
            manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
            registry_projection=projection,
            settings=settings,
        )
    assert wiring.runtime.registry_projection_evidence is not None
    assert wiring.runtime.registry_projection_evidence.runtime_revision_id == projection.evidence.runtime_revision_id
    assert "local_indexer" in wiring.runtime.registry.list_agent_ids()


def test_worker_wiring_without_projection_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    with patch(
        "intergrax.applications._shared.harness_registry_authority.build_manifest_development_registry",
    ) as manifest_builder:
        with pytest.raises(HarnessHostRegistryAuthorityError, match="MaterializedRegistryProjection"):
            build_local_workspace_background_worker_wiring(
                manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
                registry_projection=None,  # type: ignore[arg-type]
                settings=settings,
            )
    manifest_builder.assert_not_called()


def test_authority_assembly_order_before_worker_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _settings(monkeypatch)
    events: list[str] = []

    def _track(event: str, func: object, *args: object, **kwargs: object) -> object:
        events.append(event)
        return func(*args, **kwargs)

    worker = _blocking_worker_mock()
    worker.start = MagicMock(side_effect=lambda: events.append("start_worker"))
    original_deploy = ReferenceProductionLifecycleLauncher.deploy_and_activate
    sweep_queue = MagicMock(spec=TaskQueue)

    def tracked_deploy(
        self: ReferenceProductionLifecycleLauncher,
        *args: object,
        **kwargs: object,
    ) -> object:
        events.append("deploy_activate")
        return original_deploy(self, *args, **kwargs)

    with (
        patch(
            "local_workspace_application.host.background_worker_main.create_reference_production_process_composition",
            side_effect=lambda: _track(
                "create_composition",
                lambda: with_admitting_trust_admission(create_reference_production_process_composition()),
            ),
        ),
        patch.object(
            ReferenceProductionLifecycleLauncher,
            "deploy_and_activate",
            tracked_deploy,
        ),
        patch(
            "local_workspace_application.host.background_worker_main.bootstrap_production_registry_projection",
            side_effect=lambda **kwargs: _track(
                "bootstrap_projection",
                bootstrap_production_registry_projection,
                **kwargs,
            ),
        ),
        patch(
            "local_workspace_application.host.background_worker_main.build_local_workspace_harness_host_runtime",
            side_effect=lambda **kwargs: _track(
                "build_runtime_diag",
                build_local_workspace_harness_host_runtime,
                **kwargs,
            ),
        ),
        patch(
            "local_workspace_application.host.background_worker_factory.build_local_workspace_harness_host_runtime",
            side_effect=lambda **kwargs: _track(
                "build_runtime",
                build_local_workspace_harness_host_runtime,
                **kwargs,
            ),
        ),
        patch(
            "local_workspace_application.host.background_worker_factory.resolve_host_queue_execution_dependencies",
            return_value=HostQueueExecutionDependencies(
                kv_store=MagicMock(spec=DistributedKVStore),
                causal_evidence_persistence=MagicMock(spec=CausalEvidencePersistence),
            ),
        ),
        patch(
            "local_workspace_application.host.background_worker_constructor.create_kafka_worker",
            side_effect=lambda **kwargs: _track("create_worker", lambda **_: worker, **kwargs),
        ),
        patch(
            "local_workspace_application.host.background_worker_factory.create_local_workspace_kafka_message_bus",
            return_value=sweep_queue,
        ) as create_sweep_queue,
    ):
        assert main() == 0

    # The composed host opens its retention sweep queue for the worker's lifetime.
    create_sweep_queue.assert_called_once()
    assert events == [
        "create_composition",
        "deploy_activate",
        "bootstrap_projection",
        "build_runtime_diag",
        "build_runtime",
        "create_worker",
        "start_worker",
    ]


def test_bootstrap_failure_gates_worker_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _settings(monkeypatch)
    with (
        patch(
            "local_workspace_application.host.background_worker_main.activate_local_workspace_reference_production_authority",
            side_effect=HarnessHostRegistryAuthorityError("projection bootstrap failed"),
        ),
        patch(
            "local_workspace_application.host.background_worker_constructor.create_kafka_worker",
        ) as create_worker,
    ):
        with pytest.raises(HarnessHostRegistryAuthorityError, match="projection bootstrap failed"):
            main()
    create_worker.assert_not_called()


def test_background_worker_main_prod_rejects_before_production_authority_without_mongodb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _production_worker_message_bus_env(monkeypatch)
    with (
        patch(
            "local_workspace_application.host.background_worker_main.activate_local_workspace_reference_production_authority",
        ) as activate_authority,
        patch(
            "local_workspace_application.host.background_worker_main.resolve_lkw_runtime_document_store",
        ) as resolve_document_store,
        patch(
            "local_workspace_application.host.background_worker_main.build_local_workspace_worker_bootstrap_diagnostics",
        ) as bootstrap_diagnostics,
        patch(
            "local_workspace_application.host.background_worker_main._run_guarded_worker_bootstrap",
        ) as run_worker_bootstrap,
        patch(
            "local_workspace_application.host.background_worker_factory.build_local_workspace_background_worker_wiring",
        ) as build_wiring,
        patch(
            "local_workspace_application.host.background_worker_constructor.create_kafka_worker",
        ) as create_worker,
    ):
        with pytest.raises(ValueError, match="INTERGRAX_MONGODB_URI"):
            main()
    activate_authority.assert_not_called()
    resolve_document_store.assert_not_called()
    bootstrap_diagnostics.assert_not_called()
    run_worker_bootstrap.assert_not_called()
    build_wiring.assert_not_called()
    create_worker.assert_not_called()


def test_background_worker_main_runtime_validation_is_admission_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If validate_for_runtime were removed from main(), authority activation would run."""
    _production_worker_message_bus_env(monkeypatch)
    monkeypatch.setattr(
        LocalWorkspaceBackendSettings,
        "validate_for_runtime",
        lambda _self: None,
    )
    contract_marker = RuntimeError("strict_admission_contract_authority_reached")

    with patch(
        "local_workspace_application.host.background_worker_main.activate_local_workspace_reference_production_authority",
        side_effect=contract_marker,
    ) as activate_authority:
        with pytest.raises(RuntimeError, match="strict_admission_contract_authority_reached"):
            main()
    activate_authority.assert_called_once()


def test_message_bus_disabled_returns_exit_code_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS", "false")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_KAFKA_MESSAGE_BUS", "false")
    with patch(
        "local_workspace_application.host.background_worker_factory.build_local_workspace_background_worker_wiring",
    ) as build_wiring:
        assert main() == 1
    build_wiring.assert_not_called()


def test_worker_registers_background_ingest_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    _, projection = _activated_projection(monkeypatch)
    with (
        patch(
            "local_workspace_application.host.background_worker_factory.resolve_host_queue_execution_dependencies",
            return_value=HostQueueExecutionDependencies(
                kv_store=MagicMock(spec=DistributedKVStore),
                causal_evidence_persistence=MagicMock(spec=CausalEvidencePersistence),
            ),
        ),
        patch(
            "local_workspace_application.host.background_worker_constructor.create_kafka_worker",
            return_value=_blocking_worker_mock(),
        ),
    ):
        wiring = build_local_workspace_background_worker_wiring(
            manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
            registry_projection=projection,
            settings=settings,
        )
    handler = wiring.registry.get_handler(LKW_BACKGROUND_INGEST_TASK_NAME)
    assert callable(handler)
