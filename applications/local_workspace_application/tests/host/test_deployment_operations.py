from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.message_bus import MessageBus
from intergrax.queueing.worker.registry import TaskExecutionRegistry

from local_workspace_application.host.factory import create_local_workspace_backend_app
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.serving.workspace_routes import (
    ManagedWorkspaceRepository,
    mount_managed_workspace_routes,
    resolve_managed_workspace_document_store,
)
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (  # noqa: F401
    durable_runtime_document_store_resolver,
    lkw_strict_host,
    lkw_test_settings,
)
from local_workspace_application.workspaces.sync_runtime import (
    ManagedWorkspaceSyncRuntime,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host")]


def _production_settings(**updates: object) -> LocalWorkspaceBackendSettings:
    values: dict[str, object] = {
        "environment": ApiEnvironment.PROD,
        "data_home": "/var/lib/intergrax/lkw",
    }
    values.update(updates)
    return lkw_test_settings(**values)


def test_production_resolver_inmemory_without_validation_is_not_production_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolver-only path is lab-capable; production roots must call validate_for_runtime first."""
    monkeypatch.delenv("INTERGRAX_MONGODB_URI", raising=False)
    settings = _production_settings()
    with pytest.raises(ValueError, match="INTERGRAX_MONGODB_URI"):
        settings.validate_for_runtime()
    store = resolve_managed_workspace_document_store()
    assert isinstance(store, InMemoryDocumentStore)


def test_production_rejects_in_memory_durable_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INTERGRAX_MONGODB_URI", "mongodb://store")
    monkeypatch.setenv("INTERGRAX_QDRANT_URL", "http://qdrant:6333")

    with pytest.raises(ValueError, match="development-only"):
        _production_settings(document_store_backend="inmemory").validate_for_runtime()


def test_production_requires_durable_indexed_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("INTERGRAX_MONGODB_URI", raising=False)
    monkeypatch.delenv("INTERGRAX_QDRANT_URL", raising=False)

    with pytest.raises(ValueError, match="INTERGRAX_MONGODB_URI"):
        _production_settings().validate_for_runtime()


def test_production_rejects_partial_live_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INTERGRAX_MONGODB_URI", "mongodb://store")
    monkeypatch.setenv("INTERGRAX_QDRANT_URL", "http://qdrant:6333")

    with pytest.raises(
        ValueError,
        match="connected_source_live_configuration_incomplete",
    ):
        _production_settings(connected_source_opaque_ref_signing_key="configured").validate_for_runtime()


def test_readiness_reports_capabilities_and_liveness_without_secret(
    tmp_path: Path,
) -> None:
    secret = "deployment-secret-that-is-not-in-health"
    projection_settings = lkw_test_settings(data_home=str(tmp_path / "data"))
    app_settings = lkw_test_settings(
        data_home=str(tmp_path / "data"),
        include_mcp=False,
        include_scheduler=False,
        knowledge_admin_confirmation_secret=secret,
    )
    app = create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(projection_settings),
        settings=app_settings,
    )

    with TestClient(app) as client:
        assert client.get("/v1/local_workspace/liveness").json() == {"alive": True}
        body = client.get("/v1/local_workspace/readiness").json()

    assert secret not in repr(body)
    components = {item["name"]: item for item in body["components"]}
    assert components["durable_store"]["healthy"] is True
    assert components["indexed"]["enabled"] is True
    assert components["live"]["enabled"] is False
    assert components["nl_administration"]["enabled"] is True
    assert components["sync_runtime"]["detail"] == "running"


def test_mandatory_store_failure_blocks_app_creation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # The host composition supplies the store (the strict fixture resolves a file-backed store, not
    # an InMemoryDocumentStore), so break the startup probe on the store type the host really composes.
    store_type = type(durable_runtime_document_store_resolver()())
    real_query = store_type.query

    def query(store: Any, partition_key: str, *args: Any, **kwargs: Any) -> Any:
        if partition_key == "lkw:startup_probe":
            raise OSError("provider detail must not become the contract")
        return real_query(store, partition_key, *args, **kwargs)

    monkeypatch.setattr(store_type, "query", query)

    with pytest.raises(RuntimeError, match="lkw_durable_store_unavailable"):
        projection_settings = lkw_test_settings(data_home=str(tmp_path / "data"))
        app_settings = lkw_test_settings(
            data_home=str(tmp_path / "data"),
            include_mcp=False,
            include_scheduler=False,
        )
        create_local_workspace_backend_app(
            registry_projection=build_lkw_test_registry_projection(projection_settings),
            settings=app_settings,
        )


def test_sync_runtime_start_is_guarded_and_failed_start_is_stopped() -> None:
    class _Worker:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.start_calls = 0
            self.stop_calls = 0

        def start(self) -> None:
            self.start_calls += 1
            if self.fail:
                raise RuntimeError("worker-start-failure")

        def stop(self) -> None:
            self.stop_calls += 1

    def build(worker: _Worker) -> ManagedWorkspaceSyncRuntime:
        return ManagedWorkspaceSyncRuntime(
            message_bus=cast(MessageBus, object()),
            wiring_context=cast(Any, object()),
            worker=cast(Any, worker),
            registry=TaskExecutionRegistry(),
        )

    failed_worker = _Worker(fail=True)
    with pytest.raises(RuntimeError, match="worker-start-failure"):
        build(failed_worker).start()
    assert failed_worker.stop_calls == 1

    worker = _Worker()
    runtime = build(worker)
    runtime.start()
    with pytest.raises(RuntimeError, match="sync_runtime_already_started"):
        runtime.start()
    assert worker.start_calls == 1


class _TrackingStore(InMemoryDocumentStore):
    """A real conditional store: ``__getattr__`` delegation does not satisfy the protocol."""

    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self._events = events
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        self._events.append("close")
        super().close()


class _IdleActiveWorkSource:
    """The ``ActiveWorkSource`` contract of ``ManagedWorkspaceSyncRuntime.worker`` (hosted drain)."""

    def stop_intake(self) -> None:
        pass

    def in_flight_count(self) -> int:
        return 0

    def wait_idle(self, timeout_seconds: float) -> bool:
        return True


class _PartiallyStartedRuntime:
    def __init__(self, events: list[str], *, fail: bool) -> None:
        self.wiring_context = cast(Any, object())
        self.worker = _IdleActiveWorkSource()
        self._events = events
        self._fail = fail
        self.started = False
        self.start_calls = 0
        self.stop_calls = 0

    def bind_main_loop(self, _loop: Any) -> None:
        pass

    def register_knowledge_ingestion_service(self, _service: Any) -> None:
        pass

    def attach_recovery_service(self, _service: Any) -> None:
        pass

    def start(self) -> None:
        self.start_calls += 1
        self.started = True
        self._events.append("start")
        if self._fail:
            raise RuntimeError("partial-start-failure")

    def stop(self) -> None:
        self.stop_calls += 1
        self.started = False
        self._events.append("stop")


def _mount_test_host(
    *,
    settings: LocalWorkspaceBackendSettings,
    repository: ManagedWorkspaceRepository | None = None,
) -> FastAPI:
    app = FastAPI()
    mount_managed_workspace_routes(
        app,
        task_executor=cast(Any, object()),
        settings=settings,
        repository=repository,
    )
    return app


def test_sync_runtime_start_failure_cleans_owned_runtime_and_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    store = _TrackingStore(events)
    runtime = _PartiallyStartedRuntime(events, fail=True)
    monkeypatch.setattr(
        "local_workspace_application.serving.workspace_routes.resolve_managed_workspace_document_store",
        lambda **_kwargs: store,
    )
    monkeypatch.setattr(
        "local_workspace_application.serving.workspace_routes.build_managed_workspace_sync_runtime",
        lambda **_kwargs: runtime,
    )

    settings = lkw_test_settings(
        data_home=str(tmp_path / "data"),
        document_store_backend="inmemory",
        include_mcp=False,
        include_scheduler=False,
    )
    with pytest.raises(RuntimeError, match="lkw_sync_runtime_start_failed"):
        with TestClient(_mount_test_host(settings=settings)):
            pass

    assert events == ["start", "stop", "close"]
    assert runtime.start_calls == 1
    assert runtime.stop_calls == 1
    assert runtime.started is False
    assert store.close_calls == 1


def test_sync_runtime_start_failure_preserves_injected_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    store = _TrackingStore(events)
    runtime = _PartiallyStartedRuntime(events, fail=True)
    monkeypatch.setattr(
        "local_workspace_application.serving.workspace_routes.build_managed_workspace_sync_runtime",
        lambda **_kwargs: runtime,
    )
    repository = ManagedWorkspaceRepository(store)
    settings = lkw_test_settings(
        data_home=str(tmp_path / "data"),
        document_store_backend="inmemory",
        include_mcp=False,
        include_scheduler=False,
    )

    with pytest.raises(RuntimeError, match="lkw_sync_runtime_start_failed"):
        with TestClient(_mount_test_host(settings=settings, repository=repository)):
            pass

    assert events == ["start", "stop"]
    assert runtime.stop_calls == 1
    assert store.close_calls == 0


def test_successful_sync_runtime_shutdown_closes_owned_store_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    store = _TrackingStore(events)
    runtime = _PartiallyStartedRuntime(events, fail=False)
    monkeypatch.setattr(
        "local_workspace_application.serving.workspace_routes.resolve_managed_workspace_document_store",
        lambda **_kwargs: store,
    )
    monkeypatch.setattr(
        "local_workspace_application.serving.workspace_routes.build_managed_workspace_sync_runtime",
        lambda **_kwargs: runtime,
    )
    settings = lkw_test_settings(
        data_home=str(tmp_path / "data"),
        document_store_backend="inmemory",
        include_mcp=False,
        include_scheduler=False,
    )

    with TestClient(_mount_test_host(settings=settings)):
        assert runtime.started is True

    assert events == ["start", "stop", "close"]
    assert runtime.stop_calls == 1
    assert store.close_calls == 1


def test_sync_runtime_cleanup_failures_preserve_startup_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = _TrackingStore([])
    runtime = _PartiallyStartedRuntime([], fail=True)

    def fail_stop() -> None:
        raise OSError("stop-failure")

    def fail_close() -> None:
        raise OSError("close-failure")

    monkeypatch.setattr(runtime, "stop", fail_stop)
    monkeypatch.setattr(store, "close", fail_close)
    monkeypatch.setattr(
        "local_workspace_application.serving.workspace_routes.resolve_managed_workspace_document_store",
        lambda **_kwargs: store,
    )
    monkeypatch.setattr(
        "local_workspace_application.serving.workspace_routes.build_managed_workspace_sync_runtime",
        lambda **_kwargs: runtime,
    )
    settings = lkw_test_settings(
        data_home=str(tmp_path / "data"),
        document_store_backend="inmemory",
        include_mcp=False,
        include_scheduler=False,
    )

    with pytest.raises(RuntimeError, match="lkw_sync_runtime_start_failed"):
        with TestClient(_mount_test_host(settings=settings)):
            pass
