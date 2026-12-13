# © Artur Czarnecki. All rights reserved.

"""The real strict LKW process host composes from configuration, with no authority or memory bypass.

The only substitution is the document database server: a durable file-backed store stands in for
MongoDB behind the product's own document store resolver.
"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import token_bytes, token_hex
from types import ModuleType
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared import declarative_tool_wiring, harness_host_runtime
from intergrax.applications._shared.fastapi_lifespan import apply_lifespans
from intergrax.applications._shared.host_queue_execution_wiring import HostQueueExecutionDependencies
from intergrax.contracts.execution_continuation import ExecutionContinuationError
from intergrax.contracts.meaningful_side_effect_authorization import MeaningfulSideEffectAuthorizationPort
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.runtime.observability.causal_evidence_persistence import CausalEvidencePersistence
from testing_support.composed_trust_admission_stub import with_admitting_trust_admission
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore

from local_workspace_application.host import (
    background_worker_constructor,
    background_worker_factory,
    background_worker_main,
    factory,
)
from local_workspace_application.host.background_worker_constructor import BlockingBackgroundWorker
from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
)
from local_workspace_application.host.continuation_state import (
    LocalWorkspaceContinuationStateError,
)
from local_workspace_application.host.continuation_state import (
    main as initialize_continuation_state,
)
from local_workspace_application.host.main import create_local_workspace_process_app
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.workspaces import document_store_factory

_ADMISSION_THREAD = "dependency-admission-boundary"


@pytest.fixture
def strict_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    store = SqliteFileDocumentStore(tmp_path / "documents.sqlite", cursor_secret=token_bytes(32))
    monkeypatch.setattr(document_store_factory, "resolve_managed_workspace_document_store", lambda *a, **k: store)
    # Activation is not under test: the reference launcher refuses a NOT_COMPOSED trust admission (W-09),
    # so the process composition carries the same admitting test stub the other host lifecycle tests use.
    compose = background_worker_main.create_reference_production_process_composition
    monkeypatch.setattr(
        background_worker_main,
        "create_reference_production_process_composition",
        lambda *a, **k: with_admitting_trust_admission(compose(*a, **k)),
    )
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET": token_hex(32),
        "INTERGRAX_LLM_PROVIDER": "ollama",
        "INTERGRAX_QDRANT_URL": "http://localhost:6333",
        "INTERGRAX_SANDBOX_ROOT": str(tmp_path / "sandbox"),
        "LOCAL_WORKSPACE_VECTOR_STORE": "qdrant",
        "LOCAL_WORKSPACE_HOST_TENANT_ID": "lkw-boot-tenant",
        "LOCAL_WORKSPACE_OBSERVABILITY_OTLP_ENDPOINT": "http://127.0.0.1:4318/v1/logs",
        "LOCAL_WORKSPACE_API_CONTINUATION_STATE_FILE": str(tmp_path / "continuation" / "api.json"),
    }.items():
        monkeypatch.setenv(name, value)
    return tmp_path


def _boot() -> object:
    settings = LocalWorkspaceBackendSettings.from_env()
    composition, _ = activate_local_workspace_reference_production_authority(settings)
    return create_local_workspace_process_app(process_composition=composition, settings=settings)


def _admission_threads() -> set[threading.Thread]:
    return {thread for thread in threading.enumerate() if thread.name == _ADMISSION_THREAD}


def test_strict_process_host_boots_and_releases_its_resources(strict_configuration: Path) -> None:
    assert initialize_continuation_state(["api"]) == 0
    before = _admission_threads()

    app = _boot()
    with TestClient(app) as client:
        assert client.get("/openapi.json").status_code == 200

    assert _admission_threads() <= before
    # The single-writer lock was released: a restarted process composes on the same file.
    with TestClient(_boot()):
        pass


def test_strict_task_tool_invoker_carries_the_host_side_effect_authorization(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert initialize_continuation_state(["api"]) == 0
    build_enricher = factory.build_lkw_combined_task_enricher
    build_invoker = declarative_tool_wiring.build_declarative_invoker_for_application_host
    invoker_factories: list[Callable[[], object]] = []
    invoker_arguments: list[dict[str, object]] = []

    def _enricher(*args: object, **kwargs: object) -> object:
        invoker_factories.append(kwargs["declarative_tool_invoker_factory"])
        return build_enricher(*args, **kwargs)

    def _invoker(*args: object, **kwargs: object) -> object:
        invoker_arguments.append(kwargs)
        return build_invoker(*args, **kwargs)

    monkeypatch.setattr(factory, "build_lkw_combined_task_enricher", _enricher)
    monkeypatch.setattr(declarative_tool_wiring, "build_declarative_invoker_for_application_host", _invoker)
    before = _admission_threads()

    with TestClient(_boot()):
        built = invoker_factories[0]()
        assert built is not None
        # The invoker's run config authorizes with the policy the host composed (not_configured otherwise).
        host_bundle = invoker_arguments[0]["policy_bundle"]
        assert host_bundle is not None
        assert built.policy_bundle is host_bundle  # type: ignore[attr-defined]
        assert host_bundle.declarative_policy_runtime is not None

    assert _admission_threads() <= before
    assert isinstance(
        invoker_arguments[0]["meaningful_side_effect_authorization"], MeaningfulSideEffectAuthorizationPort
    )


def test_strict_host_refuses_without_continuation_file_configuration(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_API_CONTINUATION_STATE_FILE", "")

    with pytest.raises(LocalWorkspaceContinuationStateError, match="api_continuation_state_file_missing"):
        _boot()


def test_strict_host_refuses_an_uninitialized_continuation_file(strict_configuration: Path) -> None:
    with pytest.raises(LocalWorkspaceContinuationStateError, match="api_continuation_state_file_not_initialized"):
        _boot()


@pytest.mark.parametrize(
    ("module", "late_step"),
    [
        (harness_host_runtime, "materialize_host_orchestration_backend"),
        (factory, "wire_harness_host_long_running_scheduler"),
    ],
)
def test_failed_composition_leaves_no_thread_that_keeps_the_process_alive(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch, module: ModuleType, late_step: str
) -> None:
    assert initialize_continuation_state(["api"]) == 0

    def _fail(*args: object, **kwargs: object) -> object:
        raise RuntimeError("late composition failure")

    before = _admission_threads()
    with monkeypatch.context() as failing:
        failing.setattr(module, late_step, _fail)
        with pytest.raises(RuntimeError, match="late composition failure"):
            _boot()

    assert _admission_threads() <= before
    # The composition was closed: the single-writer continuation file can be taken again.
    with TestClient(_boot()):
        pass


def test_failed_host_startup_closes_the_composition(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert initialize_continuation_state(["api"]) == 0

    @asynccontextmanager
    async def _failing_startup(_app: FastAPI) -> AsyncIterator[None]:
        raise RuntimeError("host init failure")
        yield

    before = _admission_threads()
    with monkeypatch.context() as failing:
        # Entered before the harness runtime lifespan, so only the composition shutdown callback runs.
        failing.setattr(factory, "apply_lkw_daemon_lifespan", lambda app, _: apply_lifespans(app, _failing_startup))
        with pytest.raises(RuntimeError, match="host init failure"), TestClient(_boot()):
            pass

    assert _admission_threads() <= before
    with TestClient(_boot()):
        pass


def test_continuation_initialization_never_overwrites_and_files_are_per_process(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert initialize_continuation_state(["api"]) == 0
    with pytest.raises(ExecutionContinuationError, match="already exists"):
        initialize_continuation_state(["api"])

    shared = str(strict_configuration / "continuation" / "api.json")
    monkeypatch.setenv("LOCAL_WORKSPACE_WORKER_CONTINUATION_STATE_FILE", shared)
    with pytest.raises(LocalWorkspaceContinuationStateError, match="state_file_shared"):
        initialize_continuation_state(["worker"])


def test_failed_worker_start_leaves_no_thread_and_frees_the_continuation_file(
    strict_configuration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "LOCAL_WORKSPACE_WORKER_CONTINUATION_STATE_FILE",
        str(strict_configuration / "continuation" / "worker.json"),
    )
    assert initialize_continuation_state(["worker"]) == 0
    worker = MagicMock(spec=BlockingBackgroundWorker)
    worker.start = MagicMock(side_effect=RuntimeError("worker start failed"))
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
    monkeypatch.setattr(background_worker_constructor, "create_kafka_worker", lambda *a, **k: worker)
    monkeypatch.setattr(background_worker_factory, "create_local_workspace_kafka_message_bus", lambda **k: MagicMock())
    before = _admission_threads()

    for _attempt in range(2):
        with pytest.raises(RuntimeError, match="worker start failed"):
            background_worker_main.main()

    assert _admission_threads() <= before
