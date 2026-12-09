# © Artur Czarnecki. All rights reserved.

"""T-IGX-218-A: the shipped Legal host composes the artifact retention sweep (EX-D8-01)."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from intergrax.applications._shared.harness_host_runtime import (
    HarnessHostRuntime,
    build_harness_host_runtime,
    close_harness_host_runtime,
)
from intergrax.applications._shared.production_platform_persistence import (
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.contracts.artifact_ref import ArtifactClass, ArtifactRetentionClass
from intergrax.contracts.persistence_topology import PersistenceTopology
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.integrations.registry.catalog_manifests import LOG
from intergrax.runtime.agent_governance.document_store_audit_sink import GOVERNANCE_AUDIT_PARTITION_PREFIX
from intergrax.runtime.nexus.artifacts.models import Artifact
from intergrax.runtime.nexus.artifacts.retention import SWEEP_EVIDENCE_KIND
from intergrax.runtime.persistence.sqlite_opens import open_artifact_store_at
from intergrax.runtime.task.worker_bootstrap import ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME
from intergrax.skills.registry.profile import SkillProfile
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore
from testing_support.host_fixture_wiring import install_diagnostic_cursor_secret, install_host_llm_stub

from legal_application.host.factory import create_legal_backend_app
from legal_application.host.retention_wiring import (
    LegalRetentionConfigurationError,
    resolve_legal_retention_wiring,
)
from legal_application.host.settings import LegalBackendSettings
from legal_application.host.wiring import build_legal_environment_profile, build_legal_manifest
from legal_application.tests.legal_ac3_projection import build_legal_test_registry_projection

pytestmark = pytest.mark.unit


class _FakeCelery:
    """The Celery members the worker composition uses (celery is an optional dependency)."""

    def __init__(self, name: str, **_: object) -> None:
        self.conf = SimpleNamespace(beat_schedule=None)
        self.tasks: dict[str, Callable[..., Any]] = {}
        self.delivery_errors: list[BaseException] = []

    def task(self, *, name: str, bind: bool = False, **_: object) -> Callable[..., Any]:
        def register(fn: Callable[..., Any]) -> Callable[..., Any]:
            task_self = SimpleNamespace(request=SimpleNamespace(retries=0, id="fake-delivery"))

            def run(**kwargs: object) -> Any:
                return fn(task_self, **kwargs) if bind else fn(**kwargs)

            self.tasks[name] = run
            return run

        return register

    def send_task(self, name: str, *, kwargs: dict[str, object]) -> None:
        try:
            self.tasks[name](**kwargs)
        except BaseException as exc:  # the durable queue swallows publish errors
            self.delivery_errors.append(exc)
            raise


def _settings(**overrides: object) -> LegalBackendSettings:
    base = LegalBackendSettings(
        observability_otlp_endpoint="http://127.0.0.1:4317",
        host_tenant_id="legal-test-tenant",
        environment=ApiEnvironment.DEV,
        legal_product_profile="strict_legal",
        legal_llm_provider="ollama",
        legal_default_agent_id="legal",
        identity_source="body_or_context",
        include_queue_worker=True,
        enable_rag=True,
        enable_websearch=True,
        include_interaction_routes=False,  # HTTP surfaces unrelated to the queue worker
        include_mcp=False,
    )
    return replace(base, **overrides)


def _legal_environment(settings: LegalBackendSettings, *, host_posture: bool) -> ApplicationEnvironmentProfile:
    """The shipped Legal environment; ``host_posture=False`` relaxes only the mode used by the host runtime."""
    env = resolve_reference_production_strict_host_environment(build_legal_environment_profile(settings))
    integrations = env.integration_profile.model_copy(update={"notification_channel": LOG})
    skills = SkillProfile(enabled_bundles=["legal"], enabled=["legal.contract_review"])
    env = env.model_copy(update={"integration_profile": integrations, "skill_profile": skills})
    if host_posture:
        return env
    meta = env.meta.model_copy(
        update={"execution_mode": ExecutionMode.BALANCED, "application_profile": ApplicationProfile.LAB}
    )
    return env.model_copy(update={"meta": meta})


@pytest.fixture
def host_runtimes() -> Iterator[list[HarnessHostRuntime]]:
    runtimes: list[HarnessHostRuntime] = []
    yield runtimes
    for runtime in runtimes:
        close_harness_host_runtime(runtime)


def _build_host(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    settings: LegalBackendSettings,
    runtimes: list[HarnessHostRuntime],
) -> tuple[Any, SqliteFileDocumentStore]:
    install_host_llm_stub(monkeypatch)
    install_diagnostic_cursor_secret(monkeypatch)
    celery_module = types.ModuleType("celery")
    celery_module.Celery = _FakeCelery
    monkeypatch.setitem(sys.modules, "celery", celery_module)
    monkeypatch.setenv("INTERGRAX_QUEUE_BACKEND", "celery")
    monkeypatch.setenv("INTERGRAX_CELERY_BROKER_URL", "redis://broker.invalid/0")
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    relaxed = _legal_environment(settings, host_posture=False)
    strict_manifest = build_legal_manifest(settings).model_copy(
        update={"environment": _legal_environment(settings, host_posture=True)}
    )
    monkeypatch.setattr("legal_application.host.factory.build_legal_manifest", lambda _settings=None: strict_manifest)

    # The shipped STRICT Legal host runtime does not start from this repository alone (beta vector store,
    # no OTLP endpoint, no host tenant, no qualified memory provider). That is unrelated to retention, so only
    # the host runtime is composed relaxed; the factory, retention inputs and queue worker stay in STRICT posture.
    def _relaxed_runtime(manifest: Any, _env: Any, **kwargs: Any) -> Any:
        kwargs.pop("registry_projection")  # development assembly builds its own registry
        kwargs["tenant_id"] = "tenant-a"  # the shipped factory passes no host tenant
        relaxed_manifest = manifest.model_copy(update={"environment": relaxed})
        runtimes.append(build_harness_host_runtime(relaxed_manifest, relaxed, **kwargs))
        return runtimes[-1]

    monkeypatch.setattr("legal_application.host.factory.build_harness_host_runtime", _relaxed_runtime)
    monkeypatch.setattr(
        "legal_application.tests.legal_ac3_projection.build_legal_environment_profile", lambda _settings: relaxed
    )
    document_store = SqliteFileDocumentStore(
        tmp_path / "platform.db", cursor_secret=b"t-igx-218-a-cursor-secret-32-byte"
    )
    app = create_legal_backend_app(
        registry_projection=build_legal_test_registry_projection(settings),
        settings=settings,
        document_store=document_store,
        key_value_cache=SqliteDistributedKVStore(tmp_path / "kv.db"),
    )
    return app, document_store


def test_the_legal_worker_runs_the_sweep_and_writes_audit_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host_runtimes: list[HarnessHostRuntime]
) -> None:
    store_path = tmp_path / "artifacts.db"
    settings = _settings(artifact_retention_tenant_ids=("tenant-a",), artifact_store_sqlite_path=str(store_path))
    app, document_store = _build_host(monkeypatch, tmp_path, settings, host_runtimes)
    store = open_artifact_store_at(store_path)
    past = datetime.now(UTC) - timedelta(hours=2)
    store.put(
        Artifact(
            tenant_id="tenant-a",
            artifact_id="expired-1",
            run_id="run-old",
            step_id=None,
            kind="scratch",
            mime_type="text/plain",
            created_at_utc=past,
            data=b"x",
            size_bytes=1,
            artifact_class=ArtifactClass.TOOL_OUTPUT,
            retention_class=ArtifactRetentionClass.EPHEMERAL,
            expires_at_utc=past + timedelta(hours=1),
        )
    )

    celery_app = app.state.queue_celery_app
    assert ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME in celery_app.conf.beat_schedule
    celery_app.tasks[ARTIFACT_RETENTION_SWEEP_TRIGGER_NAME]()

    assert celery_app.delivery_errors == []
    with pytest.raises(KeyError):
        store.get("tenant-a", "expired-1")
    audit = document_store.query(f"{GOVERNANCE_AUDIT_PARTITION_PREFIX}:tenant-a", limit=10).documents
    assert len(audit) == 1
    evidence = list(store.list_for_run("tenant-a", str(audit[0].data["run_id"])))
    assert [(a.kind, a.retention_class) for a in evidence] == [
        (SWEEP_EVIDENCE_KIND, ArtifactRetentionClass.AUDIT_EVIDENCE)
    ]
    assert b"expired-1" in evidence[0].data


@pytest.mark.parametrize(
    ("overrides", "missing"),
    [
        ({"artifact_store_sqlite_path": "a.db"}, "LEGAL_ARTIFACT_RETENTION_TENANT_IDS"),
        ({"artifact_retention_tenant_ids": ("tenant-a",)}, "LEGAL_ARTIFACT_STORE_SQLITE_PATH"),
    ],
)
def test_the_strict_legal_worker_refuses_to_start_without_retention_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    host_runtimes: list[HarnessHostRuntime],
    overrides: dict[str, object],
    missing: str,
) -> None:
    with pytest.raises(LegalRetentionConfigurationError, match=missing):
        _build_host(monkeypatch, tmp_path, _settings(**overrides), host_runtimes)


@pytest.mark.parametrize(
    ("include_queue_worker", "production_mode", "topology"),
    [
        (False, True, PersistenceTopology.DURABLE_SINGLE_HOST),
        (True, False, PersistenceTopology.DURABLE_SINGLE_HOST),
        (True, True, PersistenceTopology.SHARED_MULTI_HOST),
    ],
)
def test_retention_configuration_that_cannot_be_honoured_is_refused(
    include_queue_worker: bool, production_mode: bool, topology: PersistenceTopology
) -> None:
    settings = _settings(
        include_queue_worker=include_queue_worker,
        artifact_retention_tenant_ids=("tenant-a",),
        artifact_store_sqlite_path="a.db",
    )
    with pytest.raises(LegalRetentionConfigurationError):
        resolve_legal_retention_wiring(
            settings, production_mode=production_mode, required_topology=topology, document_store=None
        )


def test_retention_tenants_come_only_from_the_legal_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEGAL_ARTIFACT_RETENTION_TENANT_IDS", raising=False)
    assert LegalBackendSettings.from_env().artifact_retention_tenant_ids == ()
    monkeypatch.setenv("LEGAL_ARTIFACT_RETENTION_TENANT_IDS", " tenant-b, ,tenant-a ")
    assert LegalBackendSettings.from_env().artifact_retention_tenant_ids == ("tenant-a", "tenant-b")
