# © Artur Czarnecki. All rights reserved.

"""A worker composition takes the tenant set explicitly; leaving it out is never silent."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.task_artifacts import ARTIFACT_RETENTION_SWEEP_TASK_NAME
from intergrax.queueing.providers.tenant_coverage import TenantCoverage
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.runtime.agent_governance.audit import GovernanceAuditRecorder
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.execution.identity_authority import mint_background_transport_identity
from intergrax.runtime.persistence.sqlite_opens import open_artifact_store_at
from intergrax.runtime.task.worker_bootstrap import (
    build_nexus_task_execution_registry,
    compose_worker_artifact_services,
)
from intergrax.runtime.transport.bootstrap import build_transport
from intergrax.runtime.transport.config import (
    KafkaTransportConfig,
    RabbitMQTransportConfig,
    TransportConfig,
)
from tests.unit.queueing.worker.dispatcher_test_kv import (
    DispatcherTestKVStore,
    dispatcher_test_causal_persistence,
)

pytestmark = pytest.mark.unit


def _registry(tmp_path: Path, **extra: object):
    return build_nexus_task_execution_registry(
        MagicMock(),
        host_execution=MagicMock(),
        production_mode=True,
        artifact_store=open_artifact_store_at(tmp_path / "a.db"),
        artifact_audit=MagicMock(spec=GovernanceAuditRecorder),
        **extra,
    )


def _call(handler, tenant_id: str):
    minted = mint_background_transport_identity()
    identity = BackgroundExecutionIdentity(
        tenant_id=tenant_id,
        task_id=minted.task_id,
        run_id=minted.run_id,
        attempt_id=minted.attempt_id,
        execution_id=minted.execution_id,
    )
    return handler(
        tenant_id=tenant_id,
        run_id=str(minted.run_id),
        payload=b"",
        idempotency_key=None,
        execution_identity=identity,
    )


def test_a_production_worker_without_sweep_tenants_is_refused_at_start(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="artifact_sweep_tenant_ids"):
        _registry(tmp_path)


def test_an_empty_sweep_tenant_list_covers_no_tenant(tmp_path: Path) -> None:
    registry = _registry(tmp_path, artifact_sweep_tenant_ids=())

    result = _call(registry.get_handler(ARTIFACT_RETENTION_SWEEP_TASK_NAME), "any")

    assert result.error.error_code == "tenant_not_covered_by_artifact_retention"


def test_the_sweep_handler_handed_to_the_host_refuses_an_uncovered_tenant(tmp_path: Path) -> None:
    seen: list = []
    _registry(tmp_path, artifact_sweep_tenant_ids=("covered",), on_artifact_services=seen.append)

    [services] = seen
    result = _call(services.sweep_handler, "other")

    assert result.error.error_code == "tenant_not_covered_by_artifact_retention"


_CONFIGS = {
    "kafka": TransportConfig(backend="kafka", kafka=KafkaTransportConfig(bootstrap_servers="localhost:9092")),
    "rabbitmq": TransportConfig(
        backend="rabbitmq",
        rabbitmq=RabbitMQTransportConfig(host="localhost", username="user", password="unused"),
    ),
}


def _arguments(backend: str) -> dict[str, object]:
    return {
        "config": _CONFIGS[backend],
        "execution_registry": TaskExecutionRegistry(),
        "kv_store": DispatcherTestKVStore(),
        "idempotency_store": None,
        "queue_name": "queue",
        "causal_evidence_persistence": dispatcher_test_causal_persistence(),
    }


def _stub_broker(backend: str, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """No broker is contacted; returns the stand-in for the worker opener."""
    module = f"intergrax.integrations.providers.message_bus.{backend}.bundle"
    worker = MagicMock()
    monkeypatch.setattr(f"{module}.create_{backend}_integration", MagicMock())
    monkeypatch.setattr(f"{module}.open_{backend}_worker", worker)
    monkeypatch.setattr("intergrax.runtime.transport.bundle.TransportBundle", MagicMock())
    return worker


@pytest.mark.parametrize("backend", sorted(_CONFIGS))
def test_build_transport_requires_the_coverage_to_be_named(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_broker(backend, monkeypatch)

    with pytest.raises(TypeError, match="tenant_coverage"):
        build_transport(**_arguments(backend))


@pytest.mark.parametrize("backend", sorted(_CONFIGS))
def test_build_transport_hands_the_coverage_to_the_worker(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _stub_broker(backend, monkeypatch)
    coverage = TenantCoverage(host_tenant_id="host", tenant_ids=frozenset({"host"}))

    build_transport(**_arguments(backend), tenant_coverage=coverage)

    assert worker.call_args.kwargs["tenant_coverage"] is coverage


def _lab_registry(tmp_path: Path, **extra: Any):
    return build_nexus_task_execution_registry(
        MagicMock(),
        host_execution=MagicMock(),
        production_mode=False,
        artifact_store=open_artifact_store_at(tmp_path / "a.db"),
        **extra,
    )


def test_a_laboratory_worker_without_named_sweep_tenants_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="artifact_sweep_tenant_ids"):
        _lab_registry(tmp_path)


def test_a_laboratory_worker_may_choose_every_tenant_explicitly(tmp_path: Path) -> None:
    audit = MagicMock(spec=GovernanceAuditRecorder)
    registry = _lab_registry(tmp_path, artifact_audit=audit, artifact_sweep_tenant_ids=None)

    assert _call(registry.get_handler(ARTIFACT_RETENTION_SWEEP_TASK_NAME), "any").success


def test_a_production_worker_may_not_choose_every_tenant(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="artifact_sweep_tenant_ids"):
        _registry(tmp_path, artifact_sweep_tenant_ids=None)


def test_a_host_composing_the_sweep_itself_must_name_the_tenants(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="sweep_tenant_ids"):
        compose_worker_artifact_services(  # pyright: ignore[reportCallIssue]
            TaskExecutionRegistry(), artifact_store=open_artifact_store_at(tmp_path / "a.db")
        )


def test_a_host_composing_the_sweep_itself_gets_a_restricted_handler(tmp_path: Path) -> None:
    registry = TaskExecutionRegistry()
    services = compose_worker_artifact_services(
        registry, artifact_store=open_artifact_store_at(tmp_path / "a.db"), sweep_tenant_ids=("covered",)
    )

    for handler in (services.sweep_handler, registry.get_handler(ARTIFACT_RETENTION_SWEEP_TASK_NAME)):
        error = _call(handler, "other").error
        assert error is not None and error.error_code == "tenant_not_covered_by_artifact_retention"


@pytest.mark.parametrize("tenant_id", ["", "padded "])
def test_a_host_composing_the_sweep_itself_may_not_name_a_blank_tenant(tmp_path: Path, tenant_id: str) -> None:
    with pytest.raises(ValueError, match="sweep_tenant_ids"):
        compose_worker_artifact_services(
            TaskExecutionRegistry(),
            artifact_store=open_artifact_store_at(tmp_path / "a.db"),
            sweep_tenant_ids=(tenant_id,),
        )
