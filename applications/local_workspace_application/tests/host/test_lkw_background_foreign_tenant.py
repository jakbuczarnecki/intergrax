# © Artur Czarnecki. All rights reserved.

"""A covered tenant other than the host's gets only its retention sweep from the worker."""

from __future__ import annotations

import base64
import json
from functools import partial
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from intergrax.applications._shared.host_queue_execution_wiring import HostQueueExecutionDependencies
from intergrax.contracts.task_artifacts import ARTIFACT_RETENTION_SWEEP_TASK_NAME
from intergrax.integrations.providers.message_bus.kafka.bundle import create_kafka_worker
from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.providers.kafka.kafka_delivery import KafkaMessagePosition
from intergrax.queueing.providers.tenant_coverage import TenantCoverage
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.execution.identity_authority import mint_background_transport_identity
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs.export import LogRecordExportResult

from local_workspace_application.background_ingest.contracts import (
    LKW_BACKGROUND_INGEST_TASK_NAME,
    encode_background_ingest_job,
)
from local_workspace_application.host.artifact_retention import LKW_BACKGROUND_PROOF_TENANT_ID
from local_workspace_application.host.background_worker_factory import (
    build_local_workspace_background_worker_wiring,
)
from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.background_ingest.test_background_ingest_handler import (
    _sample_job,
)
from local_workspace_application.tests.background_ingest.test_background_ingest_worker_handler import (
    _KV,
)
from local_workspace_application.tests.lkw_test_composition import (
    lkw_admitting_trust_admission,  # noqa: F401
    lkw_strict_host,  # noqa: F401
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host", "lkw_admitting_trust_admission")]


_CURSOR_SECRET_ENV = "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET"


class _DurableKV(_KV):
    @property
    def survives_process_restart(self) -> bool:
        return True


class _Drained(BaseException):
    pass


class _OneMessage(MessageConsumer):
    def __init__(self, message: bytes) -> None:
        self._messages = [message]
        self.committed = False

    def poll(self, *, timeout_seconds: float) -> bytes | None:
        if not self._messages:
            raise _Drained
        return self._messages.pop()

    def last_message_position(self) -> KafkaMessagePosition:
        return KafkaMessagePosition("intergrax.tasks", 0, 0)

    def commit(self) -> None:
        self.committed = True

    def close(self) -> None:
        return None


def _record(tenant_id: str, task_name: str = LKW_BACKGROUND_INGEST_TASK_NAME) -> bytes:
    payload = b""
    if task_name == LKW_BACKGROUND_INGEST_TASK_NAME:
        payload = encode_background_ingest_job(_sample_job(tenant_id=tenant_id))
    message = {
        "task_id": "t-foreign",
        "tenant_id": tenant_id,
        "run_id": "run-foreign",
        "task_name": task_name,
        "payload": base64.b64encode(payload).decode(),
    }
    return json.dumps(message).encode()


def _wiring(monkeypatch: pytest.MonkeyPatch, record: bytes):
    monkeypatch.setattr(OTLPLogExporter, "export", lambda _self, _batch: LogRecordExportResult.SUCCESS)
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "test-lkw-foreign-tenant-key")
    monkeypatch.setenv(_CURSOR_SECRET_ENV, "unit-test-diagnostic-problem-list-cursor-secret")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_KAFKA_MESSAGE_BUS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_REDIS", "true")
    _, projection = activate_local_workspace_reference_production_authority(LocalWorkspaceBackendSettings.from_env())
    kv = _DurableKV()
    evidence = InMemoryCausalEvidencePersistence()
    consumer = _OneMessage(record)

    # Only the broker producer is replaced: no Kafka client is installed or reached.
    monkeypatch.setattr("intergrax.integrations.providers.message_bus.kafka.opens.open_kafka_producer", MagicMock())
    with (
        patch(
            "local_workspace_application.host.background_worker_factory.resolve_host_queue_execution_dependencies",
            return_value=HostQueueExecutionDependencies(kv_store=kv, causal_evidence_persistence=evidence),
        ),
        patch(
            "local_workspace_application.host.background_worker_constructor.create_kafka_worker",
            partial(create_kafka_worker, consumer=consumer),
        ),
    ):
        wiring = build_local_workspace_background_worker_wiring(
            manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
            registry_projection=projection,
        )
    return wiring, kv, consumer


def _refusals(kv: _DurableKV, host_tenant_id: str) -> list[dict[str, str]]:
    return [
        json.loads(value)
        for (tenant, key), value in kv._data.items()
        if tenant == host_tenant_id and "refused-record:" in key
    ]


def test_job_of_a_covered_foreign_tenant_fails_and_runs_nothing(
    monkeypatch: pytest.MonkeyPatch,
    lkw_strict_host: str,  # noqa: F811
) -> None:
    tenant_id = LKW_BACKGROUND_PROOF_TENANT_ID
    wiring, kv, consumer = _wiring(monkeypatch, _record(tenant_id))
    assert tenant_id in wiring.retention_schedule._tenant_ids

    kv.set(tenant_id, "task:t-foreign:status", b"PENDING")

    with patch(
        "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute", new_callable=AsyncMock
    ) as agent:
        with pytest.raises(_Drained):
            wiring.worker.start()

    assert kv.get(tenant_id, "task:t-foreign:status") == b"PENDING"
    assert kv.get(tenant_id, "task:t-foreign:result") is None
    [refusal] = _refusals(kv, lkw_strict_host)
    assert (refusal["tenant_id"], refusal["task_id"], refusal["reason"]) == (
        tenant_id,
        "t-foreign",
        "tenant_not_covered",
    )
    assert consumer.committed
    agent.assert_not_awaited()


def test_host_execution_refuses_a_foreign_job_the_coverage_would_admit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second barrier: the coverage is widened on purpose."""
    monkeypatch.setattr(
        "local_workspace_application.host.background_worker_factory.worker_tenant_coverage",
        lambda host_tenant_id, tenant_ids: TenantCoverage(
            host_tenant_id=host_tenant_id,
            tenant_ids=frozenset(tenant_ids),
            foreign_tenant_task_names=frozenset({LKW_BACKGROUND_INGEST_TASK_NAME}),
        ),
    )
    tenant_id = LKW_BACKGROUND_PROOF_TENANT_ID
    wiring, kv, consumer = _wiring(monkeypatch, _record(tenant_id))
    assert tenant_id in wiring.retention_schedule._tenant_ids

    with patch(
        "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute", new_callable=AsyncMock
    ) as agent:
        with pytest.raises(_Drained):
            wiring.worker.start()

    assert kv.get(tenant_id, "task:t-foreign:status") == b"FAILED"
    assert b"host_tenant_mismatch" in (kv.get(tenant_id, "task:t-foreign:result") or b"")
    assert consumer.committed
    agent.assert_not_awaited()


@pytest.mark.parametrize("task_name", [LKW_BACKGROUND_INGEST_TASK_NAME, ARTIFACT_RETENTION_SWEEP_TASK_NAME])
def test_record_of_an_uncovered_tenant_does_not_settle_its_pending_task(
    monkeypatch: pytest.MonkeyPatch, task_name: str
) -> None:
    wiring, kv, consumer = _wiring(monkeypatch, _record("uncovered-tenant", task_name))
    kv.set("uncovered-tenant", "task:t-foreign:status", b"PENDING")

    with pytest.raises(_Drained):
        wiring.worker.start()

    assert kv.get("uncovered-tenant", "task:t-foreign:status") == b"PENDING"
    assert kv.get("uncovered-tenant", "task:t-foreign:result") is None
    assert consumer.committed


def test_sweep_handler_refuses_a_tenant_retention_does_not_cover(monkeypatch: pytest.MonkeyPatch) -> None:
    wiring, *_ = _wiring(monkeypatch, b"")
    sweep = MagicMock()
    monkeypatch.setattr("intergrax.runtime.nexus.artifacts.retention.ArtifactRetentionSweeper.sweep", sweep)
    minted = mint_background_transport_identity()
    identity = BackgroundExecutionIdentity(
        tenant_id="uncovered-tenant",
        task_id=minted.task_id,
        run_id=minted.run_id,
        attempt_id=minted.attempt_id,
        execution_id=minted.execution_id,
    )

    result = wiring.registry.get_handler(ARTIFACT_RETENTION_SWEEP_TASK_NAME)(
        tenant_id="uncovered-tenant",
        run_id=str(minted.run_id),
        payload=b"",
        idempotency_key=None,
        execution_identity=identity,
    )

    assert not result.success
    assert result.error is not None
    assert result.error.error_code == "tenant_not_covered_by_artifact_retention"
    sweep.assert_not_called()
