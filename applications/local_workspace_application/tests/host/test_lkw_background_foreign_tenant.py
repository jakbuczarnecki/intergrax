# © Artur Czarnecki. All rights reserved.

"""A background job of a covered tenant other than the host's is refused by the host execution."""

from __future__ import annotations

import base64
import json
from functools import partial
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from intergrax.applications._shared.host_queue_execution_wiring import HostQueueExecutionDependencies
from intergrax.integrations.providers.message_bus.kafka.bundle import create_kafka_worker
from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.providers.kafka.kafka_delivery import KafkaMessagePosition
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


def test_job_of_a_covered_foreign_tenant_fails_and_runs_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OTLPLogExporter, "export", lambda _self, _batch: LogRecordExportResult.SUCCESS)
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "test-lkw-foreign-tenant-key")
    monkeypatch.setenv(_CURSOR_SECRET_ENV, "unit-test-diagnostic-problem-list-cursor-secret")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_KAFKA_MESSAGE_BUS", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_REDIS", "true")
    _, projection = activate_local_workspace_reference_production_authority(LocalWorkspaceBackendSettings.from_env())
    kv = _DurableKV()
    evidence = InMemoryCausalEvidencePersistence()
    tenant_id = LKW_BACKGROUND_PROOF_TENANT_ID
    message = {
        "task_id": "t-foreign",
        "tenant_id": tenant_id,
        "run_id": "run-foreign",
        "task_name": LKW_BACKGROUND_INGEST_TASK_NAME,
        "payload": base64.b64encode(encode_background_ingest_job(_sample_job(tenant_id=tenant_id))).decode(),
    }
    consumer = _OneMessage(json.dumps(message).encode())

    # Only the broker producer is replaced: no Kafka client is installed or reached.
    monkeypatch.setattr("intergrax.integrations.providers.message_bus.kafka.opens.open_kafka_producer", MagicMock())
    with patch(
        "local_workspace_application.host.background_worker_factory.resolve_host_queue_execution_dependencies",
        return_value=HostQueueExecutionDependencies(kv_store=kv, causal_evidence_persistence=evidence),
    ):
        wiring = build_local_workspace_background_worker_wiring(
            manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
            registry_projection=projection,
            worker_constructor=partial(create_kafka_worker, consumer=consumer),
        )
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
