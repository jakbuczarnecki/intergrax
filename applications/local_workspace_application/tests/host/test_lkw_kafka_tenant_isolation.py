# © Artur Czarnecki. All rights reserved.

"""Hosts of different tenants cannot take or fail each other's Kafka jobs (FIXJ-J1)."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from intergrax.applications._shared.host_queue_execution_wiring import HostQueueExecutionDependencies
from intergrax.queueing.contracts.task_queue import TaskRequest
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs.export import LogRecordExportResult

from local_workspace_application.background_ingest.contracts import (
    LKW_BACKGROUND_INGEST_TASK_NAME,
    encode_background_ingest_job,
)
from local_workspace_application.host.background_worker_factory import (
    build_local_workspace_background_worker_wiring,
)
from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
)
from local_workspace_application.host.message_bus_wiring import create_local_workspace_kafka_message_bus
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.background_ingest.test_background_ingest_handler import (
    _sample_job,
)
from local_workspace_application.tests.host.test_lkw_background_foreign_tenant import (
    _CURSOR_SECRET_ENV,
    _Drained,
    _DurableKV,
    _OneMessage,
)
from local_workspace_application.tests.lkw_test_composition import (
    lkw_admitting_trust_admission,  # noqa: F401
    lkw_strict_host,  # noqa: F401
)

pytestmark = pytest.mark.unit

_OPENS = "intergrax.integrations.providers.message_bus.kafka.opens"
_BUNDLE = "intergrax.integrations.providers.message_bus.kafka.bundle"
_KAFKA_NAME = re.compile(r"[A-Za-z0-9._-]{1,249}")
_KAFKA_ENV = ("INTERGRAX_KAFKA_TOPIC", "INTERGRAX_KAFKA_CONSUMER_GROUP")


class _Producer:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes]] = []

    def publish(self, topic: str, payload: bytes) -> None:
        self.published.append((topic, payload))


def _job_topic(tenant_id: str) -> str:
    """The topic a host bound to ``tenant_id`` publishes its own jobs to."""
    producer = _Producer()
    with (
        patch(f"{_OPENS}.open_kafka_producer", lambda _config, **_k: producer),
        patch(f"{_BUNDLE}.open_kafka_producer", lambda _config, **_k: producer),
        patch(f"{_BUNDLE}.open_kafka_consumer", MagicMock()),
    ):
        bus = create_local_workspace_kafka_message_bus(tenant_id=tenant_id, kv_store=_DurableKV())
        bus.enqueue(TaskRequest(tenant_id=tenant_id, run_id="r", task_name="t", payload=b""))
    return next(topic for topic, raw in producer.published if b'"payload_base64"' in raw)


@pytest.mark.parametrize("explicit", [None, ("intergrax.tasks", "lkw-background-ingest")])
def test_hosts_of_different_tenants_never_share_a_task_topic(
    monkeypatch: pytest.MonkeyPatch, explicit: tuple[str, str] | None
) -> None:
    for index, name in enumerate(_KAFKA_ENV):
        if explicit is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, explicit[index])
    tenants = ("tenant-a", "tenant-b", "tenant.a", "tenant_a", "Tenant-a", "zażółć gęś/1", "t" * 400)

    topics = [_job_topic(tenant) for tenant in tenants]

    assert len(set(topics)) == len(tenants)
    assert all(_KAFKA_NAME.fullmatch(topic) for topic in topics)
    assert topics == [_job_topic(tenant) for tenant in tenants]


def _run_worker(
    monkeypatch: pytest.MonkeyPatch, message: dict[str, object], *, publish: Callable[[str, bytes], None] | None = None
) -> tuple[Any, _DurableKV, _OneMessage, _Producer, dict[str, str], AsyncMock]:
    monkeypatch.setattr(OTLPLogExporter, "export", lambda _self, _batch: LogRecordExportResult.SUCCESS)
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "test-lkw-isolation-key")
    monkeypatch.setenv(_CURSOR_SECRET_ENV, "unit-test-diagnostic-problem-list-cursor-secret")
    for name in ("MESSAGE_BUS", "KAFKA_MESSAGE_BUS", "REDIS"):
        monkeypatch.setenv(f"LOCAL_WORKSPACE_ENABLE_{name}", "true")
    for name in _KAFKA_ENV:
        monkeypatch.delenv(name, raising=False)
    _, projection = activate_local_workspace_reference_production_authority(LocalWorkspaceBackendSettings.from_env())
    kv = _DurableKV()
    consumer = _OneMessage(json.dumps(message).encode())
    producer = _Producer()
    if publish is not None:
        producer.publish = publish  # type: ignore[method-assign]
    subscribed: dict[str, str] = {}

    def _open_consumer(config, *, topic=None, consumer_group=None, consumer_=None, **_k):
        subscribed["topic"] = topic or config.topic
        subscribed["group"] = consumer_group or config.consumer_group
        return consumer

    monkeypatch.setattr(f"{_OPENS}.open_kafka_producer", lambda _config, **_k: producer)
    monkeypatch.setattr(f"{_OPENS}.open_kafka_consumer", _open_consumer)
    monkeypatch.setattr(f"{_BUNDLE}.open_kafka_producer", lambda _config, **_k: producer)
    monkeypatch.setattr(f"{_BUNDLE}.open_kafka_consumer", lambda _config, **_k: MagicMock())
    with patch(
        "local_workspace_application.host.background_worker_factory.resolve_host_queue_execution_dependencies",
        return_value=HostQueueExecutionDependencies(
            kv_store=kv, causal_evidence_persistence=InMemoryCausalEvidencePersistence()
        ),
    ):
        wiring = build_local_workspace_background_worker_wiring(
            manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
            registry_projection=projection,
        )
    agent = AsyncMock()
    monkeypatch.setattr("intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute", agent)
    return wiring, kv, consumer, producer, subscribed, agent


def _record(tenant_id: str) -> dict[str, object]:
    return {
        "task_id": "t-other",
        "tenant_id": tenant_id,
        "run_id": "run-other",
        "task_name": LKW_BACKGROUND_INGEST_TASK_NAME,
        "payload": base64.b64encode(encode_background_ingest_job(_sample_job(tenant_id=tenant_id))).decode(),
    }


@pytest.mark.usefixtures("lkw_strict_host", "lkw_admitting_trust_admission")
def test_record_of_another_tenant_goes_to_its_owner_untouched(
    monkeypatch: pytest.MonkeyPatch,
    lkw_strict_host: str,  # noqa: F811
) -> None:
    record = _record("owner-tenant")
    wiring, kv, consumer, producer, subscribed, agent = _run_worker(monkeypatch, record)
    with pytest.raises(_Drained):
        wiring.worker.start()

    assert [key for key in kv._data if key[0] == "owner-tenant"] == []
    assert consumer.committed
    agent.assert_not_awaited()
    assert producer.published == [(_job_topic("owner-tenant"), json.dumps(record).encode())]
    assert subscribed["topic"] == _job_topic(lkw_strict_host)
    assert subscribed["group"] != "intergrax-default"


@pytest.mark.usefixtures("lkw_strict_host", "lkw_admitting_trust_admission")
def test_record_that_cannot_be_handed_over_stays_uncommitted(monkeypatch: pytest.MonkeyPatch) -> None:
    def _refuse(topic: str, payload: bytes) -> None:
        raise RuntimeError("broker_unavailable")

    wiring, kv, consumer, _producer, _subscribed, agent = _run_worker(
        monkeypatch, _record("owner-tenant"), publish=_refuse
    )

    with pytest.raises(RuntimeError, match="broker_unavailable"):
        wiring.worker.start()

    assert [key for key in kv._data if key[0] == "owner-tenant"] == []
    assert not consumer.committed
    agent.assert_not_awaited()
