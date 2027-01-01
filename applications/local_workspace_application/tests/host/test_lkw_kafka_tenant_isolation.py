# © Artur Czarnecki. All rights reserved.

"""Hosts of different tenants cannot take or fail each other's Kafka jobs (FIXJ-J1)."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from intergrax.applications._shared.host_queue_execution_wiring import HostQueueExecutionDependencies
from intergrax.contracts.task_artifacts import ARTIFACT_RETENTION_SWEEP_TASK_NAME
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
from local_workspace_application.file_watcher.sidecar import (
    FileWatcherSidecarResult,
    run_local_workspace_file_watcher_sidecar,
)
from local_workspace_application.host.artifact_retention import LKW_BACKGROUND_PROOF_TENANT_ID
from local_workspace_application.host.background_worker_factory import (
    build_local_workspace_background_worker_wiring,
)
from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
)
from local_workspace_application.host.host_runtime_composition import LocalWorkspaceHostRuntimeAuthorityError
from local_workspace_application.host.message_bus_wiring import create_local_workspace_kafka_message_bus
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.background_ingest.test_background_ingest_handler import (
    _sample_job,
)
from local_workspace_application.tests.file_watcher.test_sidecar import _enabled_settings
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


_TASK_TOPIC_PREFIX = "intergrax.tasks."
_WORKER_FACTORY = "local_workspace_application.host.background_worker_factory"
_SIDECAR = "local_workspace_application.file_watcher.sidecar"


class _Producer:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes]] = []

    def publish(self, topic: str, payload: bytes) -> None:
        self.published.append((topic, payload))


class _Records(_OneMessage):
    """The records of one partition in order, counting the commits."""

    def __init__(self, messages: list[dict[str, object]]) -> None:
        super().__init__(b"")
        self._messages = [json.dumps(message).encode() for message in reversed(messages)]
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1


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


def _configure_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OTLPLogExporter, "export", lambda _self, _batch: LogRecordExportResult.SUCCESS)
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "test-lkw-isolation-key")
    monkeypatch.setenv(_CURSOR_SECRET_ENV, "unit-test-diagnostic-problem-list-cursor-secret")
    for name in ("MESSAGE_BUS", "KAFKA_MESSAGE_BUS", "REDIS"):
        monkeypatch.setenv(f"LOCAL_WORKSPACE_ENABLE_{name}", "true")
    for name in _KAFKA_ENV:
        monkeypatch.delenv(name, raising=False)


def _run_worker(
    monkeypatch: pytest.MonkeyPatch, messages: list[dict[str, object]]
) -> tuple[Any, _DurableKV, _Records, _Producer, dict[str, str], AsyncMock]:
    """The default worker composition; only the broker clients and the queue stores are replaced."""
    _configure_worker(monkeypatch)
    _, projection = activate_local_workspace_reference_production_authority(LocalWorkspaceBackendSettings.from_env())
    kv = _DurableKV()
    consumer = _Records(messages)
    producer = _Producer()
    subscribed: dict[str, str] = {}

    def _open_consumer(config, *, topic=None, consumer_group=None, **_k):
        subscribed["topic"] = topic or config.topic
        subscribed["group"] = consumer_group or config.consumer_group
        return consumer

    monkeypatch.setattr(f"{_OPENS}.open_kafka_producer", lambda _config, **_k: producer)
    monkeypatch.setattr(f"{_OPENS}.open_kafka_consumer", _open_consumer)
    with patch(
        f"{_WORKER_FACTORY}.resolve_host_queue_execution_dependencies",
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


def _record(tenant_id: str, task_id: str = "t-other") -> dict[str, object]:
    return {
        "task_id": task_id,
        "tenant_id": tenant_id,
        "run_id": f"run-{task_id}",
        "task_name": LKW_BACKGROUND_INGEST_TASK_NAME,
        "payload": base64.b64encode(encode_background_ingest_job(_sample_job(tenant_id=tenant_id))).decode(),
    }


@pytest.mark.usefixtures("lkw_admitting_trust_admission")
@pytest.mark.parametrize("tenant_id", [LKW_BACKGROUND_PROOF_TENANT_ID, "owner-tenant"])
def test_record_of_a_tenant_the_host_does_not_serve_fails_visibly_and_the_worker_goes_on(
    monkeypatch: pytest.MonkeyPatch,
    lkw_strict_host: str,  # noqa: F811
    tenant_id: str,
) -> None:
    wiring, kv, consumer, producer, _subscribed, agent = _run_worker(
        monkeypatch, [_record(tenant_id, "t-first"), _record(tenant_id, "t-second")]
    )

    with pytest.raises(_Drained):
        wiring.worker.start()

    for task_id in ("t-first", "t-second"):
        # Not the host's job to run: refused without a row under that tenant.
        assert kv.get(tenant_id, f"task:{task_id}:status") is None
        assert kv.get(tenant_id, f"task:{task_id}:result") is None
    refusals = [
        json.loads(value)
        for (tenant, key), value in kv._data.items()
        if tenant == lkw_strict_host and "refused-record:" in key
    ]
    assert sorted((r["tenant_id"], r["task_id"], r["reason"]) for r in refusals) == [
        (tenant_id, "t-first", "tenant_not_covered"),
        (tenant_id, "t-second", "tenant_not_covered"),
    ]
    assert consumer.commits == 2
    agent.assert_not_awaited()
    assert [topic for topic, _ in producer.published if topic.startswith(_TASK_TOPIC_PREFIX)] == []


@pytest.mark.usefixtures("lkw_admitting_trust_admission")
def test_worker_reads_the_topic_and_group_of_its_host_tenant(
    monkeypatch: pytest.MonkeyPatch,
    lkw_strict_host: str,  # noqa: F811
) -> None:
    *_, subscribed, _agent = _run_worker(monkeypatch, [])
    suffix = f"{lkw_strict_host}-{hashlib.sha256(lkw_strict_host.encode()).hexdigest()[:32]}"

    assert subscribed == {
        "topic": f"intergrax.tasks.{suffix}",
        "group": f"intergrax-default.{suffix}",
    }
    assert subscribed["topic"] == _job_topic(lkw_strict_host)


@pytest.mark.usefixtures("lkw_admitting_trust_admission")
def test_sweeps_of_every_swept_tenant_are_executed(
    monkeypatch: pytest.MonkeyPatch,
    lkw_strict_host: str,  # noqa: F811
) -> None:
    wiring, kv, consumer, producer, _subscribed, _agent = _run_worker(monkeypatch, [])
    swept = (lkw_strict_host, LKW_BACKGROUND_PROOF_TENANT_ID)
    topic = _job_topic(lkw_strict_host)
    monkeypatch.setattr(f"{_BUNDLE}.open_kafka_producer", lambda _config, **_k: producer)
    monkeypatch.setattr(f"{_BUNDLE}.open_kafka_consumer", MagicMock())
    schedule = wiring.retention_schedule
    queue = schedule._task_queue_factory()
    for tenant_id in schedule._tenant_ids:
        queue.enqueue(
            TaskRequest(
                tenant_id=tenant_id, run_id=tenant_id, task_name=ARTIFACT_RETENTION_SWEEP_TASK_NAME, payload=b""
            )
        )
    records = [json.loads(payload) for name, payload in producer.published if name == topic]
    assert {record["tenant_id"] for record in records} >= set(swept)
    assert {record["task_name"] for record in records} == {ARTIFACT_RETENTION_SWEEP_TASK_NAME}
    consumer._messages = [payload for name, payload in reversed(producer.published) if name == topic]

    with pytest.raises(_Drained):
        wiring.worker.start()

    for record in records:
        assert kv.get(record["tenant_id"], f"task:{record['task_id']}:status") == b"SUCCEEDED"


@pytest.mark.usefixtures("lkw_admitting_trust_admission")
def test_worker_of_a_fail_closed_host_refuses_a_watcher_of_another_tenant(
    monkeypatch: pytest.MonkeyPatch,
    lkw_strict_host: str,  # noqa: F811
) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_FILE_WATCHER_ENABLED", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_FILE_WATCHER_TENANT_ID", "watched-tenant")

    with pytest.raises(LocalWorkspaceHostRuntimeAuthorityError, match="FILE_WATCHER_TENANT_ID"):
        _run_worker(monkeypatch, [])


@pytest.mark.usefixtures("lkw_admitting_trust_admission")
def test_worker_of_a_laboratory_host_covers_a_watcher_of_another_tenant(
    monkeypatch: pytest.MonkeyPatch,
    lkw_strict_host: str,  # noqa: F811
) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_FILE_WATCHER_ENABLED", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_FILE_WATCHER_TENANT_ID", "watched-tenant")
    monkeypatch.setattr(f"{_WORKER_FACTORY}.wiring_fails_closed", lambda _environment: False)

    wiring, *_ = _run_worker(monkeypatch, [])

    assert "watched-tenant" in wiring.retention_schedule._tenant_ids


def _run_watcher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, watched_tenant_id: str
) -> tuple[FileWatcherSidecarResult, list[str]]:
    for name in ("MESSAGE_BUS", "KAFKA_MESSAGE_BUS", "REDIS"):
        monkeypatch.setenv(f"LOCAL_WORKSPACE_ENABLE_{name}", "true")
    bus_tenants: list[str] = []

    def _bus(*, tenant_id: str) -> None:
        bus_tenants.append(tenant_id)
        raise RuntimeError("stop_after_the_refusal_check")

    monkeypatch.setattr(f"{_SIDECAR}.create_local_workspace_kafka_message_bus", _bus)
    settings = _enabled_settings(tmp_path, host_tenant_id="host-tenant", file_watcher_tenant_id=watched_tenant_id)
    return run_local_workspace_file_watcher_sidecar(settings=settings), bus_tenants


def test_watcher_of_a_fail_closed_host_refuses_another_tenant(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, bus_tenants = _run_watcher(monkeypatch, tmp_path, watched_tenant_id="watched-tenant")

    assert result.exit_kind == "configuration_error"
    assert result.error_id == "local_workspace_host_recovery_tenant_mismatch"
    assert bus_tenants == []


@pytest.mark.parametrize(("watched_tenant_id", "fails_closed"), [("host-tenant", True), ("watched-tenant", False)])
def test_watcher_starts_for_the_host_tenant_and_on_a_laboratory_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, watched_tenant_id: str, fails_closed: bool
) -> None:
    monkeypatch.setattr(f"{_SIDECAR}.wiring_fails_closed", lambda _environment: fails_closed, raising=False)

    result, bus_tenants = _run_watcher(monkeypatch, tmp_path, watched_tenant_id=watched_tenant_id)

    assert result.error_id == "message_bus_initialization_failed"
    assert bus_tenants == ["host-tenant"]
