# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import base64
import time
import uuid

import pytest
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.providers.message_bus.kafka.bundle import (
    create_kafka_integration,
    create_kafka_worker,
)
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel

pytestmark = pytest.mark.integration


class InMemoryKVStore(DistributedKVStore):
    """Declares restart durability: the worker admission path refuses a KV that does not.

    The test subject is the broker transport, not KV durability, so the in-process double
    stands in for the durable KV the worker contract requires."""

    @property
    def survives_process_restart(self) -> bool:
        return True

    def __init__(self) -> None:
        self._data: dict[tuple[str, str], bytes] = {}

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return self._data.get((tenant_id, key))

    def set(
        self,
        tenant_id: str,
        key: str,
        value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        self._data[(tenant_id, key)] = value

    def delete(self, tenant_id: str, key: str) -> None:
        self._data.pop((tenant_id, key), None)

    def compare_and_set(
        self,
        tenant_id: str,
        key: str,
        expected: bytes | None,
        new_value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        current = self._data.get((tenant_id, key))
        if current != expected:
            return False
        self._data[(tenant_id, key)] = new_value
        return True


def _poll_until_message(consumer, *, deadline_seconds: float = 60.0) -> bytes | None:
    """Poll until a message arrives or the deadline passes (bounded, event-based: no fixed sleep)."""
    deadline = time.monotonic() + deadline_seconds
    while True:
        raw = consumer.poll(timeout_seconds=1.0)
        if raw is not None or time.monotonic() >= deadline:
            return raw


class DummyOutput(BaseModel):
    value: str


def test_kafka_worker_end_to_end() -> None:
    broker = "localhost:9092"
    topic = f"intergrax-test-{uuid.uuid4()}"
    group_id = f"intergrax-group-{uuid.uuid4()}"

    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key,
        execution_identity,
    ) -> ToolExecutionResult[DummyOutput]:
        return ToolExecutionResult(
            success=True,
            output=DummyOutput(value="OK"),
            error=None,
        )

    registry.register("dummy", handler)

    kv = InMemoryKVStore()

    bundle = create_kafka_integration(
        kv_store=kv,
        bootstrap_servers=broker,
        topic=topic,
        consumer_group=group_id,
    )

    worker = create_kafka_worker(
        kv_store=kv,
        execution_registry=registry,
        bootstrap_servers=broker,
        topic=topic,
        consumer_group=group_id,
        consumer=bundle.consumer,
        poll_timeout_seconds=0.2,
        causal_evidence_persistence=InMemoryCausalEvidencePersistence(),
    )

    queue = bundle.message_bus

    request = TaskRequest(
        tenant_id="tenant-A",
        run_id="run-1",
        task_name="dummy",
        payload=b"input",
        idempotency_key=None,
    )

    handle = queue.enqueue(request=request)
    task_id = handle.task_id

    raw = _poll_until_message(bundle.consumer)
    assert raw is not None

    worker.process_message(raw_payload=raw)

    status_bytes = kv.get("tenant-A", f"task:{task_id}:status")
    assert status_bytes == TaskStatus.SUCCEEDED.value.encode("utf-8")

    result_bytes = kv.get("tenant-A", f"task:{task_id}:result")
    assert result_bytes is not None

    decoded = result_bytes.decode("utf-8")
    parts = decoded.split("|", 3)

    assert parts[0] == TaskStatus.SUCCEEDED.value
    assert parts[1] == "1"
    assert parts[2] == ""

    output_json = base64.b64decode(parts[3].encode("ascii"))
    output_model = DummyOutput.model_validate_json(output_json.decode("utf-8"))

    assert output_model.value == "OK"
