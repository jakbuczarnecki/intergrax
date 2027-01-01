# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import base64
import threading
import time
import uuid

import pytest
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.runtime.transport.bootstrap import build_transport
from intergrax.runtime.transport.config import (
    KafkaTransportConfig,
    RabbitMQTransportConfig,
    TransportConfig,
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


class DummyOutput(BaseModel):
    value: str


@pytest.mark.parametrize("backend", ["kafka", "rabbitmq"])
def test_transport_switch_runtime(backend: str) -> None:
    queue_name = f"intergrax-switch-{uuid.uuid4()}"

    if backend == "kafka":
        config = TransportConfig(
            backend="kafka",
            kafka=KafkaTransportConfig(
                bootstrap_servers="localhost:9092",
            ),
        )
        consumer_group = f"group-{uuid.uuid4()}"
    else:
        config = TransportConfig(
            backend="rabbitmq",
            rabbitmq=RabbitMQTransportConfig(
                host="localhost",
                username="intergrax",
                password="intergrax",
            ),
        )
        consumer_group = None

    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[DummyOutput]:
        return ToolExecutionResult(
            success=True,
            output=DummyOutput(value="OK"),
            error=None,
        )

    registry.register("dummy", handler)

    kv = InMemoryKVStore()
    causal_evidence = InMemoryCausalEvidencePersistence()

    bundle = build_transport(
        config=config,
        execution_registry=registry,
        kv_store=kv,
        idempotency_store=None,
        queue_name=queue_name,
        causal_evidence_persistence=causal_evidence,
        consumer_group=consumer_group,
        tenant_coverage=None,
    )

    # Start worker in background thread
    worker_thread = threading.Thread(
        target=bundle.worker.start,
        daemon=True,
    )
    worker_thread.start()

    request = TaskRequest(
        tenant_id="tenant-A",
        run_id="run-1",
        task_name="dummy",
        payload=b"input",
        idempotency_key=None,
    )

    handle = bundle.task_queue.enqueue(request=request)
    task_id = handle.task_id

    # wait for processing
    deadline = time.time() + 5.0
    while time.time() < deadline:
        status_bytes = kv.get("tenant-A", f"task:{task_id}:status")
        if status_bytes == TaskStatus.SUCCEEDED.value.encode("utf-8"):
            break
        time.sleep(0.1)

    status_bytes = kv.get("tenant-A", f"task:{task_id}:status")
    assert status_bytes == TaskStatus.SUCCEEDED.value.encode("utf-8")

    result_bytes = kv.get("tenant-A", f"task:{task_id}:result")
    assert result_bytes is not None

    decoded = result_bytes.decode("utf-8")
    parts = decoded.split("|", 3)

    output_json = base64.b64decode(parts[3].encode("ascii"))
    output_model = DummyOutput.model_validate_json(output_json.decode("utf-8"))

    assert output_model.value == "OK"
