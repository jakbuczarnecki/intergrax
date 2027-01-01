# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import base64
import json
import uuid
from typing import Protocol, runtime_checkable

from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.queueing.contracts.message_producer import MessageProducer
from intergrax.queueing.contracts.task_queue import (
    TaskHandle,
    TaskRequest,
    TaskStatus,
)
from intergrax.queueing.providers.broker_task_queue_base import (
    BrokerBackedTaskQueueBase,
)


@runtime_checkable
class _ClosableProducer(Protocol):
    def close(self) -> None: ...


class RabbitMQTaskQueue(BrokerBackedTaskQueueBase):
    """
    RabbitMQ-backed TaskQueue implementation.

    This provider is transport-only:
    - RabbitMQ is used for publishing tasks
    - DistributedKVStore is used for status/result storage

    Worker consumption loop must be implemented separately.
    """

    def __init__(
        self,
        *,
        producer: MessageProducer,
        queue: str,
        kv_store: DistributedKVStore,
        closes_producer: bool = False,
    ) -> None:
        super().__init__(
            kv_store=kv_store,
            provider_name="rabbitmq",
        )
        self._producer: MessageProducer = producer
        self._queue: str = queue
        self._closes_producer = closes_producer

    def close(self) -> None:
        """Close the producer only when it was built for this queue."""
        if self._closes_producer and isinstance(self._producer, _ClosableProducer):
            self._producer.close()

    def enqueue(
        self,
        request: TaskRequest,
    ) -> TaskHandle:
        self._require_tenant_spelling(request.tenant_id)
        task_id: str = str(uuid.uuid4())

        # Explicitly initialize task state
        self._kv_store.set(
            tenant_id=request.tenant_id,
            key=self._status_key(task_id),
            value=b"PENDING",
        )
        self.register_task_index(
            tenant_id=request.tenant_id,
            task_id=task_id,
            task_name=request.task_name,
            status=TaskStatus.PENDING,
        )

        encoded_payload: str = base64.b64encode(request.payload).decode("ascii")

        message = {
            "task_id": task_id,
            "tenant_id": request.tenant_id,
            "run_id": request.run_id,
            "task_name": request.task_name,
            "provider": self._provider_name,
            "payload": encoded_payload,
            "idempotency_key": request.idempotency_key,
        }

        # Serialize to raw bytes for transport layer
        payload_bytes: bytes = json.dumps(message).encode("utf-8")

        self._producer.publish(
            topic=self._queue,
            payload=payload_bytes,
        )

        return TaskHandle(
            task_id=task_id,
            provider="rabbitmq",
            tenant_id=request.tenant_id,
        )
