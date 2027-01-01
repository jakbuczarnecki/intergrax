# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import base64
import hashlib
import json
import uuid
from typing import Protocol, runtime_checkable

from intergrax.background_tasks.events import TaskEvent, TaskEventName
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.providers.message_bus.kafka.config import KafkaIntegrationConfig
from intergrax.integrations.providers.message_bus.kafka.lifecycle import KafkaTaskLifecycleEmitter
from intergrax.queueing.contracts.message_producer import MessageProducer
from intergrax.queueing.contracts.task_queue import (
    TaskHandle,
    TaskRequest,
    TaskStatus,
    is_terminal_task_status,
)
from intergrax.queueing.providers.broker_task_queue_base import BrokerBackedTaskQueueBase
from intergrax.queueing.task_index import is_task_indexed


@runtime_checkable
class _BufferingProducer(Protocol):
    def flush_pending(self) -> None: ...


class KafkaTaskQueue(BrokerBackedTaskQueueBase):
    """
    Kafka-backed TaskQueue implementation.

    Composition root: ``intergrax.integrations.providers.message_bus.kafka.create_kafka_integration``.
    """

    def __init__(
        self,
        *,
        producer: MessageProducer,
        config: KafkaIntegrationConfig,
        kv_store: DistributedKVStore,
        lifecycle_emitter: KafkaTaskLifecycleEmitter | None = None,
    ) -> None:
        super().__init__(
            kv_store=kv_store,
            provider_name="kafka",
        )
        self._producer: MessageProducer = producer
        self._config = config
        self._lifecycle_emitter = lifecycle_emitter

    def close(self) -> None:
        """
        Hand over what the producer still buffers, with the producer's bounded wait.

        The producer is injected, so it is not shut down here.
        """
        if isinstance(self._producer, _BufferingProducer):
            self._producer.flush_pending()

    def _emit_enqueue_event(
        self,
        name: TaskEventName,
        *,
        request: TaskRequest,
        task_id: str,
        status: str | None = None,
    ) -> None:
        if self._lifecycle_emitter is None:
            return
        correlation_id = self._correlation_id_from_payload(request.payload)
        self._lifecycle_emitter.emit(
            TaskEvent(
                name=name,
                task_id=task_id,
                tenant_id=request.tenant_id,
                run_id=request.run_id,
                task_name=request.task_name,
                provider=self._provider_name,
                correlation_id=correlation_id,
                idempotency_key=request.idempotency_key,
                status=status,
            )
        )

    @staticmethod
    def _correlation_id_from_payload(payload: bytes) -> str | None:
        try:
            raw = json.loads(payload.decode("utf-8"))
        except Exception:
            return None
        if isinstance(raw, dict) and raw.get("correlation_id"):
            return str(raw["correlation_id"])
        return None

    def enqueue(
        self,
        request: TaskRequest,
    ) -> TaskHandle:
        """
        Publish the task; its id is the caller's ``run_id``.

        A run id names one submission (task name and payload) of a tenant until the task is purged;
        another submission under it is refused. A repeat of a settled task returns it unchanged. A
        repeat of an unsettled one publishes again, so an enqueue that raised can be retried.
        A status is written only over the one that was read, so a repeat never unsettles a task.
        """
        self._require_tenant_spelling(request.tenant_id)
        task_id = request.run_id.strip() or str(uuid.uuid4())
        handle = TaskHandle(task_id=task_id, provider="kafka", tenant_id=request.tenant_id)
        stored_status = self._kv_store.get(tenant_id=request.tenant_id, key=self._status_key(task_id))
        status = None if stored_status is None else TaskStatus(stored_status.decode("utf-8"))
        settled = status is not None and is_terminal_task_status(status)
        self._claim_run_id(request, task_id, settled=settled)
        if settled:
            return handle

        self._emit_enqueue_event(
            TaskEventName.ENQUEUE_REQUESTED,
            request=request,
            task_id=task_id,
            status=TaskStatus.PENDING.value,
        )

        if status is not TaskStatus.RUNNING:
            if self._kv_store.compare_and_set(
                request.tenant_id,
                self._status_key(task_id),
                stored_status,
                TaskStatus.PENDING.value.encode("utf-8"),
            ):
                # An indexed row may already carry the worker's status; only a missing one is added.
                if status is None or not is_task_indexed(
                    self._kv_store,
                    tenant_id=request.tenant_id,
                    task_id=task_id,
                    provider=self._provider_name,
                ):
                    self.register_task_index(
                        tenant_id=request.tenant_id,
                        task_id=task_id,
                        task_name=request.task_name,
                        status=TaskStatus.PENDING,
                    )
            else:
                current = self._kv_store.get(tenant_id=request.tenant_id, key=self._status_key(task_id))
                if current is not None and is_terminal_task_status(TaskStatus(current.decode("utf-8"))):
                    return handle

        encoded_payload = base64.b64encode(request.payload).decode("ascii")
        message = {
            "task_id": task_id,
            "tenant_id": request.tenant_id,
            "run_id": request.run_id,
            "task_name": request.task_name,
            "provider": self._provider_name,
            "payload": encoded_payload,
            "payload_base64": encoded_payload,
            "idempotency_key": request.idempotency_key,
            "priority": request.priority.value,
            "correlation_id": self._correlation_id_from_payload(request.payload),
        }
        payload_bytes = json.dumps(message, separators=(",", ":"), sort_keys=True).encode("utf-8")

        self._producer.publish(
            topic=self._config.topic,
            payload=payload_bytes,
        )
        self._emit_enqueue_event(
            TaskEventName.ENQUEUED,
            request=request,
            task_id=task_id,
            status=TaskStatus.PENDING.value,
        )

        return handle

    def _claim_run_id(self, request: TaskRequest, task_id: str, *, settled: bool) -> None:
        """Record what ``task_id`` was first used for and refuse any other use."""
        key = self._submission_key(task_id)
        submission = hashlib.sha256(request.task_name.encode("utf-8") + b"\0" + request.payload).hexdigest()
        recorded = self._kv_store.get(tenant_id=request.tenant_id, key=key)
        if recorded is None:
            # A settled task with no record cannot be compared; it stays as it is and gets none.
            if settled or self._kv_store.compare_and_set(request.tenant_id, key, None, submission.encode("ascii")):
                return
            recorded = self._kv_store.get(tenant_id=request.tenant_id, key=key)
        if recorded != submission.encode("ascii"):
            raise ValueError(f"{self._provider_name}_task_queue_run_id_reused")
