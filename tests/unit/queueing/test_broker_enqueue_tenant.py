# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-FIXW A-1: a broker queue refuses a tenant id that its worker could not serve."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.integrations.providers.message_bus.kafka.bundle import resolve_kafka_config
from intergrax.queueing.contracts.task_queue import TaskRequest
from intergrax.queueing.providers.broker_task_queue_base import BrokerBackedTaskQueueBase
from intergrax.queueing.providers.kafka.kafka_task_queue import KafkaTaskQueue
from intergrax.queueing.providers.rabbitmq.rabbitmq_task_queue import RabbitMQTaskQueue

pytestmark = pytest.mark.unit


def _kafka(producer: MagicMock, kv_store: MagicMock, emitter: MagicMock) -> BrokerBackedTaskQueueBase:
    return KafkaTaskQueue(
        producer=producer,
        config=resolve_kafka_config(),
        kv_store=kv_store,
        lifecycle_emitter=emitter,
    )


def _rabbitmq(producer: MagicMock, kv_store: MagicMock, emitter: MagicMock) -> BrokerBackedTaskQueueBase:
    return RabbitMQTaskQueue(producer=producer, queue="tasks", kv_store=kv_store)


@pytest.mark.parametrize(
    ("build", "prefix"),
    [(_kafka, "kafka_task_queue"), (_rabbitmq, "rabbitmq_task_queue")],
    ids=["kafka", "rabbitmq"],
)
@pytest.mark.parametrize(
    ("tenant_id", "reason"),
    [("", "tenant_required"), ("  ", "tenant_padded"), ("acme ", "tenant_padded"), (" acme", "tenant_padded")],
)
def test_enqueue_refuses_the_tenant_before_any_effect(build, prefix: str, tenant_id: str, reason: str) -> None:
    producer, kv_store, emitter = MagicMock(), MagicMock(), MagicMock()
    queue = build(producer, kv_store, emitter)

    with pytest.raises(ValueError, match=f"{prefix}_{reason}"):
        queue.enqueue(TaskRequest(tenant_id=tenant_id, run_id="r1", task_name="ok", payload=b"x"))

    assert kv_store.method_calls == []
    assert producer.method_calls == []
    assert emitter.method_calls == []
