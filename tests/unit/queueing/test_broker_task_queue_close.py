# © Artur Czarnecki. All rights reserved.

"""A broker-backed queue closes: buffered records are handed over once, with a bounded wait (FIXP)."""

from __future__ import annotations

import logging

import pytest
from intergrax.integrations.providers.message_bus.kafka.bundle import resolve_kafka_config
from intergrax.integrations.providers.message_bus.kafka.integration import KafkaMessageBusIntegration
from intergrax.queueing.contracts.message_producer import MessageProducer
from intergrax.queueing.contracts.task_queue import TaskRequest
from intergrax.queueing.providers.kafka.kafka_task_queue import KafkaTaskQueue
from intergrax.queueing.providers.rabbitmq.rabbitmq_task_queue import RabbitMQTaskQueue
from tests.unit.queueing.test_afs_w7_05_kafka_offset_commit import _TENANT, _KVStore
from tests.unit.queueing.test_afs_w7_05_kafka_producer_delivery import (  # noqa: F401
    producer,
    producer_module,
)

pytestmark = pytest.mark.unit


class _Producer:
    def publish(self, topic: str, payload: bytes) -> None:
        return None


def _kafka_queue(message_producer: MessageProducer) -> KafkaTaskQueue:
    return KafkaTaskQueue(producer=message_producer, config=resolve_kafka_config(), kv_store=_KVStore())


def test_kafka_bus_closes_more_than_once() -> None:
    bus = KafkaMessageBusIntegration.from_client(_kafka_queue(_Producer()), enabled=True)

    bus.close()
    bus.close()


def test_rabbitmq_queue_closes() -> None:
    queue = RabbitMQTaskQueue(producer=_Producer(), queue="tasks", kv_store=_KVStore())

    queue.close()
    queue.close()


def test_close_hands_over_the_record_the_publish_left_buffered(
    producer: MessageProducer,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = producer._producer
    client.answer = lambda topic, value: "silent"
    queue = _kafka_queue(producer)
    with pytest.raises(RuntimeError, match="no delivery report"):
        queue.enqueue(TaskRequest(tenant_id=_TENANT, task_name="ok", payload=b"input", run_id="run-1"))
    client.answer = lambda topic, value: None
    client.queued, client.held = client.held, []

    with caplog.at_level(logging.WARNING):
        queue.close()

    assert client.accepted == [resolve_kafka_config().topic]
    assert caplog.text == ""


def test_close_waits_a_bounded_time_and_reports_what_stays_buffered(
    producer: MessageProducer,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = producer._producer
    waits: list[float] = []

    def _flush(timeout: float) -> int:
        waits.append(timeout)
        return 2

    client.flush = _flush

    with caplog.at_level(logging.WARNING):
        _kafka_queue(producer).close()

    assert waits == [10.0]
    assert "2 message(s)" in caplog.text
