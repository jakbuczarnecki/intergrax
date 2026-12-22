# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""AFS-W7-05: a record the Kafka broker rejects does not pass as published."""

from __future__ import annotations

import importlib
import json
import logging
import sys
from collections.abc import Iterator
from types import ModuleType

import pytest
from intergrax.background_tasks.events import TaskEventName
from intergrax.integrations.providers.message_bus.kafka.bundle import resolve_kafka_config
from intergrax.integrations.providers.message_bus.kafka.lifecycle import KafkaTaskLifecycleEmitter
from intergrax.queueing.contracts.message_producer import MessageProducer, MessageRejectedError
from intergrax.queueing.contracts.task_queue import TaskRequest
from intergrax.queueing.providers.kafka.kafka_task_queue import KafkaTaskQueue
from tests.unit.queueing.test_afs_w7_05_kafka_offset_commit import _TENANT, _Harness, _KVStore, _message

pytestmark = pytest.mark.unit

_PRODUCER_MODULE = "intergrax.queueing.providers.kafka.confluent_kafka_message_producer"


class _Error:
    def __init__(self, name: str) -> None:
        self._name = name

    def name(self) -> str:
        return self._name

    def code(self) -> int:
        return 10


class _KafkaException(Exception):
    pass


class _FakeProducer:
    """librdkafka's shape: a report arrives from poll/flush, and a failed record leaves the queue."""

    def __init__(self, config: dict[str, str]) -> None:
        self.answer = lambda topic, value: None  # error name, None for success, or "silent"
        self.queued: list[tuple] = []
        self.held: list[tuple] = []
        self.accepted: list[str] = []

    def produce(self, *, topic: str, value: bytes, on_delivery) -> None:
        self.queued.append((topic, value, on_delivery))

    def poll(self, timeout: float) -> int:
        return 0

    def flush(self, timeout: float) -> int:
        queued, self.queued = self.queued, []
        for topic, value, on_delivery in queued:
            name = self.answer(topic, value)
            if name == "silent":
                self.held.append((topic, value, on_delivery))
                continue
            if name is None:
                self.accepted.append(topic)
            on_delivery(None if name is None else _Error(name), object())
        return len(self.held)


@pytest.fixture
def producer_module() -> Iterator[ModuleType]:
    """The adapter over a fake client, installed or not; neither outlives the test."""
    client = ModuleType("confluent_kafka")
    client.Producer = _FakeProducer
    client.KafkaException = _KafkaException
    client.KafkaError = _Error
    client.Message = object
    package_name, _, attribute = _PRODUCER_MODULE.rpartition(".")
    package = importlib.import_module(package_name)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "confluent_kafka", client)
        patch.delitem(sys.modules, _PRODUCER_MODULE, raising=False)
        patch.delattr(package, attribute, raising=False)
        try:
            yield importlib.import_module(_PRODUCER_MODULE)
        finally:
            sys.modules.pop(_PRODUCER_MODULE, None)
            if hasattr(package, attribute):
                delattr(package, attribute)


@pytest.fixture
def producer(producer_module):
    return producer_module.ConfluentKafkaMessageProducer(bootstrap_servers="unused:9092")


def test_confirmed_record_is_published(producer) -> None:
    producer.publish(topic="tasks", payload=b"secret")
    assert producer._producer.accepted == ["tasks"]


@pytest.mark.parametrize(
    ("name", "error_type"),
    [("MSG_SIZE_TOO_LARGE", MessageRejectedError), ("_MSG_TIMED_OUT", RuntimeError)],
)
def test_reported_error_raises_without_the_payload(producer, name: str, error_type: type) -> None:
    producer._producer.answer = lambda topic, value: name

    with pytest.raises(error_type) as raised:
        producer.publish(topic="tasks", payload=b"secret")

    assert type(raised.value) is error_type
    assert name in str(raised.value) and "tasks" in str(raised.value)
    assert "secret" not in str(raised.value)


def test_record_refused_by_the_client_itself_raises_the_same_way(producer) -> None:
    def refuse(**kwargs: object) -> None:
        raise _KafkaException(_Error("MSG_SIZE_TOO_LARGE"))

    producer._producer.produce = refuse

    with pytest.raises(MessageRejectedError):
        producer.publish(topic="tasks", payload=b"secret")


def test_missing_report_raises(producer) -> None:
    producer._producer.answer = lambda topic, value: "silent"

    with pytest.raises(RuntimeError, match="no delivery report"):
        producer.publish(topic="tasks", payload=b"secret")


def test_late_report_of_an_earlier_call_does_not_answer_the_current_one(producer) -> None:
    client = producer._producer
    client.answer = lambda topic, value: "silent"
    with pytest.raises(RuntimeError):
        producer.publish(topic="tasks", payload=b"first")
    _, _, late = client.held.pop()

    def late_success_only(topic: str, value: bytes) -> str:
        late(None, object())
        return "silent"

    client.answer = late_success_only
    with pytest.raises(RuntimeError, match="no delivery report"):
        producer.publish(topic="tasks", payload=b"second")

    client.answer = lambda topic, value: None
    producer.publish(topic="tasks", payload=b"third")  # the older record is still queued


def _event_harness(producer, *rejected: str) -> _Harness:
    def answer(topic: str, value: bytes) -> str | None:
        return "MSG_SIZE_TOO_LARGE" if json.loads(value)["event"] in rejected else None

    producer._producer.answer = answer
    config = resolve_kafka_config()
    harness = _Harness(_message("t1"), _message("t2", "boom"))
    harness.emitter = KafkaTaskLifecycleEmitter(
        producer=producer,
        events_topic=config.events_topic,
        status_topic=config.status_topic,
        results_topic=config.results_topic,
    )
    return harness


@pytest.mark.parametrize(
    "rejected",
    [
        TaskEventName.DISPATCHED,
        TaskEventName.STARTED,
        TaskEventName.SUCCEEDED,
        TaskEventName.RESULT_STORED,
        TaskEventName.FAILED,
        TaskEventName.ACKNOWLEDGED,
    ],
)
def test_rejected_event_is_logged_and_never_stops_or_reruns_the_task(
    producer, rejected: TaskEventName, caplog: pytest.LogCaptureFixture
) -> None:
    harness = _event_harness(producer, rejected.value)

    with caplog.at_level(logging.ERROR):
        harness.run()

    assert harness.calls == ["ok", "boom"]
    assert harness.consumer.committed == 2
    assert (harness.kv.status("t1"), harness.kv.status("t2")) == ("SUCCEEDED", "FAILED")
    assert "task_id=t" in caplog.text
    assert f"topic={resolve_kafka_config().events_topic}" in caplog.text


@pytest.mark.parametrize("failing", [TaskEventName.DISPATCHED, TaskEventName.SUCCEEDED])
def test_unreported_event_stops_uncommitted_and_the_effect_runs_once(producer, failing: TaskEventName) -> None:
    harness = _event_harness(producer)
    producer._producer.answer = lambda topic, value: "silent" if json.loads(value)["event"] == failing.value else None

    with pytest.raises(RuntimeError, match="no delivery report"):
        harness.run()
    assert harness.consumer.committed == 0

    producer._producer.answer = lambda topic, value: None
    harness.restart_and_run()
    assert harness.calls == ["ok", "boom"]
    assert harness.consumer.committed == 2


def test_rejected_task_record_reaches_the_enqueuing_caller(producer: MessageProducer) -> None:
    producer._producer.answer = lambda topic, value: "MSG_SIZE_TOO_LARGE"
    kv = _KVStore()
    queue = KafkaTaskQueue(producer=producer, config=resolve_kafka_config(), kv_store=kv)

    with pytest.raises(MessageRejectedError):
        queue.enqueue(TaskRequest(tenant_id=_TENANT, task_name="ok", payload=b"input", run_id="run-1"))

    # Same leftover as a flush timeout: the status row written before the publish.
    assert kv.data[(_TENANT, "task:run-1:status")] == b"PENDING"
