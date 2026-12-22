# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import logging
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.queueing.providers.kafka.kafka_worker import KafkaWorker
from tests.unit.queueing._confluent_client import client, consumer_adapter

KafkaError = client.KafkaError
KafkaException = client.KafkaException
consumer_module: Any = None  # set by the fake_vendor fixture

pytestmark = pytest.mark.unit


class _Message:
    def __init__(self, value: bytes | None = None, error: KafkaError | None = None) -> None:
        self._value = value
        self._error = error

    def value(self) -> bytes | None:
        return self._value

    def error(self) -> KafkaError | None:
        return self._error


class _FakeConsumer:
    def __init__(self, config: dict[str, str]) -> None:
        self.script: list[Any] = []
        self.committed: list[_Message] = []
        self.topics: dict[str, SimpleNamespace] = {}

    def subscribe(self, topics: list[str]) -> None:
        return None

    def poll(self, timeout: float) -> _Message | None:
        if not self.script:
            return None
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def list_topics(self, timeout: float) -> SimpleNamespace:
        return SimpleNamespace(topics=self.topics)

    def commit(self, *, message: _Message, asynchronous: bool) -> None:
        self.committed.append(message)


@pytest.fixture
def fake_vendor(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with consumer_adapter() as module:
        monkeypatch.setattr(module, "Consumer", _FakeConsumer)
        monkeypatch.setitem(globals(), "consumer_module", module)
        yield


def _error(code: int, *, fatal: bool = False) -> _Message:
    return _Message(error=KafkaError(code, "scripted", fatal=fatal))


def _build(**kwargs: Any) -> Any:
    return consumer_module.ConfluentKafkaMessageConsumer(
        bootstrap_servers="unused:9092", group_id="g", topic="t", **kwargs
    )


def test_unknown_topic_on_first_poll_is_no_message_yet(fake_vendor: None) -> None:
    consumer = _build()
    consumer._consumer.script = [
        _error(KafkaError.UNKNOWN_TOPIC_OR_PART),
        _Message(value=b"payload"),
    ]

    assert consumer.poll(timeout_seconds=0.0) is None
    assert consumer.poll(timeout_seconds=0.0) == b"payload"


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _timed(clock: _Clock) -> Any:
    return _build(transient_grace_seconds=30.0, clock=clock, sleep=clock.sleep)


def test_transient_error_spends_the_poll_budget_once(fake_vendor: None) -> None:
    clock = _Clock()
    consumer = _timed(clock)
    consumer._consumer.script = [_error(KafkaError.UNKNOWN_TOPIC_OR_PART)]

    assert consumer.poll(timeout_seconds=1.0) is None
    assert clock.sleeps == [1.0]


def test_missing_topic_raises_after_grace_although_reported_once(
    fake_vendor: None, caplog: pytest.LogCaptureFixture
) -> None:
    clock = _Clock()
    consumer = _timed(clock)
    consumer._consumer.script = [_error(KafkaError.UNKNOWN_TOPIC_OR_PART)]

    with caplog.at_level(logging.WARNING, logger=consumer_module.__name__):
        assert consumer.poll(timeout_seconds=1.0) is None
    assert [r.getMessage() for r in caplog.records] == [
        "Kafka consumer poll hit transient error UNKNOWN_TOPIC_OR_PART; retrying for up to 30 s"
    ]

    clock.now += 28.0
    assert consumer.poll(timeout_seconds=1.0) is None
    clock.now += 1.0
    with pytest.raises(KafkaException) as raised:
        consumer.poll(timeout_seconds=1.0)
    assert raised.value.args[0].code() == KafkaError.UNKNOWN_TOPIC_OR_PART


def test_topic_present_after_grace_keeps_the_idle_consumer_alive(fake_vendor: None) -> None:
    clock = _Clock()
    consumer = _timed(clock)
    consumer._consumer.script = [_error(KafkaError.UNKNOWN_TOPIC_OR_PART)]
    consumer._consumer.topics = {"t": SimpleNamespace(error=None)}

    assert consumer.poll(timeout_seconds=1.0) is None
    clock.now += 60.0
    assert consumer.poll(timeout_seconds=1.0) is None
    consumer._consumer.topics = {}
    assert consumer.poll(timeout_seconds=1.0) is None


@pytest.mark.parametrize(
    "error",
    [
        _error(KafkaError.TOPIC_AUTHORIZATION_FAILED),
        _error(KafkaError.GROUP_AUTHORIZATION_FAILED),
        _error(KafkaError.SASL_AUTHENTICATION_FAILED),
        _error(KafkaError._AUTHENTICATION),
        _error(KafkaError._FATAL, fatal=True),
        _error(KafkaError.UNKNOWN_TOPIC_OR_PART, fatal=True),
    ],
    ids=lambda message: f"{message.error().name()}-{message.error().fatal()}",
)
def test_fatal_and_authorization_errors_raise(fake_vendor: None, error: _Message) -> None:
    consumer = _build()
    consumer._consumer.script = [error]

    with pytest.raises(KafkaException):
        consumer.poll(timeout_seconds=0.0)


def test_transient_error_does_not_disturb_commit_of_polled_message(fake_vendor: None) -> None:
    consumer = _build()
    first = _Message(value=b"one")
    second = _Message(value=b"two")
    consumer._consumer.script = [first, _error(KafkaError._TRANSPORT), second]

    assert consumer.poll(timeout_seconds=0.0) == b"one"
    assert consumer.poll(timeout_seconds=0.0) is None
    consumer.commit()
    assert consumer.poll(timeout_seconds=0.0) == b"two"
    consumer.commit()

    assert consumer._consumer.committed == [first, second]


_ENVELOPE = b'{"task_id":"t1","tenant_id":"a","run_id":"r1","task_name":"ok"}'


class _StopLoop(BaseException):
    pass


def test_worker_loop_survives_transient_error(fake_vendor: None, monkeypatch: pytest.MonkeyPatch) -> None:
    consumer = _build()
    consumer._consumer.script = [
        _error(KafkaError.UNKNOWN_TOPIC_OR_PART),
        _Message(value=_ENVELOPE),
        _StopLoop(),
    ]
    processed: list[bytes] = []
    worker = KafkaWorker(
        consumer=consumer,
        registry=MagicMock(),
        kv_store=MagicMock(get=MagicMock(return_value=None)),
        config=MagicMock(),
        identity_persistence=MagicMock(load=MagicMock(return_value=None)),
        causal_evidence_persistence=MagicMock(),
        attempt_lifecycle=MagicMock(),
        execution_terminal=MagicMock(),
        poll_timeout_seconds=0.0,
    )
    monkeypatch.setattr(worker, "process_message", lambda *, raw_payload: processed.append(raw_payload))

    with pytest.raises(_StopLoop):
        worker.start()

    assert processed == [_ENVELOPE]
    assert len(consumer._consumer.committed) == 1
