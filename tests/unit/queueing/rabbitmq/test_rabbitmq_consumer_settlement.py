# © Artur Czarnecki. All rights reserved.

"""The RabbitMQ consumer holds one unacknowledged message until the caller settles it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pika = pytest.importorskip("pika")

from intergrax.queueing.providers.rabbitmq.rabbitmq_message_consumer import RabbitMQMessageConsumer  # noqa: E402

pytestmark = pytest.mark.unit


class _Broker:
    def __init__(self, *messages: bytes) -> None:
        self.ready: list[tuple[bytes, bool]] = [(body, False) for body in messages]
        self.connections: list[_Connection] = []
        self.sent: list[tuple[str, int, int]] = []
        self.auto_acks: list[bool] = []

    def connect(self, parameters: object) -> _Connection:
        connection = _Connection(self, len(self.connections))
        self.connections.append(connection)
        return connection


class _Connection:
    def __init__(self, broker: _Broker, number: int) -> None:
        self.broker = broker
        self.number = number
        self.is_open = True
        self.fail = False
        self.unacked: dict[int, bytes] = {}
        self._tag = 0

    def channel(self) -> _Channel:
        return _Channel(self)

    def close(self) -> None:
        """Closing or losing a connection returns its unacknowledged messages to the queue."""
        self.is_open = False
        returned = [(body, True) for body in self.unacked.values()]
        self.unacked.clear()
        self.broker.ready[:0] = returned


class _Channel:
    def __init__(self, connection: _Connection) -> None:
        self.connection = connection

    @property
    def is_open(self) -> bool:
        return self.connection.is_open

    def _use(self) -> None:
        if not self.is_open:
            raise pika.exceptions.ChannelWrongStateError("closed")
        if self.connection.fail:
            self.connection.close()
            raise pika.exceptions.StreamLostError("lost")

    def queue_declare(self, *, queue: str, durable: bool) -> None:
        self._use()

    def basic_get(self, *, queue: str, auto_ack: bool) -> tuple[object, object, bytes | None]:
        self._use()
        broker = self.connection.broker
        broker.auto_acks.append(auto_ack)
        if not broker.ready:
            return None, None, None
        body, redelivered = broker.ready.pop(0)
        self.connection._tag += 1
        if not auto_ack:
            self.connection.unacked[self.connection._tag] = body
        return SimpleNamespace(delivery_tag=self.connection._tag, redelivered=redelivered), None, body

    def basic_ack(self, *, delivery_tag: int) -> None:
        self._use()
        del self.connection.unacked[delivery_tag]
        self.connection.broker.sent.append(("ack", self.connection.number, delivery_tag))

    def basic_nack(self, *, delivery_tag: int, requeue: bool) -> None:
        self._use()
        assert requeue
        body = self.connection.unacked.pop(delivery_tag)
        self.connection.broker.ready.insert(0, (body, True))
        self.connection.broker.sent.append(("nack", self.connection.number, delivery_tag))


@pytest.fixture
def broker(monkeypatch: pytest.MonkeyPatch) -> _Broker:
    fake = _Broker(b"one", b"two")
    monkeypatch.setattr(pika, "BlockingConnection", fake.connect)
    return fake


def _consumer() -> RabbitMQMessageConsumer:
    return RabbitMQMessageConsumer(host="localhost", queue="q")


def test_receive_reads_without_acknowledgement_and_acknowledge_settles(broker: _Broker) -> None:
    consumer = _consumer()

    received = consumer.receive(timeout_seconds=0)

    assert received is not None
    assert (received.payload, received.redelivered) == (b"one", False)
    assert broker.auto_acks == [False]
    assert broker.sent == []
    consumer.acknowledge()
    assert broker.sent == [("ack", 0, 1)]


def test_only_one_message_is_unsettled_at_a_time(broker: _Broker) -> None:
    consumer = _consumer()
    consumer.receive(timeout_seconds=0)

    with pytest.raises(RuntimeError, match="unsettled"):
        consumer.receive(timeout_seconds=0)

    assert broker.ready == [(b"two", False)]


def test_release_returns_the_message_as_redelivered(broker: _Broker) -> None:
    consumer = _consumer()
    consumer.receive(timeout_seconds=0)

    consumer.release()

    again = consumer.receive(timeout_seconds=0)
    assert again is not None
    assert (again.payload, again.redelivered) == (b"one", True)


def test_no_acknowledgement_is_sent_after_the_connection_was_dropped(broker: _Broker) -> None:
    consumer = _consumer()
    consumer.receive(timeout_seconds=0)
    broker.connections[0].close()

    consumer.acknowledge()

    assert broker.sent == []
    again = consumer.receive(timeout_seconds=0)
    assert again is not None
    assert (again.payload, again.redelivered) == (b"one", True)
    assert len(broker.connections) == 2


@pytest.mark.parametrize("settle", ["acknowledge", "release"])
def test_a_connection_lost_while_settling_is_not_an_error_of_the_caller(broker: _Broker, settle: str) -> None:
    consumer = _consumer()
    consumer.receive(timeout_seconds=0)
    broker.connections[0].fail = True

    getattr(consumer, settle)()

    again = consumer.receive(timeout_seconds=0)
    assert again is not None
    assert (again.payload, again.redelivered) == (b"one", True)


def test_close_leaves_the_unsettled_message_to_redelivery(broker: _Broker) -> None:
    consumer = _consumer()
    consumer.receive(timeout_seconds=0)

    consumer.close()
    consumer.acknowledge()

    assert broker.sent == []
    assert broker.ready == [(b"one", True), (b"two", False)]


def test_poll_keeps_acknowledging_on_receipt(broker: _Broker) -> None:
    consumer = _consumer()

    assert consumer.poll(timeout_seconds=0) == b"one"
    assert broker.auto_acks == [True]
