# © Artur Czarnecki. All rights reserved.

"""RabbitMQ producer and consumer recover after a lost connection, over fake pika objects."""

from __future__ import annotations

import threading
import time

import pytest

pika = pytest.importorskip("pika")

from intergrax.integrations.providers.message_bus.rabbitmq import opens  # noqa: E402
from intergrax.integrations.providers.message_bus.rabbitmq.bundle import (  # noqa: E402
    create_rabbitmq_integration,
    create_rabbitmq_message_bus,
)
from intergrax.integrations.providers.message_bus.rabbitmq.config import (  # noqa: E402
    RabbitMQIntegrationConfig,
)
from intergrax.queueing.providers.rabbitmq.rabbitmq_message_consumer import (  # noqa: E402
    RabbitMQMessageConsumer,
)
from intergrax.queueing.providers.rabbitmq.rabbitmq_message_producer import (  # noqa: E402
    RabbitMQMessageProducer,
)
from tests.unit.queueing.test_afs_w7_05_kafka_offset_commit import _KVStore  # noqa: E402

pytestmark = pytest.mark.unit

_LOST = pika.exceptions.StreamLostError


class _Broker:
    """Stands for the server; connections opened before a restart are dead afterwards."""

    def __init__(self) -> None:
        self.up = True
        self.connections: list[_Connection] = []
        self.published: list[bytes] = []
        self.publish_calls = 0
        self.declared: list[str] = []
        self.messages: list[bytes] = []
        self.gets = 0
        self.fail_publish: Exception | None = None
        self.busy = 0
        self.overlapped = False

    def connect(self, parameters: object) -> _Connection:
        self.parameters = parameters
        if not self.up:
            raise pika.exceptions.AMQPConnectionError("connection refused")
        connection = _Connection(self)
        self.connections.append(connection)
        return connection

    def restart(self) -> None:
        for connection in self.connections:
            connection.dead = True


class _Connection:
    def __init__(self, broker: _Broker) -> None:
        self.broker = broker
        self.dead = False
        self.is_open = True
        self.channels: list[_Channel] = []

    def channel(self) -> _Channel:
        channel = _Channel(self)
        self.channels.append(channel)
        return channel

    def close(self) -> None:
        if not self.is_open:
            raise pika.exceptions.ConnectionWrongStateError("closed")
        self.is_open = False


class _Channel:
    def __init__(self, connection: _Connection) -> None:
        self.connection = connection
        self.confirms = False
        self.closed = False

    @property
    def is_open(self) -> bool:
        return not self.closed and self.connection.is_open

    def _use(self) -> _Broker:
        if not self.is_open:
            raise pika.exceptions.ChannelWrongStateError("channel is closed")
        if self.connection.dead:
            self.connection.is_open = False
            raise _LOST("stream lost")
        return self.connection.broker

    def confirm_delivery(self) -> None:
        self._use()
        self.confirms = True

    def queue_declare(self, *, queue: str, durable: bool) -> None:
        self._use().declared.append(queue)

    def basic_publish(self, *, exchange: str, routing_key: str, body: bytes, properties: object) -> None:
        broker = self._use()
        assert self.confirms
        broker.publish_calls += 1
        broker.busy += 1
        broker.overlapped = broker.overlapped or broker.busy > 1
        time.sleep(0.001)
        broker.busy -= 1
        if broker.fail_publish is not None:
            error, broker.fail_publish = broker.fail_publish, None
            raise error
        broker.published.append(body)

    def basic_get(self, *, queue: str, auto_ack: bool) -> tuple[object, object, bytes | None]:
        broker = self._use()
        assert auto_ack
        broker.gets += 1
        if not broker.messages:
            return None, None, None
        return object(), None, broker.messages.pop(0)

    def close(self) -> None:
        self._use()
        self.closed = True


@pytest.fixture
def broker(monkeypatch: pytest.MonkeyPatch) -> _Broker:
    fake = _Broker()
    monkeypatch.setattr(pika, "BlockingConnection", fake.connect)
    return fake


def _producer() -> RabbitMQMessageProducer:
    return RabbitMQMessageProducer(host="localhost")


def test_producer_publishes_again_after_broker_restart(broker: _Broker) -> None:
    producer = _producer()
    producer.publish("q", b"1")
    broker.restart()
    broker.up = False

    with pytest.raises(RuntimeError, match="could not be opened"):
        producer.publish("q", b"2")
    with pytest.raises(RuntimeError, match="could not be opened"):
        producer.publish("q", b"3")

    broker.up = True
    producer.publish("q", b"4")
    assert broker.published == [b"1", b"4"]


def test_connection_lost_while_idle_is_replaced_within_the_same_publish(broker: _Broker) -> None:
    producer = _producer()
    broker.restart()

    producer.publish("q", b"1")

    assert broker.published == [b"1"]
    assert broker.publish_calls == 1
    assert len(broker.connections) == 2


def test_connection_already_reported_closed_is_replaced(broker: _Broker) -> None:
    producer = _producer()
    broker.connections[0].is_open = False

    producer.publish("q", b"1")

    assert broker.published == [b"1"]
    assert broker.connections[1].channels[0].confirms


def test_unconfirmed_publish_is_not_sent_again_and_the_next_one_reconnects(broker: _Broker) -> None:
    producer = _producer()
    broker.fail_publish = _LOST("lost before the confirmation")

    with pytest.raises(RuntimeError, match="failed to confirm"):
        producer.publish("q", b"1")

    assert broker.publish_calls == 1
    assert broker.published == []
    assert not broker.connections[0].is_open
    producer.publish("q", b"2")
    assert broker.published == [b"2"]
    assert len(broker.connections) == 2


def test_failure_on_a_new_connection_is_not_repeated(broker: _Broker, monkeypatch: pytest.MonkeyPatch) -> None:
    producer = _producer()
    broker.connections[0].is_open = False

    def _declare(self: _Channel, *, queue: str, durable: bool) -> None:
        raise _LOST("stream lost")

    monkeypatch.setattr(_Channel, "queue_declare", _declare)

    with pytest.raises(_LOST):
        producer.publish("q", b"1")

    assert len(broker.connections) == 2
    assert broker.publish_calls == 0


def test_blocked_broker_wait_is_bounded(broker: _Broker) -> None:
    _producer()

    assert broker.parameters.blocked_connection_timeout == 30.0
    assert broker.parameters.connection_attempts == 1


def test_concurrent_publishes_use_the_connection_one_at_a_time(broker: _Broker) -> None:
    producer = _producer()
    threads = [threading.Thread(target=producer.publish, args=("q", b"x")) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(broker.published) == 16
    assert not broker.overlapped


def test_closed_producer_does_not_reopen(broker: _Broker) -> None:
    producer = _producer()

    producer.close()
    producer.close()

    with pytest.raises(RuntimeError, match="producer is closed"):
        producer.publish("q", b"1")
    assert not broker.connections[0].is_open
    assert len(broker.connections) == 1


def test_queue_closes_the_producer_its_opener_built(broker: _Broker) -> None:
    bus = create_rabbitmq_message_bus(kv_store=_KVStore())

    bus.close()
    bus.close()

    assert not broker.connections[0].is_open


def test_bundle_queue_closes_the_producer_it_built(broker: _Broker) -> None:
    bundle = create_rabbitmq_integration(kv_store=_KVStore())

    bundle.message_bus.close()

    with pytest.raises(RuntimeError, match="producer is closed"):
        bundle.producer.publish("q", b"1")


def test_queue_leaves_an_injected_producer_open(broker: _Broker) -> None:
    producer = _producer()
    queue = opens.open_rabbitmq_task_queue(RabbitMQIntegrationConfig(), kv_store=_KVStore(), producer=producer)

    queue.close()

    producer.publish("q", b"1")
    assert broker.published == [b"1"]


def test_consumer_recovers_on_the_poll_after_a_failed_one(broker: _Broker) -> None:
    consumer = RabbitMQMessageConsumer(host="localhost", queue="q")
    broker.restart()
    broker.messages = [b"1"]

    with pytest.raises(_LOST):
        consumer.poll(timeout_seconds=0)
    assert broker.messages == [b"1"]

    assert consumer.poll(timeout_seconds=0) == b"1"
    assert broker.declared == ["q", "q"]


def test_consumer_reconnect_failure_stays_retryable(broker: _Broker) -> None:
    consumer = RabbitMQMessageConsumer(host="localhost", queue="q")
    broker.connections[0].is_open = False
    broker.up = False

    with pytest.raises(RuntimeError, match="could not be opened"):
        consumer.poll(timeout_seconds=0)

    broker.up = True
    assert consumer.poll(timeout_seconds=0) is None


def test_closed_consumer_does_not_reopen(broker: _Broker) -> None:
    consumer = RabbitMQMessageConsumer(host="localhost", queue="q")

    consumer.close()
    consumer.close()

    with pytest.raises(RuntimeError, match="consumer is closed"):
        consumer.poll(timeout_seconds=0)
    assert len(broker.connections) == 1


class _Time:
    """A clock that moves only when the consumer waits; ``on_wait`` runs in each wait."""

    def __init__(self) -> None:
        self.now = 100.0
        self.waits: list[float] = []
        self.on_wait = lambda: None

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds
        assert len(self.waits) < 100, "the poll does not end"
        self.on_wait()


def _timed_consumer(times: _Time) -> RabbitMQMessageConsumer:
    return RabbitMQMessageConsumer(host="localhost", queue="q", clock=times.clock, sleep=times.sleep)


def test_empty_poll_waits_the_timeout_and_keeps_reading(broker: _Broker) -> None:
    times = _Time()

    assert _timed_consumer(times).poll(timeout_seconds=1.0) is None

    assert sum(times.waits) == pytest.approx(1.0)
    assert max(times.waits) <= 0.1
    # Each read does the connection's input and output, so heartbeats go on.
    assert broker.gets == len(times.waits) + 1


def test_zero_timeout_reads_once_without_waiting(broker: _Broker) -> None:
    times = _Time()

    assert _timed_consumer(times).poll(timeout_seconds=0) is None

    assert (broker.gets, times.waits) == (1, [])


def test_poll_returns_as_soon_as_a_message_arrives(broker: _Broker) -> None:
    times = _Time()
    consumer = _timed_consumer(times)

    def arrive() -> None:
        # The lock is free while the consumer waits.
        assert consumer._lock.acquire(blocking=False)
        consumer._lock.release()
        if len(times.waits) == 3:
            broker.messages.append(b"1")

    times.on_wait = arrive

    assert consumer.poll(timeout_seconds=60.0) == b"1"
    assert len(times.waits) == 3


def test_close_ends_a_waiting_poll(broker: _Broker) -> None:
    times = _Time()
    consumer = _timed_consumer(times)
    times.on_wait = consumer.close

    assert consumer.poll(timeout_seconds=60.0) is None

    assert len(times.waits) == 1
    with pytest.raises(RuntimeError, match="consumer is closed"):
        consumer.poll(timeout_seconds=0)


def test_close_wakes_the_default_wait(broker: _Broker, monkeypatch: pytest.MonkeyPatch) -> None:
    # A long interval: only close() can end the wait before the join gives up.
    monkeypatch.setattr(
        "intergrax.queueing.providers.rabbitmq.rabbitmq_message_consumer._IDLE_READ_INTERVAL_SECONDS", 60.0
    )
    consumer = RabbitMQMessageConsumer(host="localhost", queue="q")
    answers: list[bytes | None] = []
    thread = threading.Thread(target=lambda: answers.append(consumer.poll(timeout_seconds=60.0)), daemon=True)
    thread.start()
    while broker.gets == 0 and thread.is_alive():
        thread.join(0.001)

    consumer.close()
    thread.join(10)

    assert answers == [None]
