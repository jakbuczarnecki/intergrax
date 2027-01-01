# © Artur Czarnecki. All rights reserved.

"""The RabbitMQ worker polls again after a transport error and refuses an uncovered tenant."""

from __future__ import annotations

import json
import logging
import socket
from collections.abc import Callable

import pytest
from intergrax.integrations.providers.message_bus.rabbitmq import opens
from intergrax.integrations.providers.message_bus.rabbitmq.config import RabbitMQIntegrationConfig
from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.providers.rabbitmq.rabbitmq_worker import (
    RabbitMQWorker,
    _is_transient_poll_error,
)
from tests.unit.queueing.test_afs_w7_05_kafka_offset_commit import (
    _TENANT,
    _Harness,
    _KVStore,
    _message,
)

pytestmark = pytest.mark.unit

_HOST = "host-tenant"


class _Drained(BaseException):
    pass


class _Script(MessageConsumer):
    """Each poll returns or raises the next step."""

    def __init__(self, *steps: object) -> None:
        self.steps = list(steps)
        self.polls = 0

    def poll(self, *, timeout_seconds: float) -> bytes | None:
        self.polls += 1
        if not self.steps:
            raise _Drained
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    def close(self) -> None:
        return None


def _worker(harness: _Harness, consumer: MessageConsumer, sleep: Callable[[float], None], **extra: object):
    return RabbitMQWorker(
        consumer=consumer,
        registry=harness.registry,
        kv_store=harness.kv,
        identity_persistence=harness.admission.identity_persistence,
        causal_evidence_persistence=harness.evidence,
        attempt_lifecycle=harness.admission.attempt_lifecycle,
        execution_terminal=harness.admission.execution_terminal,
        sleep=sleep,
        **extra,
    )


def _wrapped(cause: Exception) -> RuntimeError:
    """What the consumer raises when a new connection cannot be opened."""
    error = RuntimeError("RabbitMQ connection could not be opened")
    error.__cause__ = cause
    return error


def test_transient_poll_errors_are_polled_again_with_a_bounded_growing_pause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    harness = _Harness()
    failures = [ConnectionError("lost"), TimeoutError("slow"), _wrapped(ConnectionRefusedError("down"))]
    consumer = _Script(*failures, *[ConnectionError("lost")] * 4, _message(), ConnectionError("lost"))
    pauses: list[float] = []

    with caplog.at_level(logging.WARNING), pytest.raises(_Drained):
        _worker(harness, consumer, pauses.append).start()

    assert pauses == [1, 2, 4, 8, 16, 30, 30, 1]
    assert harness.calls == ["ok"]
    assert "polls again" in caplog.text


@pytest.mark.parametrize(
    "error",
    [ValueError("bad"), TypeError("bug"), RuntimeError("RabbitMQ consumer is closed"), _wrapped(ValueError("x"))],
)
def test_other_poll_errors_still_end_the_loop(error: Exception) -> None:
    pauses: list[float] = []
    consumer = _Script(error)

    with pytest.raises(type(error)) as raised:
        _worker(_Harness(), consumer, pauses.append).start()

    assert raised.value is error
    assert pauses == []
    assert consumer.polls == 1


def test_an_error_of_process_message_is_not_swallowed() -> None:
    pauses: list[float] = []
    consumer = _Script(b"not json", _message())

    with pytest.raises(ValueError):
        _worker(_Harness(), consumer, pauses.append).start()

    assert pauses == []
    assert consumer.polls == 1


@pytest.mark.parametrize(
    ("name", "arguments", "transient"),
    [
        ("AMQPConnectionError", (), True),
        ("StreamLostError", ("gone",), True),
        ("AMQPHeartbeatTimeout", (), True),
        ("ChannelWrongStateError", ("closed",), True),
        ("ConnectionClosedByBroker", (320, "forced"), True),
        ("ChannelClosedByBroker", (404, "no queue"), True),
        ("ChannelClosedByBroker", (403, "refused"), False),
        ("ChannelClosedByBroker", (406, "precondition"), False),
        ("ConnectionClosedByBroker", (530, "not allowed"), False),
        ("AuthenticationError", ("PLAIN",), False),
        ("ProbableAuthenticationError", (), False),
        ("ProbableAccessDeniedError", (), False),
        ("IncompatibleProtocolError", (), False),
        ("UnroutableError", ([],), False),
    ],
)
def test_pika_errors_are_split_into_transient_and_permanent(
    name: str, arguments: tuple[object, ...], transient: bool
) -> None:
    pika = pytest.importorskip("pika")
    error = getattr(pika.exceptions, name)(*arguments)
    pauses: list[float] = []

    with pytest.raises(_Drained if transient else type(error)):
        _worker(_Harness(), _Script(error), pauses.append).start()

    assert pauses == ([1] if transient else [])


class _TtlKV(_KVStore):
    def __init__(self) -> None:
        super().__init__()
        self.ttls: dict[str, int | None] = {}

    def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        self.ttls[key] = ttl_seconds
        super().set(tenant_id, key, value, ttl_seconds=ttl_seconds)


def _opened(harness: _Harness, consumer: MessageConsumer, kv: _KVStore, **extra: object) -> RabbitMQWorker:
    return opens.open_rabbitmq_worker(
        RabbitMQIntegrationConfig(),
        kv_store=kv,
        registry=harness.registry,
        consumer=consumer,
        causal_evidence_persistence=harness.evidence,
        **extra,
    )


@pytest.mark.parametrize("task_name", ["ok", "boom", "unknown-task", " "])
def test_record_of_an_uncovered_tenant_leaves_its_task_row_and_the_worker_goes_on(
    task_name: str, caplog: pytest.LogCaptureFixture
) -> None:
    from intergrax.queueing.providers.tenant_coverage import TenantCoverage

    harness = _Harness()
    kv = _TtlKV()
    kv.data[("other-tenant", "task:t1:status")] = b"PENDING"
    consumer = _Script(_message(task_name=task_name, tenant_id="other-tenant"), _message("t2"))
    coverage = TenantCoverage(
        host_tenant_id=_HOST,
        tenant_ids=frozenset({_HOST, _TENANT}),
        foreign_tenant_task_names=frozenset({"ok"}),
    )

    with caplog.at_level(logging.ERROR), pytest.raises(_Drained):
        _opened(harness, consumer, kv, tenant_coverage=coverage).start()

    assert [key for key in kv.data if key[0] == "other-tenant"] == [("other-tenant", "task:t1:status")]
    assert kv.data[("other-tenant", "task:t1:status")] == b"PENDING"
    assert harness.calls == ["ok"]
    assert "does not cover" in caplog.text
    [(key, value)] = [
        (key, value)
        for (tenant, key), value in kv.data.items()
        if tenant == _HOST and key.startswith("refused-record:")
    ]
    assert json.loads(value)["reason"] == "tenant_not_covered"
    assert kv.ttls[key] == 30 * 24 * 3600


@pytest.mark.parametrize("payload", [b"not json", _message(task_id=" ")])
def test_with_a_coverage_an_unusable_message_is_dropped_without_a_row(payload: bytes) -> None:
    from intergrax.queueing.providers.tenant_coverage import TenantCoverage

    harness = _Harness()
    coverage = TenantCoverage(host_tenant_id=_HOST, tenant_ids=frozenset({_HOST, _TENANT}))

    with pytest.raises(_Drained):
        _opened(harness, _Script(payload), harness.kv, tenant_coverage=coverage).start()

    assert harness.kv.data == {}


@pytest.mark.parametrize("covered", [True, False])
def test_with_a_coverage_a_plain_consumer_records_a_padded_tenant(covered: bool) -> None:
    from intergrax.queueing.providers.tenant_coverage import TenantCoverage

    harness = _Harness()
    padded = f" {_TENANT if covered else 'other-tenant'}"
    coverage = TenantCoverage(
        host_tenant_id=_HOST,
        tenant_ids=frozenset({_HOST, _TENANT}),
        foreign_tenant_task_names=frozenset({"ok"}),
    )

    with pytest.raises(_Drained):
        _opened(harness, _Script(_message(tenant_id=padded)), harness.kv, tenant_coverage=coverage).start()

    assert harness.calls == []
    if covered:
        assert harness.kv.data[(padded, "task:t1:status")] == b"FAILED"
    else:
        [(tenant, key)] = list(harness.kv.data)
        assert tenant == _HOST and key.startswith("refused-record:")
    assert harness.calls == []


def test_task_not_listed_for_a_covered_foreign_tenant_is_refused() -> None:
    from intergrax.queueing.providers.tenant_coverage import TenantCoverage

    harness = _Harness()
    kv = _TtlKV()
    kv.data[(_TENANT, "task:t1:status")] = b"PENDING"
    coverage = TenantCoverage(host_tenant_id=_HOST, tenant_ids=frozenset({_HOST, _TENANT}))

    with pytest.raises(_Drained):
        _opened(harness, _Script(_message()), kv, tenant_coverage=coverage).start()

    assert [key for key in kv.data if key[0] == _TENANT] == [(_TENANT, "task:t1:status")]
    assert kv.data[(_TENANT, "task:t1:status")] == b"PENDING"
    assert harness.calls == []
    [refusal] = [json.loads(v) for (t, k), v in kv.data.items() if t == _HOST and "refused-record:" in k]
    assert (refusal["tenant_id"], refusal["reason"]) == (_TENANT, "tenant_not_covered")


def _name_resolution_errors() -> list[Exception]:
    failure = socket.gaierror(11001, "getaddrinfo failed")
    caused = OSError("connect failed")
    caused.__cause__ = failure
    handled = OSError("connect failed")
    handled.__context__ = failure
    return [failure, _wrapped(failure), _wrapped(caused), handled]


@pytest.mark.parametrize("error", _name_resolution_errors(), ids=["raw", "wrapped", "cause", "context"])
def test_a_failed_name_resolution_is_polled_again(error: Exception) -> None:
    assert _is_transient_poll_error(error)


class _Connection:
    """A broker connection whose channel fails its read with the given error."""

    def __init__(self, error: BaseException) -> None:
        self.is_open = True
        self.is_closed = False
        self._error = error

    def channel(self) -> _Connection:
        return self

    def queue_declare(self, **_: object) -> None:
        return None

    def basic_get(self, **_: object) -> object:
        raise self._error

    def close(self) -> None:
        self.is_open = False


@pytest.mark.parametrize("failing", ["connection", "resolver"])
def test_a_reopen_that_cannot_resolve_the_broker_is_polled_again(failing: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pika = pytest.importorskip("pika")
    from intergrax.queueing.providers.rabbitmq.rabbitmq_message_consumer import RabbitMQMessageConsumer

    real_connection = pika.BlockingConnection
    failure = socket.gaierror(11001, "getaddrinfo failed")

    def resolve(*_: object, **__: object) -> object:
        raise failure

    def unresolved(parameters: object) -> object:
        if failing == "connection":
            raise failure
        monkeypatch.setattr(socket, "getaddrinfo", resolve)
        return real_connection(parameters)

    opens_left = [
        lambda _: _Connection(pika.exceptions.StreamLostError("gone")),
        unresolved,
        lambda _: _Connection(_Drained()),
    ]
    monkeypatch.setattr(pika, "BlockingConnection", lambda parameters: opens_left.pop(0)(parameters))
    consumer = RabbitMQMessageConsumer(host="broker.invalid", queue="q")
    pauses: list[float] = []

    with pytest.raises(_Drained):
        _worker(_Harness(), consumer, pauses.append).start()

    assert pauses == [1, 2]
    assert opens_left == []


def _permanent_over_name_resolution() -> list[Exception]:
    pika = pytest.importorskip("pika")
    failure = socket.gaierror(11001, "getaddrinfo failed")
    refused = pika.exceptions.AuthenticationError("PLAIN")
    refused.__context__ = failure
    forbidden = pika.exceptions.ChannelClosedByBroker(403, "refused")
    forbidden.__cause__ = failure
    wrapped = pika.exceptions.ProbableAccessDeniedError()
    wrapped.__context__ = failure
    suppressed = ValueError("bad")
    suppressed.__context__ = failure
    suppressed.__suppress_context__ = True
    return [refused, forbidden, _wrapped(wrapped), suppressed]


@pytest.mark.parametrize("index", range(4), ids=["auth", "reply-code", "wrapped", "suppressed-context"])
def test_a_permanent_error_is_not_retried_for_a_name_resolution_behind_it(index: int) -> None:
    assert not _is_transient_poll_error(_permanent_over_name_resolution()[index])
