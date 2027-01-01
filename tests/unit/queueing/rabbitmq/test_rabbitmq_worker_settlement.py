# © Artur Czarnecki. All rights reserved.

"""The RabbitMQ worker acknowledges a message only once it is settled."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.providers.rabbitmq.rabbitmq_worker import RabbitMQWorker
from intergrax.queueing.providers.tenant_coverage import TenantCoverage
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from tests.unit.queueing.test_afs_w7_05_kafka_offset_commit import (
    _TENANT,
    _Harness,
    _message,
)

pytestmark = pytest.mark.unit

_LIMIT = 20


class _Drained(BaseException):
    pass


class _Queue(MessageConsumer):
    """One queue with manual acknowledgement: a released message returns to the head as redelivered."""

    def __init__(self, *payloads: bytes) -> None:
        self.ready = [(payload, False) for payload in payloads]
        self.unsettled: bytes | None = None
        self.log: list[str] = []
        self.deliveries = 0

    def poll(self, *, timeout_seconds: float) -> bytes | None:
        raise AssertionError("the worker must not read with acknowledgement on receipt")

    def receive(self, *, timeout_seconds: float):
        from intergrax.queueing.contracts.message_consumer import ReceivedMessage

        assert self.unsettled is None
        if not self.ready:
            raise _Drained
        self.unsettled, redelivered = self.ready.pop(0)
        self.deliveries += 1
        return ReceivedMessage(payload=self.unsettled, redelivered=redelivered)

    def acknowledge(self) -> None:
        assert self.unsettled is not None
        self.unsettled = None
        self.log.append("ack")

    def release(self) -> None:
        assert self.unsettled is not None
        self.ready.insert(0, (self.unsettled, True))
        self.unsettled = None
        self.log.append("release")

    def close(self) -> None:
        return None


def _worker(
    harness: _Harness,
    consumer: MessageConsumer,
    pauses: list[float] | None = None,
    **extra: object,
) -> RabbitMQWorker:
    sleeps: list[float] = [] if pauses is None else pauses
    return RabbitMQWorker(
        consumer=consumer,
        registry=harness.registry,
        kv_store=harness.kv,
        idempotency_store=harness.ledger,
        identity_persistence=harness.admission.identity_persistence,
        causal_evidence_persistence=harness.evidence,
        attempt_lifecycle=harness.admission.attempt_lifecycle,
        execution_terminal=harness.admission.execution_terminal,
        sleep=sleeps.append,
        **extra,
    )


def _drain(worker: RabbitMQWorker) -> None:
    with pytest.raises(_Drained):
        worker.start()


def _register(harness: _Harness, name: str, body: Callable[[], None]) -> None:
    from intergrax.queueing.worker.registry import mark_background_task_without_external_side_effects
    from intergrax.tools.execution_models import ToolExecutionResult
    from tests.unit.queueing.test_afs_w7_05_kafka_offset_commit import _Output

    @mark_background_task_without_external_side_effects
    def handler(*, tenant_id, run_id, payload, idempotency_key, execution_identity):
        harness.calls.append(name)
        body()
        return ToolExecutionResult.ok(_Output())

    harness.registry.register(name, handler)


def test_the_message_is_unsettled_while_the_handler_runs_and_acknowledged_after() -> None:
    harness = _Harness()
    queue = _Queue(_message(task_name="watch"))
    seen: list[tuple[bytes | None, list[str]]] = []
    _register(harness, "watch", lambda: seen.append((queue.unsettled, list(queue.log))))

    _drain(_worker(harness, queue))

    assert seen == [(_message(task_name="watch"), [])]
    assert queue.log == ["ack"]
    assert harness.kv.status("t1") == "SUCCEEDED"


def test_a_worker_that_dies_in_the_handler_leaves_the_message_to_redelivery() -> None:
    harness = _Harness()
    queue = _Queue(_message(task_name="stop"))

    with pytest.raises(KeyboardInterrupt):
        _worker(harness, queue).start()

    assert queue.log == ["release"]
    assert queue.ready == [(_message(task_name="stop"), True)]


def test_a_recorded_handler_failure_is_acknowledged_and_ends_the_loop_as_before() -> None:
    harness = _Harness()
    queue = _Queue(_message(task_name="boom"))

    with pytest.raises(RuntimeError, match="handler boom"):
        _worker(harness, queue).start()

    assert queue.log == ["ack"]
    assert harness.kv.status("t1") == "FAILED"


def test_a_redelivery_of_a_settled_task_is_acknowledged_without_running() -> None:
    harness = _Harness()
    queue = _Queue(_message())
    _drain(_worker(harness, queue))
    result = harness.kv.data[(_TENANT, "task:t1:result")]
    # The acknowledgement was lost: the broker delivers the same message again.
    queue.ready = [(_message(), True)]

    _drain(_worker(harness, queue))

    assert harness.calls == ["ok"]
    assert queue.log == ["ack", "ack"]
    assert harness.kv.data[(_TENANT, "task:t1:result")] == result


@pytest.mark.parametrize("key", ["task:t1:status", "task:t1:result"])
def test_a_store_outage_returns_the_message_with_a_growing_pause(key: str) -> None:
    harness = _Harness()
    queue = _Queue(_message())
    failures = [True, True, True]
    harness.kv.fail_set = lambda written, value: written == key and bool(failures) and failures.pop()
    pauses: list[float] = []

    _drain(_worker(harness, queue, pauses))

    assert queue.log == ["release", "release", "release", "ack"]
    assert pauses == [1, 2, 4]
    assert harness.kv.status("t1") == "SUCCEEDED"


def test_a_store_that_cannot_be_read_is_not_a_task_failure() -> None:
    harness = _Harness()
    queue = _Queue(_message())
    failures = [True]
    harness.kv.fail_get = lambda key: bool(failures) and failures.pop()

    _drain(_worker(harness, queue))

    assert queue.log == ["release", "ack"]
    assert harness.kv.status("t1") == "SUCCEEDED"


@pytest.mark.parametrize("with_coverage", [False, True])
def test_an_undecodable_message_is_acknowledged_and_handled_as_before(with_coverage: bool) -> None:
    harness = _Harness()
    queue = _Queue(b"not json")
    coverage = TenantCoverage(host_tenant_id=_TENANT, tenant_ids=frozenset({_TENANT}))
    worker = _worker(harness, queue, tenant_coverage=coverage if with_coverage else None)

    with pytest.raises(_Drained if with_coverage else ValueError):
        worker.start()

    assert queue.log == ["ack"]


def test_a_message_with_an_unusable_field_is_recorded_failed_and_acknowledged() -> None:
    harness = _Harness()
    queue = _Queue(_message(payload=7))

    _drain(_worker(harness, queue))

    assert queue.log == ["ack"]
    assert harness.calls == []
    assert harness.kv.status("t1") == "FAILED"


def test_a_refusal_is_acknowledged_only_after_it_is_recorded() -> None:
    harness = _Harness()
    queue = _Queue(_message())
    coverage = TenantCoverage(host_tenant_id="host", tenant_ids=frozenset({"host"}))
    failures = [True]
    harness.kv.fail_set = lambda key, value: bool(failures) and failures.pop()
    pauses: list[float] = []

    _drain(_worker(harness, queue, pauses, tenant_coverage=coverage))

    assert queue.log == ["release", "ack"]
    assert pauses == [1]
    assert harness.calls == []
    assert any(tenant == "host" and key.startswith("refused-record:") for tenant, key in harness.kv.data)
    assert harness.kv.status("t1") is None


def test_a_message_that_always_kills_the_worker_is_given_up_after_the_limit() -> None:
    harness = _Harness()
    queue = _Queue(_message(task_name="stop"), _message("t2"))
    worker = _worker(harness, queue)

    # The first delivery and each counted redelivery end the worker; a supervisor starts it again.
    for _ in range(_LIMIT + 1):
        with pytest.raises(KeyboardInterrupt):
            worker.start()
    _drain(worker)

    assert harness.calls.count("stop") == _LIMIT + 1
    assert harness.kv.status("t1") == "FAILED"
    assert b"redelivery_limit_exceeded" in harness.kv.data[(_TENANT, "task:t1:result")]
    assert harness.kv.status("t2") == "SUCCEEDED"
    assert not any(key.startswith("rabbitmq-redelivery:") for _, key in harness.kv.data)


def test_an_error_that_is_never_the_tasks_fault_is_given_up_after_the_limit() -> None:
    harness = _Harness()
    queue = _Queue(_message(), _message("t2"))
    failures = {"task:t1:result": _LIMIT + 1}

    def fail(key: str, value: bytes) -> bool:
        if failures.get(key, 0) > 0:
            failures[key] -= 1
            return True
        return False

    harness.kv.fail_set = fail
    pauses: list[float] = []

    _drain(_worker(harness, queue, pauses))

    assert harness.kv.status("t1") == "FAILED"
    assert harness.kv.status("t2") == "SUCCEEDED"
    assert pauses[:7] == [1, 2, 4, 8, 16, 30, 30]
    assert len(pauses) == _LIMIT + 1


def _redeliver_while_running(harness: _Harness, message: bytes) -> tuple[_Queue, list[float]]:
    """A second worker gets the message while the first still runs (the broker dropped the connection)."""
    second = _Queue()
    second.ready = [(message, True)]
    pauses: list[float] = []

    class _OnePass(BaseException):
        pass

    def stop(pause: float) -> None:
        pauses.append(pause)
        if len(pauses) == _LIMIT + 2:
            raise _OnePass

    running: list[bool] = []

    def body() -> None:
        if running:
            return
        running.append(True)
        worker = _worker(harness, second)
        worker._sleep = stop
        with pytest.raises((_OnePass, _Drained)):
            worker.start()

    _register(harness, "long", body)
    return second, pauses


def test_the_ledger_claim_keeps_a_redelivery_from_running_a_keyed_task_twice() -> None:
    message = _message(task_name="long", idempotency_key="k1")
    harness = _Harness()
    harness.ledger = InMemoryIdempotencyStore()
    second, pauses = _redeliver_while_running(harness, message)

    _drain(_worker(harness, _Queue(message)))

    assert harness.calls == ["long"]
    assert set(second.log) == {"release"}
    # Waiting for the live claim does not use up the redelivery limit.
    assert len(pauses) == _LIMIT + 2
    assert harness.kv.status("t1") == "SUCCEEDED"


def test_a_task_without_a_ledger_claim_can_run_twice_at_once() -> None:
    """Recorded limit: nothing claims an unkeyed task without external side effects."""
    message = _message(task_name="long")
    harness = _Harness()
    second, _ = _redeliver_while_running(harness, message)

    _drain(_worker(harness, _Queue(message)))

    assert harness.calls == ["long", "long"]
    assert second.log == ["ack"]


def test_a_plain_consumer_keeps_the_read_without_a_settle_step() -> None:
    harness = _Harness()

    class _Plain(MessageConsumer):
        def __init__(self) -> None:
            self.steps = [_message()]

        def poll(self, *, timeout_seconds: float) -> bytes | None:
            if not self.steps:
                raise _Drained
            return self.steps.pop()

        def close(self) -> None:
            return None

    _drain(_worker(harness, _Plain()))

    assert harness.kv.status("t1") == "SUCCEEDED"


def _stored(harness: _Harness, tenant_id: str) -> bytes | None:
    return harness.kv.data.get((tenant_id, "task:t1:status"))


@pytest.mark.parametrize("tenant_id", [f"{_TENANT} ", "  ", ""], ids=["padded", "blank", "empty"])
def test_a_named_task_with_an_unusable_tenant_is_never_acknowledged_without_a_status(tenant_id: str) -> None:
    harness = _Harness()
    queue = _Queue(_message(tenant_id=tenant_id))
    failures = [True]
    harness.kv.fail_set = lambda key, value: bool(failures) and failures.pop()

    _drain(_worker(harness, queue))

    assert queue.log == ["release", "ack"]
    assert _stored(harness, tenant_id) in (b"SUCCEEDED", b"FAILED")


def test_a_covered_tenant_spelled_with_padding_is_recorded_failed_without_running() -> None:
    padded = f"{_TENANT} "
    harness = _Harness()
    queue = _Queue(_message(tenant_id=padded))
    coverage = TenantCoverage(host_tenant_id=_TENANT, tenant_ids=frozenset({_TENANT}))
    failures = [True]
    harness.kv.fail_set = lambda key, value: bool(failures) and failures.pop()

    _drain(_worker(harness, queue, tenant_coverage=coverage))

    assert queue.log == ["release", "ack"]
    assert harness.calls == []
    assert _stored(harness, padded) == b"FAILED"
    assert b"field tenant_id" in harness.kv.data[(padded, "task:t1:result")]


def test_an_uncovered_tenant_spelled_with_padding_is_refused_on_record() -> None:
    harness = _Harness()
    queue = _Queue(_message(tenant_id="other "))
    coverage = TenantCoverage(host_tenant_id="host", tenant_ids=frozenset({"host"}))

    _drain(_worker(harness, queue, tenant_coverage=coverage))

    assert queue.log == ["ack"]
    assert harness.calls == []
    assert any(tenant == "host" and key.startswith("refused-record:") for tenant, key in harness.kv.data)
    assert _stored(harness, "other ") is None
