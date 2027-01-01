# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""The RabbitMQ worker acknowledges a message only once it is settled: real broker."""

from __future__ import annotations

import base64
import json
import os
import queue as thread_queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pika
import pytest
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.providers.message_bus.rabbitmq.bundle import create_rabbitmq_integration
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus
from intergrax.queueing.providers.rabbitmq import rabbitmq_message_consumer as consumer_module
from intergrax.queueing.providers.rabbitmq.rabbitmq_message_consumer import RabbitMQMessageConsumer
from intergrax.queueing.providers.rabbitmq.rabbitmq_worker import RabbitMQWorker
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel

pytestmark = pytest.mark.integration

_HOST = "localhost"
_USER = "intergrax"
_PASSWORD = "intergrax"
_MANAGEMENT = f"http://{_HOST}:15672/api"
_TENANT = "tenant-A"
_TASK = "dummy"
_WAIT_SECONDS = 60.0


class _KVStore(DistributedKVStore):
    """In-memory store; ``fails`` makes chosen writes raise."""

    def __init__(self) -> None:
        self.data: dict[tuple[str, str], bytes] = {}
        self.fails: Callable[[str, bytes], bool] = lambda key, value: False

    @property
    def survives_process_restart(self) -> bool:
        return True

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return self.data.get((tenant_id, key))

    def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        if self.fails(key, value):
            raise ConnectionError("store unavailable")
        self.data[(tenant_id, key)] = value

    def delete(self, tenant_id: str, key: str) -> None:
        self.data.pop((tenant_id, key), None)

    def compare_and_set(
        self,
        tenant_id: str,
        key: str,
        expected: bytes | None,
        new_value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        if self.data.get((tenant_id, key)) != expected:
            return False
        self.set(tenant_id, key, new_value)
        return True


class _Output(BaseModel):
    value: str


def _wait_until(condition: Callable[[], object], what: str) -> None:
    deadline = time.monotonic() + _WAIT_SECONDS
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out waiting for {what}")
        threading.Event().wait(0.1)


def _connect() -> pika.BlockingConnection:
    return pika.BlockingConnection(
        pika.ConnectionParameters(host=_HOST, credentials=pika.PlainCredentials(_USER, _PASSWORD))
    )


def _ready(queue: str) -> int:
    """Messages the broker can deliver now; unacknowledged ones are not counted."""
    connection = _connect()
    try:
        return connection.channel().queue_declare(queue=queue, passive=True).method.message_count
    finally:
        connection.close()


def _management(path: str, *, method: str = "GET") -> object:
    token = base64.b64encode(f"{_USER}:{_PASSWORD}".encode()).decode("ascii")
    request = urllib.request.Request(
        f"{_MANAGEMENT}/{path}", method=method, headers={"Authorization": f"Basic {token}"}
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as response:
        body = response.read()
    return json.loads(body) if body else None


def _queue_counts(queue: str) -> tuple[int | None, int | None, int | None]:
    """(ready, unacknowledged, total) as the broker reports them; refreshed every few seconds."""
    try:
        row = _management(f"queues/%2F/{queue}")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        return None, None, None
    return row.get("messages_ready"), row.get("messages_unacknowledged"), row.get("messages")


@pytest.fixture
def queue_name() -> Iterator[str]:
    try:
        connection = _connect()
    except pika.exceptions.AMQPConnectionError:
        pytest.skip("no RabbitMQ broker on localhost")
    name = f"intergrax-settle-live-{uuid.uuid4().hex}"
    connection.channel().queue_declare(queue=name, durable=True)
    connection.close()
    try:
        yield name
    finally:
        connection = _connect()
        connection.channel().queue_delete(queue=name)
        connection.close()


def _enqueue(queue: str, kv: _KVStore) -> str:
    bundle = create_rabbitmq_integration(kv_store=kv, host=_HOST, username=_USER, password=_PASSWORD, queue=queue)
    try:
        request = TaskRequest(
            tenant_id=_TENANT, run_id="run-1", task_name=_TASK, payload=b"input", idempotency_key=None
        )
        return bundle.message_bus.enqueue(request=request).task_id
    finally:
        bundle.message_bus.close()
        bundle.producer.close()
        bundle.consumer.close()


def _publish_raw(queue: str, payload: bytes) -> None:
    connection = _connect()
    try:
        channel = connection.channel()
        channel.confirm_delivery()
        channel.basic_publish(exchange="", routing_key=queue, body=payload, mandatory=True)
    finally:
        connection.close()


class _Running:
    """A real consumer and worker, ``start()`` on its own thread."""

    def __init__(
        self,
        queue: str,
        kv: _KVStore,
        on_run: Callable[[], None] = lambda: None,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.runs = 0
        self.redelivered: list[bool] = []
        self.settled: list[str] = []
        self.error: BaseException | None = None
        self.consumer = RabbitMQMessageConsumer(host=_HOST, queue=queue, username=_USER, password=_PASSWORD)
        self._record_calls()

        registry = TaskExecutionRegistry()

        @mark_background_task_without_external_side_effects
        def handler(**_: object) -> ToolExecutionResult[_Output]:
            self.runs += 1
            on_run()
            return ToolExecutionResult(success=True, output=_Output(value="OK"), error=None)

        registry.register(_TASK, handler)
        admission = wire_background_execution_admission_dependencies(kv_store=kv)
        worker = RabbitMQWorker(
            consumer=self.consumer,
            registry=registry,
            kv_store=kv,
            identity_persistence=admission.identity_persistence,
            causal_evidence_persistence=InMemoryCausalEvidencePersistence(),
            attempt_lifecycle=admission.attempt_lifecycle,
            execution_terminal=admission.execution_terminal,
            poll_timeout_seconds=0.2,
            sleep=sleep,
        )
        self._thread = threading.Thread(target=self._run, args=(worker,), daemon=True)
        self._thread.start()

    def _record_calls(self) -> None:
        receive, acknowledge, release = (
            self.consumer.receive,
            self.consumer.acknowledge,
            self.consumer.release,
        )

        def recorded_receive(*, timeout_seconds: float):
            message = receive(timeout_seconds=timeout_seconds)
            if message is not None:
                self.redelivered.append(message.redelivered)
            return message

        def recorded_acknowledge() -> None:
            acknowledge()
            self.settled.append("acknowledge")

        def recorded_release() -> None:
            release()
            self.settled.append("release")

        self.consumer.receive = recorded_receive
        self.consumer.acknowledge = recorded_acknowledge
        self.consumer.release = recorded_release

    def _run(self, worker: RabbitMQWorker) -> None:
        try:
            worker.start()
        except BaseException as exc:
            self.error = exc

    def join(self) -> None:
        self._thread.join(timeout=_WAIT_SECONDS)
        assert not self._thread.is_alive(), "the worker loop did not end"

    def stop(self) -> None:
        self.consumer.close()
        self.join()
        assert "consumer is closed" in str(self.error), repr(self.error)


def _status(kv: _KVStore, task_id: str) -> bytes | None:
    return kv.get(_TENANT, f"task:{task_id}:status")


def _succeeded(kv: _KVStore, task_id: str) -> bool:
    return _status(kv, task_id) == TaskStatus.SUCCEEDED.value.encode()


def test_unacknowledged_while_the_handler_runs_and_gone_after(queue_name: str) -> None:
    kv = _KVStore()
    task_id = _enqueue(queue_name, kv)
    started, finish = threading.Event(), threading.Event()

    def on_run() -> None:
        started.set()
        assert finish.wait(_WAIT_SECONDS)

    running = _Running(queue_name, kv, on_run)
    try:
        assert started.wait(_WAIT_SECONDS)
        _wait_until(lambda: _queue_counts(queue_name) == (0, 1, 1), "one unacknowledged message")
        assert not _succeeded(kv, task_id)
        finish.set()
        _wait_until(lambda: running.settled, "the acknowledgement")
        assert _succeeded(kv, task_id)
        _wait_until(lambda: _queue_counts(queue_name) == (0, 0, 0), "an empty queue")
    finally:
        finish.set()
        running.stop()
    assert (running.runs, running.redelivered, running.settled) == (1, [False], ["acknowledge"])
    assert _ready(queue_name) == 0


def test_a_killed_worker_process_leaves_the_message_to_a_second_worker(queue_name: str, tmp_path: Path) -> None:
    kv = _KVStore()
    task_id = _enqueue(queue_name, kv)
    environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[4]))
    lines: thread_queue.Queue[str] = thread_queue.Queue()
    errors = tmp_path / "child.err"
    with errors.open("w") as stderr:
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), queue_name],
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            env=environment,
        )
        try:
            threading.Thread(target=lambda: lines.put(child.stdout.readline()), daemon=True).start()
            line = lines.get(timeout=_WAIT_SECONDS)
            assert line.strip() == "handler-started", errors.read_text()
            assert child.poll() is None
            assert _ready(queue_name) == 0
        finally:
            child.kill()
            child.wait(timeout=_WAIT_SECONDS)
            child.stdout.close()
    _wait_until(lambda: _ready(queue_name) == 1, "the message of the killed worker")

    running = _Running(queue_name, kv)
    try:
        _wait_until(lambda: running.settled, "the acknowledgement")
    finally:
        running.stop()
    assert (running.runs, running.redelivered, running.settled) == (1, [True], ["acknowledge"])
    assert _succeeded(kv, task_id)
    assert _ready(queue_name) == 0


def test_a_store_failure_returns_the_message_until_the_store_works(queue_name: str) -> None:
    kv = _KVStore()
    task_id = _enqueue(queue_name, kv)
    kv.fails = lambda key, value: key.endswith(":result")
    returned: list[int] = []

    def heal(seconds: float) -> None:
        _wait_until(lambda: _ready(queue_name) == 1, "the returned message")
        returned.append(1)
        kv.fails = lambda key, value: False

    running = _Running(queue_name, kv, sleep=heal)
    try:
        _wait_until(lambda: "acknowledge" in running.settled, "the acknowledgement")
    finally:
        running.stop()
    assert returned == [1]
    assert running.settled == ["release", "acknowledge"]
    assert running.redelivered == [False, True]
    assert running.runs == 2
    assert _succeeded(kv, task_id)
    assert _ready(queue_name) == 0


def test_a_connection_closed_by_the_broker_redelivers_and_does_not_run_again(
    queue_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection_name = f"{queue_name}-worker"
    parameters_of = consumer_module.rabbitmq_parameters

    def named_parameters(**kwargs: object) -> pika.ConnectionParameters:
        parameters = parameters_of(**kwargs)
        parameters.client_properties = {"connection_name": connection_name}
        return parameters

    monkeypatch.setattr(consumer_module, "rabbitmq_parameters", named_parameters)
    kv = _KVStore()
    task_id = _enqueue(queue_name, kv)
    closed: list[str] = []

    def own_connections() -> list[str]:
        return [
            row["name"]
            for row in _management("connections")
            if row.get("client_properties", {}).get("connection_name") == connection_name
        ]

    def close_own_connection() -> None:
        _wait_until(own_connections, "the worker connection in the broker list")
        (name,) = own_connections()
        _management(f"connections/{urllib.parse.quote(name, safe='')}", method="DELETE")
        _wait_until(lambda: _ready(queue_name) == 1, "the broker to take the message back")
        closed.append(name)

    running = _Running(queue_name, kv, close_own_connection)
    try:
        _wait_until(lambda: len(running.settled) == 2, "the redelivery to be settled")
    finally:
        running.stop()
    assert len(closed) == 1
    assert running.runs == 1
    assert running.redelivered == [False, True]
    assert running.settled == ["acknowledge", "acknowledge"]
    assert _succeeded(kv, task_id)
    assert _ready(queue_name) == 0


def test_an_undecodable_message_is_removed(queue_name: str) -> None:
    _publish_raw(queue_name, b"not json")
    running = _Running(queue_name, _KVStore())
    try:
        # Without tenant coverage the decoding error still ends the loop, after the acknowledgement.
        running.join()
    finally:
        running.consumer.close()
    assert isinstance(running.error, ValueError), repr(running.error)
    assert (running.runs, running.settled) == (0, ["acknowledge"])
    assert _ready(queue_name) == 0


def test_a_message_past_the_redelivery_limit_is_recorded_failed_and_removed(queue_name: str) -> None:
    kv = _KVStore()
    task_id = _enqueue(queue_name, kv)
    kv.fails = lambda key, value: key.endswith(":status") and value == TaskStatus.RUNNING.value.encode()
    pauses: list[float] = []

    running = _Running(queue_name, kv, sleep=pauses.append)
    try:
        _wait_until(lambda: "acknowledge" in running.settled, "the message to be given up")
    finally:
        running.stop()
    assert running.redelivered == [False] + [True] * 21
    assert running.settled == ["release"] * 21 + ["acknowledge"]
    assert len(pauses) == 21
    assert running.runs == 0
    assert _status(kv, task_id) == TaskStatus.FAILED.value.encode()
    assert b"redelivery_limit_exceeded" in kv.get(_TENANT, f"task:{task_id}:result")
    assert _ready(queue_name) == 0


def test_close_with_an_unsettled_message_returns_it(queue_name: str) -> None:
    _publish_raw(queue_name, b"held")
    first = RabbitMQMessageConsumer(host=_HOST, queue=queue_name, username=_USER, password=_PASSWORD)
    try:
        message = first.receive(timeout_seconds=_WAIT_SECONDS)
        assert message is not None and not message.redelivered
        assert _ready(queue_name) == 0
    finally:
        first.close()
    _wait_until(lambda: _ready(queue_name) == 1, "the returned message")

    second = RabbitMQMessageConsumer(host=_HOST, queue=queue_name, username=_USER, password=_PASSWORD)
    try:
        again = second.receive(timeout_seconds=_WAIT_SECONDS)
        assert again is not None and again.redelivered and again.payload == b"held"
        second.acknowledge()
    finally:
        second.close()
    assert _ready(queue_name) == 0


def _run_worker_that_stays_in_the_handler(queue: str) -> None:
    def stay() -> None:
        print("handler-started", flush=True)
        threading.Event().wait(_WAIT_SECONDS * 2)

    _Running(queue, _KVStore(), stay).join()


if __name__ == "__main__":
    _run_worker_that_stays_in_the_handler(sys.argv[1])
