# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""AFS-W7-05: the Kafka worker commits an offset only after the message outcome is recorded."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.background_tasks.events import TaskEvent, TaskEventName
from intergrax.contracts.idempotency_store import (
    IdempotencyStoredRecordUnreadableError,
    InvocationOperationIdentity,
)
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.distributed.providers.redis_idempotency_store import (
    RedisClusterLegacyGuardError,
    RedisIdempotencyStore,
)
from intergrax.integrations.providers.message_bus.kafka.bundle import resolve_kafka_config
from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.providers.kafka.kafka_delivery import KafkaMessagePosition
from intergrax.queueing.providers.kafka.kafka_worker import KafkaWorker
from intergrax.queueing.providers.rabbitmq.rabbitmq_worker import RabbitMQWorker
from intergrax.queueing.task_index import load_task_index, purge_completed_tasks_from_index
from intergrax.queueing.worker.execution import IdempotencyLockConflictError
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_declares_external_side_effects,
    mark_background_task_external_effects_via_runtime_tool_invoker,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.required_audit_evidence import (
    RequiredAuditEvidencePersistenceError,
)
from intergrax.runtime.execution.execution_terminal import persistence as terminal_persistence
from intergrax.runtime.execution.identity_authority import mint_background_transport_identity
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from tests.unit.queueing._confluent_client import consumer_adapter

pytestmark = pytest.mark.unit

_TENANT = "tenant-a"
_SECRET_PAYLOAD = b"\xff{do-not-log-me"


class _StoreDown(ConnectionError):
    pass


class _EventsDown(RuntimeError):
    pass


class _DrainedError(BaseException):
    pass


class _KVStore(DistributedKVStore):
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], bytes] = {}
        self.fail_set = lambda key, value: False
        self.fail_get = lambda key: False

    @property
    def survives_process_restart(self) -> bool:
        return True

    def get(self, tenant_id: str, key: str) -> bytes | None:
        if self.fail_get(key):
            raise _StoreDown("kv unavailable")
        return self.data.get((tenant_id, key))

    def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        if self.fail_set(key, value):
            raise _StoreDown("kv unavailable")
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

    def status(self, task_id: str) -> str | None:
        raw = self.data.get((_TENANT, f"task:{task_id}:status"))
        return None if raw is None else raw.decode()


@dataclass
class _Position:
    topic: str
    partition: int
    offset: int


class _PartitionConsumer(MessageConsumer):
    """One partition: a commit covers every earlier offset; a restart resumes at the committed one."""

    def __init__(self, messages: list[bytes]) -> None:
        self.messages = messages
        self.position = 0
        self.committed = 0

    def restart(self) -> None:
        self.position = self.committed

    def poll(self, *, timeout_seconds: float) -> bytes | None:
        if self.position >= len(self.messages):
            raise _DrainedError
        self.position += 1
        return self.messages[self.position - 1]

    def last_message_position(self) -> _Position:
        return _Position("intergrax.tasks", 0, self.position - 1)

    def commit(self) -> None:
        self.committed = self.position

    def close(self) -> None:
        return None


class _Emitter:
    def __init__(self) -> None:
        self.down: set[TaskEventName] = set()
        self.names: list[TaskEventName] = []

    def emit(self, event: TaskEvent) -> None:
        if event.name in self.down:
            raise _EventsDown("events topic unavailable")
        self.names.append(event.name)


class _Output(BaseModel):
    value: str = "ok"


def _message(task_id: str = "t1", task_name: str = "ok", **overrides: object) -> bytes:
    body: dict[str, object] = {
        "task_id": task_id,
        "tenant_id": _TENANT,
        "run_id": f"run-{task_id}",
        "task_name": task_name,
        "payload": base64.b64encode(b"input").decode(),
    }
    body.update(overrides)
    return json.dumps(body).encode()


class _Harness:
    def __init__(self, *messages: bytes) -> None:
        self.kv = _KVStore()
        self.consumer = _PartitionConsumer(list(messages))
        self.emitter = _Emitter()
        self.calls: list[str] = []
        self.evidence = InMemoryCausalEvidencePersistence()
        self.ledger: InMemoryIdempotencyStore | None = None
        self.registry = TaskExecutionRegistry()
        self.admission = wire_background_execution_admission_dependencies(kv_store=self.kv)
        self._register("ok")
        self._register("boom", RuntimeError("handler boom"))
        self._register("stop", KeyboardInterrupt())

    def _register(self, name: str, error: BaseException | None = None) -> None:
        @mark_background_task_without_external_side_effects
        def handler(*, tenant_id, run_id, payload, idempotency_key, execution_identity):
            self.calls.append(name)
            if error is not None:
                raise error
            return ToolExecutionResult(success=True, output=_Output(), error=None)

        self.registry.register(name, handler)

    def run(self) -> None:
        worker = KafkaWorker(
            consumer=self.consumer,
            registry=self.registry,
            kv_store=self.kv,
            config=resolve_kafka_config(),
            lifecycle_emitter=self.emitter,
            identity_persistence=self.admission.identity_persistence,
            causal_evidence_persistence=self.evidence,
            idempotency_store=self.ledger,
            attempt_lifecycle=self.admission.attempt_lifecycle,
            execution_terminal=self.admission.execution_terminal,
        )
        with pytest.raises(_DrainedError):
            worker.start()

    def restart_and_run(self) -> None:
        self.consumer.restart()
        self.run()


# Positive controls


def test_success_is_recorded_then_committed() -> None:
    harness = _Harness(_message())

    harness.run()

    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "SUCCEEDED")
    assert harness.emitter.names[-1] is TaskEventName.ACKNOWLEDGED


@pytest.mark.parametrize("task_name", ["boom", "unregistered"])
def test_handler_failure_is_recorded_then_committed(task_name: str) -> None:
    harness = _Harness(_message("t1", task_name), _message("t2"))

    harness.run()

    assert harness.consumer.committed == 2
    assert (harness.kv.status("t1"), harness.kv.status("t2")) == ("FAILED", "SUCCEEDED")


def test_stop_mid_message_does_not_commit_and_redelivery_runs_it_again() -> None:
    harness = _Harness(_message("t1", "stop"))

    with pytest.raises(KeyboardInterrupt):
        harness.run()

    assert (harness.consumer.committed, harness.kv.status("t1")) == (0, "RUNNING")
    harness.consumer.restart()
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    assert harness.calls == ["stop", "stop"]


# Infrastructure faults: no commit, stop consuming


def _fail_writes(harness: _Harness, matches: Callable[[str], bool]) -> None:
    harness.kv.fail_set = lambda key, value: matches(key)


def _fail_reads(harness: _Harness, matches: Callable[[str], bool]) -> None:
    harness.kv.fail_get = matches


@pytest.mark.parametrize(
    "break_it",
    [
        pytest.param(lambda h: _fail_writes(h, lambda k: k == "task:t1:status"), id="status-write"),
        pytest.param(lambda h: _fail_writes(h, lambda k: True), id="all-writes"),
        pytest.param(lambda h: _fail_reads(h, lambda k: True), id="all-reads"),
        pytest.param(lambda h: _fail_reads(h, lambda k: k.startswith("bg_exec_identity")), id="identity-read"),
        pytest.param(lambda h: h.emitter.down.add(TaskEventName.DISPATCHED), id="events-topic"),
    ],
)
def test_infrastructure_fault_stops_without_committing_past_the_message(break_it) -> None:
    harness = _Harness(_message("t1"), _message("t2"))
    break_it(harness)

    with pytest.raises((_StoreDown, _EventsDown, RuntimeError)):
        harness.run()

    assert harness.consumer.committed == 0
    assert harness.consumer.position == 1
    assert harness.calls == []

    harness.kv.fail_set = lambda key, value: False
    harness.kv.fail_get = lambda key: False
    harness.emitter.down.clear()
    harness.restart_and_run()

    assert harness.consumer.committed == 2
    assert (harness.kv.status("t1"), harness.kv.status("t2")) == ("SUCCEEDED", "SUCCEEDED")


def test_events_topic_down_after_success_never_runs_the_effect_again() -> None:
    harness = _Harness(_message())
    harness.emitter.down.update({TaskEventName.SUCCEEDED, TaskEventName.FAILED})

    with pytest.raises(_EventsDown):
        harness.run()

    assert harness.consumer.committed == 0
    harness.emitter.down.clear()
    harness.restart_and_run()

    assert harness.consumer.committed == 1
    assert harness.calls == ["ok"]


# Redelivery


@pytest.mark.parametrize("status", ["SUCCEEDED", "FAILED", "DEAD_LETTERED"])
def test_redelivery_of_a_terminal_status_does_not_run(status: str) -> None:
    harness = _Harness(_message())
    harness.kv.data[(_TENANT, "task:t1:status")] = status.encode()

    harness.run()

    assert harness.calls == []
    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, status)


def test_stale_running_status_does_not_block_redelivery() -> None:
    harness = _Harness(_message())
    harness.kv.data[(_TENANT, "task:t1:status")] = b"RUNNING"

    harness.run()

    assert harness.calls == ["ok"]
    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "SUCCEEDED")


# Faults of the message itself


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"payload": "abc"}, id="payload-not-base64"),
        pytest.param({"payload": 5}, id="payload-not-text"),
        pytest.param({"run_id": None}, id="run-id"),
        pytest.param({"task_name": 7}, id="task-name"),
        pytest.param({"idempotency_key": 7}, id="idempotency-key"),
        pytest.param({"correlation_id": ["x"]}, id="correlation-id"),
        pytest.param({"provider": " "}, id="provider"),
    ],
)
def test_invalid_envelope_is_recorded_failed_and_committed(overrides: dict[str, object]) -> None:
    harness = _Harness(_message("t1", **overrides), _message("t2"))

    harness.run()

    assert harness.consumer.committed == 2
    assert (harness.kv.status("t1"), harness.kv.status("t2")) == ("FAILED", "SUCCEEDED")
    assert harness.kv.data[(_TENANT, "task:t1:result")].startswith(b"FAILED|1|invalid_message")
    assert TaskEventName.FAILED in harness.emitter.names


def _corrupt_identity(harness: _Harness) -> None:
    harness.kv.data[(_TENANT, "bg_exec_identity:kafka:t1")] = b"not an identity record"


@pytest.mark.parametrize("key_prefix", ["execution_terminal", "attempt_lifecycle", "identity"])
def test_corrupt_authority_record_is_recorded_failed_and_committed(key_prefix: str) -> None:
    harness = _Harness(_message("t1", "stop"))
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    if key_prefix == "identity":
        _corrupt_identity(harness)
    elif key_prefix == "attempt_lifecycle":
        (key,) = [k for k in harness.kv.data if "attempt" in k[1]]
        harness.kv.data[key] = b"[]"
    else:
        from intergrax.runtime.execution.execution_terminal import persistence

        identity = harness.admission.identity_persistence.load(_transport_ref())
        key = (_TENANT, persistence._kv_storage_key(str(identity.task_id)))
        harness.kv.data[key] = b"[]"
    harness.calls.clear()

    harness.restart_and_run()

    assert harness.calls == []
    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "FAILED")


def _transport_ref():
    from intergrax.runtime.background_execution.transport_ref import BackgroundTransportExecutionRef

    return BackgroundTransportExecutionRef(tenant_id=_TENANT, provider="kafka", transport_task_id="t1")


def test_failure_to_record_a_message_fault_does_not_commit() -> None:
    harness = _Harness(_message("t1", payload="abc"))
    harness.kv.fail_set = lambda key, value: value == b"FAILED"

    with pytest.raises(_StoreDown):
        harness.run()

    assert harness.consumer.committed == 0


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_SECRET_PAYLOAD, id="not-utf8"),
        pytest.param(b"do-not-log-me", id="not-json"),
        pytest.param(b'["do-not-log-me"]', id="not-an-object"),
        pytest.param(b'{"tenant_id": "do-not-log-me"}', id="no-task-id"),
        pytest.param(b'{"task_id": "do-not-log-me"}', id="no-tenant-id"),
    ],
)
def test_unusable_message_is_logged_by_position_only_and_committed(
    payload: bytes,
    caplog: pytest.LogCaptureFixture,
) -> None:
    harness = _Harness(payload, _message("t2"))

    with caplog.at_level(logging.ERROR):
        harness.run()

    assert harness.consumer.committed == 2
    assert harness.kv.status("t2") == "SUCCEEDED"
    assert "intergrax.tasks partition=0 offset=0" in caplog.text
    assert "do-not-log-me" not in caplog.text


def test_confluent_consumer_reports_the_position_of_the_uncommitted_message() -> None:
    with consumer_adapter() as module:
        consumer = module.ConfluentKafkaMessageConsumer.__new__(module.ConfluentKafkaMessageConsumer)
    consumer._last_message = None
    assert consumer.last_message_position() is None

    consumer._last_message = MagicMock(
        topic=MagicMock(return_value="tasks"),
        partition=MagicMock(return_value=2),
        offset=MagicMock(return_value=41),
    )

    assert consumer.last_message_position() == KafkaMessagePosition(topic="tasks", partition=2, offset=41)


# Infrastructure faults inside message processing


def _unavailable(*args: object, **kwargs: object) -> None:
    raise _StoreDown("unavailable")


class _ClaimDownLedger(InMemoryIdempotencyStore):
    claim = staticmethod(_unavailable)


class _CompletionDownLedger(InMemoryIdempotencyStore):
    complete_with_claim = staticmethod(_unavailable)


def _assert_left_uncommitted(harness: _Harness) -> None:
    assert harness.consumer.committed == 0
    assert harness.consumer.position == 1
    assert harness.kv.status("t1") != "FAILED"
    assert TaskEventName.FAILED not in harness.emitter.names


def test_evidence_store_outage_is_not_recorded_as_a_task_failure() -> None:
    harness = _Harness(_message("t1"), _message("t2"))
    healthy = harness.evidence
    harness.evidence = MagicMock(append=_unavailable)

    with pytest.raises(RequiredAuditEvidencePersistenceError):
        harness.run()

    _assert_left_uncommitted(harness)
    assert harness.calls == []
    harness.evidence = healthy
    harness.restart_and_run()
    assert (harness.kv.status("t1"), harness.kv.status("t2")) == ("SUCCEEDED", "SUCCEEDED")


def test_ledger_claim_outage_is_not_recorded_as_a_task_failure() -> None:
    harness = _Harness(_message("t1", idempotency_key="k1"))
    harness.ledger = _ClaimDownLedger()

    with pytest.raises(_StoreDown):
        harness.run()

    _assert_left_uncommitted(harness)
    assert harness.calls == []


def test_ledger_completion_outage_never_runs_the_effect_twice() -> None:
    harness = _Harness(_message("t1", idempotency_key="k1"))
    harness.ledger = _CompletionDownLedger()

    with pytest.raises(_StoreDown):
        harness.run()
    _assert_left_uncommitted(harness)

    # The claim is still live: redelivery waits for it instead of settling the task.
    with pytest.raises(IdempotencyLockConflictError):
        harness.restart_and_run()
    _assert_left_uncommitted(harness)
    assert harness.calls == ["ok"]


def test_uncertain_ledger_outcome_is_recorded_failed_and_committed() -> None:
    harness = _Harness(_message("t1", idempotency_key="k1"))
    harness.ledger = InMemoryIdempotencyStore()
    harness.ledger.claim(tenant_id=_TENANT, key="ok:k1", owner_id="dead-worker", lease_seconds=-1)

    harness.run()

    assert harness.calls == []
    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "FAILED")


@pytest.mark.parametrize("failing_key", ["task:t1:result", "task:t1:status", "__intergrax_task_index_v1__"])
def test_failed_write_after_the_effect_is_completed_through_the_ledger(failing_key: str) -> None:
    harness = _Harness(_message("t1", idempotency_key="k1"))
    harness.ledger = InMemoryIdempotencyStore()
    harness.kv.fail_set = lambda key, value: key == failing_key and harness.calls == ["ok"]

    with pytest.raises(_StoreDown):
        harness.run()
    _assert_left_uncommitted(harness)

    harness.kv.fail_set = lambda key, value: False
    harness.restart_and_run()

    assert harness.calls == ["ok"]
    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "SUCCEEDED")
    assert harness.kv.data[(_TENANT, "task:t1:result")].startswith(b"SUCCEEDED|1||")


@pytest.mark.parametrize("name", [TaskEventName.SUCCEEDED, TaskEventName.RESULT_STORED])
def test_failed_publish_after_the_effect_keeps_the_task_succeeded(name: TaskEventName) -> None:
    harness = _Harness(_message())
    harness.emitter.down.add(name)

    with pytest.raises(_EventsDown):
        harness.run()
    _assert_left_uncommitted(harness)
    assert harness.kv.status("t1") == "SUCCEEDED"

    harness.emitter.down.clear()
    harness.restart_and_run()
    assert (harness.consumer.committed, harness.calls) == (1, ["ok"])


def test_handler_without_key_or_effects_runs_again_after_a_failed_write() -> None:
    harness = _Harness(_message())
    harness.kv.fail_set = lambda key, value: key == "task:t1:result"

    with pytest.raises(_StoreDown):
        harness.run()
    harness.kv.fail_set = lambda key, value: False
    harness.restart_and_run()

    assert harness.calls == ["ok", "ok"]
    assert harness.kv.status("t1") == "SUCCEEDED"


@pytest.mark.parametrize("crash_key", ["task:t1:result", "task:t1:status", "__intergrax_task_index_v1__"])
def test_crash_between_the_outcome_writes_never_leaves_success_without_a_result(crash_key: str) -> None:
    harness = _Harness(_message())

    def crash(key: str, value: bytes) -> bool:
        if key == crash_key and harness.calls:
            raise KeyboardInterrupt
        return False

    harness.kv.fail_set = crash
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    harness.kv.fail_set = lambda key, value: False
    harness.restart_and_run()

    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "SUCCEEDED")
    assert harness.kv.data[(_TENANT, "task:t1:result")].startswith(b"SUCCEEDED|1||")


def test_broker_without_the_hook_still_records_an_infrastructure_fault_as_failed() -> None:
    harness = _Harness()
    worker = RabbitMQWorker(
        consumer=harness.consumer,
        registry=harness.registry,
        kv_store=harness.kv,
        identity_persistence=harness.admission.identity_persistence,
        causal_evidence_persistence=MagicMock(append=_unavailable),
        attempt_lifecycle=harness.admission.attempt_lifecycle,
        execution_terminal=harness.admission.execution_terminal,
    )

    with pytest.raises(RequiredAuditEvidencePersistenceError):
        worker.process_message(raw_payload=_message())

    assert harness.kv.status("t1") == "FAILED"


# Input that can never be processed


class _Utf8KVStore(_KVStore):
    """Encodes keys like the Redis and SQLite clients do."""

    def get(self, tenant_id: str, key: str) -> bytes | None:
        f"{tenant_id}:{key}".encode()
        return super().get(tenant_id, key)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_message("t1")[:-1] + b', "x": ' + b"9" * 5000 + b"}", id="huge-integer"),
        pytest.param(_message("bad\ud800"), id="surrogate-task-id"),
        pytest.param(_message("t1", tenant_id="bad\ud800"), id="surrogate-tenant-id"),
    ],
)
def test_unprocessable_identity_or_number_is_skipped(payload: bytes) -> None:
    harness = _Harness(payload, _message("t2"))
    harness.kv = _Utf8KVStore()
    harness.admission = wire_background_execution_admission_dependencies(kv_store=harness.kv)

    harness.run()

    assert harness.consumer.committed == 2
    assert harness.kv.status("t2") == "SUCCEEDED"


@pytest.mark.parametrize("field", ["run_id", "task_name", "idempotency_key", "correlation_id", "provider"])
def test_surrogate_in_another_field_is_recorded_failed_and_committed(field: str) -> None:
    harness = _Harness(_message("t1", **{field: "bad\ud800"}))

    harness.run()

    assert harness.calls == []
    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "FAILED")


def test_handler_error_with_unencodable_text_is_recorded_failed_and_committed() -> None:
    harness = _Harness(_message("t1", "odd"))
    harness._register("odd", RuntimeError("bad \ud800 text"))

    harness.run()

    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "FAILED")


def test_unserializable_handler_output_is_recorded_failed_and_committed() -> None:
    harness = _Harness(_message("t1", "odd-output"))

    @mark_background_task_without_external_side_effects
    def handler(*, tenant_id, run_id, payload, idempotency_key, execution_identity):
        return ToolExecutionResult(success=True, output=_Output(value="\ud800"), error=None)

    harness.registry.register("odd-output", handler)

    harness.run()

    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "FAILED")


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(b"not json", id="not-json"),
        pytest.param(b"\xff\xfe", id="not-utf8"),
        pytest.param(
            b'{"active_attempt_id":"x","generation":1,"run_id":"x","schema_version":1}',
            id="bad-identifier",
        ),
    ],
)
def test_undecodable_attempt_record_is_recorded_failed_and_committed(record: bytes) -> None:
    harness = _Harness(_message("t1", "stop"))
    with pytest.raises(KeyboardInterrupt):
        harness.run()
    (key,) = [k for k in harness.kv.data if "attempt" in k[1]]
    harness.kv.data[key] = record
    harness.calls.clear()

    harness.restart_and_run()

    assert harness.calls == []
    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "FAILED")


# A handler result that is not a ToolExecutionResult with a model output


_BAD_RESULTS = [
    pytest.param(None, id="none"),
    pytest.param(ToolExecutionResult(success=True, output={"a": 1}, error=None), id="dict-output"),
    pytest.param(ToolExecutionResult(success=False, output=None, error="text"), id="text-error"),
]


def _register_returning(harness: _Harness, value: object, *, effectful: bool, name: str = "bad") -> None:
    def handler(*, tenant_id, run_id, payload, idempotency_key, execution_identity):
        harness.calls.append(name)
        if isinstance(value, BaseException):
            raise value
        return value

    if effectful:
        mark_background_task_declares_external_side_effects(handler)
        mark_background_task_external_effects_via_runtime_tool_invoker(handler)
    else:
        mark_background_task_without_external_side_effects(handler)
    harness.registry.register(name, handler)


def _outcome(harness: _Harness, task_id: str) -> str:
    return harness.kv.data[(_TENANT, f"task:{task_id}:result")].decode()


@pytest.mark.parametrize("value", _BAD_RESULTS)
@pytest.mark.parametrize("keyed", [False, True], ids=["keyless", "keyed"])
def test_bad_result_shape_of_a_harmless_handler_is_a_recorded_handler_fault(value: object, keyed: bool) -> None:
    overrides = {"idempotency_key": "same"} if keyed else {}
    harness = _Harness(_message("t1", "bad", **overrides), _message("t2", "bad", **overrides), _message("t3"))
    harness.ledger = InMemoryIdempotencyStore() if keyed else None
    _register_returning(harness, value, effectful=False)

    harness.run()

    assert harness.consumer.committed == 3
    assert [harness.kv.status(task) for task in ("t1", "t2", "t3")] == ["FAILED", "FAILED", "SUCCEEDED"]
    assert "handler result" in _outcome(harness, "t1")


@pytest.mark.parametrize("value", _BAD_RESULTS)
def test_bad_result_shape_of_an_effectful_handler_is_uncertain_and_never_rerun(value: object) -> None:
    harness = _Harness(
        _message("t1", "bad", idempotency_key="same"),
        _message("t2", "bad", idempotency_key="same"),
        _message("t3", "bad"),
    )
    harness.ledger = InMemoryIdempotencyStore()
    _register_returning(harness, value, effectful=True)

    harness.run()

    assert harness.consumer.committed == 3
    assert harness.calls == ["bad", "bad"]  # once for the key "same", once for the keyless t3
    for task in ("t1", "t2", "t3"):
        assert harness.kv.status(task) == "FAILED"
        assert "uncertain" in _outcome(harness, task)


@pytest.mark.parametrize("effectful", [False, True])
def test_cancelled_error_from_the_handler_is_a_handler_fault(effectful: bool) -> None:
    harness = _Harness(_message("t1", "bad"), _message("t2"))
    harness.ledger = InMemoryIdempotencyStore()
    _register_returning(harness, asyncio.CancelledError(), effectful=effectful)

    harness.run()

    assert harness.consumer.committed == 2
    assert harness.kv.status("t1") == "FAILED"


def test_no_ledger_for_an_effectful_task_names_the_configuration_fault() -> None:
    harness = _Harness(_message("t1", "bad"))
    _register_returning(harness, None, effectful=True)

    with pytest.raises(ValueError, match="Configuration fault: this worker has no idempotency store"):
        harness.run()

    assert harness.consumer.committed == 0


# A ledger entry that exists but cannot be used


def _sqlite_harness(tmp_path: Path) -> tuple[_Harness, str]:
    """t1 completes under the key "same"; t2 asks for the same key."""
    harness = _Harness(
        _message("t1", idempotency_key="same"),
        _message("t2", idempotency_key="same"),
        _message("t3"),
    )
    database = str(tmp_path / "ledger.db")
    harness.ledger = SQLiteIdempotencyStore(database)
    return harness, database


def _blob(pickled: bytes) -> str:
    return base64.b64encode(pickled).decode("ascii")


@pytest.mark.parametrize(
    ("column", "value"),
    [
        pytest.param("result_blob", _blob(b"garbage"), id="unpickling-error"),
        pytest.param("result_blob", _blob(b"cintergrax_no_such_module\nOutput\n."), id="moved-module"),
        pytest.param("result_blob", _blob(b"cbuiltins\nNoSuchOutput\n."), id="renamed-class"),
        pytest.param("result_blob", "not base64 !", id="bad-base64"),
        pytest.param("result_blob", _blob(b"N."), id="stored-none"),
        pytest.param("result_blob", None, id="no-blob"),
        pytest.param("schema_version", "tool_idempotency_ledger.v0", id="other-schema-version"),
        pytest.param("status", "finished", id="unknown-status"),
    ],
)
def test_unreadable_stored_result_is_an_uncertain_outcome_and_never_a_rerun(
    tmp_path: Path, column: str, value: str | None
) -> None:
    harness, database = _sqlite_harness(tmp_path)

    class _Corrupting(_PartitionConsumer):
        def commit(self) -> None:
            super().commit()
            if self.committed == 1:
                connection = sqlite3.connect(database)
                with connection:
                    connection.execute(f"UPDATE idempotency_ledger SET {column} = ?", (value,))
                connection.close()

    harness.consumer = _Corrupting(harness.consumer.messages)

    harness.run()

    assert harness.consumer.committed == 3
    assert harness.calls == ["ok", "ok"]  # t1 and t3; never again for "same"
    assert [harness.kv.status(task) for task in ("t1", "t2", "t3")] == ["SUCCEEDED", "FAILED", "SUCCEEDED"]
    assert "uncertain" in _outcome(harness, "t2")


def test_redis_ledger_reports_an_unreadable_result_by_type() -> None:
    with pytest.raises(IdempotencyStoredRecordUnreadableError):
        RedisIdempotencyStore._deserialize_result(_blob(b"garbage"))


def test_output_that_fails_to_serialize_in_any_way_is_a_handler_fault() -> None:
    class _Broken(BaseModel):
        def model_dump_json(self, **kwargs: object) -> str:
            raise RuntimeError("cannot serialize")

    harness = _Harness(_message("t1", "bad"), _message("t2"))
    _register_returning(harness, ToolExecutionResult(success=True, output=_Broken(), error=None), effectful=False)

    harness.run()

    assert (harness.consumer.committed, harness.kv.status("t1")) == (2, "FAILED")


def test_key_bound_to_another_operation_is_recorded_and_committed() -> None:
    harness = _Harness(_message("t1", idempotency_key="same"), _message("t2"))
    harness.ledger = InMemoryIdempotencyStore()
    claim = harness.ledger.claim(
        _TENANT,
        "ok:same",
        "other",
        60,
        InvocationOperationIdentity(tool_id="tool", operation_fingerprint="sha256:" + "f" * 64),
    ).claim
    assert claim is not None

    harness.run()

    assert harness.consumer.committed == 2
    assert harness.kv.status("t1") == "FAILED"
    assert harness.calls == ["ok"]


# Stored authority and index data


@pytest.mark.parametrize("run_id", ["x", "run_", "run_NOT-HEX"])
def test_terminal_record_with_a_non_canonical_run_id_is_recorded_and_committed(run_id: str) -> None:
    harness = _Harness(_message("t1"), _message("t2"))
    identities = harness.admission.identity_persistence
    persisted = identities.store_if_absent(_transport_ref(), mint_background_transport_identity())
    record = {
        "schema_version": terminal_persistence._TERMINAL_SCHEMA_VERSION,
        "tenant_id": _TENANT,
        "task_id": str(persisted.task_id),
        "run_id": run_id,
        "outcome": "completed",
        "reason": "completed",
        "recorded_at_utc": "2026-12-22T00:00:00+00:00",
    }
    harness.kv.data[(_TENANT, terminal_persistence._kv_storage_key(str(persisted.task_id)))] = json.dumps(
        record
    ).encode()

    harness.run()

    assert harness.consumer.committed == 2
    assert (harness.kv.status("t1"), harness.kv.status("t2")) == ("FAILED", "SUCCEEDED")
    assert harness.calls == ["ok"]


@pytest.mark.parametrize("updated_at", ['"soon"', "[1]"])
def test_bad_timestamp_in_the_task_index_does_not_hold_the_partition(updated_at: str) -> None:
    harness = _Harness(_message("t1"))
    index = f'[{{"task_id": "old", "updated_at_epoch": {updated_at}}}]'
    harness.kv.data[(_TENANT, "__intergrax_task_index_v1__")] = index.encode()

    harness.run()

    assert (harness.consumer.committed, harness.kv.status("t1")) == (1, "SUCCEEDED")


def test_broker_without_the_hook_keeps_writing_the_status_first() -> None:
    harness = _Harness()
    writes: list[str] = []
    harness.kv.fail_set = lambda key, value: writes.append(key) is not None
    worker = RabbitMQWorker(
        consumer=harness.consumer,
        registry=harness.registry,
        kv_store=harness.kv,
        identity_persistence=harness.admission.identity_persistence,
        causal_evidence_persistence=harness.evidence,
        attempt_lifecycle=harness.admission.attempt_lifecycle,
        execution_terminal=harness.admission.execution_terminal,
    )

    worker.process_message(raw_payload=_message())

    outcome_writes = [key for key in writes if key.startswith("task:t1:")]
    assert outcome_writes == ["task:t1:status", "task:t1:status", "task:t1:result"]


# A ledger condition that is not a property of one record


def test_redis_cluster_guard_holds_every_message_and_names_the_condition(caplog: pytest.LogCaptureFixture) -> None:
    class _GuardedLedger(InMemoryIdempotencyStore):
        def claim(self, *args: object, **kwargs: object):
            raise RedisClusterLegacyGuardError("cluster legacy guard refusal")

    harness = _Harness(*(_message(task, idempotency_key=task) for task in ("t1", "t2", "t3")))
    harness.ledger = _GuardedLedger()

    for _ in range(3):
        with pytest.raises(RedisClusterLegacyGuardError):
            harness.restart_and_run()

    assert harness.consumer.committed == 0
    assert harness.calls == []
    assert harness.kv.status("t1") != "FAILED"
    assert "RedisClusterLegacyGuardError" in caplog.text


# A task index record with an unreadable timestamp


@pytest.mark.parametrize("bad", ["corrupt", "", [1], {}, "nan"])
@pytest.mark.parametrize("older_than", [0, 10**9])
def test_purge_keeps_a_record_with_an_unreadable_timestamp(bad: object, older_than: int) -> None:
    message = _message("t1")
    harness = _Harness(message, _message("t2"), message)
    harness.run()
    key = (_TENANT, "__intergrax_task_index_v1__")
    rows = json.loads(harness.kv.data[key])
    for row in rows:
        if row["task_id"] == "t1":
            row["updated_at_epoch"] = bad
    harness.kv.data[key] = json.dumps(rows).encode()

    for _ in range(2):  # the second purge reads the index the first one saved
        purge_completed_tasks_from_index(harness.kv, tenant_id=_TENANT, provider="kafka", older_than_seconds=older_than)

    assert "t1" in [record.task_id for record in load_task_index(harness.kv, _TENANT)]
    assert harness.kv.status("t1") == "SUCCEEDED"


# An attempt record written by another version


@pytest.mark.parametrize("reason", ["x", ""])
def test_unknown_transition_reason_is_an_uncertain_outcome_and_never_a_rerun(reason: str) -> None:
    harness = _Harness(_message("t1"), _message("t2"))
    identities = harness.admission.identity_persistence
    persisted = identities.store_if_absent(_transport_ref(), mint_background_transport_identity())
    harness.admission.attempt_lifecycle.record_initial_attempt(
        tenant_id=_TENANT, run_id=persisted.run_id, attempt_id=persisted.attempt_id
    )
    [key] = [key for key, value in harness.kv.data.items() if b"transition_reason" in value]
    record = json.loads(harness.kv.data[key])
    record["transition_reason"] = reason
    harness.kv.data[key] = json.dumps(record, separators=(",", ":"), sort_keys=True).encode()

    harness.run()

    assert harness.consumer.committed == 2
    assert harness.calls == ["ok"]
    assert (harness.kv.status("t1"), harness.kv.status("t2")) == ("FAILED", "SUCCEEDED")
    assert "uncertain" in _outcome(harness, "t1")
