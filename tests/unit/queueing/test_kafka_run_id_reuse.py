# © Artur Czarnecki. All rights reserved.

"""A run id names one submission of a tenant: a repeat never resets a settled task."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.integrations.providers.message_bus.kafka.config import KafkaIntegrationConfig
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.kafka.kafka_task_queue import KafkaTaskQueue
from tests.unit.integrations.providers.message_bus.test_kafka import InMemoryKVStore

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _request(*, tenant_id: str = "tenant-a", task_name: str = "task", payload: bytes = b"one") -> TaskRequest:
    return TaskRequest(tenant_id=tenant_id, run_id="run-1", task_name=task_name, payload=payload)


def _queue() -> tuple[KafkaTaskQueue, MagicMock, InMemoryKVStore]:
    producer, kv = MagicMock(), InMemoryKVStore()
    return KafkaTaskQueue(producer=producer, config=KafkaIntegrationConfig(), kv_store=kv), producer, kv


def _settle(kv: InMemoryKVStore, status: TaskStatus) -> None:
    kv.set("tenant-a", "task:run-1:status", status.value.encode("utf-8"))


@pytest.mark.parametrize("status", [TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.DEAD_LETTERED])
def test_a_repeat_of_a_settled_run_id_returns_the_task_unchanged(status: TaskStatus) -> None:
    queue, producer, kv = _queue()
    first = queue.enqueue(_request())
    _settle(kv, status)

    assert queue.enqueue(_request()) == first
    assert queue.get_status(first) == status
    producer.publish.assert_called_once()


@pytest.mark.parametrize("other", [_request(payload=b"two"), _request(task_name="other")], ids=["payload", "name"])
@pytest.mark.parametrize("status", [TaskStatus.PENDING, TaskStatus.SUCCEEDED])
def test_a_used_run_id_refuses_another_submission(other: TaskRequest, status: TaskStatus) -> None:
    queue, producer, kv = _queue()
    handle = queue.enqueue(_request())
    _settle(kv, status)

    with pytest.raises(ValueError, match="kafka_task_queue_run_id_reused"):
        queue.enqueue(other)

    assert queue.get_status(handle) == status
    producer.publish.assert_called_once()


def test_another_tenant_may_use_the_same_run_id() -> None:
    queue, producer, _ = _queue()
    queue.enqueue(_request())

    queue.enqueue(_request(tenant_id="tenant-b", payload=b"two"))

    assert producer.publish.call_count == 2


def test_an_enqueue_that_raised_is_published_again_by_its_repeat() -> None:
    queue, producer, _ = _queue()
    producer.publish.side_effect = [RuntimeError("no delivery report"), None]
    with pytest.raises(RuntimeError):
        queue.enqueue(_request())

    handle = queue.enqueue(_request())

    assert queue.get_status(handle) == TaskStatus.PENDING
    assert producer.publish.call_count == 2


def test_a_repeat_does_not_set_a_running_task_back_to_pending() -> None:
    queue, _, kv = _queue()
    handle = queue.enqueue(_request())
    _settle(kv, TaskStatus.RUNNING)

    queue.enqueue(_request())

    assert queue.get_status(handle) == TaskStatus.RUNNING


def test_a_settled_task_without_a_recorded_submission_is_not_reset() -> None:
    queue, producer, kv = _queue()
    _settle(kv, TaskStatus.SUCCEEDED)

    assert queue.enqueue(_request()) == TaskHandle(task_id="run-1", provider="kafka", tenant_id="tenant-a")
    producer.publish.assert_not_called()
    assert kv.get("tenant-a", "task:run-1:submission") is None


def test_a_purged_run_id_is_free_again() -> None:
    queue, producer, kv = _queue()
    handle = queue.enqueue(_request())
    queue.cancel(handle)
    assert queue.purge_completed("tenant-a") == 1

    queue.enqueue(_request(payload=b"two"))

    assert queue.get_status(handle) == TaskStatus.PENDING
    assert producer.publish.call_count == 2
