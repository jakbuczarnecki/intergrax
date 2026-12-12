# © Artur Czarnecki. All rights reserved.

"""T-IGX-203-A (EX-D7-03): durable producers carry the real caller identity or fail closed."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from intergrax.fastapi_core.execution.models import ExecutionRequest
from intergrax.queueing.contracts.task_queue import TaskExecutionIdentity, TaskHandle
from intergrax.runtime.governance.active_governed_execution_task import (
    bind_governed_execution_task,
    reset_governed_execution_task,
)
from intergrax.runtime.task.queued_host_task_execution_adapter import QueuedHostTaskExecutionAdapter
from intergrax.runtime.vendor_knowledge.sync_jobs import (
    VendorKnowledgeSyncScheduler,
    decode_vendor_knowledge_sync_job,
)
from intergrax.tools.providers.message_bus.contracts import MessageBusEnqueueInput
from intergrax.tools.providers.message_bus.service import message_bus_enqueue
from intergrax.tools.registry.wiring import ToolWiringContext

pytestmark = [pytest.mark.unit]


def _queue() -> MagicMock:
    queue = MagicMock()
    queue.enqueue.return_value = TaskHandle(task_id="q-1", provider="fake", tenant_id="t-1")
    return queue


@pytest.mark.asyncio
async def test_queued_host_adapter_carries_request_caller() -> None:
    queue, runs = _queue(), MagicMock()
    await QueuedHostTaskExecutionAdapter(queue, runs).start_execution(
        ExecutionRequest(
            run_id="r-1", tenant_id="t-1", user_id="user-1", input_payload={}, metadata={"request_id": "req-1"}
        )
    )
    assert queue.enqueue.call_args.args[0].identity == TaskExecutionIdentity(principal_id="user-1", trace_id="req-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", [None, "", "  "])
async def test_queued_host_adapter_fails_closed_without_caller(user_id: str | None) -> None:
    queue, runs = _queue(), MagicMock()
    await QueuedHostTaskExecutionAdapter(queue, runs).start_execution(
        ExecutionRequest(run_id="r-1", tenant_id="t-1", user_id=user_id, input_payload={})
    )
    queue.enqueue.assert_not_called()
    assert runs.mark_failed.call_args.kwargs["error_message"] == "producer_identity_required"


def test_vendor_sync_identity_survives_continuation_and_recovery() -> None:
    queue = _queue()
    scheduler = VendorKnowledgeSyncScheduler(task_queue=queue)
    scheduler.enqueue_incremental(
        tenant_id="t-1",
        binding_id="b-1",
        operation_id="o-1",
        run_id="r-1",
        principal_id="user-1",
        trace_id="req-1",
    )
    job = decode_vendor_knowledge_sync_job(queue.enqueue.call_args.args[0].payload)
    scheduler.enqueue_continuation(parent_job=job, run_id="r-1", trigger_delivery_id="d" * 64)
    scheduler.enqueue_recovery(interrupted_job=job, run_id="r-1")

    expected = TaskExecutionIdentity(principal_id="user-1", trace_id="req-1")
    assert [call.args[0].identity for call in queue.enqueue.call_args_list] == [expected] * 3


def test_vendor_sync_job_without_origin_principal_fails_closed() -> None:
    queue = _queue()
    scheduler = VendorKnowledgeSyncScheduler(task_queue=queue)
    legacy = decode_vendor_knowledge_sync_job(
        b'{"schema_version":"vendor_knowledge.sync_job.v1","tenant_id":"t-1","binding_id":"b-1",'
        b'"operation_id":"o-1","mode":"incremental","restart":false,"page_size":10,"recovery_attempt":0}'
    )
    with pytest.raises(RuntimeError, match="producer_identity_required"):
        scheduler.enqueue_continuation(parent_job=legacy, run_id="r-1", trigger_delivery_id="d" * 64)
    with pytest.raises(RuntimeError, match="producer_identity_required"):
        scheduler.enqueue_recovery(interrupted_job=legacy, run_id="r-1")
    queue.enqueue.assert_not_called()


def _enqueue_input() -> MessageBusEnqueueInput:
    return MessageBusEnqueueInput(tenant_id="t-1", run_id="r-1", task_name="x", payload_base64="eA==")


def test_message_bus_carries_governed_task_principal() -> None:
    queue = _queue()
    token = bind_governed_execution_task(SimpleNamespace(tenant_id="t-1", user_id="user-1"))
    try:
        message_bus_enqueue(ToolWiringContext(message_bus=queue), _enqueue_input())
    finally:
        reset_governed_execution_task(token)
    assert queue.enqueue.call_args.args[0].identity == TaskExecutionIdentity(principal_id="user-1")


@pytest.mark.parametrize("task", [None, SimpleNamespace(tenant_id="other", user_id="user-1")])
def test_message_bus_fails_closed_without_caller_of_that_tenant(task: SimpleNamespace | None) -> None:
    queue = _queue()
    token = bind_governed_execution_task(task)
    try:
        with pytest.raises(RuntimeError, match="producer_identity_required"):
            message_bus_enqueue(ToolWiringContext(message_bus=queue), _enqueue_input())
    finally:
        reset_governed_execution_task(token)
    queue.enqueue.assert_not_called()
