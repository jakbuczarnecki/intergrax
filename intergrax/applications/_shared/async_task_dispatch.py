# © Artur Czarnecki. All rights reserved.

"""Deferred Nexus task dispatch (ORCH-6.1)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from intergrax.applications._shared.async_task_index_protocol import AsyncTaskIndexProtocol

from intergrax.contracts.execution_identity import RunId, TaskId
from intergrax.contracts.execution_reconstruction import ExecutionReconstructionReader
from intergrax.runtime.human.escalation import reconstruct_stop
from intergrax.runtime.interactions.task_executor import TaskExecutor
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_state import TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AsyncTaskHandle:
    task_id: str
    status: str
    result: TaskResult | None = None
    error: str | None = None
    tenant_id: str | None = None


class InMemoryAsyncTaskIndex:
    """Lightweight async handle store for single-process hosts without a message bus."""

    def __init__(self) -> None:
        self._handles: dict[str, AsyncTaskHandle] = {}
        self._tasks: dict[str, asyncio.Task[TaskResult]] = {}

    def get(self, task_id: str) -> AsyncTaskHandle | None:
        return self._handles.get(task_id)

    async def enqueue(self, runner: UnifiedTaskRunner, task: Task) -> AsyncTaskHandle:
        task_id = task.task_id
        self._handles[task_id] = AsyncTaskHandle(task_id=task_id, status="pending", tenant_id=task.tenant_id)

        async def _run() -> TaskResult:
            self._handles[task_id] = AsyncTaskHandle(task_id=task_id, status="running", tenant_id=task.tenant_id)
            try:
                result = await runner.run_task(task)
            except Exception as exc:
                self._handles[task_id] = AsyncTaskHandle(
                    task_id=task_id,
                    status="failed",
                    error=f"{exc.__class__.__name__}: {exc}",
                    tenant_id=task.tenant_id,
                )
                raise
            self._handles[task_id] = AsyncTaskHandle(
                task_id=task_id,
                status=result.state.value,
                result=result,
                tenant_id=task.tenant_id,
            )
            return result

        self._tasks[task_id] = asyncio.create_task(_run())
        return self._handles[task_id]

    async def enqueue_task_executor(self, executor: TaskExecutor, task: Task) -> AsyncTaskHandle:
        task_id = task.task_id
        self._handles[task_id] = AsyncTaskHandle(task_id=task_id, status="pending", tenant_id=task.tenant_id)

        async def _run() -> TaskResult:
            self._handles[task_id] = AsyncTaskHandle(task_id=task_id, status="running", tenant_id=task.tenant_id)
            try:
                result = await executor.execute(task)
            except Exception as exc:
                self._handles[task_id] = AsyncTaskHandle(
                    task_id=task_id,
                    status="failed",
                    error=f"{exc.__class__.__name__}: {exc}",
                    tenant_id=task.tenant_id,
                )
                raise
            self._handles[task_id] = AsyncTaskHandle(
                task_id=task_id,
                status=result.state.value,
                result=result,
                tenant_id=task.tenant_id,
            )
            return result

        self._tasks[task_id] = asyncio.create_task(_run())
        return self._handles[task_id]

    def clear_for_tests(self) -> None:
        self._handles.clear()
        self._tasks.clear()


_DEFAULT_INDEX = InMemoryAsyncTaskIndex()


async def run_async(
    runner: UnifiedTaskRunner,
    task: Task,
    *,
    index: AsyncTaskIndexProtocol | InMemoryAsyncTaskIndex | None = None,
) -> dict[str, Any]:
    """Enqueue a Nexus task without blocking the caller."""
    store = index or _DEFAULT_INDEX
    handle = await store.enqueue(runner, task)
    return {
        "task_id": handle.task_id,
        "status": handle.status,
        "async": True,
    }


async def run_async_task_executor(
    executor: TaskExecutor,
    task: Task,
    *,
    index: AsyncTaskIndexProtocol | InMemoryAsyncTaskIndex | None = None,
) -> dict[str, Any]:
    """Enqueue a task through canonical host execution without blocking the caller."""
    store = index or _DEFAULT_INDEX
    handle = await store.enqueue_task_executor(executor, task)
    return {
        "task_id": handle.task_id,
        "status": handle.status,
        "async": True,
    }


async def get_async_status(
    task_id: str,
    *,
    index: AsyncTaskIndexProtocol | InMemoryAsyncTaskIndex | None = None,
    tenant_id: str | None = None,
    reconstruction_reader: ExecutionReconstructionReader | None = None,
) -> dict[str, Any]:
    """Status of an async handle; with ``tenant_id`` only that tenant's handles are visible.

    A run that stopped without completing also carries a read-only ``stop`` trace.
    """
    store = index or _DEFAULT_INDEX
    handle = store.get(task_id)
    if handle is None or (tenant_id is not None and handle.tenant_id != tenant_id):
        return {"task_id": task_id, "status": "not_found"}
    payload: dict[str, Any] = {
        "task_id": handle.task_id,
        "status": handle.status,
    }
    if handle.error:
        payload["error"] = handle.error
    if handle.result is not None:
        payload["state"] = handle.result.state.value
        payload["answer"] = handle.result.answer
    stopped = handle.status == "failed" if handle.result is None else handle.result.state is not TaskState.COMPLETED
    if stopped:
        payload["stop"] = _stop_report(reconstruction_reader, handle)
    return payload


def _not_reconstructable(*limitations: str) -> dict[str, Any]:
    return {"reconstructable": False, "reason": None, "chain": [], "limitations": list(limitations)}


def _stop_report(reader: ExecutionReconstructionReader | None, handle: AsyncTaskHandle) -> dict[str, Any]:
    """Why the run stopped, read from recorded history only; never resumes or repeats anything."""
    if reader is None:
        return _not_reconstructable("no execution reconstruction reader is configured")
    run_id = None if handle.result is None else handle.result.run_id
    if not handle.tenant_id or not run_id:
        return _not_reconstructable("the tenant or run identity of this task is not known")
    try:
        reconstruction = reader.reconstruct_execution(handle.tenant_id, TaskId(handle.task_id), RunId(run_id))
        owners = {reconstruction.tenant_id, *(item.event.tenant_id for item in reconstruction.positioned_events)}
        if owners != {handle.tenant_id}:
            return _not_reconstructable("recorded history does not belong to the tenant of this task")
        reason, chain, limitations = reconstruct_stop(reconstruction)
    except Exception as exc:
        _LOG.warning("stop reconstruction failed for task %s", handle.task_id, exc_info=True)
        return _not_reconstructable(f"execution history could not be read: {exc.__class__.__name__}")
    if reason is None:
        return _not_reconstructable(*limitations)
    return {
        "reconstructable": True,
        "reason": reason.value,
        "chain": [
            {"event_id": event.event_id, "event_type": event.event_type.value, "node_id": event.node_id}
            for event in chain
        ],
        "limitations": list(limitations),
    }
