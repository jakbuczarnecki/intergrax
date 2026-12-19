# © Artur Czarnecki. All rights reserved.

"""TaskExecutionRegistry handler for LKW background ingest (LKW.4D / LKW.4E)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from typing import Protocol

from intergrax.contracts.execution_identity import AttemptId, RunId
from intergrax.queueing.contracts.task_queue import TaskExecutionIdentity, TaskRequest, TaskStatus
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_declares_external_side_effects,
    mark_background_task_external_effects_via_runtime_tool_invoker,
)
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.background_execution.identity_admission import (
    assert_handler_run_id_matches_identity,
)
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task import TaskResult as RuntimeTaskResult
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel, Field

from local_workspace_application.background_ingest.contracts import (
    LKW_BACKGROUND_INGEST_TASK_NAME,
    background_ingest_idempotency_key,
    decode_background_ingest_job,
)
from local_workspace_application.background_ingest.handler import (
    LKW_BACKGROUND_INGEST_AGENT_ID,
    handle_background_ingest_task_request,
)


class BackgroundIngestTaskRunner(Protocol):
    async def run_task(
        self,
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
    ) -> RuntimeTaskResult: ...


class BackgroundIngestReportSink(Protocol):
    """Where the ingest report goes; the implementation owns its TTL."""

    def require_retention(self, tenant_id: str) -> None: ...

    def write_ingest_report(
        self,
        *,
        identity: BackgroundExecutionIdentity,
        workspace_id: str,
        agent_id: str,
        report: bytes,
    ) -> None: ...


class BackgroundIngestWorkerOutput(BaseModel):
    """Worker handler output returned through Tier-0 queue plane."""

    answer: str | None = None
    agent_id: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)
    schema_version: str = "lkw.background_ingest_worker.v1"


def _run_coro_sync(coro: object) -> object:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)  # type: ignore[arg-type]

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def make_background_ingest_worker_handler(
    runner: BackgroundIngestTaskRunner,
    report_sink: BackgroundIngestReportSink,
):
    """Build a TaskExecutionRegistry handler for ``lkw.background_ingest.v1``."""

    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None = None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[BackgroundIngestWorkerOutput]:
        try:
            job = decode_background_ingest_job(payload)
            if job.tenant_id != tenant_id:
                return ToolExecutionResult.fail(
                    "background_ingest_tenant_mismatch",
                    "background_ingest_tenant_mismatch",
                )
            if execution_identity.tenant_id != tenant_id:
                return ToolExecutionResult.fail(
                    "background_ingest_tenant_mismatch",
                    "background_ingest_tenant_mismatch",
                )
            if job.tenant_id != execution_identity.tenant_id:
                return ToolExecutionResult.fail(
                    "background_ingest_tenant_mismatch",
                    "background_ingest_tenant_mismatch",
                )
            assert_handler_run_id_matches_identity(
                handler_run_id=run_id,
                execution_identity=execution_identity,
            )
            # Refuse before the ingest effects: a report that can never expire must not exist.
            report_sink.require_retention(execution_identity.tenant_id)
            resolved_idempotency = idempotency_key or background_ingest_idempotency_key(job)
            request = TaskRequest(
                tenant_id=tenant_id,
                run_id=run_id,
                task_name=LKW_BACKGROUND_INGEST_TASK_NAME,
                payload=payload,
                idempotency_key=resolved_idempotency,
                # Carry the identity the handler already holds and validated above; never mint one.
                identity=TaskExecutionIdentity(
                    task_id=execution_identity.task_id,
                    run_id=execution_identity.run_id,
                    attempt_id=execution_identity.attempt_id,
                    execution_id=execution_identity.execution_id,
                ),
            )
            queue_result = _run_coro_sync(
                handle_background_ingest_task_request(
                    request,
                    runner,
                    task_id=execution_identity.task_id,
                    run_id=execution_identity.run_id,
                    attempt_id=execution_identity.attempt_id,
                ),
            )
            if queue_result.status != TaskStatus.SUCCEEDED:
                message = queue_result.error_message or queue_result.status.value
                return ToolExecutionResult.fail("background_ingest_failed", message)

            decoded: dict[str, object] = {}
            if queue_result.output:
                parsed = json.loads(queue_result.output.decode("utf-8"))
                if isinstance(parsed, dict):
                    decoded = parsed

            # A failed write fails the job: success means the report is stored with its TTL.
            report_sink.write_ingest_report(
                identity=execution_identity,
                workspace_id=job.workspace_id,
                agent_id=str(decoded.get("agent_id") or LKW_BACKGROUND_INGEST_AGENT_ID),
                report=queue_result.output or b"{}",
            )

            return ToolExecutionResult.ok(
                BackgroundIngestWorkerOutput(
                    answer=str(decoded.get("answer") or ""),
                    agent_id=str(decoded.get("agent_id") or "") or None,
                    metadata=dict(decoded.get("metadata") or {}),
                )
            )
        except Exception as exc:  # noqa: BLE001 - worker plane normalizes failures
            return ToolExecutionResult.fail(type(exc).__name__, str(exc))

    # The ingest agent runs on the host execution; its tools go through RuntimeToolInvoker.
    mark_background_task_declares_external_side_effects(handler)
    return mark_background_task_external_effects_via_runtime_tool_invoker(handler)


def register_background_ingest_worker_handler(
    registry: TaskExecutionRegistry,
    runner: BackgroundIngestTaskRunner,
    report_sink: BackgroundIngestReportSink,
    *,
    logical_task_name: str = LKW_BACKGROUND_INGEST_TASK_NAME,
) -> None:
    registry.register(logical_task_name, make_background_ingest_worker_handler(runner, report_sink))
