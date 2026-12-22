# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from typing import Any

from intergrax.contracts.execution_identity import (
    RunId,
    mint_task_id,
    validate_run_id,
)
from intergrax.fastapi_core.execution.models import ExecutionRequest
from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.identity_authority import default_execution_identity_authority
from intergrax.runtime.task.task import Task, TaskContext, TaskResult
from intergrax.runtime.task.task_metadata_bridge import caller_metadata_mapping

TASK_PAYLOAD_VERSION = 1


def new_run_id() -> RunId:
    """Harness/eval legacy alias — delegates to canonical authority; not for HTTP/MCP intake."""
    return default_execution_identity_authority.mint_run_identity()


def task_from_runtime_request(
    runtime_req: RuntimeRequest,
    *,
    tenant_id: str,
    user_id: str,
    capability: str | None = None,
) -> Task:
    """Build a Nexus Task from a RuntimeRequest (HTTP / eval intake)."""
    cap = capability or runtime_req.metadata.get("capability")
    flat_metadata = {
        "source": "runtime_request",
        "runtime_metadata": dict(runtime_req.metadata),
        **dict(runtime_req.metadata),
    }
    return Task(
        task_id=runtime_req.task_id,
        tenant_id=tenant_id,
        user_id=user_id,
        session_id=runtime_req.session_id,
        agent_id=runtime_req.agent_id,
        message=runtime_req.message or "",
        context=TaskContext(capability=cap),
        metadata=flat_metadata,
    )


class TaskIdentityMismatchError(ValueError):
    """A serialized task names an identity other than the authoritative one."""


def require_task_identity(task: Task, *, tenant_id: str | None, user_id: str | None) -> None:
    """A serialized task may only name the authoritative tenant and user; unknown identity refuses."""
    if not tenant_id or task.tenant_id != tenant_id:
        raise TaskIdentityMismatchError("tenant mismatch between task payload and authenticated identity")
    if not user_id or task.user_id != user_id:
        raise TaskIdentityMismatchError("user mismatch between task payload and authenticated identity")


def task_from_execution_request(
    request: ExecutionRequest,
    *,
    execution_identity: BackgroundExecutionIdentity | None = None,
) -> Task:
    """Deserialize Task from FastAPI Core ExecutionRequest payload."""
    payload = request.input_payload or {}
    task_payload = payload.get("task")
    if isinstance(task_payload, dict):
        task = Task.model_validate(task_payload)
        require_task_identity(
            task,
            tenant_id=execution_identity.tenant_id if execution_identity is not None else request.tenant_id,
            user_id=request.user_id,
        )
        if execution_identity is not None:
            return task.model_copy(update={"task_id": execution_identity.task_id})
        return task

    message = str(payload.get("message", ""))
    capability = payload.get("capability")
    agent_id = payload.get("agent_id")
    session_id = payload.get("session_id")

    return Task(
        task_id=(execution_identity.task_id if execution_identity is not None else mint_task_id()),
        tenant_id=(execution_identity.tenant_id if execution_identity is not None else request.tenant_id),
        user_id=request.user_id or "",
        session_id=str(session_id) if session_id else None,
        agent_id=str(agent_id) if agent_id else None,
        message=message,
        context=TaskContext(
            capability=str(capability) if capability else None,
        ),
        metadata=caller_metadata_mapping(payload.get("metadata")),
    )


def task_to_execution_payload(task: Task) -> dict[str, Any]:
    """Serialize Task for RunService / worker dispatch."""
    return {
        "version": TASK_PAYLOAD_VERSION,
        "task": task.model_dump(mode="json"),
    }


def task_result_to_payload(result: TaskResult) -> dict[str, Any]:
    """Serialize TaskResult for RunStore.result_payload."""
    result.sync_metadata()
    payload: dict[str, Any] = {
        "task_id": result.task_id,
        "run_id": result.run_id,
        "state": result.state.value,
        "answer": result.answer,
        "agent_id": result.agent_id,
        "metadata": dict(result.metadata),
        "summary": result.summary.model_dump(mode="json"),
    }
    if result.execution_result is not None:
        payload["execution_result"] = result.execution_result.model_dump(mode="json")
    return payload


def runtime_request_with_run_id(request: RuntimeRequest, run_id: RunId) -> RuntimeRequest:
    """Return RuntimeRequest with an updated canonical run_id (execute boundary field)."""
    validated_run_id = validate_run_id(run_id)
    return RuntimeRequest(
        agent_id=request.agent_id,
        user_id=request.user_id,
        session_id=request.session_id,
        message=request.message,
        task_id=request.task_id,
        run_id=validated_run_id,
        attachments=list(request.attachments),
        workspace_id=request.workspace_id,
        tenant_id=request.tenant_id,
        metadata=dict(request.metadata),
        declarative_hitl_grant=request.declarative_hitl_grant,
        instructions=request.instructions,
        history_compression_strategy=request.history_compression_strategy,
        max_output_tokens=request.max_output_tokens,
    )
