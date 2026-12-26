# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Partial result snapshots for long-running tasks (§26, J.5)."""

from __future__ import annotations

import logging
import traceback
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.runtime_checkpoint import UaepStepOutput
from intergrax.runtime.task.task_state import TaskState

logger = logging.getLogger(__name__)

_PAUSED_STATES = frozenset(
    {
        TaskState.WAITING_FOR_HUMAN.value,
        TaskState.WAITING_FOR_RESOURCES.value,
        TaskState.NEEDS_MORE_INFORMATION.value,
    }
)


class PartialResultSnapshot(BaseModel):
    """Serializable partial progress captured at a checkpoint."""

    checkpoint_id: str
    progress_message: str
    task_state: str
    created_at_utc: str
    uaep_step_index: int | None = None
    uaep_step_id: str | None = None
    last_step_summary: str | None = None
    partial_payload: dict[str, Any] = Field(default_factory=dict)
    schema_version: str = "partial_result.v1"


def partial_result_from_checkpoint(checkpoint: TaskCheckpoint) -> PartialResultSnapshot:
    runtime = checkpoint.runtime
    partial_payload: dict[str, Any] = {}
    last_step_summary: str | None = None
    uaep_step_index: int | None = None
    uaep_step_id: str | None = None

    if runtime is not None:
        uaep_step_index = runtime.uaep_step_index
        uaep_step_id = runtime.uaep_step_id
        if runtime.last_step_output:
            last_output = runtime.last_step_output
            if isinstance(last_output, UaepStepOutput):
                last_step_summary = last_output.summary or None
                partial_payload["last_step_output"] = last_output.model_dump()
            elif isinstance(last_output, dict):
                last_step_summary = str(last_output.get("summary") or "") or None
                partial_payload["last_step_output"] = dict(last_output)
        if runtime.prior_node_outputs:
            partial_payload["prior_node_outputs"] = dict(runtime.prior_node_outputs)
        if runtime.graph_node_id:
            partial_payload["graph_node_id"] = runtime.graph_node_id
        if runtime.plan_id:
            partial_payload["plan_id"] = runtime.plan_id
        if runtime.graph_id:
            partial_payload["graph_id"] = runtime.graph_id

    return PartialResultSnapshot(
        checkpoint_id=checkpoint.checkpoint_id,
        progress_message=checkpoint.progress_message,
        task_state=checkpoint.task_state.value,
        created_at_utc=checkpoint.created_at_utc,
        uaep_step_index=uaep_step_index,
        uaep_step_id=uaep_step_id,
        last_step_summary=last_step_summary,
        partial_payload=partial_payload,
    )


def _snapshot_validation_summary(error: ValidationError) -> str:
    """Name the failing fields and error types only; snapshot values never leave the store."""
    details = ", ".join(
        f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['type']}"
        for item in error.errors(include_url=False, include_context=False, include_input=False)
    )
    return f"task_snapshot_invalid ({error.error_count()}): {details}"


def build_task_progress_view(
    *,
    task_id: str,
    tenant_id: str,
    checkpoints: list[TaskCheckpoint],
) -> dict[str, Any]:
    """Aggregate checkpoint history into a debug/lab progress view."""
    partial_results = [partial_result_from_checkpoint(row) for row in checkpoints]
    latest_checkpoint = checkpoints[-1] if checkpoints else None
    latest_partial = partial_results[-1] if partial_results else None

    task_state = TaskState.CREATED.value
    progress_message = ""
    resume_token: str | None = None
    checkpoint_id: str | None = None
    notify_channel: str | None = None
    human_request_expires_at: str | None = None
    task_snapshot_error: str | None = None

    if latest_checkpoint is not None:
        task_state = latest_checkpoint.task_state.value
        progress_message = latest_checkpoint.progress_message
        resume_token = latest_checkpoint.resume_token
        checkpoint_id = latest_checkpoint.checkpoint_id
        notify_channel = latest_checkpoint.notify_channel
        from intergrax.runtime.task.task import Task

        try:
            task = Task.model_validate(latest_checkpoint.task_snapshot)
        except ValidationError as error:
            task_snapshot_error = _snapshot_validation_summary(error)
        except TypeError as error:  # some field validators raise it, and pydantic does not wrap it
            task_snapshot_error = "task_snapshot_invalid: TypeError"
            # The message may quote the stored value, so only the place is logged.
            frame = traceback.extract_tb(error.__traceback__)[-1]
            logger.warning(
                "checkpoint %s has an unreadable task snapshot: TypeError raised in %s (line %s)",
                latest_checkpoint.checkpoint_id,
                frame.name,
                frame.lineno,
            )
        else:
            human_request_expires_at = task.runtime.governance.human_request_expires_at
            if not progress_message:
                progress_message = task.runtime.orchestration.progress_message

    return {
        "task_id": task_id,
        "tenant_id": tenant_id,
        "task_state": task_state,
        "progress_message": progress_message,
        "resume_token": resume_token,
        "checkpoint_id": checkpoint_id,
        "notify_channel": notify_channel,
        "human_request_expires_at": human_request_expires_at,
        "task_snapshot_valid": task_snapshot_error is None,
        "task_snapshot_error": task_snapshot_error,
        "is_paused": task_state in _PAUSED_STATES,
        "partial_results": partial_results,
        "latest_partial_result": latest_partial,
        "checkpoint_count": len(checkpoints),
    }
