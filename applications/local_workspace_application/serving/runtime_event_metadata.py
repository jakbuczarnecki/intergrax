# © Artur Czarnecki. All rights reserved.

"""Safe runtime TOOL_* event summary for LKW HTTP responses (LKW-PF1A).

The store reads, TOOL_* aggregation and redaction are runtime-owned
(``intergrax.runtime.events.tool_event_summary``, FRZ-BND-06); this module derives the candidate run ids from
the task result and attaches the summary to the response metadata.
"""

from __future__ import annotations

from typing import Any

from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
from intergrax.runtime.events.tool_event_summary import RUNTIME_EVENT_SUMMARY_KEY, read_tool_event_summary
from intergrax.runtime.task.task import TaskResult


def _task_run_id_candidates(task_result: TaskResult) -> set[str]:
    candidates = {task_result.task_id}
    if task_result.run_id:
        candidates.add(task_result.run_id)

    metadata = task_result.metadata or {}
    app_summary = metadata.get("application_run_summary.v1") or metadata.get("application_run_summary")
    if isinstance(app_summary, dict):
        for invocation in app_summary.get("agent_invocations") or []:
            if not isinstance(invocation, dict):
                continue
            agent_run_id = invocation.get("run_id")
            if isinstance(agent_run_id, str) and agent_run_id.strip():
                candidates.add(agent_run_id.strip())

    return candidates


def attach_runtime_event_summary_metadata(
    metadata: dict[str, Any],
    *,
    task_result: TaskResult,
    runtime_event_persistence: RuntimeEventPersistence | None,
    tenant_id: str,
) -> dict[str, Any]:
    """Attach curated ``runtime_event_summary.v1`` derived from platform runtime events."""
    metadata[RUNTIME_EVENT_SUMMARY_KEY] = read_tool_event_summary(
        runtime_event_persistence,
        task_id=task_result.task_id,
        run_id=task_result.run_id or "",
        candidate_run_ids=_task_run_id_candidates(task_result),
        tenant_id=tenant_id,
    )
    return metadata
