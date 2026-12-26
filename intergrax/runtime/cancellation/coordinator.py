# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Cooperative task cancellation helpers (§42.26, Phase G.8)."""

from __future__ import annotations

from typing import Any

from intergrax.runtime.execution.checkpoint_execution_graph_bridge import ExecutionGraph, ExecutionNodeStatus
from intergrax.runtime.task.task import Task
from intergrax.utils.cooperative_cancellation import (
    CooperativeCancellationAbort,
    cooperative_delay_seconds,
)
from intergrax.utils.time_provider import SystemTimeProvider

CANCELLATION_REQUESTED_KEY = "cancellation_requested"
CANCELLATION_REASON_KEY = "cancellation_reason"

__all__ = [
    "CANCELLATION_REASON_KEY",
    "CANCELLATION_REQUESTED_KEY",
    "CancellationCoordinator",
    "CooperativeCancellationAbort",
    "cooperative_delay_seconds",
]


class CancellationCoordinator:
    """Request, detect and clear cooperative cancellation signals on tasks."""

    @staticmethod
    def is_requested(metadata: dict[str, Any]) -> bool:
        return bool(metadata.get(CANCELLATION_REQUESTED_KEY))

    @staticmethod
    def request(task: Task, *, reason: str = "") -> None:
        task.metadata[CANCELLATION_REQUESTED_KEY] = True
        if reason:
            task.metadata[CANCELLATION_REASON_KEY] = reason
        CancellationCoordinator.close_wait(task)
        task.sync_metadata()

    @staticmethod
    def close_wait(task: Task) -> bool:
        """Expire an unanswered human wait so a later approval is refused; the request is kept."""
        gov = task.runtime.governance
        request = gov.human_request
        if request is None:
            return False
        resolution = gov.hitl_resolution
        if resolution is not None and resolution.human_request_id == request.request_id:
            return False
        if request.timeout_seconds is None:
            gov.human_request = request.model_copy(update={"timeout_seconds": 1})
        gov.human_request_expires_at = SystemTimeProvider.utc_now().isoformat()
        return True

    @staticmethod
    def clear(task: Task) -> None:
        task.metadata.pop(CANCELLATION_REQUESTED_KEY, None)
        task.metadata.pop(CANCELLATION_REASON_KEY, None)
        task.sync_metadata()

    @staticmethod
    def propagate(source: dict[str, Any], target: dict[str, Any]) -> None:
        if not CancellationCoordinator.is_requested(source):
            return
        target[CANCELLATION_REQUESTED_KEY] = True
        reason = source.get(CANCELLATION_REASON_KEY)
        if reason:
            target[CANCELLATION_REASON_KEY] = reason

    @staticmethod
    def mark_pending_graph_nodes_cancelled(graph: ExecutionGraph) -> list[str]:
        cancelled_ids: list[str] = []
        for node in graph.nodes:
            if node.status in (ExecutionNodeStatus.PENDING, ExecutionNodeStatus.RUNNING):
                # A node that was running may have caused an effect; keep that visible.
                if node.status is ExecutionNodeStatus.RUNNING:
                    node.metadata["cancelled_in_flight"] = True
                node.status = ExecutionNodeStatus.SKIPPED
                node.metadata["cancelled"] = True
                cancelled_ids.append(node.node_id)
        return cancelled_ids

    @staticmethod
    def clear_checkpoint_state(task: Task) -> None:
        """Stub cleanup after cancel — drop resume pointers without deleting store rows."""
        task.runtime.orchestration.checkpoint_id = None
        task.runtime.orchestration.resume_token = None
        task.runtime.orchestration.progress_message = ""
        task.options.long_running.resume_token = None
        task.sync_metadata()
