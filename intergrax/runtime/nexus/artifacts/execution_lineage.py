# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Lineage of an artifact written now, taken from the writer's active execution identity.

An identity is never invented: attempt and execution are stamped only when the active identity
belongs to the run the artifact is written for. An artifact without them never resolves as a
receipt (IIS-W6-07).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from intergrax.contracts.artifact_ref import ArtifactLineage
from intergrax.contracts.execution_identity import (
    peek_active_execution_id,
    peek_active_execution_identity,
    peek_active_execution_task_id,
)

# Execution ids stamped on artifacts written inside the current collection scope (child work included).
_WRITING_EXECUTIONS: ContextVar[set[str] | None] = ContextVar("artifact_writing_executions", default=None)


@contextmanager
def collect_writing_executions() -> Iterator[set[str]]:
    """Collect the execution ids under which artifacts are written until the scope ends."""
    written: set[str] = set()
    token = _WRITING_EXECUTIONS.set(written)
    try:
        yield written
    finally:
        _WRITING_EXECUTIONS.reset(token)


def active_artifact_lineage(
    *,
    run_id: str,
    task_id: str | None,
    trace_id: str = "",
) -> ArtifactLineage:
    """``task_id`` is the writer's own; a different active task leaves the artifact without one."""
    bound = peek_active_execution_identity()
    if bound is None or str(bound[0]) != run_id:
        return ArtifactLineage(run_id=run_id, task_id=task_id, trace_id=trace_id)
    active_task = peek_active_execution_task_id()
    if active_task is not None:
        task_id = None if task_id is not None and task_id != str(active_task) else str(active_task)
    execution_id = peek_active_execution_id()
    written = _WRITING_EXECUTIONS.get()
    if written is not None and execution_id is not None:
        written.add(str(execution_id))
    return ArtifactLineage(
        run_id=run_id,
        task_id=task_id,
        attempt_id=str(bound[1]),
        execution_id=None if execution_id is None else str(execution_id),
        trace_id=trace_id,
    )
