# © Artur Czarnecki. All rights reserved.

"""LKW binding authority for the retrieval source scope (EDER-N-0001).

The host application that resolves source membership decides which sources retrieval is
restricted to. The host composition root creates one authority, gives it to the membership
resolver to grant a scope, and puts :meth:`LkwSourceScopeAuthority.guard` in front of host
task execution. A task that carries a source scope without this authority's grant never runs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass

from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.task.task import Task, TaskResult

SOURCE_SCOPE_METADATA_KEY = "allowed_source_ids"
SOURCE_SCOPE_GRANT_METADATA_KEY = "allowed_source_ids_grant"
SOURCE_SCOPE_NOT_GRANTED = "source_scope_not_host_granted"


class LkwSourceScopeNotGrantedError(PermissionError):
    """A task restricts retrieval sources without the host authority's grant."""

    def __init__(self) -> None:
        super().__init__(SOURCE_SCOPE_NOT_GRANTED)


class LkwSourceScopeAuthority:
    """Grants and verifies source scopes with a key that never leaves this process."""

    def __init__(self) -> None:
        self._key = secrets.token_bytes(32)

    def grant(self, task: Task, allowed_source_ids: tuple[str, ...]) -> Task:
        """Return ``task`` restricted to the sources the host resolved for it."""
        source_ids = list(allowed_source_ids)
        metadata = dict(task.metadata)
        metadata[SOURCE_SCOPE_METADATA_KEY] = source_ids
        metadata[SOURCE_SCOPE_GRANT_METADATA_KEY] = self._signature(task, source_ids)
        return task.model_copy(update={"metadata": metadata})

    def require_granted(self, task: Task) -> None:
        """Fail closed on a source scope that is not exactly what this authority granted."""
        if SOURCE_SCOPE_METADATA_KEY not in task.metadata:
            return
        source_ids = task.metadata[SOURCE_SCOPE_METADATA_KEY]
        signature = task.metadata.get(SOURCE_SCOPE_GRANT_METADATA_KEY)
        if (
            not isinstance(source_ids, list)
            or not isinstance(signature, str)
            or not hmac.compare_digest(signature.encode(), self._signature(task, source_ids).encode())
        ):
            raise LkwSourceScopeNotGrantedError

    def guard(self, host_execution: HostTaskExecutionPort) -> HostTaskExecutionPort:
        """Host execution that runs only tasks whose source scope this authority granted."""
        return _SourceScopeGuardedHostExecution(host_execution, self)

    def _signature(self, task: Task, source_ids: list[object]) -> str:
        # A grant is valid for one tenant, task and workspace only.
        payload = json.dumps(
            [
                task.tenant_id,
                task.task_id,
                task.metadata.get("workspace_id"),
                task.metadata.get("collection_id"),
                source_ids,
            ],
            default=repr,
        )
        return hmac.new(self._key, payload.encode(), hashlib.sha256).hexdigest()


@dataclass(frozen=True, slots=True)
class _SourceScopeGuardedHostExecution:
    _inner: HostTaskExecutionPort
    _authority: LkwSourceScopeAuthority

    async def execute(
        self,
        task: Task,
        *,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
        execution_id: ExecutionId | None = None,
        resume_checkpoint: TaskCheckpoint | None = None,
        restore_existing_execution: bool = False,
    ) -> TaskResult:
        self._authority.require_granted(task)
        return await self._inner.execute(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            resume_checkpoint=resume_checkpoint,
            restore_existing_execution=restore_existing_execution,
        )
