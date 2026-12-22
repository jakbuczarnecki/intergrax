# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

import logging

from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.task_environment_state import APP_ENV_STATE_RUNTIME_KEY
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.sandbox.sandbox_runtime import SANDBOX_SESSION_ID_KEY
from intergrax.runtime.sandbox.session_tenant import sandbox_tenant_refusal
from intergrax.runtime.task.task import Task
from intergrax.runtime.workspace.manager import ShadowWorkspaceManager
from intergrax.runtime.workspace.shadow_workspace import SHADOW_WORKSPACE_ID_KEY

_LOGGER = logging.getLogger(__name__)


def clear_isolation_refs_in_task_env_state(task: Task) -> None:
    """Drop shadow/sandbox handles from persisted ``app_env_state.v1`` after task cleanup."""
    raw = task.metadata.get(APP_ENV_STATE_RUNTIME_KEY)
    if not isinstance(raw, dict):
        return
    if raw.get("shadow_workspace") is None and raw.get("sandbox_session") is None:
        return
    updated = dict(raw)
    updated["shadow_workspace"] = None
    updated["sandbox_session"] = None
    task.metadata[APP_ENV_STATE_RUNTIME_KEY] = updated
    task.sync_metadata()


def cleanup_shadow_for_task(
    task: Task,
    executions: list[AgentExecutionResult],
    *,
    shadow_manager: ShadowWorkspaceManager,
) -> None:
    iso = task.options.isolation
    if not iso.shadow_workspace or not iso.shadow_workspace_cleanup:
        return
    workspace_id: str | None = None
    if executions:
        workspace_id = executions[-1].structured_data.get(SHADOW_WORKSPACE_ID_KEY)
    if workspace_id:
        workspace = shadow_manager.get(str(workspace_id))
        if workspace is None:
            return
        refusal = sandbox_tenant_refusal(workspace, task.tenant_id)
        if refusal is not None:
            _LOGGER.warning("shadow workspace cleanup refused: %s (task_id=%s)", refusal, task.task_id)
            return
        shadow_manager.cleanup(str(workspace_id))
    else:
        shadow_manager.cleanup_for_task(
            tenant_id=task.tenant_id,
            task_id=task.task_id,
        )


def cleanup_sandbox_for_task(
    task: Task,
    executions: list[AgentExecutionResult],
    *,
    sandbox_manager: SandboxSessionManager,
) -> None:
    iso = task.options.isolation
    if not iso.sandbox or not iso.sandbox_cleanup:
        return
    session_id: str | None = None
    if executions:
        session_id = executions[-1].structured_data.get(SANDBOX_SESSION_ID_KEY)
    if session_id:
        session = sandbox_manager.get(str(session_id))
        if session is None:
            return
        refusal = sandbox_tenant_refusal(session, task.tenant_id)
        if refusal is not None:
            _LOGGER.warning("sandbox cleanup refused: %s (task_id=%s)", refusal, task.task_id)
            return
        sandbox_manager.cleanup(str(session_id))
    else:
        sandbox_manager.cleanup_for_task(
            tenant_id=task.tenant_id,
            task_id=task.task_id,
        )
