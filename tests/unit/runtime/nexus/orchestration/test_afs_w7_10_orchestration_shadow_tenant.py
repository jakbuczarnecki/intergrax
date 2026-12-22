# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 — artifact rollup and cleanup use a shadow workspace only for its tenant."""

from __future__ import annotations

import logging

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.runtime.nexus.orchestration.run_artifact_bundle_builder import build_run_artifact_bundle
from intergrax.runtime.nexus.orchestration.workspace_cleanup import cleanup_shadow_for_task
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskIsolationOptions
from intergrax.runtime.workspace.manager import ShadowWorkspaceManager
from intergrax.runtime.workspace.shadow_workspace import SHADOW_WORKSPACE_ID_KEY, ShadowWorkspace

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _task(tenant_id: str) -> Task:
    return Task(
        tenant_id=tenant_id,
        user_id="user-1",
        message="rollup",
        options=TaskExecutionOptions(
            isolation=TaskIsolationOptions(shadow_workspace=True, shadow_workspace_cleanup=True)
        ),
    )


def _executions(workspace_id: str) -> list[AgentExecutionResult]:
    return [
        AgentExecutionResult(
            agent_id="agent",
            run_id="run-1",
            status=AgentExecutionStatus.COMPLETED,
            structured_data={SHADOW_WORKSPACE_ID_KEY: workspace_id},
        )
    ]


def _workspace_of_tenant_a(tmp_path) -> tuple[ShadowWorkspaceManager, ShadowWorkspace]:
    manager = ShadowWorkspaceManager(root=tmp_path / "shadow")
    workspace = manager.open_or_create(tenant_id="tenant-a", task_id="task-a")
    workspace.write_text("result.txt", "ok")
    manager.open_or_create(tenant_id="tenant-b", task_id="task-b").write_text("own.txt", "ok")
    return manager, workspace


def _bundle(task: Task, workspace_id: str, manager: ShadowWorkspaceManager, tmp_path):
    return build_run_artifact_bundle(
        task=task,
        graph_id="graph-1",
        executions=_executions(workspace_id),
        shadow_manager=manager,
        sandbox_manager=SandboxSessionManager(root=tmp_path / "sandbox"),
    )


def test_rollup_does_not_list_a_workspace_of_another_tenant(tmp_path, caplog) -> None:
    manager, workspace = _workspace_of_tenant_a(tmp_path)

    with caplog.at_level(logging.WARNING):
        bundle = _bundle(_task("tenant-b"), workspace.workspace_id, manager, tmp_path)

    assert bundle.workspace == []
    assert "sandbox_tenant_mismatch" in caplog.text
    assert "result.txt" not in caplog.text


def test_rollup_lists_the_workspace_of_the_run_tenant(tmp_path) -> None:
    manager, workspace = _workspace_of_tenant_a(tmp_path)

    bundle = _bundle(_task("tenant-a"), workspace.workspace_id, manager, tmp_path)

    assert [ref.relative_path for ref in bundle.workspace] == ["result.txt"]


def test_cleanup_does_not_delete_a_workspace_of_another_tenant(tmp_path, caplog) -> None:
    manager, workspace = _workspace_of_tenant_a(tmp_path)

    with caplog.at_level(logging.WARNING):
        cleanup_shadow_for_task(_task("tenant-b"), _executions(workspace.workspace_id), shadow_manager=manager)

    assert manager.get(workspace.workspace_id) is workspace
    assert (workspace.root / "result.txt").is_file()
    assert "sandbox_tenant_mismatch" in caplog.text


def test_cleanup_deletes_the_workspace_of_the_run_tenant(tmp_path) -> None:
    manager, workspace = _workspace_of_tenant_a(tmp_path)

    cleanup_shadow_for_task(_task("tenant-a"), _executions(workspace.workspace_id), shadow_manager=manager)

    assert manager.get(workspace.workspace_id) is None
    assert not workspace.exists_on_disk()
