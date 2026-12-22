# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 (EX-D4-04) — artifact rollup and cleanup use a sandbox session only for its tenant."""

from __future__ import annotations

import logging

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.runtime.nexus.orchestration.run_artifact_bundle_builder import build_run_artifact_bundle
from intergrax.runtime.nexus.orchestration.workspace_cleanup import cleanup_sandbox_for_task
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.sandbox.sandbox_runtime import SANDBOX_SESSION_ID_KEY
from intergrax.runtime.sandbox.session import SandboxSession
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskIsolationOptions
from intergrax.runtime.workspace.manager import ShadowWorkspaceManager

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _task(tenant_id: str) -> Task:
    return Task(
        tenant_id=tenant_id,
        user_id="user-1",
        message="rollup",
        options=TaskExecutionOptions(isolation=TaskIsolationOptions(sandbox=True, sandbox_cleanup=True)),
    )


def _executions(session_id: str) -> list[AgentExecutionResult]:
    return [
        AgentExecutionResult(
            agent_id="agent",
            run_id="run-1",
            status=AgentExecutionStatus.COMPLETED,
            structured_data={SANDBOX_SESSION_ID_KEY: session_id},
        )
    ]


def _session_of_tenant_a(tmp_path) -> tuple[SandboxSessionManager, SandboxSession]:
    manager = SandboxSessionManager(root=tmp_path / "sandbox")
    session = manager.open_or_create(tenant_id="tenant-a", task_id="task-a")
    session.execute("write_file", {"path": "result.txt", "content": "ok"})
    return manager, session


def _bundle(task: Task, session_id: str, manager: SandboxSessionManager, tmp_path):
    return build_run_artifact_bundle(
        task=task,
        graph_id="graph-1",
        executions=_executions(session_id),
        shadow_manager=ShadowWorkspaceManager(root=tmp_path / "shadow"),
        sandbox_manager=manager,
    )


def test_rollup_does_not_list_a_session_of_another_tenant(tmp_path, caplog) -> None:
    manager, session = _session_of_tenant_a(tmp_path)

    with caplog.at_level(logging.WARNING):
        bundle = _bundle(_task("tenant-b"), session.session_id, manager, tmp_path)

    assert bundle.sandbox == []
    assert "sandbox_tenant_mismatch" in caplog.text
    assert "result.txt" not in caplog.text


def test_rollup_lists_the_session_of_the_run_tenant(tmp_path) -> None:
    manager, session = _session_of_tenant_a(tmp_path)

    bundle = _bundle(_task("tenant-a"), session.session_id, manager, tmp_path)

    assert [ref.relative_path for ref in bundle.sandbox] == ["result.txt"]


def test_cleanup_does_not_delete_a_session_of_another_tenant(tmp_path, caplog) -> None:
    manager, session = _session_of_tenant_a(tmp_path)

    with caplog.at_level(logging.WARNING):
        cleanup_sandbox_for_task(_task("tenant-b"), _executions(session.session_id), sandbox_manager=manager)

    assert manager.get(session.session_id) is session
    assert (session.root / "result.txt").is_file()
    assert "sandbox_tenant_mismatch" in caplog.text


def test_cleanup_deletes_the_session_of_the_run_tenant(tmp_path) -> None:
    manager, session = _session_of_tenant_a(tmp_path)

    cleanup_sandbox_for_task(_task("tenant-a"), _executions(session.session_id), sandbox_manager=manager)

    assert manager.get(session.session_id) is None
    assert not session.exists_on_disk()


def test_missing_run_tenant_neither_lists_nor_deletes(tmp_path, caplog) -> None:
    manager, session = _session_of_tenant_a(tmp_path)
    task = _task("tenant-a").model_copy(update={"tenant_id": ""})

    with caplog.at_level(logging.WARNING):
        bundle = _bundle(task, session.session_id, manager, tmp_path)
        cleanup_sandbox_for_task(task, _executions(session.session_id), sandbox_manager=manager)

    assert bundle.sandbox == []
    assert manager.get(session.session_id) is session
    assert session.exists_on_disk()
    assert "sandbox_run_tenant_missing" in caplog.text
