# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 — a lab host composed for a tenant does not run tasks of another tenant."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.runtime.task.task import Task

from lab_application.host.settings import LabApplicationSettings

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _StopAtRoutes(Exception):
    """Ends composition once the run routes have received the execution port."""


def _composed_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tenant: str | None):
    import lab_application.host.factory as lab_factory

    seen: dict[str, object] = {}
    real_build = lab_factory.build_harness_host_runtime

    def _build(*args, **kwargs):
        seen["runtime"] = real_build(*args, **kwargs)
        return seen["runtime"]

    def _mount(*_args, host_execution, **_kwargs):
        seen["execution"] = host_execution
        raise _StopAtRoutes

    monkeypatch.setattr(lab_factory, "build_harness_host_runtime", _build)
    monkeypatch.setattr(lab_factory, "mount_lab_routes", _mount)
    with pytest.raises(_StopAtRoutes):
        lab_factory.create_lab_application(
            settings=LabApplicationSettings(sandbox_tenant_id=tenant),
            db_path=tmp_path / "lab.db",
        )
    return seen["execution"], seen["runtime"]


@pytest.mark.asyncio
async def test_lab_host_with_a_tenant_refuses_a_task_of_another_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog
) -> None:
    execution, _runtime = _composed_execution(monkeypatch, tmp_path, "acme")

    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="lab_host_tenant_mismatch"):
        await execution.execute(Task(tenant_id="other", user_id="user-1", message="hi"))

    assert "lab_host_tenant_mismatch" in caplog.text


def test_lab_host_without_a_tenant_keeps_the_runtime_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    execution, runtime = _composed_execution(monkeypatch, tmp_path, None)

    assert execution is runtime.execution


def test_lab_host_with_a_tenant_composes_memory_and_tools_as_without_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _execution, runtime = _composed_execution(monkeypatch, tmp_path, "acme")
    context = runtime.env_wiring.tool_wiring.wiring_context

    assert runtime.tenant_id == ""
    assert context.tenant_id is None
    assert context.user_profile_manager is None
    assert "memory_control_plane" not in context.extras


def _client(tmp_path: Path, tenant: str | None, *, include_mcp: bool = False) -> TestClient:
    from lab_application.host.factory import create_lab_application

    app = create_lab_application(
        settings=LabApplicationSettings(
            sandbox_tenant_id=tenant, environment=ApiEnvironment.DEV, include_mcp=include_mcp
        ),
        db_path=tmp_path / "trace.db",
        checkpoints_db_path=tmp_path / "lab.db",
        runtime_events_db_path=tmp_path / "events.db",
        experiments_db_path=tmp_path / "experiments.db",
    )
    return TestClient(app, raise_server_exceptions=False)


def _run_body(tenant: str) -> dict[str, str]:
    return {"tenant_id": tenant, "user_id": "user-1", "message": "hello", "capability": "echo.basic"}


def test_lab_host_with_a_tenant_starts_without_the_ollama_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "ollama", None)

    client = _client(tmp_path, "acme")

    assert client.post("/v1/lab/run", json=_run_body("acme")).json()["state"] == "completed"
    assert client.post("/v1/lab/run", json=_run_body("other")).status_code == 403


@pytest.mark.parametrize(
    "path",
    ["/v1/lab/run", "/v1/interactions/intake", "/debug/interactions/intake?execute=true"],
)
def test_lab_host_answers_403_for_a_task_of_another_tenant(tmp_path: Path, path: str) -> None:
    response = _client(tmp_path, "acme").post(path, json=_run_body("other"))

    assert response.status_code == 403
    assert response.json() == {"detail": "lab_host_tenant_mismatch"}
    assert "acme" not in response.text


def test_lab_host_answers_403_when_a_human_response_resume_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from intergrax.debug.hitl_service import DebugHitlResumeService

    async def _resume(self, *_args, **_kwargs):
        await self._host_execution.execute(Task(tenant_id="other", user_id="user-1", message="resume"))

    monkeypatch.setattr(DebugHitlResumeService, "resume_with_human_response", _resume)

    response = _client(tmp_path, "acme").post(
        "/debug/tasks/task-1/human-response?tenant=other",
        json={"response": "approve", "resume_token": "token-1"},
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "lab_host_tenant_mismatch"}


@pytest.mark.parametrize(
    "path",
    ["/v1/lab/run", "/v1/interactions/intake", "/debug/interactions/intake?execute=true"],
)
def test_lab_host_with_mcp_answers_403_for_a_task_of_another_tenant(tmp_path: Path, path: str) -> None:
    pytest.importorskip("fastmcp")

    response = _client(tmp_path, "acme", include_mcp=True).post(path, json=_run_body("other"))

    assert response.status_code == 403
    assert response.json() == {"detail": "lab_host_tenant_mismatch"}
    assert "acme" not in response.text


@pytest.mark.parametrize(("tenant", "state"), [("acme", "on"), (None, "off")])
def test_lab_host_logs_the_tenant_gate_state_once_without_the_tenant(
    tmp_path: Path, caplog, tenant: str | None, state: str
) -> None:
    with caplog.at_level(logging.INFO, logger="lab_application.host.factory"):
        _client(tmp_path, tenant)

    messages = [r.getMessage() for r in caplog.records if r.name == "lab_application.host.factory"]
    assert messages == [f"lab tenant gate: {state}"]
