# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 — a lab host composed for a tenant does not run tasks of another tenant."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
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
