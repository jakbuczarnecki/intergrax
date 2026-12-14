# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P14: a run paused through ``/v1/tasks/run-async`` leaves a checkpoint that resume accepts."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from intergrax.runtime.execution.continuation.persistence import (
    ExecutionContinuationDurableBacking,
    backing_execution_continuation_state_store,
)
from testing_support.nexus_hitl_test_agent import NexusBasicHitlTestAgent

from poc_template_application.host import factory as poc_factory
from poc_template_application.host.settings import PocTemplateApplicationSettings

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "t-poc"


def _settings() -> PocTemplateApplicationSettings:
    return PocTemplateApplicationSettings(
        include_task_control=True,
        include_mcp=False,
        include_scheduler=True,
        include_interaction_routes=False,
    )


def _probe(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Register a human-gate agent after the real runtime build; record the store each consumer received."""
    seen: dict[str, list[Any]] = {"runtime": [], "scheduler": [], "task_control": []}
    real_build = poc_factory.build_harness_host_runtime
    real_scheduler = poc_factory.wire_harness_host_long_running_scheduler
    real_task_control = poc_factory.wire_harness_task_control

    def _build(*args: Any, **kwargs: Any) -> Any:
        seen["runtime"].append(kwargs.get("checkpoint_store"))
        kwargs.setdefault("tenant_id", _TENANT)
        kwargs.setdefault(
            "execution_continuation_state_store",
            backing_execution_continuation_state_store(ExecutionContinuationDurableBacking()),
        )
        runtime = real_build(*args, **kwargs)
        runtime.registry.register(NexusBasicHitlTestAgent(capability="hitl.pipeline"))
        return runtime

    def _scheduler(runtime: Any, **kwargs: Any) -> Any:
        seen["scheduler"].append(kwargs.get("checkpoint_store"))
        return real_scheduler(runtime, **kwargs)

    def _task_control(app: Any, **kwargs: Any) -> Any:
        seen["task_control"].append(kwargs.get("checkpoint_store"))
        return real_task_control(app, **kwargs)

    monkeypatch.setattr(poc_factory, "build_harness_host_runtime", _build)
    monkeypatch.setattr(poc_factory, "wire_harness_host_long_running_scheduler", _scheduler)
    monkeypatch.setattr(poc_factory, "wire_harness_task_control", _task_control)
    return seen


def test_poc_template_runtime_scheduler_and_task_control_share_one_checkpoint_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _probe(monkeypatch)

    poc_factory.create_poc_template_application(
        settings=_settings(),
        checkpoints_db_path=tmp_path / "checkpoints.db",
    )

    assert [len(v) for v in seen.values()] == [1, 1, 1]
    store = seen["task_control"][0]
    assert store is not None
    assert seen["runtime"][0] is store
    assert seen["scheduler"][0] is store


def test_poc_template_run_async_pause_writes_a_checkpoint_the_resume_route_can_find(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _probe(monkeypatch)
    app = poc_factory.create_poc_template_application(
        settings=_settings(),
        checkpoints_db_path=tmp_path / "checkpoints.db",
    )
    store = seen["task_control"][0]
    with TestClient(app) as client:
        run = client.post(
            "/v1/tasks/run-async",
            json={
                "tenant_id": _TENANT,
                "message": "needs approval",
                "capability": "hitl.pipeline",
                "metadata": {"long_running": True, "long_running_notify_channel": "log"},
            },
        )
        assert run.status_code == 200, run.text
        task_id = run.json()["task_id"]
        status: dict[str, Any] = {}
        for _ in range(100):
            status = client.get(f"/v1/tasks/{task_id}/status").json()
            if status.get("state") or status.get("status") in {"failed", "error"}:
                break
            time.sleep(0.1)
        checkpoint = store.get_latest(task_id, _TENANT)
        token = getattr(checkpoint, "resume_token", None)

    assert status.get("state") == "waiting_for_human", status
    assert checkpoint is not None and token
    # The resume route authorizes a token through this same store.
    assert store.get_by_token(task_id, _TENANT, token) is not None
