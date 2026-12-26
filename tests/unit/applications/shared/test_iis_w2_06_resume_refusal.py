# © Artur Czarnecki. All rights reserved.

"""IIS-W2-06 with IIS-W8-03: an unusable resume checkpoint ends as a refusal, never a fresh start."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared import harness_task_routes
from intergrax.applications._shared.task_control import GovernedResumeResult, TaskControlResult
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.http_auth.harness_auth import resolve_harness_authenticated_principal
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal
from intergrax.runtime.long_running.checkpoint_resume_validation import CheckpointResumeValidationError
from intergrax.runtime.long_running.coordinator import LongRunningCoordinator
from intergrax.runtime.task.task import Task
from tests.unit.applications.harness_canonical_task_routes_test_support import (
    mount_canonical_harness_task_routes_for_tests,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _Store:
    """A store that holds nothing, or a row that cannot be decoded."""

    def __init__(self, *, unreadable: bool = False) -> None:
        self.unreadable = unreadable

    def get_by_token(self, task_id: str, tenant_id: str, resume_token: str):
        if self.unreadable:
            raise ValueError("cannot decode row")
        return None

    def get_latest(self, task_id: str, tenant_id: str):
        return None


@pytest.mark.parametrize(
    ("unreadable", "reason"),
    [(False, "resume_checkpoint_missing"), (True, "resume_checkpoint_unreadable")],
)
def test_restore_refuses_a_named_checkpoint_it_cannot_use(unreadable: bool, reason: str) -> None:
    task = Task(tenant_id="tenant-a", user_id="user-1", message="continue")
    task.options.long_running.enabled = True
    task.options.long_running.resume_token = "token-1"

    with pytest.raises(CheckpointResumeValidationError) as refused:
        LongRunningCoordinator.restore_if_resuming(task, _Store(unreadable=unreadable))

    assert refused.value.result.reason == reason


@pytest.mark.parametrize(
    "detail",
    ["resume_checkpoint_unreadable", "checkpoint_restore_validation_failed", "some_new_refusal"],
)
def test_resume_route_answers_every_refusal_with_a_conflict(
    detail: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def refused(*args, **kwargs) -> GovernedResumeResult:
        return GovernedResumeResult(
            accepted=False,
            blocked=TaskControlResult(task_id="task-1", action="resume", accepted=False, detail=detail),
        )

    monkeypatch.setattr(harness_task_routes, "governed_resume_checkpoint_task_with_host_execution", refused)
    app = FastAPI()
    mount_canonical_harness_task_routes_for_tests(app, checkpoint_store=_Store())
    app.dependency_overrides[resolve_harness_authenticated_principal] = lambda: HarnessAuthenticatedPrincipal(
        tenant_id="tenant-a",
        user_id="user-1",
        principal_type=PrincipalType.USER,
        auth_subject="user-1",
        auth_mode="identity_provider",
    )

    response = TestClient(app).post("/v1/tasks/task-1/resume", json={"resume_token": "t", "mutation_id": "m"})

    assert response.status_code == 409
    assert response.json()["detail"] == detail
