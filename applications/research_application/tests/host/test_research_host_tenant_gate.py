# © Artur Czarnecki. All rights reserved.

"""One Research host serves one tenant: a run of another tenant is refused."""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.runtime.execution import host_task
from intergrax.runtime.task.task import Task

from research_application.tests.research_strict_host_support import (
    install_research_strict_environment,
    serve_research_reference_production,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _Admitted(RuntimeError):
    """Raised right after the tenant gate, so an admitted task runs nothing."""


@pytest.mark.parametrize(
    ("tenant_id", "served"),
    [("research-test-tenant", True), ("tenant-foreign", False)],
)
def test_research_host_serves_only_its_tenant(
    configured_research_llm: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tenant_id: str,
    served: bool,
) -> None:
    install_research_strict_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("INTERGRAX_HARNESS_TENANT_ID", tenant_id)
    admitted: list[str] = []

    def _admitted(task: Task, **_kwargs: object) -> None:
        admitted.append(task.tenant_id)
        raise _Admitted

    monkeypatch.setattr(host_task, "resolve_task_execution_capabilities", _admitted)
    answers: list[tuple[int, object]] = []

    def _check(app: FastAPI) -> None:
        with TestClient(app, headers={"Authorization": "Bearer gate-test-harness-key"}) as client:
            # The sentinel stops the admitted run; how the app answers it is not under test.
            with contextlib.suppress(_Admitted):
                # The body must name the API key's service principal, which is its user id.
                body = {"tenant_id": tenant_id, "user_id": "harness-api-key", "message": "hello"}
                response = client.post("/v1/research/run", json=body)
                answers.append((response.status_code, response.json()))

    serve_research_reference_production(monkeypatch, _check)

    if served:
        assert admitted == [tenant_id]
    else:
        assert admitted == []
        assert answers == [(403, {"detail": "host_tenant_mismatch"})]
