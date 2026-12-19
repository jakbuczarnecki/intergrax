# © Artur Czarnecki. All rights reserved.

"""ECS-S5-39 (EDER-N-0001): the composition root enforces who may restrict retrieval sources."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.contracts.rag_retrieval_source_scope import RagRetrievalSourceScopeState
from intergrax.runtime.task.task import Task, TaskContext
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs.export import LogRecordExportResult

from local_search.steps import search_job
from local_workspace_application.host.factory import create_local_workspace_backend_app
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.host.source_scope_authority import (
    LkwSourceScopeAuthority,
    LkwSourceScopeNotGrantedError,
)
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (
    LKW_TEST_HOST_TENANT_ID,
    lkw_strict_host,  # noqa: F401
    lkw_test_settings,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.usefixtures("lkw_strict_host")]

_PREFIX = "/v1/local_workspace"
_WORKSPACE = "ws-authority"
_REJECTED = "source_scope_not_host_granted"


@pytest.fixture(autouse=True)
def _no_collector(monkeypatch: pytest.MonkeyPatch) -> None:
    """No collector runs in unit tests, and a failed export of a critical event fails the run."""
    monkeypatch.setattr(OTLPLogExporter, "export", lambda _self, _batch: LogRecordExportResult.SUCCESS)


@pytest.fixture
def bound_scopes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Record every source scope the single binder sets for retrieval."""
    recorded: list[tuple[str, ...]] = []
    original = search_job.bind_rag_retrieval_source_scope

    def _recording_bind(state: RagRetrievalSourceScopeState) -> Any:
        if state.is_present:
            recorded.append(state.allowed_source_ids)
        return original(state)

    monkeypatch.setattr(search_job, "bind_rag_retrieval_source_scope", _recording_bind)
    return recorded


def _app() -> FastAPI:
    settings: LocalWorkspaceBackendSettings = lkw_test_settings(
        include_mcp=False,
        include_scheduler=False,
    )
    return create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(settings), settings=settings
    )


def _run_body(metadata: dict[str, object]) -> dict[str, object]:
    return {
        "tenant_id": LKW_TEST_HOST_TENANT_ID,
        "message": "find docs",
        "capability": "local.workspace.search",
        "metadata": {"query": "find docs", "workspace_id": _WORKSPACE, **metadata},
    }


@pytest.mark.parametrize(
    "metadata",
    [
        {"allowed_source_ids": ["source-chosen-by-caller"]},
        {"allowed_source_ids": ["source-chosen-by-caller"], "allowed_source_ids_grant": "0" * 64},
        {"allowed_source_ids": []},
    ],
    ids=["no_grant", "forged_grant", "empty_scope"],
)
def test_run_rejects_a_source_scope_the_host_did_not_grant(
    metadata: dict[str, object], bound_scopes: list[tuple[str, ...]]
) -> None:
    with TestClient(_app()) as client:
        response = client.post(f"{_PREFIX}/run", json=_run_body(metadata))

    assert response.status_code == 403, response.text
    assert response.json()["detail"] == _REJECTED
    assert bound_scopes == []


def test_every_host_execution_entry_point_shares_the_enforcement(
    bound_scopes: list[tuple[str, ...]],
) -> None:
    """MCP, task control, scheduler and intake receive the same guarded port as ``/run``."""
    app = _app()
    host_execution = app.state.lkw_task_executor.host_execution
    task = Task(
        tenant_id=LKW_TEST_HOST_TENANT_ID,
        user_id="u1",
        message="find docs",
        context=TaskContext(capability="local.workspace.search"),
        metadata={"allowed_source_ids": ["source-chosen-by-caller"]},
    )
    with TestClient(app) as client:
        assert client.portal is not None
        with pytest.raises(PermissionError, match=_REJECTED):
            client.portal.call(host_execution.execute, task)

    assert bound_scopes == []


def test_host_resolved_ask_scope_reaches_retrieval(
    bound_scopes: list[tuple[str, ...]],
) -> None:
    """Positive control: the membership resolver's own scope is granted and bound."""
    app = _app()
    with TestClient(app) as client:
        assert client.portal is not None

        async def _retrieve() -> None:
            await app.state.lkw_ask_service._retrieve_verified_evidence(
                tenant_id=LKW_TEST_HOST_TENANT_ID,
                workspace_id=_WORKSPACE,
                question="find docs",
                limit=5,
                allowed_source_ids=("source-a",),
            )

        try:
            client.portal.call(_retrieve)
        except Exception as exc:
            # No index is seeded: evidence mapping may fail after the scope was bound. An exception before
            # the scope was bound is the real failure and must stay visible, not become an empty list.
            assert _REJECTED not in str(exc)
            if not bound_scopes:
                raise

    assert bound_scopes == [("source-a",)]


def _granted(authority: LkwSourceScopeAuthority) -> Task:
    task = Task(
        tenant_id=LKW_TEST_HOST_TENANT_ID,
        user_id="u1",
        message="find docs",
        metadata={"workspace_id": _WORKSPACE, "collection_id": _WORKSPACE},
    )
    return authority.grant(task, ("source-a",))


def test_authority_accepts_its_own_grant_and_an_unscoped_task() -> None:
    authority = LkwSourceScopeAuthority()
    granted = _granted(authority)
    authority.require_granted(granted)
    authority.require_granted(granted.model_copy(update={"metadata": {}}))


@pytest.mark.parametrize(
    "changed",
    [
        {"allowed_source_ids": ["source-a", "source-b"]},
        {"allowed_source_ids": "source-a"},
        {"allowed_source_ids": None},
        {"workspace_id": "ws-other"},
        {"collection_id": "ws-other"},
        {"allowed_source_ids_grant": None},
        {"allowed_source_ids_grant": "zażółć"},
    ],
)
def test_authority_rejects_a_changed_grant(changed: dict[str, object]) -> None:
    authority = LkwSourceScopeAuthority()
    granted = _granted(authority)
    tampered = granted.model_copy(update={"metadata": {**granted.metadata, **changed}})
    with pytest.raises(LkwSourceScopeNotGrantedError):
        authority.require_granted(tampered)


@pytest.mark.parametrize("identity", [{"tenant_id": "other-tenant"}, {"task_id": "task_other"}])
def test_authority_rejects_a_grant_replayed_on_another_task(identity: dict[str, str]) -> None:
    authority = LkwSourceScopeAuthority()
    replayed = _granted(authority).model_copy(update=identity)
    with pytest.raises(LkwSourceScopeNotGrantedError):
        authority.require_granted(replayed)


def test_authority_rejects_another_authority_grant() -> None:
    with pytest.raises(LkwSourceScopeNotGrantedError):
        LkwSourceScopeAuthority().require_granted(_granted(LkwSourceScopeAuthority()))
