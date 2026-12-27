# © Artur Czarnecki. All rights reserved.

"""NT-WF-A07 siblings: no serving surface or tool turns a missing tenant into 'default'."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.testclient import TestClient
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.fastapi_core.context import RequestContext
from intergrax.memory.contracts.memory_control import MemoryControlAccessDenied, MemoryControlPlane
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.memory.contracts import MemorySemanticSearchInput
from intergrax.tools.providers.memory.handlers import MemorySemanticSearchHandler
from intergrax.tools.providers.memory.service import memory_semantic_search
from intergrax.tools.registry.wiring import ToolWiringContext

from attestation_demo.serving.fastapi_router import mount_attestation_demo_routes
from dispute_sim_application.serving.fastapi_router import mount_dispute_sim_routes
from governed_contractor_application.serving.fastapi_router import mount_governed_contractor_routes
from local_workspace_application.serving.workspace_routes import resolve_tenant_id

pytestmark = pytest.mark.unit

_NO_TENANT: list[dict[str, object]] = [{}, {"tenant_id": None}, {"tenant_id": ""}, {"tenant_id": "   "}]
_NO_TENANT_IDS = ["missing", "null", "empty", "whitespace"]


def _app(context_tenant: str | None) -> FastAPI:
    app = FastAPI()

    @app.middleware("http")
    async def _bind_context(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.context = RequestContext(
            request_id="request-1",
            path=request.url.path,
            method=request.method,
            tenant_id=context_tenant,
            user_id="default-user" if context_tenant else None,
            auth=None,
        )
        return await call_next(request)

    return app


def _executor() -> MagicMock:
    executor = MagicMock()
    executor.execute = AsyncMock(side_effect=RuntimeError("stop after admission"))
    return executor


def _post(app: FastAPI, path: str, fields: dict[str, object]) -> int:
    client = TestClient(app, raise_server_exceptions=False)
    return client.post(path, json={"message": "hello", "capability": "demo.capability", **fields}).status_code


@pytest.mark.parametrize("tenant_fields", _NO_TENANT, ids=_NO_TENANT_IDS)
def test_attestation_run_without_tenant_is_rejected(tenant_fields: dict[str, object]) -> None:
    executor = _executor()
    app = _app(None)
    mount_attestation_demo_routes(app, host_execution=executor, registry=MagicMock(), boundary_event_buffer=MagicMock())

    assert _post(app, "/v1/attestation_demo/poc/run", tenant_fields) == 422
    executor.execute.assert_not_awaited()


@pytest.mark.parametrize("mount", [mount_dispute_sim_routes, mount_governed_contractor_routes])
@pytest.mark.parametrize("tenant_fields", _NO_TENANT, ids=_NO_TENANT_IDS)
def test_run_without_any_tenant_is_rejected(mount: Callable[..., object], tenant_fields: dict[str, object]) -> None:
    executor = _executor()
    app = _app(None)
    mount(app, host_execution=executor, registry=MagicMock(), prefix="/v1/app")

    assert _post(app, "/v1/app/run", tenant_fields) == 422
    executor.execute.assert_not_awaited()


@pytest.mark.parametrize("mount", [mount_dispute_sim_routes, mount_governed_contractor_routes])
def test_run_without_body_tenant_uses_authenticated_tenant(mount: Callable[..., object]) -> None:
    executor = _executor()
    app = _app("tenant-auth")
    mount(app, host_execution=executor, registry=MagicMock(), prefix="/v1/app")

    _post(app, "/v1/app/run", {})

    executor.execute.assert_awaited_once()
    assert executor.execute.await_args.args[0].tenant_id == "tenant-auth"


@pytest.mark.parametrize("mount", [mount_dispute_sim_routes, mount_governed_contractor_routes])
def test_run_with_body_tenant_conflicting_with_authenticated_tenant_is_rejected(
    mount: Callable[..., object],
) -> None:
    executor = _executor()
    app = _app("tenant-auth")
    mount(app, host_execution=executor, registry=MagicMock(), prefix="/v1/app")

    assert _post(app, "/v1/app/run", {"tenant_id": "tenant-other"}) == 400
    executor.execute.assert_not_awaited()


def test_dispute_context_only_rejects_asserted_tenant() -> None:
    executor = _executor()
    app = _app(None)
    mount_dispute_sim_routes(app, host_execution=executor, registry=MagicMock(), identity_source="context_only")

    assert _post(app, "/v1/dispute_sim/run", {"tenant_id": "tenant-asserted"}) == 401
    executor.execute.assert_not_awaited()


def test_lkw_workspace_tenant_is_never_defaulted() -> None:
    request = Request({"type": "http", "headers": [], "state": {}})

    with pytest.raises(HTTPException) as caught:
        resolve_tenant_id(request, body_tenant_id="  ", header_tenant_id=None)

    assert (caught.value.status_code, caught.value.detail) == (400, "tenant_id_required")


@pytest.mark.parametrize("asserted", ["tenant-asserted", "  "])
def test_lkw_no_app_scope_refuses_any_asserted_tenant(asserted: str) -> None:
    request = Request({"type": "http", "headers": [], "state": {}})

    with pytest.raises(HTTPException) as caught:
        resolve_tenant_id(request, body_tenant_id=asserted, header_tenant_id=asserted)

    assert (caught.value.status_code, caught.value.detail) == (400, "tenant_id_required")


def _search_context(tenant_id: str | None) -> tuple[ToolWiringContext, MagicMock]:
    session_manager = MagicMock()
    session_manager.search_session_semantic_recall = AsyncMock(return_value=[])
    extras = {
        "session_manager": session_manager,
        "request_identity": RequestIdentity(tenant_id="tenant-a", user_id="user-1"),
        "memory_control_plane": MagicMock(spec=MemoryControlPlane),
    }
    return ToolWiringContext(tenant_id=tenant_id, extras=extras), session_manager


def _episodic_search(**fields: str) -> MemorySemanticSearchInput:
    return MemorySemanticSearchInput(user_id="user-1", query="q", session_id="session-1", include_ltm=False, **fields)


@pytest.mark.parametrize(
    ("context_tenant", "fields"),
    [(None, {}), (None, {"tenant_id": "tenant-asserted"}), ("tenant-a", {"tenant_id": "tenant-b"})],
    ids=["no-tenant", "unbound-assertion", "conflict"],
)
def test_episodic_search_refuses_unbound_or_foreign_tenant(context_tenant: str | None, fields: dict[str, str]) -> None:
    ctx, session_manager = _search_context(context_tenant)

    with pytest.raises(PermissionError):
        memory_semantic_search(ctx, _episodic_search(**fields))

    session_manager.search_session_semantic_recall.assert_not_awaited()


def test_episodic_search_uses_wiring_tenant() -> None:
    ctx, session_manager = _search_context("tenant-a")

    memory_semantic_search(ctx, _episodic_search())

    assert session_manager.search_session_semantic_recall.await_args.kwargs["tenant_id"] == "tenant-a"


def _semantic_request(user_id: str) -> ToolExecutionRequest:
    params = MemorySemanticSearchInput(user_id=user_id, query="q", session_id="session-1", include_ltm=False)
    return ToolExecutionRequest(
        run_id="run-1", step_id="step/1", tool_id="memory.semantic_search", input=params, run_tenant_id="tenant-a"
    )


@pytest.mark.parametrize("user_id", ["user-1", "  "], ids=["own", "blank"])
def test_episodic_search_is_filtered_by_the_identity_user(user_id: str) -> None:
    ctx, session_manager = _search_context("tenant-a")

    MemorySemanticSearchHandler(ctx).execute(_semantic_request(user_id))

    assert session_manager.search_session_semantic_recall.await_args.kwargs["user_id"] == "user-1"


def test_episodic_search_for_another_user_is_refused_before_any_read() -> None:
    ctx, session_manager = _search_context("tenant-a")

    with pytest.raises(MemoryControlAccessDenied):
        MemorySemanticSearchHandler(ctx).execute(_semantic_request("user-2"))

    session_manager.search_session_semantic_recall.assert_not_awaited()


@pytest.mark.parametrize("missing", ["request_identity", "memory_control_plane"])
def test_episodic_search_without_a_control_plane_identity_is_refused(missing: str) -> None:
    ctx, session_manager = _search_context("tenant-a")
    del ctx.extras[missing]

    with pytest.raises(MemoryControlAccessDenied):
        MemorySemanticSearchHandler(ctx).execute(_semantic_request("user-1"))

    session_manager.search_session_semantic_recall.assert_not_awaited()
