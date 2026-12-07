"""T-IGX-203-A: LKW durable producers pass an explicit real principal or fail closed."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.tools.registry.wiring import ToolWiringContext

from local_workspace_application.file_watcher.runtime import (
    FileWatcherRuntimeConfig,
    build_file_watcher_runtime,
)
from local_workspace_application.serving import background_task_proof_routes as routes

pytestmark = [pytest.mark.unit]


def test_file_watcher_runtime_requires_configured_principal(tmp_path: Path) -> None:
    config = FileWatcherRuntimeConfig(
        tenant_id="t-1", workspace_id="w-1", collection_id="c-1", allowed_roots=frozenset({str(tmp_path.resolve())})
    )
    with pytest.raises(RuntimeError, match="file_watcher_principal_id_required"):
        build_file_watcher_runtime(config=config, wiring_context=ToolWiringContext(message_bus=MagicMock()))


@pytest.mark.parametrize(("user_id", "expected"), [(None, 401), ("user-1", 200)])
def test_background_task_proof_route_uses_authenticated_user(
    monkeypatch: pytest.MonkeyPatch, user_id: str | None, expected: int
) -> None:
    seen: list[str] = []

    async def _enqueue(**kwargs: object) -> routes.LocalWorkspaceBackgroundTaskProofEnqueueResponseV1:
        seen.append(str(kwargs["principal_id"]))
        return routes.LocalWorkspaceBackgroundTaskProofEnqueueResponseV1.model_construct()

    monkeypatch.setattr(routes, "_proof_endpoint_enabled", lambda _settings: True)
    monkeypatch.setattr(routes, "enqueue_local_workspace_background_task_proof", _enqueue)
    monkeypatch.setattr(routes, "get_request_context", lambda _request: SimpleNamespace(user_id=user_id))
    app = FastAPI()
    routes.mount_local_workspace_background_task_proof_routes(
        app, settings=MagicMock(), wiring_context=ToolWiringContext(), prefix="/p"
    )

    response = TestClient(app, raise_server_exceptions=False).post("/p/proof/background-task/enqueue")

    if user_id is None:
        assert (response.status_code, seen) == (expected, [])
    else:
        assert seen == ["user-1"]
