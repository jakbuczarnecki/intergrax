"""LKW development in-memory mode: explicit volatile opt-out for background admission (AFS-W2-03-P22)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from intergrax.contracts.attempt_lifecycle import AttemptLifecycleError
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.runtime.background_execution.admission_wiring import (
    VOLATILE_BACKGROUND_ADMISSION_WARNING,
)

from local_workspace_application.serving.workspace_routes import (
    ManagedWorkspaceRepository,
    mount_managed_workspace_routes,
)
from local_workspace_application.tests.lkw_test_composition import lkw_test_settings
from local_workspace_application.workspaces.sync_runtime import ManagedWorkspaceSyncRuntime

pytestmark = pytest.mark.unit


def _mount(
    *,
    environment: ApiEnvironment,
    development_in_memory_store: bool | None,
    tmp_path: Path,
) -> FastAPI:
    settings = lkw_test_settings(
        environment=environment,
        data_home=str(tmp_path / "data"),
        document_store_backend="inmemory",
        include_mcp=False,
        include_scheduler=False,
    )
    kwargs: dict[str, Any] = {}
    if development_in_memory_store is not None:
        kwargs["development_in_memory_store"] = development_in_memory_store
    app = FastAPI()
    mount_managed_workspace_routes(
        app,
        task_executor=cast(Any, object()),
        settings=settings,
        repository=ManagedWorkspaceRepository(InMemoryDocumentStore()),
        **kwargs,
    )
    return app


def test_non_prod_host_composed_in_memory_starts_sync_runtime_and_warns(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        app = _mount(environment=ApiEnvironment.DEV, development_in_memory_store=True, tmp_path=tmp_path)
    runtime = app.state.lkw_managed_workspace_sync_runtime
    assert isinstance(runtime, ManagedWorkspaceSyncRuntime)
    warnings = [r for r in caplog.records if VOLATILE_BACKGROUND_ADMISSION_WARNING in r.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING


def test_prod_refuses_volatile_even_when_host_composed_in_memory(tmp_path: Path) -> None:
    with pytest.raises(AttemptLifecycleError):
        _mount(environment=ApiEnvironment.PROD, development_in_memory_store=True, tmp_path=tmp_path)


def test_injected_volatile_store_without_optout_is_refused(tmp_path: Path) -> None:
    with pytest.raises(AttemptLifecycleError):
        _mount(environment=ApiEnvironment.DEV, development_in_memory_store=None, tmp_path=tmp_path)


def test_host_derives_development_flag_from_its_own_backend_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_workspace_application.workspaces.document_store_factory import (
        lkw_runtime_uses_development_in_memory_store,
    )

    monkeypatch.delenv("LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND", raising=False)
    monkeypatch.delenv("INTERGRAX_MONGODB_URI", raising=False)
    assert lkw_runtime_uses_development_in_memory_store(lkw_test_settings(document_store_backend="inmemory"))
    assert lkw_runtime_uses_development_in_memory_store(lkw_test_settings(document_store_backend="auto"))
    assert not lkw_runtime_uses_development_in_memory_store(lkw_test_settings(document_store_backend="mongodb"))
    monkeypatch.setenv("INTERGRAX_MONGODB_URI", "mongodb://store")
    assert not lkw_runtime_uses_development_in_memory_store(lkw_test_settings(document_store_backend="auto"))
