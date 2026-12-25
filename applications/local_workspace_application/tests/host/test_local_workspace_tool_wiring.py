# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path
from secrets import token_bytes

import pytest
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store
from intergrax.tools.providers.rag.index_lifecycle_service import (
    RAG_CHECK_INDEX_STATUS_TOOL_ID,
    RAG_GET_DOCUMENT_TOOL_ID,
    RAG_LIST_DOCUMENTS_TOOL_ID,
)
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore

from local_workspace_application.host.continuation_state import (
    LocalWorkspaceContinuationRole,
    open_local_workspace_continuation_state_store,
)
from local_workspace_application.host.environment_profile import build_local_workspace_environment_profile
from local_workspace_application.host.orchestration_decision_requirement_policy import (
    default_local_workspace_harness_orchestration_decision_requirement_policy,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.host.tool_wiring import wire_local_workspace_tools
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (  # noqa: F401
    LKW_TEST_HOST_TENANT_ID,
    lkw_strict_host,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host")]


def test_lkw_base_tool_profile_includes_t7_rag_and_document_tools() -> None:
    wiring = wire_local_workspace_tools()
    enabled = set(wiring.profile.enabled)
    for tool_id in (
        "document.parse_preview",
        RAG_LIST_DOCUMENTS_TOOL_ID,
        RAG_GET_DOCUMENT_TOOL_ID,
        RAG_CHECK_INDEX_STATUS_TOOL_ID,
    ):
        assert tool_id in enabled


def test_factory_runtime_receives_web_url_staging_read_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_home = tmp_path / "factory-data"
    data_home.mkdir()
    monkeypatch.setenv("LKW_DATA_HOME", str(data_home))

    settings = LocalWorkspaceBackendSettings.from_env()
    env = build_local_workspace_environment_profile(settings)
    runtime = build_harness_host_runtime(
        LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        env,
        settings=settings,
        tenant_id=LKW_TEST_HOST_TENANT_ID,
        registry_projection=build_lkw_test_registry_projection(settings),
        document_store=SqliteFileDocumentStore(tmp_path / "runtime.sqlite", cursor_secret=token_bytes(32)),
        human_decision_store=create_sqlite_human_decision_store(data_dir=tmp_path),
        runtime_events_db_path=tmp_path / "events.db",
        execution_continuation_state_store=open_local_workspace_continuation_state_store(
            settings, LocalWorkspaceContinuationRole.API
        ),
        orchestration_decision_requirement_policy=(
            default_local_workspace_harness_orchestration_decision_requirement_policy()
        ),
    )
    roots = runtime.env_wiring.tool_wiring.wiring_context.read_allowlist_roots
    assert settings.web_url_staging_dir in roots
    assert settings.managed_upload_staging_dir in roots
