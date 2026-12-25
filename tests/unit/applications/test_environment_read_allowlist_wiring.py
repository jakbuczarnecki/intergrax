# © Artur Czarnecki. All rights reserved.

"""Shared environment wiring — read allowlist root merge semantics."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.environment_wiring import (
    _merge_integration_read_allowlist_roots,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.applications._shared.production_platform_persistence import (
    build_reference_production_platform_persistence,
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications._shared.roster_agent_contract_authority import (
    materialize_manifest_contract_authority_lab_compat,
)
from intergrax.integrations.contracts.shipped_manifests import OTEL, SQLITE
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.governance.orchestration_decision_bound_effect_composition import (
    lab_orchestration_decision_requirement_policy,
)
from intergrax.tools.registry.wiring import ToolWiringContext
from testing_support.mcp_ac3_strict_product_memory_test_wiring import apply_strict_product_memory_test_patches

from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _profile_with_read_roots(*blocks: tuple[str, list[str]]) -> IntegrationProfile:
    options: dict[str, dict[str, object]] = {OTEL.slug: {}, SQLITE.slug: {}}
    for slug, roots in blocks:
        options[slug] = {"allowed_read_roots": roots}
    return IntegrationProfile(relational_store=SQLITE, options=options)


def test_merge_single_option_block_contributes_roots() -> None:
    ctx = ToolWiringContext()
    profile = _profile_with_read_roots(("block_a", ["/data/a"]))
    merged = _merge_integration_read_allowlist_roots(ctx, profile)
    assert merged.read_allowlist_roots == frozenset({"/data/a"})


def test_merge_two_option_blocks_preserve_both_root_sets() -> None:
    ctx = ToolWiringContext()
    profile = _profile_with_read_roots(
        ("block_a", ["/data/a"]),
        ("block_b", ["/data/b"]),
    )
    merged = _merge_integration_read_allowlist_roots(ctx, profile)
    assert merged.read_allowlist_roots == frozenset({"/data/a", "/data/b"})


def test_merge_preserves_existing_context_roots() -> None:
    ctx = ToolWiringContext(read_allowlist_roots=frozenset({"/existing"}))
    profile = _profile_with_read_roots(("block_a", ["/data/a"]))
    merged = _merge_integration_read_allowlist_roots(ctx, profile)
    assert merged.read_allowlist_roots == frozenset({"/existing", "/data/a"})


def test_merge_deduplicates_duplicate_roots() -> None:
    ctx = ToolWiringContext(read_allowlist_roots=frozenset({"/shared"}))
    profile = _profile_with_read_roots(
        ("block_a", ["/shared", "/data/a"]),
        ("block_b", ["/shared", "/data/b"]),
    )
    merged = _merge_integration_read_allowlist_roots(ctx, profile)
    assert merged.read_allowlist_roots == frozenset({"/shared", "/data/a", "/data/b"})


def test_merge_without_option_roots_keeps_existing_context() -> None:
    ctx = ToolWiringContext(read_allowlist_roots=frozenset({"/existing"}))
    profile = IntegrationProfile(relational_store=SQLITE, options={OTEL.slug: {}})
    merged = _merge_integration_read_allowlist_roots(ctx, profile)
    assert merged.read_allowlist_roots == frozenset({"/existing"})


def test_merge_ignores_malformed_string_allowed_read_roots() -> None:
    ctx = ToolWiringContext(read_allowlist_roots=frozenset({"/existing"}))
    profile = IntegrationProfile(
        relational_store=SQLITE,
        options={OTEL.slug: {"allowed_read_roots": "/not-a-list"}},
    )
    merged = _merge_integration_read_allowlist_roots(ctx, profile)
    assert merged.read_allowlist_roots == frozenset({"/existing"})


def test_lkw_factory_runtime_includes_staging_and_user_read_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_home = tmp_path / "factory-data"
    user_docs = tmp_path / "user-docs"
    data_home.mkdir()
    user_docs.mkdir()
    monkeypatch.setenv("LKW_DATA_HOME", str(data_home))
    monkeypatch.setenv("LOCAL_WORKSPACE_OBSERVABILITY_OTLP_ENDPOINT", "http://127.0.0.1:4318/v1/logs")
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", "lkw-test-tenant")
    monkeypatch.setenv("INTERGRAX_LLM_PROVIDER", "ollama")
    apply_strict_product_memory_test_patches(monkeypatch)
    monkeypatch.setenv("INTERGRAX_ALLOWED_READ_ROOTS", str(user_docs.resolve()))

    settings = LocalWorkspaceBackendSettings.from_env()
    env = build_local_workspace_environment_profile(settings)
    projection = build_lkw_test_registry_projection(settings)
    platform = build_reference_production_platform_persistence(db_path=tmp_path / "platform-kv.db")
    runtime = build_harness_host_runtime(
        LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        resolve_reference_production_strict_host_environment(env),
        settings=settings,
        registry_projection=projection,
        orchestration_decision_requirement_policy=lab_orchestration_decision_requirement_policy(),
        trace_db_path=tmp_path / "trace.db",
        runtime_events_db_path=tmp_path / "runtime-events.db",
        tenant_id="lkw-test-tenant",
        disable_human_decision_persistence=True,
        execution_continuation_state_store=open_production_execution_continuation_state_store(
            tmp_path / "continuation.state",
            missing_file_policy="empty",
        ),
        agent_contract_authority=materialize_manifest_contract_authority_lab_compat(
            LOCAL_WORKSPACE_APPLICATION_MANIFEST
        ),
        key_value_cache=platform.kv_store,
        document_store=platform.document_store,
    )
    roots = runtime.env_wiring.tool_wiring.wiring_context.read_allowlist_roots
    assert settings.managed_upload_staging_dir in roots
    assert settings.web_url_staging_dir in roots
    assert str(user_docs.resolve()) in roots


def test_lkw_factory_runtime_merges_multiple_option_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_home = tmp_path / "factory-data"
    data_home.mkdir()
    monkeypatch.setenv("LKW_DATA_HOME", str(data_home))
    monkeypatch.setenv("LOCAL_WORKSPACE_OBSERVABILITY_OTLP_ENDPOINT", "http://127.0.0.1:4318/v1/logs")
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", "lkw-test-tenant")
    monkeypatch.setenv("INTERGRAX_LLM_PROVIDER", "ollama")
    apply_strict_product_memory_test_patches(monkeypatch)

    settings = LocalWorkspaceBackendSettings.from_env()
    env = build_local_workspace_environment_profile(settings)
    integration = env.integration_profile.model_copy(
        update={
            "options": {
                **env.integration_profile.options,
                "extra_host": {"allowed_read_roots": ["/extra/read/root"]},
            }
        }
    )
    env = env.model_copy(update={"integration_profile": integration})
    projection = build_lkw_test_registry_projection(settings)
    platform = build_reference_production_platform_persistence(db_path=tmp_path / "platform-kv.db")
    runtime = build_harness_host_runtime(
        LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        resolve_reference_production_strict_host_environment(env),
        settings=settings,
        registry_projection=projection,
        orchestration_decision_requirement_policy=lab_orchestration_decision_requirement_policy(),
        trace_db_path=tmp_path / "trace.db",
        runtime_events_db_path=tmp_path / "runtime-events.db",
        tenant_id="lkw-test-tenant",
        disable_human_decision_persistence=True,
        execution_continuation_state_store=open_production_execution_continuation_state_store(
            tmp_path / "continuation.state",
            missing_file_policy="empty",
        ),
        agent_contract_authority=materialize_manifest_contract_authority_lab_compat(
            LOCAL_WORKSPACE_APPLICATION_MANIFEST
        ),
        key_value_cache=platform.kv_store,
        document_store=platform.document_store,
    )
    roots = runtime.env_wiring.tool_wiring.wiring_context.read_allowlist_roots
    assert settings.managed_upload_staging_dir in roots
    assert settings.web_url_staging_dir in roots
    assert "/extra/read/root" in roots
