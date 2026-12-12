# © Artur Czarnecki. All rights reserved.

"""ACP-MIG-7 — post-fleet-migration host binding smoke for key Tier-3 manifests."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.wiring import build_application_registry
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.contracts.agent_run_enums import CognitivePattern
from intergrax.fastapi_core.config import ApiEnvironment

from dispute_sim_application.host.agent_builders import DISPUTE_SIM_AGENT_BUILDERS
from dispute_sim_application.manifest import DISPUTE_SIM_APPLICATION_MANIFEST
from lab_application.host.agent_builders import LAB_AGENT_BUILDERS
from lab_application.host.settings import LabApplicationSettings
from lab_application.host.wiring import build_lab_registry
from lab_application.manifest import build_lab_manifest
from legal_application.host.settings import LegalBackendSettings
from legal_application.tests.legal_ac3_projection import build_legal_test_registry_projection
from local_workspace_application.host.agent_builders import LOCAL_WORKSPACE_AGENT_BUILDERS
from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.lkw_test_composition import lkw_test_settings
from research_application.host.agent_builders import RESEARCH_AGENT_BUILDERS
from research_application.manifest import RESEARCH_APPLICATION_MANIFEST
from research_application.tests.research_ac3_projection import (
    build_research_test_registry_projection,
)
from research_application.tests.research_strict_host_support import (
    install_research_strict_environment,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

MIGRATED_AGENT_IDS = frozenset(
    {
        "echo",
        "signoff_probe",
        "research",
        "research-summary",
        "legal",
        "local_indexer",
        "local_search",
        "local_synthesizer",
        "dispute_intake",
        "dispute_analyst",
        "dispute_strategist",
        "dispute_scenario",
        "organization_worker",
        "intergrax_assistant",
        "problem_radar",
        "vendor_discovery",
    }
)


def _assert_migrated_contract(agent_id: str, registry) -> None:
    contract = registry.get_contract(agent_id)
    assert contract.cognitive_pattern == CognitivePattern.REFLEX
    assert contract.pattern_version


def _set_product_vector_settings(monkeypatch: pytest.MonkeyPatch, tenant_id: str) -> None:
    """Operator-required vector settings of a product host, with explicit test values."""
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_QDRANT_TENANT_ID", tenant_id)


def test_lab_manifest_registry_migrated_agents() -> None:
    settings = LabApplicationSettings(
        include_echo=True,
        include_signoff_probe=True,
        include_research=True,
        include_mock_agents=False,
    )
    registry = build_lab_registry(settings=settings)
    for agent_id in ("echo", "signoff_probe", "research", "research-summary"):
        if registry.has(agent_id):
            _assert_migrated_contract(agent_id, registry)


def test_legal_host_registry_migrated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _set_product_vector_settings(monkeypatch, "legal-test-tenant")
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    settings = LegalBackendSettings(
        host_tenant_id="legal-test-tenant",
        observability_otlp_endpoint="http://127.0.0.1:4317",
        environment=ApiEnvironment.DEV,
        legal_product_profile="strict_legal",
        legal_llm_provider="ollama",
        legal_default_agent_id="legal",
        route_prefix="/v1/legal",
        identity_source="body_or_context",
        cors_allow_origins=frozenset(),
        allowed_hosts=frozenset(),
        openapi_enabled_override=None,
        session_sqlite_path=None,
        enable_rag=True,
        enable_websearch=True,
        # Tools the legal skill bundle requires beyond the flag-driven defaults (LEGAL_ENABLED_TOOLS).
        extra_enabled_tool_ids=(
            "knowledge.search",
            "memory.read",
            "memory.write",
            "workspace.read_file",
            "workspace.write_file",
        ),
    )
    registry = build_legal_test_registry_projection(settings).agent_registry
    assert registry.has("legal")
    _assert_migrated_contract("legal", registry)


def test_research_host_registry_migrated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    install_research_strict_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("RESEARCH_HOST_TENANT_ID", "research-test-tenant")
    _set_product_vector_settings(monkeypatch, "research-test-tenant")
    registry = build_research_test_registry_projection().agent_registry
    for agent_id in ("research", "research-summary"):
        assert registry.has(agent_id)
        _assert_migrated_contract(agent_id, registry)


def test_lkw_host_registry_migrated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_LLM_PROVIDER", "ollama")
    settings = lkw_test_settings()
    ctx = ApplicationBuildContext.for_manifest(
        LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        settings=settings,
        environment=build_local_workspace_environment_profile(settings),
    )
    registry = build_application_registry(
        LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        ctx,
        builders=LOCAL_WORKSPACE_AGENT_BUILDERS,
    )
    for agent_id in ("local_indexer", "local_search", "local_synthesizer"):
        assert registry.has(agent_id)
        _assert_migrated_contract(agent_id, registry)


def test_dsw_host_registry_migrated() -> None:
    ctx = ApplicationBuildContext.for_manifest(DISPUTE_SIM_APPLICATION_MANIFEST)
    registry = build_application_registry(
        DISPUTE_SIM_APPLICATION_MANIFEST,
        ctx,
        builders=DISPUTE_SIM_AGENT_BUILDERS,
    )
    for agent_id in (
        "dispute_intake",
        "dispute_analyst",
        "dispute_strategist",
        "dispute_scenario",
    ):
        assert registry.has(agent_id)
        _assert_migrated_contract(agent_id, registry)


def test_lab_manifest_builders_round_trip() -> None:
    settings = LabApplicationSettings(include_echo=True, include_mock_agents=False)
    manifest = build_lab_manifest(settings)
    ctx = ApplicationBuildContext.for_manifest(manifest, settings=settings)
    registry = build_application_registry(manifest, ctx, builders=LAB_AGENT_BUILDERS)
    assert registry.has("echo")
    _assert_migrated_contract("echo", registry)


def test_research_manifest_builders_round_trip() -> None:
    ctx = ApplicationBuildContext.for_manifest(RESEARCH_APPLICATION_MANIFEST)
    registry = build_application_registry(
        RESEARCH_APPLICATION_MANIFEST,
        ctx,
        builders=RESEARCH_AGENT_BUILDERS,
    )
    for agent_id in ("research", "research-summary"):
        _assert_migrated_contract(agent_id, registry)
