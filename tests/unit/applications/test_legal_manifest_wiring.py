# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.wiring import build_application_registry
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.fastapi_core.config import ApiEnvironment

from legal_application.host.settings import LegalBackendSettings
from legal_application.host.wiring import build_legal_manifest
from legal_application.manifest import LEGAL_APPLICATION_MANIFEST
from legal_application.tests.legal_reference_lifecycle import activated_legal_composition

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _dev_settings(**overrides: object) -> LegalBackendSettings:
    base = dict(
        environment=ApiEnvironment.DEV,
        legal_product_profile="strict_legal",
        legal_llm_provider="ollama",
        legal_default_agent_id="legal-default",
        route_prefix="/v1/legal",
        identity_source="body_or_context",
        cors_allow_origins=frozenset(),
        allowed_hosts=frozenset(),
        openapi_enabled_override=None,
        session_sqlite_path=None,
        host_tenant_id="legal-test-tenant",
        observability_otlp_endpoint="http://127.0.0.1:4317",
    )
    base.update(overrides)
    return LegalBackendSettings(**base)  # type: ignore[arg-type]


def test_legal_manifest_is_product_profile() -> None:
    assert LEGAL_APPLICATION_MANIFEST.profile.value == "product"
    assert len(LEGAL_APPLICATION_MANIFEST.enabled_agents()) == 1
    assert LEGAL_APPLICATION_MANIFEST.enabled_agents()[0].default is True


def test_build_legal_manifest_overrides_contract_id() -> None:
    settings = _dev_settings(legal_default_agent_id="custom-legal-id")
    manifest = build_legal_manifest(settings)
    assert manifest.agents[0].contract_id == "custom-legal-id"


def test_legal_environment_observability_assembly_valid(tmp_path: Path) -> None:
    from intergrax.applications._shared.observability_assembly_resolver import (
        assert_observability_assembly_valid,
    )
    from intergrax.applications._shared.observability_wiring import wire_application_observability

    from legal_application.host.wiring import build_legal_environment_profile

    env = build_legal_environment_profile(_dev_settings())
    assert env.integration_profile.observability_backend is not None
    wiring = wire_application_observability(env, runtime_events_db_path=tmp_path / "events.db")
    assert_observability_assembly_valid(wiring, env)


@pytest.mark.no_ci
def test_build_legal_registry_materializes_default_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Operator-required settings of the strict legal host, with explicit test values.
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setenv("INTERGRAX_INTEGRATION_NOTIFICATION_CHANNEL", "log")
    settings = _dev_settings(legal_default_agent_id="legal", enable_rag=True, enable_websearch=True)
    with activated_legal_composition(settings, tmp_path) as (_, projection):
        assert projection.agent_registry.has("legal")


@pytest.mark.no_ci
def test_build_legal_registry_passes_tool_context() -> None:
    # The legal.contract_review skill needs rag.retrieve and websearch.query; the host enables both explicitly.
    settings = _dev_settings(enable_rag=True, enable_websearch=True)
    manifest = build_legal_manifest(settings)
    from legal_application.host.tool_wiring import wire_legal_tools

    tool_wiring = wire_legal_tools(settings=settings)
    from intergrax.applications._shared.application_composition_context import (
        composition_for_factory_context,
    )

    ctx = ApplicationBuildContext.for_manifest(manifest, settings=settings)
    composition = composition_for_factory_context(
        ctx,
        tool_profile=tool_wiring.profile,
        tool_wiring_context=tool_wiring.wiring_context,
        skill_profile=manifest.environment.skill_profile,
    )
    registry = build_application_registry(manifest, ctx, composition=composition)
    assert registry.list_agent_ids()
