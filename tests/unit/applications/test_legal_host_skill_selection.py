# © Artur Czarnecki. All rights reserved.

"""The legal environment built from settings offers a skill only together with its tools."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.skills.providers.legal.plugin import LegalSkillPlugin

from legal_application.host.host_runtime_composition import resolve_legal_memory_admission_evidence
from legal_application.host.settings import LegalBackendSettings
from legal_application.host.wiring import build_legal_environment_profile, build_legal_manifest

_LEGAL_SKILL_IDS = frozenset(manifest.skill_id for manifest in LegalSkillPlugin.skill_manifests())


def _settings(*, rag: bool, websearch: bool) -> LegalBackendSettings:
    return LegalBackendSettings(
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
        enable_rag=rag,
        enable_websearch=websearch,
        observability_otlp_endpoint="http://127.0.0.1:4318",
    )


@pytest.mark.parametrize(
    ("rag", "websearch", "expected"),
    [
        (False, False, []),
        (True, False, []),
        (True, True, ["legal.contract_review"]),
    ],
    ids=["no_tools", "retrieval_only", "retrieval_and_web_search"],
)
def test_legal_skills_follow_enabled_tools(
    rag: bool,
    websearch: bool,
    expected: list[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Operator configuration of a strict start: OTLP endpoint, sandbox root and the embedding provider
    # (the builder profile names none; the shipped manifest names this one).
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path))
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    settings = _settings(rag=rag, websearch=websearch)

    with caplog.at_level(logging.WARNING, logger="legal_application.host.wiring"):
        env = build_legal_environment_profile(settings)

    skills = env.capabilities.skills
    assert skills.enabled == expected
    assert skills.enabled_bundles == []
    assert skills.register_all_catalog_bundles is False
    tools = set(env.tool_profile.enabled)
    for manifest in LegalSkillPlugin.skill_manifests():
        if manifest.skill_id in skills.enabled:
            assert set(manifest.tool_ids) <= tools
    left_out = {record.args[0] for record in caplog.records if record.name == "legal_application.host.wiring"}
    assert left_out == _LEGAL_SKILL_IDS - set(expected)

    wire_application_environment(
        build_legal_manifest(settings),
        env,
        settings=settings,
        conformance_check=False,
        tenant_id="tenant-legal",
        memory_admission_evidence=resolve_legal_memory_admission_evidence(),
    )
