# © Artur Czarnecki. All rights reserved.

"""PLUGIN-SEC-ADOPTION-1: Tier-3 canonical security plugin bootstrap ownership."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import pytest
from intergrax.agent_distribution.ed25519_package_attestation_verifier import Ed25519PackageAttestationVerifier
from intergrax.agent_distribution.package_attestation import StaticPublisherVerificationKeyProvider
from intergrax.agent_distribution.trust import AgentPackageTrustPolicy
from intergrax.applications._shared import environment_wiring as environment_wiring_module
from intergrax.applications._shared.context_wiring import ContextAssemblyError
from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.applications._shared.security_assembly_resolver import SecurityAssemblyError
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    MemoryProfile,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.platform_plugin_evidence import (
    PLATFORM_PLUGIN_DOMAIN_CONTEXT,
    PLATFORM_PLUGIN_DOMAIN_SECURITY,
)
from intergrax.context.bootstrap import reset_context_catalog_bootstrap_for_tests
from intergrax.context.registry import clear_context_plugin_catalog
from intergrax.core.catalog_bootstrap import bootstrap_catalogs, reset_tier0_catalog_bootstrap_for_tests
from intergrax.core.plugin_env import INTERGRAX_DISCOVER_PLUGINS_ENV
from intergrax.core.plugins.admission import PluginAdmissionReasonCode, PluginProvenanceAdmission
from intergrax.core.plugins.discovery import (
    EP_CONTEXT,
    EP_MEMORY_STORES,
    EP_SECURITY_DEFENSES,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.core.security_bootstrap import SecurityBootstrapResult, bootstrap_security_providers
from intergrax.integrations.registry.bootstrap import reset_default_integrations_state
from intergrax.integrations.registry.catalog import clear_catalog
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.memory.resolver.errors import MemoryStorePluginResolutionError
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.security.defense_plugin import SecurityFailMode, SecurityInspectionResult
from intergrax.runtime.security.defense_registry import (
    get_security_defense_plugin,
    reset_security_defense_registry_for_tests,
)
from intergrax.skills.registry.bootstrap import reset_default_skills_for_tests
from intergrax.skills.registry.catalog import clear_skill_catalog
from intergrax.tools.registry.bootstrap import reset_default_tools_bootstrap
from intergrax.tools.registry.catalog import clear_tool_catalog

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_GROUP = "intergrax.security_defenses"
# STRICT composes skill policy fragments only under a host tenant scope (fail-closed).
_STRICT_TENANT = "tenant-adoption"


class _EntryPoint:
    def __init__(self, name: str, value: str, group: str) -> None:
        self.name = name
        self.value = value
        self.group = group


class _EntryPoints:
    def __init__(self, entries: list[_EntryPoint]) -> None:
        self._entries = entries

    def select(self, *, group: str) -> list[_EntryPoint]:
        return [entry for entry in self._entries if entry.group == group]


class _AlphaDefense:
    plugin_id = "lab.alpha"
    version = "1.0.0"
    hook_points = frozenset()
    priority = 0
    fail_mode = SecurityFailMode.FAIL_CLOSED

    def inspect(self, point: HookPoint, ctx: object) -> SecurityInspectionResult:
        return SecurityInspectionResult(plugin_id=self.plugin_id, hook_point=str(point))


class _GammaDefense:
    plugin_id = "lab.alpha"
    version = "1.0.0"
    hook_points = frozenset()
    priority = 0
    fail_mode = SecurityFailMode.FAIL_CLOSED

    def inspect(self, point: HookPoint, ctx: object) -> SecurityInspectionResult:
        return SecurityInspectionResult(plugin_id=self.plugin_id, hook_point=str(point))


class _NotADefense:
    pass


class _UnsupportedContextTarget:
    value = "not-a-plugin"


@pytest.fixture(autouse=True)
def _reset_plugin_state() -> None:
    clear_catalog()
    clear_tool_catalog()
    clear_skill_catalog()
    reset_default_integrations_state()
    reset_default_tools_bootstrap()
    reset_default_skills_for_tests()
    reset_tier0_catalog_bootstrap_for_tests()
    reset_entry_point_spec_cache_for_tests()
    reset_security_defense_registry_for_tests()
    reset_context_catalog_bootstrap_for_tests()
    clear_context_plugin_catalog()
    yield
    clear_catalog()
    clear_tool_catalog()
    clear_skill_catalog()
    reset_default_integrations_state()
    reset_default_tools_bootstrap()
    reset_default_skills_for_tests()
    reset_tier0_catalog_bootstrap_for_tests()
    reset_entry_point_spec_cache_for_tests()
    reset_security_defense_registry_for_tests()
    reset_context_catalog_bootstrap_for_tests()
    clear_context_plugin_catalog()


@pytest.fixture(autouse=True)
def _stub_environment_llm_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    from testing_support.application_environment_test_support import stub_environment_llm_adapter

    stub_environment_llm_adapter(monkeypatch)


def _install_eps(monkeypatch: pytest.MonkeyPatch, entries: list[_EntryPoint]) -> None:
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: _EntryPoints(entries))


def _ep(name: str, attr: str) -> _EntryPoint:
    return _EntryPoint(name, f"{__name__}:{attr}", _GROUP)


def _context_ep(name: str, attr: str) -> _EntryPoint:
    return _EntryPoint(name, f"{__name__}:{attr}", EP_CONTEXT)


def _memory_ep(name: str, value: str) -> _EntryPoint:
    return _EntryPoint(name, value, EP_MEMORY_STORES)


def _strict_env(profile_id: str) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id=profile_id)
    return env.model_copy(
        update={
            "meta": env.meta.model_copy(update={"execution_mode": ExecutionMode.STRICT}),
            # STRICT fails closed without an embedding binding (FC-3); these plugin-adoption tests need no RAG.
            "context_profile": env.context_profile.model_copy(
                update={"enable_rag": False, "enable_websearch": False},
            ),
            # Tenant-scoped memory needs a tenant in STRICT (Q-TEN-10); no tenant is composed here.
            "memory_profile": env.memory_profile.model_copy(
                update={
                    "enable_user_memory": False,
                    "enable_org_memory": False,
                    "enable_long_term_memory": False,
                },
            ),
        },
    )


def _lab_provenance() -> PluginProvenanceAdmission:
    """Explicit lab provenance admission: unsigned in-process stubs pass, invalid attestations do not."""
    return PluginProvenanceAdmission(
        trust_policy=AgentPackageTrustPolicy(forbid_unsigned_or_unqualified=False),
        attestation_verifier=Ed25519PackageAttestationVerifier(
            key_provider=StaticPublisherVerificationKeyProvider({}),
        ),
    )


def test_bootstrap_catalogs_does_not_invoke_security_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    original = bootstrap_security_providers

    def _spy(**kwargs: object) -> object:
        calls.append(dict(kwargs))
        return original(**kwargs)

    monkeypatch.setattr(
        "intergrax.core.security_bootstrap.bootstrap_security_providers",
        _spy,
    )
    bootstrap_catalogs(register_shipped=False, discover_entry_points=False)
    bootstrap_catalogs(register_shipped=False, discover_entry_points=False)
    assert calls == []


def test_wire_application_environment_bootstraps_security_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    original = environment_wiring_module.bootstrap_security_providers

    def _count(**kwargs: object) -> object:
        calls.append(dict(kwargs))
        return original(**kwargs)

    monkeypatch.setattr(environment_wiring_module, "bootstrap_security_providers", _count)
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    _install_eps(monkeypatch, [_ep("alpha", "_AlphaDefense")])

    settings = LabApplicationSettings.from_env()
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec.adoption.once")
    wiring = wire_application_environment(build_lab_manifest(settings), env, conformance_check=False)

    assert len(calls) == 1
    security_report = wiring.platform_plugin_evidence.report_for(PLATFORM_PLUGIN_DOMAIN_SECURITY)
    assert security_report is not None
    assert security_report.group == EP_SECURITY_DEFENSES
    assert [item.name for item in security_report.accepted] == ["alpha"]
    assert security_report.critical_bootstrap_acceptable is True
    assert not any(
        item.reason_code is PluginAdmissionReasonCode.ALREADY_REGISTERED for item in security_report.rejected
    )
    assert get_security_defense_plugin("lab.alpha") is not None


def test_wire_application_environment_security_evidence_matches_canonical_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[object] = []
    original = environment_wiring_module._bootstrap_application_security_providers

    def _capture(
        env: ApplicationEnvironmentProfile,
        plugin_provenance: PluginProvenanceAdmission | None,
    ) -> SecurityBootstrapResult:
        result = original(env, plugin_provenance)
        captured.append(result.load_report)
        return result

    monkeypatch.setattr(
        environment_wiring_module,
        "_bootstrap_application_security_providers",
        _capture,
    )
    settings = LabApplicationSettings.from_env()
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec.adoption.evidence")
    wiring = wire_application_environment(build_lab_manifest(settings), env, conformance_check=False)

    assert captured
    assert wiring.platform_plugin_evidence.report_for(PLATFORM_PLUGIN_DOMAIN_SECURITY) is captured[0]


def test_strict_wire_application_environment_fails_on_invalid_security_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    _install_eps(
        monkeypatch,
        [
            _ep("alpha", "_AlphaDefense"),
            _ep("nope", "_NotADefense"),
        ],
    )
    settings = LabApplicationSettings.from_env()
    env = _strict_env("sec.adoption.strict-invalid")

    with pytest.raises(SecurityAssemblyError, match="invalid_target_type"):
        wire_application_environment(
            build_lab_manifest(settings), env, conformance_check=False, plugin_provenance=_lab_provenance()
        )


def test_strict_wire_application_environment_fails_on_plugin_id_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    _install_eps(
        monkeypatch,
        [
            _ep("foo", "_AlphaDefense"),
            _ep("bar", "_GammaDefense"),
        ],
    )
    settings = LabApplicationSettings.from_env()
    env = _strict_env("sec.adoption.strict-collision")

    with pytest.raises(SecurityAssemblyError, match="plugin_id_collision"):
        wire_application_environment(
            build_lab_manifest(settings), env, conformance_check=False, plugin_provenance=_lab_provenance()
        )


def test_strict_wire_application_environment_allows_valid_security_plugin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    _install_eps(monkeypatch, [_ep("alpha", "_AlphaDefense")])
    settings = LabApplicationSettings.from_env()
    env = _strict_env("sec.adoption.strict-ok")

    wiring = wire_application_environment(
        build_lab_manifest(settings),
        env,
        conformance_check=False,
        plugin_provenance=_lab_provenance(),
        tenant_id=_STRICT_TENANT,
    )

    security_report = wiring.platform_plugin_evidence.report_for(PLATFORM_PLUGIN_DOMAIN_SECURITY)
    assert security_report is not None
    assert security_report.critical_bootstrap_acceptable is True
    assert get_security_defense_plugin("lab.alpha") is not None


def test_wire_application_environment_discovery_disabled_security_evidence_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.delenv(INTERGRAX_DISCOVER_PLUGINS_ENV, raising=False)
    _install_eps(monkeypatch, [_ep("alpha", "_AlphaDefense")])
    settings = LabApplicationSettings.from_env()
    env = _strict_env("sec.adoption.discovery-off")

    wiring = wire_application_environment(
        build_lab_manifest(settings), env, conformance_check=False, tenant_id=_STRICT_TENANT
    )

    security_report = wiring.platform_plugin_evidence.report_for(PLATFORM_PLUGIN_DOMAIN_SECURITY)
    assert security_report is not None
    assert security_report.registered_count == 0
    assert security_report.accepted == ()
    assert security_report.critical_bootstrap_acceptable is True
    assert get_security_defense_plugin("harness.strict_injection") is not None


def test_strict_wire_application_environment_fails_on_invalid_context_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    _install_eps(
        monkeypatch,
        [_context_ep("unsupported_ep", "_UnsupportedContextTarget")],
    )
    settings = LabApplicationSettings.from_env()
    env = _strict_env("ctx.adoption.strict-invalid")

    with pytest.raises(ContextAssemblyError, match="invalid_target_type"):
        wire_application_environment(
            build_lab_manifest(settings), env, conformance_check=False, plugin_provenance=_lab_provenance()
        )


def test_non_strict_wire_application_environment_allows_invalid_context_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    _install_eps(
        monkeypatch,
        [_context_ep("unsupported_ep", "_UnsupportedContextTarget")],
    )
    settings = LabApplicationSettings.from_env()
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="ctx.adoption.non-strict-invalid")

    wiring = wire_application_environment(build_lab_manifest(settings), env, conformance_check=False)

    context_report = wiring.platform_plugin_evidence.report_for(PLATFORM_PLUGIN_DOMAIN_CONTEXT)
    assert context_report is not None
    assert context_report.critical_bootstrap_acceptable is False


def test_strict_wire_application_environment_fails_on_failed_memory_plugin_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_profile_ep = (
        "tests.fixtures.plugin_packages.memory_store_plugin.memory_store_plugin.plugin:"
        "ExternalInMemoryUserProfileStorePlugin"
    )
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    _install_eps(
        monkeypatch,
        [
            _memory_ep("external_user_profile", user_profile_ep),
            _memory_ep("broken_sibling", "not-a-valid-target"),
        ],
    )
    settings = LabApplicationSettings.from_env()
    env = _strict_env("mem.adoption.strict-failed-sibling").model_copy(
        update={
            "integration_profile": IntegrationProfile(),
            "memory_profile": MemoryProfile(
                user_profile_store_plugin_id="external.in_memory_user_profile",
            ),
        },
    )

    with pytest.raises(MemoryStorePluginResolutionError, match="memory plugin load failed: broken_sibling"):
        wire_application_environment(
            build_lab_manifest(settings), env, conformance_check=False, plugin_provenance=_lab_provenance()
        )


def test_non_strict_wire_application_environment_allows_failed_memory_plugin_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_profile_ep = (
        "tests.fixtures.plugin_packages.memory_store_plugin.memory_store_plugin.plugin:"
        "ExternalInMemoryUserProfileStorePlugin"
    )
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    _install_eps(
        monkeypatch,
        [
            _memory_ep("external_user_profile", user_profile_ep),
            _memory_ep("broken_sibling", "not-a-valid-target"),
        ],
    )
    settings = LabApplicationSettings.from_env()
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="mem.adoption.non-strict-failed").model_copy(
        update={
            "integration_profile": IntegrationProfile(),
            "memory_profile": MemoryProfile(
                user_profile_store_plugin_id="external.in_memory_user_profile",
            ),
        },
    )

    wiring = wire_application_environment(build_lab_manifest(settings), env, conformance_check=False)

    memory_report = wiring.platform_plugin_evidence.memory_report()
    assert memory_report is not None
    assert len(memory_report.failed) == 1
    assert memory_report.critical_bootstrap_acceptable is False
