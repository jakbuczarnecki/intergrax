# © Artur Czarnecki. All rights reserved.

"""T-IGX-194-A: a STRICT host never imports an unattested integration or context entry point (FRZ-SEC-06)."""

from __future__ import annotations

import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.applications._shared import environment_wiring
from intergrax.applications._shared.context_wiring import (
    resolve_context_plugin_registry_from_environment,
    validate_context_plugin_ids,
)
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.context import bootstrap as context_bootstrap
from intergrax.core.catalog_bootstrap import reset_tier0_catalog_bootstrap_for_tests
from intergrax.core.plugin_env import INTERGRAX_DISCOVER_PLUGINS_ENV
from intergrax.core.plugins import discovery
from intergrax.core.plugins.admission import PluginAdmissionReasonCode, PluginProvenanceAdmission
from intergrax.core.plugins.discovery import EP_CONTEXT, EP_INTEGRATIONS, EntryPointSpec
from intergrax.core.plugins.first_party import is_first_party_entry_point
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from intergrax.integrations.registry.bootstrap import reset_default_integrations_state
from intergrax.integrations.registry.catalog import clear_catalog
from intergrax.runtime.security import defense_plugin_loader
from tests.support.entry_point_distribution import publish_entry_point_distribution

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = [pytest.mark.unit]


class _Stop(Exception):
    """Ends the host wiring right after its context catalog step."""


def _reset() -> None:
    clear_catalog()
    reset_default_integrations_state()
    reset_tier0_catalog_bootstrap_for_tests()
    discovery.reset_entry_point_spec_cache_for_tests()
    context_bootstrap.reset_context_catalog_bootstrap_for_tests()


@pytest.fixture
def imported(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Publish one unattested entry point per catalog group and record every import attempt."""
    _reset()
    loaded: list[str] = []

    def _specs(group: str) -> tuple[EntryPointSpec, ...]:
        if group not in (EP_INTEGRATIONS, EP_CONTEXT):
            return ()
        return (EntryPointSpec(name="unattested", group=group, value=f"{group}:Plugin", distribution="unattested"),)

    def _load(value: str) -> object:
        loaded.append(value.split(":")[0])
        return object

    monkeypatch.setattr(discovery, "iter_entry_point_specs", _specs)
    monkeypatch.setattr(context_bootstrap, "iter_entry_point_specs", _specs)
    monkeypatch.setattr(discovery, "load_entry_point_value", _load)
    # The defense loader has its own admission test; keep installed defense plugins out of this one.
    monkeypatch.setattr(defense_plugin_loader, "iter_entry_point_specs", lambda _group: ())
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    yield loaded
    _reset()


def _strict_env() -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="supply.catalog.provenance")
    return env.model_copy(update={"meta": env.meta.model_copy(update={"execution_mode": ExecutionMode.STRICT})})


def _provenance() -> PluginProvenanceAdmission:
    from intergrax.agent_distribution.ed25519_package_attestation_verifier import Ed25519PackageAttestationVerifier
    from intergrax.agent_distribution.trust import AgentPackageTrustPolicy

    return PluginProvenanceAdmission(
        trust_policy=AgentPackageTrustPolicy(),
        attestation_verifier=Ed25519PackageAttestationVerifier(key_provider=None),
    )


def test_strict_host_wiring_rejects_unattested_integration_and_context_plugins_before_import(
    imported: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results: list[context_bootstrap.ContextCatalogBootstrapResult] = []

    def _stop(_env: object, result: context_bootstrap.ContextCatalogBootstrapResult) -> None:
        results.append(result)
        raise _Stop

    monkeypatch.setattr(environment_wiring, "assert_strict_context_bootstrap_acceptable", _stop)
    settings = LabApplicationSettings.from_env()

    with pytest.raises(_Stop):
        environment_wiring.wire_application_environment(
            build_lab_manifest(settings),
            _strict_env(),
            conformance_check=False,
            plugin_provenance=_provenance(),
        )

    assert imported == [], "strict root imported an unattested entry point"
    report = results[0].load_report
    assert [item.reason_code for item in report.rejected] == [PluginAdmissionReasonCode.PLUGIN_PROVENANCE_MISSING]
    assert not report.critical_bootstrap_acceptable


def test_context_catalog_requires_a_provenance_policy_when_demanded(imported: list[str]) -> None:
    with pytest.raises(SecurityConfigurationError) as refusal:
        context_bootstrap.bootstrap_context_catalog(discover_entry_points=True, require_plugin_provenance=True)

    assert refusal.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert imported == []


def test_strict_context_helpers_do_not_discover_entry_points(imported: list[str]) -> None:
    env = _strict_env()
    env = env.model_copy(
        update={
            "context_profile": env.context_profile.model_copy(update={"context_plugin_ids": ["intergrax.builtin"]}),
        }
    )

    validate_context_plugin_ids(env)
    resolve_context_plugin_registry_from_environment(env)

    assert imported == []


def test_the_shipped_context_entry_point_does_not_block_a_strict_catalog() -> None:
    context_bootstrap.reset_context_catalog_bootstrap_for_tests()
    discovery.reset_entry_point_spec_cache_for_tests()

    result = context_bootstrap.bootstrap_context_catalog(
        discover_entry_points=True,
        plugin_provenance=_provenance(),
        require_plugin_provenance=True,
    )

    assert result.load_report.critical_bootstrap_acceptable
    assert "intergrax.builtin" in result.catalog_plugin_ids


@pytest.fixture
def published_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Publish one real unattested context entry point; yield its target module name."""
    module = f"sec06_context_{uuid.uuid4().hex}"
    publish_entry_point_distribution(tmp_path, group=EP_CONTEXT, name="sec06", module=module)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    _reset()
    yield module
    _reset()
    sys.modules.pop(module, None)


@pytest.mark.parametrize(
    "posture",
    [{"execution_mode": ExecutionMode.STRICT}, {"application_profile": ApplicationProfile.PRODUCT}],
    ids=["strict", "product_non_strict"],
)
def test_sec_06_context_registry_helper_imports_no_entry_point_on_a_fail_closed_posture(
    published_context: str,
    posture: dict[str, object],
) -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06.context.helper")
    env = env.model_copy(update={"meta": env.meta.model_copy(update=posture)})

    resolve_context_plugin_registry_from_environment(env)

    assert published_context not in sys.modules


def test_sec_06_context_registry_helper_still_discovers_on_lab(
    published_context: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06.context.helper.lab")
    # Unguarded discovery collides on the platform's own builtin entry point; leave it out of the listing.
    listed = discovery.iter_entry_point_specs
    monkeypatch.setattr(
        discovery,
        "iter_entry_point_specs",
        lambda group: tuple(spec for spec in listed(group) if not is_first_party_entry_point(spec)),
    )

    resolve_context_plugin_registry_from_environment(env)

    assert published_context in sys.modules
