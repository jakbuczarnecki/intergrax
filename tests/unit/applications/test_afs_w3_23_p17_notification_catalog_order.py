# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P17: a host resolves its notification adapter from a catalog it has not bootstrapped yet."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.notification_wiring import resolve_host_notification_adapter
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.binding import IntegrationBinding
from intergrax.integrations.providers.notification_channel.log.manifest import MANIFEST as LOG
from intergrax.integrations.registry import bootstrap, catalog
from intergrax.integrations.registry.profile import IntegrationProfile

pytestmark = pytest.mark.unit


@pytest.fixture
def unbootstrapped_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalog, "_CATALOG", {})
    monkeypatch.setattr(bootstrap, "_BOOTSTRAPPED", False)


def _env_with_notification_binding() -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.product_defaults(skill_bundles=["harness"], profile_id="p17.order")
    profile = (env.integration_profile or IntegrationProfile()).model_copy(
        update={
            "notification_channel": IntegrationBinding.from_manifest(LOG),
            "options": {LOG.slug: {}},
        },
    )
    return env.model_copy(update={"integration_profile": profile})


def test_bound_notification_channel_resolves_before_catalog_bootstrap(unbootstrapped_catalog: None) -> None:
    env = _env_with_notification_binding()
    adapter = resolve_host_notification_adapter(env, integration_profile=env.integration_profile)
    assert adapter is not None


def test_strict_host_without_notification_binding_still_refuses(unbootstrapped_catalog: None) -> None:
    env = ApplicationEnvironmentProfile.product_defaults(skill_bundles=["harness"], profile_id="p17.unbound")
    env = env.model_copy(update={"integration_profile": IntegrationProfile()})
    with pytest.raises(IntegrationConfigurationError, match="notification_channel binding is required"):
        resolve_host_notification_adapter(env, integration_profile=env.integration_profile)


def test_dispute_sim_binds_the_notification_channel_the_operator_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dispute_sim_application.host.environment_profile import build_dispute_sim_environment_profile
    from dispute_sim_application.host.settings import DisputeSimBackendSettings
    from dispute_sim_application.host.wiring import apply_operator_notification_channel

    env = build_dispute_sim_environment_profile(DisputeSimBackendSettings.from_env())
    monkeypatch.delenv("INTERGRAX_INTEGRATION_NOTIFICATION_CHANNEL", raising=False)
    assert apply_operator_notification_channel(env) == env

    monkeypatch.setenv("INTERGRAX_INTEGRATION_NOTIFICATION_CHANNEL", LOG.slug)
    bound = apply_operator_notification_channel(env)
    assert bound.integration_profile.notification_channel is not None
    assert bound.integration_profile.notification_channel.slug == LOG.slug


@pytest.fixture
def entry_point_plugin(monkeypatch: pytest.MonkeyPatch, unbootstrapped_catalog: None) -> list[str]:
    """Publish one entry-point integration plugin, discovery enabled; record every import attempt."""
    from intergrax.core import catalog_bootstrap
    from intergrax.core.plugin_env import INTERGRAX_DISCOVER_PLUGINS_ENV
    from intergrax.core.plugins import discovery
    from intergrax.core.plugins.discovery import EP_INTEGRATIONS, EntryPointSpec

    monkeypatch.setattr(catalog_bootstrap, "_tier0_shipped_done", False)
    discovery.reset_entry_point_spec_cache_for_tests()
    loaded: list[str] = []

    def _specs(group: str) -> tuple[EntryPointSpec, ...]:
        if group != EP_INTEGRATIONS:
            return ()
        return (EntryPointSpec(name="p17-plugin", group=group, value="p17_plugin:Plugin", distribution="p17-plugin"),)

    def _load(value: str) -> object:
        loaded.append(value)
        return object

    monkeypatch.setattr(discovery, "iter_entry_point_specs", _specs)
    monkeypatch.setattr(discovery, "load_entry_point_value", _load)
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    yield loaded
    discovery.reset_entry_point_spec_cache_for_tests()


def _provenance(*, forbid_unsigned: bool):
    from intergrax.agent_distribution.ed25519_package_attestation_verifier import Ed25519PackageAttestationVerifier
    from intergrax.agent_distribution.trust import AgentPackageTrustPolicy
    from intergrax.core.plugins.admission import PluginProvenanceAdmission

    return PluginProvenanceAdmission(
        trust_policy=AgentPackageTrustPolicy(forbid_unsigned_or_unqualified=forbid_unsigned),
        attestation_verifier=Ed25519PackageAttestationVerifier(key_provider=None),
    )


def test_resolving_a_bound_channel_imports_no_entry_point_plugin(entry_point_plugin: list[str]) -> None:
    env = _env_with_notification_binding()
    resolve_host_notification_adapter(env, integration_profile=env.integration_profile)
    assert entry_point_plugin == []


def test_later_bootstrap_with_provenance_still_applies_its_policy(entry_point_plugin: list[str]) -> None:
    from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog

    env = _env_with_notification_binding()
    resolve_host_notification_adapter(env, integration_profile=env.integration_profile)
    assert entry_point_plugin == []

    # STRICT policy: an unattested plugin is refused before import.
    bootstrap_application_integration_catalog(
        plugin_provenance=_provenance(forbid_unsigned=True),
        require_plugin_provenance=True,
    )
    assert entry_point_plugin == []

    # Admitting policy: the same later bootstrap discovers and imports the plugin.
    bootstrap_application_integration_catalog(
        plugin_provenance=_provenance(forbid_unsigned=False),
        require_plugin_provenance=True,
    )
    assert entry_point_plugin == ["p17_plugin:Plugin"]
