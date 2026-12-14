# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P17: a host resolves its notification adapter from a catalog it has not bootstrapped yet."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.notification_wiring import resolve_host_notification_adapter
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.core.binding import IntegrationBinding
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
