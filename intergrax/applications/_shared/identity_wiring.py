# © Artur Czarnecki. All rights reserved.

"""Apply identity profile and optional OIDC provider to harness HTTP hosts."""

from __future__ import annotations

import os

from fastapi import FastAPI

from intergrax.applications._shared.harness_auth import HarnessAuthState, apply_harness_auth_middleware
from intergrax.applications.contracts.environment_profile import IdentityProfile
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.identity_provider import IdentityProviderBackend
from intergrax.integrations.registry.factory import resolve_from_profile
from intergrax.integrations.registry.profile import IntegrationProfile


def resolve_identity_provider_backend(
    integration_profile: IntegrationProfile | None,
) -> IdentityProviderBackend | None:
    """Resolve configured ``identity_provider`` integration when present."""
    if integration_profile is None:
        return None
    backend = integration_profile.instance_for_category(IntegrationCategory.IDENTITY_PROVIDER)
    if backend is None:
        slug = integration_profile.slug_for_category(IntegrationCategory.IDENTITY_PROVIDER)
        if slug is None:
            return None
        backend = resolve_from_profile(integration_profile, IntegrationCategory.IDENTITY_PROVIDER)
    if isinstance(backend, IdentityProviderBackend):
        return backend
    return None


def resolve_mcp_composition_harness_auth(
    profile: IdentityProfile,
    *,
    integration_profile: IntegrationProfile | None = None,
) -> HarnessAuthState | None:
    """Harness auth the host MCP server is composed with: the same state HTTP identity wiring applies.

    ``None`` when the profile configures no way to verify a caller, so a fail-closed host refuses
    MCP composition.
    """
    state = _application_harness_auth_state(profile, integration_profile=integration_profile)
    if state.identity_provider is None and state.resolved_api_key is None:
        return None
    return state


def _application_harness_auth_state(
    profile: IdentityProfile,
    *,
    integration_profile: IntegrationProfile | None,
) -> HarnessAuthState:
    api_key_service_id = profile.service_identities.get("harness") or "harness-api-key"
    api_key_tenant_id = (os.environ.get("INTERGRAX_HARNESS_TENANT_ID") or "").strip() or None
    return HarnessAuthState(
        identity_provider=resolve_identity_provider_backend(integration_profile),
        require_api_key=profile.require_api_key,
        resolved_api_key=(os.environ.get(profile.api_key_env) or "").strip() or None,
        tenant_required=profile.tenant_required,
        api_key_principal_tenant_id=api_key_tenant_id,
        api_key_principal_service_id=api_key_service_id,
    )


def wire_application_identity(
    app: FastAPI,
    profile: IdentityProfile,
    *,
    integration_profile: IntegrationProfile | None = None,
) -> HarnessAuthState:
    """
    Configure harness API key middleware and optional OIDC identity provider.

    When ``require_api_key`` is true and no key is configured, startup should fail
    in the host factory (same guard as lab strict harness).
    """
    state = _application_harness_auth_state(profile, integration_profile=integration_profile)
    if profile.require_api_key:
        if not state.resolved_api_key and state.identity_provider is None:
            raise ValueError(
                f"{profile.api_key_env} is required when identity_profile.require_api_key=true "
                "and no identity_provider integration is configured"
            )
    app.state.harness_auth = state
    apply_harness_auth_middleware(app, require_auth=profile.require_api_key)
    return state
