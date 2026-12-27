# © Artur Czarnecki. All rights reserved.

"""The platform identity of this host: harness auth for the doors, JWT verifier for ``ApiConfig``.

Fail closed: without a configured identity provider the host does not start.
"""

from __future__ import annotations

from dataclasses import replace

from fastapi import HTTPException
from intergrax.applications._shared.identity_wiring import resolve_mcp_composition_harness_auth
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.fastapi_core.auth.providers.jwt.verifier import JwtClaims, JwtVerifier
from intergrax.http_auth.harness_auth import HarnessAuthState, verify_harness_bearer_identity
from intergrax.http_auth.harness_principal import identity_user_to_harness_principal
from intergrax.integrations.contracts.identity_provider import IdentityProviderBackend


def build_harness_auth(
    environment: ApplicationEnvironmentProfile,
    *,
    identity_provider_slug: str | None,
    identity_provider: IdentityProviderBackend | None = None,
) -> HarnessAuthState:
    """Harness auth with a required tenant; ``identity_provider`` overrides the configured slug."""
    integration = environment.integration_profile
    if identity_provider_slug is not None and integration is not None:
        integration = integration.model_copy(update={"identity_provider": identity_provider_slug})
    state = resolve_mcp_composition_harness_auth(environment.identity_profile, integration_profile=integration)
    state = state or HarnessAuthState()
    if identity_provider is not None:
        state = replace(state, identity_provider=identity_provider)
    if state.identity_provider is None:
        raise RuntimeError("scenario_studio_application needs an identity provider (SCENARIO_STUDIO_IDENTITY_PROVIDER)")
    return replace(state, tenant_required=True)


class IdentityProviderJwtVerifier(JwtVerifier):
    """Platform ``JwtVerifier`` over the identity provider; no claim is synthesized."""

    def __init__(self, identity_provider: IdentityProviderBackend) -> None:
        self._identity_provider = identity_provider

    def verify(self, token: str) -> JwtClaims | None:
        try:
            user = verify_harness_bearer_identity(
                authorization=f"Bearer {token}", identity_provider=self._identity_provider
            )
            if user is None:
                return None
            principal = identity_user_to_harness_principal(user)
        except HTTPException:
            return None
        if not principal.auth_subject or not principal.tenant_id:
            return None
        return JwtClaims(subject=principal.auth_subject, tenant_id=principal.tenant_id, scopes=tuple(user.scopes))
