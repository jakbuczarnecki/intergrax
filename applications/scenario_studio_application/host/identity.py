# © Artur Czarnecki. All rights reserved.

"""The platform identity of this host: harness auth for the doors, JWT verifier for ``ApiConfig``.

Fail closed: without a configured identity provider and token audience the host does not start.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Sequence
from dataclasses import replace

from agents.scenario_factory.canonical import parse_json_strict
from fastapi import HTTPException
from intergrax.applications._shared.identity_wiring import resolve_mcp_composition_harness_auth
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.fastapi_core.auth.providers.jwt.verifier import JwtClaims, JwtVerifier
from intergrax.http_auth.harness_auth import HarnessAuthState, verify_harness_bearer_identity
from intergrax.http_auth.harness_principal import identity_user_to_harness_principal
from intergrax.integrations.contracts.identity_provider import IdentityProviderBackend, IdentityTenant, IdentityUser


def build_harness_auth(
    environment: ApplicationEnvironmentProfile,
    *,
    identity_provider_slug: str | None,
    token_audience: str | None = None,
    identity_provider: IdentityProviderBackend | None = None,
) -> HarnessAuthState:
    """Harness auth with a required tenant; ``identity_provider`` overrides the configured slug.

    The configured provider is bound to ``token_audience``; an injected one checks its own tokens.
    """
    integration = environment.integration_profile
    if identity_provider_slug is not None and integration is not None:
        integration = integration.model_copy(update={"identity_provider": identity_provider_slug})
    state = resolve_mcp_composition_harness_auth(environment.identity_profile, integration_profile=integration)
    state = state or HarnessAuthState()
    if identity_provider is not None:
        state = replace(state, identity_provider=identity_provider)
    if state.identity_provider is None:
        raise RuntimeError("scenario_studio_application needs an identity provider (SCENARIO_STUDIO_IDENTITY_PROVIDER)")
    if identity_provider is None:
        audience = (token_audience or "").strip()
        if not audience:
            raise RuntimeError(
                "scenario_studio_application needs the audience of its tokens (SCENARIO_STUDIO_TOKEN_AUDIENCE)"
            )
        state = replace(state, identity_provider=AudienceBoundIdentityProvider(state.identity_provider, audience))
    return replace(state, tenant_required=True)


class AudienceBoundIdentityProvider(IdentityProviderBackend):
    """The configured provider, for tokens issued for this application only.

    The platform adapter asks the provider's ``/userinfo``, which also accepts a token issued for
    another application. The provider vouches for the token first; then its own claims are read.
    A token whose claims cannot be read is refused.
    """

    def __init__(self, provider: IdentityProviderBackend, audience: str) -> None:
        self._provider = provider
        self._audience = audience

    def verify_token(self, token: str) -> IdentityUser:
        user = self._provider.verify_token(token)
        self._require_own(token)
        return user

    def userinfo(self, token: str) -> IdentityUser:
        user = self._provider.userinfo(token)
        self._require_own(token)
        return user

    def list_tenants(self, *, limit: int = 50) -> Sequence[IdentityTenant]:
        return self._provider.list_tenants(limit=limit)

    def _require_own(self, token: str) -> None:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("the token carries no readable claims")
        claims = parse_json_strict(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
        if not isinstance(claims, dict):
            raise ValueError("the token carries no readable claims")
        audiences = claims.get("aud")
        if self._audience not in (audiences if isinstance(audiences, list) else [audiences]):
            raise ValueError("the token was issued for another application")
        expires = claims.get("exp")
        if isinstance(expires, bool) or not isinstance(expires, (int, float)) or expires <= time.time():
            raise ValueError("the token is expired or never expires")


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
