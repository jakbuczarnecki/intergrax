# © Artur Czarnecki. All rights reserved.

"""Tenant of an application run route on a fail-closed host (T-IGX-355-A)."""

from __future__ import annotations

from typing import Literal

from fastapi import HTTPException, Request

from intergrax.applications._shared.harness_auth import (
    require_harness_authenticated_principal,
    resolve_harness_auth_state_from_app,
    resolve_harness_authenticated_principal,
)
from intergrax.applications._shared.harness_principal import (
    harness_principal_to_request_identity,
    reject_identity_assertion_conflicts,
)
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile


def fail_closed_identity_source[IdentitySource: str](
    env: ApplicationEnvironmentProfile,
    configured: IdentitySource,
) -> IdentitySource | Literal["context_only"]:
    """A fail-closed host takes run identity from the authenticated context only."""
    return "context_only" if wiring_fails_closed(env) else configured


def resolve_verified_run_tenant(request: Request, *, asserted_tenant_id: str | None) -> str:
    """Return the tenant of the verified principal; a client assertion may only agree with it.

    A host without harness identity state has no verified principal, so the request is refused.
    """
    principal = None
    if resolve_harness_auth_state_from_app(request.app) is not None:
        principal = resolve_harness_authenticated_principal(
            request,
            x_api_key=request.headers.get("x-api-key"),
            authorization=request.headers.get("authorization"),
        )
    require_harness_authenticated_principal(principal)
    assert principal is not None
    reject_identity_assertion_conflicts(
        canonical=harness_principal_to_request_identity(principal),
        asserted_tenant_id=asserted_tenant_id,
        asserted_user_id=None,
    )
    return principal.tenant_id


def resolve_run_route_tenant(
    request: Request,
    *,
    asserted_tenant_id: str | None,
    require_authenticated_principal: bool,
) -> str:
    """Tenant of a run route: the verified principal, or on a laboratory host the named one. No default."""
    if require_authenticated_principal:
        return resolve_verified_run_tenant(request, asserted_tenant_id=asserted_tenant_id)
    tenant_id = (asserted_tenant_id or "").strip()
    if not tenant_id:
        raise HTTPException(status_code=422, detail="tenant_id_required")
    return tenant_id
