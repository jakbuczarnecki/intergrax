# © Artur Czarnecki. All rights reserved.

"""One tenant rule for every LKW surface (W-19).

The verified API key principal is the authority, else the strict host tenant. A client assertion
(header, body, query) may only agree with it. A laboratory host without either keeps the tenant
the client names.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from fastapi import FastAPI, HTTPException, Request, status
from intergrax.contracts.agent_run import PrincipalType, RequestIdentity
from intergrax.fastapi_core.context import get_request_context
from intergrax.http_auth.harness_auth import HarnessAuthState


@dataclass(frozen=True, slots=True)
class LkwTenantAuthority:
    host_bound_tenant_id: str | None = None
    require_authenticated_principal: bool = False

    def resolve(self, request: Request, *asserted_tenant_ids: str | None, laboratory_default: str = "") -> str:
        verified = _verified_tenant_id(request)
        if self.require_authenticated_principal and not verified:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="authenticated_principal_required",
            )
        if verified and self.host_bound_tenant_id and verified != self.host_bound_tenant_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="principal_tenant_not_host_tenant",
            )
        asserted = [value.strip() for value in asserted_tenant_ids if value and value.strip()]
        tenant_id = verified or self.host_bound_tenant_id or (asserted[0] if asserted else laboratory_default)
        if not tenant_id:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="tenant_id_required")
        if any(value != tenant_id for value in asserted):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="tenant_id_conflicts_with_authority",
            )
        return tenant_id

    def bind_harness_auth(self, harness_auth: HarnessAuthState) -> HarnessAuthState:
        """Harness API key of a strict host that names no tenant of its own acts for the host tenant."""
        if self.host_bound_tenant_id is None or harness_auth.api_key_principal_tenant_id:
            return harness_auth
        return replace(
            harness_auth,
            api_key_principal_tenant_id=self.host_bound_tenant_id,
            tenant_required=True,
        )


def lkw_request_identity(tenant_id: str, user_id: str | None = None) -> RequestIdentity:
    """Canonical identity of a request user whose tenant an LKW authority already resolved.

    Callers pass the tenant the host authority (verified principal or host-bound tenant) resolved,
    never a raw client assertion. The user name never changes the principal type.
    """
    return RequestIdentity(tenant_id=tenant_id, user_id=(user_id or "").strip() or None)


def lkw_host_identity(tenant_id: str, account: str) -> RequestIdentity:
    """Canonical identity of a host-owned job: a service principal, never a human approver."""
    return RequestIdentity(
        tenant_id=tenant_id,
        user_id=account.strip() or None,
        principal_type=PrincipalType.SERVICE,
    )


def bind_lkw_tenant_authority(app: FastAPI, authority: LkwTenantAuthority) -> None:
    """Composition wiring: store the host's request rule; it carries no tenant scope of its own."""
    app.state.lkw_request_authority = authority


def resolve_lkw_request_tenant(
    request: Request,
    *asserted_tenant_ids: str | None,
    laboratory_default: str = "",
) -> str:
    """Apply the host authority; an app composed without one is a laboratory app."""
    try:
        app = request.app
    except KeyError:  # no app in the ASGI scope: never build a permissive authority
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="tenant_id_required") from None
    try:
        authority = app.state.lkw_request_authority
    except AttributeError:  # app composed without an authority is a laboratory app
        authority = LkwTenantAuthority()
    return authority.resolve(request, *asserted_tenant_ids, laboratory_default=laboratory_default)


def _verified_tenant_id(request: Request) -> str:
    try:
        context = get_request_context(request)
    except (AttributeError, RuntimeError):
        return ""  # no request context middleware, so no verified principal
    return (context.tenant_id or "").strip()


__all__ = [
    "LkwTenantAuthority",
    "bind_lkw_tenant_authority",
    "lkw_host_identity",
    "lkw_request_identity",
    "resolve_lkw_request_tenant",
]
