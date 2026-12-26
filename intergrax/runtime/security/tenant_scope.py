# © Artur Czarnecki. All rights reserved.

"""Security-owned tenant scope normalization and isolation checks for middleware."""

from __future__ import annotations


def normalize_tenant_scope_id(value: str | None) -> str | None:
    """Normalize middleware tenant identity; blank/whitespace → absence (None)."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return stripped


def tenant_scope_denial_reason(
    request_tenant_id: str | None,
    resource_tenant_id: str | None,
    *,
    allow_unscoped: bool,
    resource_is_global: bool = False,
) -> str | None:
    """Why the request may not reach the resource; ``None`` when it may.

    A tenant request reaches a resource without a tenant only when the resource is declared global
    (OPD-101). The declaration on a resource that also carries a tenant is contradictory and denied.
    """
    request = normalize_tenant_scope_id(request_tenant_id)
    resource = normalize_tenant_scope_id(resource_tenant_id)
    if resource_is_global and resource is not None:
        return "resource declared global carries a tenant"
    if request is None and resource is None:
        return None if allow_unscoped else "neither request nor resource has a tenant"
    if request is None:
        return "request has no tenant for a tenant resource"
    if resource is None:
        return None if resource_is_global else "resource has no tenant and is not declared global"
    return None if request == resource else "tenant mismatch"


def tenant_scope_is_valid(
    request_tenant_id: str | None,
    resource_tenant_id: str | None,
    *,
    allow_unscoped: bool,
    resource_is_global: bool = False,
) -> bool:
    """Evaluate request vs resource tenant scope after normalization."""
    return (
        tenant_scope_denial_reason(
            request_tenant_id,
            resource_tenant_id,
            allow_unscoped=allow_unscoped,
            resource_is_global=resource_is_global,
        )
        is None
    )
