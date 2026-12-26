# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.memory.contracts.memory_control import MemoryControlAccessDenied
from intergrax.tools.providers.storage.service import TenantScopeRequiredError
from intergrax.tools.registry.wiring import ToolWiringContext


def bound_tenant_id(ctx: ToolWiringContext, asserted_tenant_id: str) -> str:
    """The host-wired tenant is the authority; tool input may only agree with it."""
    tenant_id = (ctx.tenant_id or "").strip()
    if not tenant_id:
        raise TenantScopeRequiredError("tool wiring context requires a non-blank tenant_id")
    asserted = asserted_tenant_id.strip()
    if asserted and asserted != tenant_id:
        raise TenantScopeRequiredError("tool input tenant_id does not match the tool wiring context")
    return tenant_id


def require_run_tenant(ctx: ToolWiringContext, asserted_tenant_id: str) -> str:
    """The run's tenant is the authority; tool input may only agree with it."""
    tenant_id = (ctx.run_tenant_id or "").strip()
    if not tenant_id:
        raise TenantScopeRequiredError("tool execution requires the run tenant")
    asserted = asserted_tenant_id.strip()
    if asserted and asserted != tenant_id:
        raise TenantScopeRequiredError("tool input tenant_id does not match the run tenant")
    return tenant_id


def require_run_principal(
    ctx: ToolWiringContext,
    *,
    asserted_tenant_id: str,
    asserted_user_id: str = "",
) -> tuple[str, RequestIdentity]:
    """Return the run tenant and its canonical identity (with a non-blank ``user_id``).

    Tool arguments are model-controlled: they may only agree with the principal, never name one.
    """
    tenant_id = require_run_tenant(ctx, asserted_tenant_id)
    identity = ctx.extras.get("request_identity")
    if not isinstance(identity, RequestIdentity) or not (identity.user_id or "").strip():
        raise MemoryControlAccessDenied("tool requires a canonical request identity")
    if identity.tenant_id != tenant_id:
        raise MemoryControlAccessDenied("request identity does not belong to the run tenant")
    asserted_user = asserted_user_id.strip()
    if asserted_user and asserted_user != identity.user_id.strip():
        raise MemoryControlAccessDenied("tool input user_id does not match the canonical principal")
    return tenant_id, identity
