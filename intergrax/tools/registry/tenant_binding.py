# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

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
