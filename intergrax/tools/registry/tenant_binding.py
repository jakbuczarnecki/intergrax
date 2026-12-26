# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from pydantic import BaseModel

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.memory.contracts.memory_control import MemoryControlAccessDenied
from intergrax.rag.vectorstore.contracts.native_vectorstore import VectorStoreScope
from intergrax.tools.providers.storage.service import TenantScopeRequiredError
from intergrax.tools.registry.wiring import ToolWiringContext
from intergrax.utils import attribute_access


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


def require_run_store_tenant(ctx: ToolWiringContext, asserted_tenant_id: str = "") -> str:
    """``require_run_tenant`` for operations whose data is selected by the wired vector store.

    A wired store must declare a ``bound_scope`` of the run tenant; one that declares none is refused.
    """
    tenant_id = require_run_tenant(ctx, asserted_tenant_id)
    if ctx.vectorstore_manager is None:
        return tenant_id
    scope = attribute_access.optional(ctx.vectorstore_manager, "bound_scope", None)
    if not isinstance(scope, VectorStoreScope):
        raise TenantScopeRequiredError("wired vector store declares no tenant scope")
    if scope.tenant_id != tenant_id:
        raise TenantScopeRequiredError("wired vector store does not belong to the run tenant")
    return tenant_id


def bind_run_tenant[ParamsT: BaseModel](ctx: ToolWiringContext, params: ParamsT) -> ParamsT:
    """Copy of ``params`` whose ``tenant_id`` is the run tenant; a different asserted tenant is refused."""
    tenant_id = require_run_tenant(ctx, getattr(params, "tenant_id") or "")
    return params.model_copy(update={"tenant_id": tenant_id})


def bind_run_owner[ParamsT: BaseModel](ctx: ToolWiringContext, params: ParamsT) -> ParamsT:
    """``bind_run_tenant`` for writes that also record an owner in ``user_id`` or ``metadata``."""
    bound = bind_run_tenant(ctx, params)
    metadata = getattr(params, "metadata")
    require_run_tenant(ctx, str(metadata.get("tenant_id") or ""))
    tenant_id = getattr(bound, "tenant_id")
    metadata_user = str(metadata.get("user_id") or "")
    if metadata_user.strip():
        require_run_principal(ctx, asserted_tenant_id=tenant_id, asserted_user_id=metadata_user)
    user_id = str(getattr(params, "user_id") or "")
    if not user_id.strip():
        return bound
    _, identity = require_run_principal(ctx, asserted_tenant_id=tenant_id, asserted_user_id=user_id)
    return bound.model_copy(update={"user_id": identity.user_id.strip()})


def run_scoped_idempotency_key(tenant_id: str, key: str | None) -> str | None:
    """Namespace a model-chosen idempotency key so it cannot select another tenant's run."""
    if key is None or not key.strip():
        return None
    return f"{len(tenant_id)}:{tenant_id}:{key.strip()}"
