# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Run-tenant binding for RAG tools (AFS-W7-05-P336, AFS-W7-05-P339)."""

from __future__ import annotations

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request
from intergrax.tools.providers.rag.scope import vectorstore_tenant_id
from intergrax.tools.tool_executor import InModelT, OutModelT

RAG_RUN_TENANT_MISSING = "rag_run_tenant_missing"
RAG_RUN_TENANT_MISMATCH = "rag_run_tenant_mismatch"
RAG_STORE_TENANT_UNBOUND = "rag_store_tenant_unbound"


class RagRunTenantRefusedError(PermissionError):
    """A RAG tool call is not bound to the run's tenant; no backend was touched."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _required_run_tenant(request: ToolExecutionRequest[InModelT]) -> str:
    run_tenant = (request.run_tenant_id or "").strip()
    if not run_tenant:
        raise RagRunTenantRefusedError(RAG_RUN_TENANT_MISSING)
    return run_tenant


def bind_idempotency_key_to_tenant(tenant_id: str | None, explicit_key: str | None) -> str | None:
    """Namespace a caller-chosen job key so that it can only match runs of the same tenant."""
    key = (explicit_key or "").strip()
    tenant = (tenant_id or "").strip()
    if not key or not tenant:
        return explicit_key
    return f"rag-tenant:{len(tenant)}:{tenant}:{key}"


class RagRunTenantToolHandler(ServiceToolHandler[InModelT, OutModelT]):
    """
    Service handler whose ``tenant_id`` input is always the run's tenant.

    The tool argument is model/caller controlled and never selects a tenant: it may
    only be omitted or repeat the run tenant. Tenant values carried in ``metadata``
    or ``filters`` follow the same rule.
    """

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        run_tenant = _required_run_tenant(request)
        fields = request.input.model_dump()
        asserted = [fields.get("tenant_id")]
        for carrier in ("metadata", "filters"):
            asserted.append((fields.get(carrier) or {}).get("tenant_id"))
        for value in asserted:
            if value is not None and value != "" and str(value).strip() != run_tenant:
                raise RagRunTenantRefusedError(RAG_RUN_TENANT_MISMATCH)

        service = type(self)._service
        ctx = effective_wiring_for_request(request, self._ctx)
        return service(ctx, request.input.model_copy(update={"tenant_id": run_tenant}))


class RagWiredStoreToolHandler(ServiceToolHandler[InModelT, OutModelT]):
    """
    Service handler for tools without a tenant argument that act on the wired store.

    The wired store's tenant is its manager's ``bound_scope.tenant_id``; it must be the
    run tenant. A store without a bound scope cannot prove its tenant and is refused.
    """

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        run_tenant = _required_run_tenant(request)
        service = type(self)._service
        ctx = effective_wiring_for_request(request, self._ctx)
        if ctx.vectorstore_manager is not None:
            store_tenant = vectorstore_tenant_id(ctx.vectorstore_manager)
            if store_tenant is None:
                raise RagRunTenantRefusedError(RAG_STORE_TENANT_UNBOUND)
            if store_tenant != run_tenant:
                raise RagRunTenantRefusedError(RAG_RUN_TENANT_MISMATCH)
        return service(ctx, request.input)
