# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Run-tenant binding for RAG tools (AFS-W7-05-P336, AFS-W7-05-P339)."""

from __future__ import annotations

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import (
    RunTenantBoundToolHandler,
    RunTenantRefusedError,
    run_scoped_wiring,
)
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request
from intergrax.tools.providers.rag.scope import prepare_shared_rag_state, vectorstore_tenant_id
from intergrax.tools.registry.wiring import ToolWiringContext
from intergrax.tools.tool_executor import InModelT, OutModelT

RAG_RUN_TENANT_MISSING = "rag_run_tenant_missing"
RAG_RUN_TENANT_MISMATCH = "rag_run_tenant_mismatch"
RAG_STORE_TENANT_UNBOUND = "rag_store_tenant_unbound"


class RagRunTenantRefusedError(RunTenantRefusedError):
    """A RAG tool call is not bound to the run's tenant; no backend was touched."""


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


class RagRunTenantToolHandler(RunTenantBoundToolHandler[InModelT, OutModelT]):
    """Run-tenant bound handler that refuses with the RAG error and reason codes."""

    _refusal = RagRunTenantRefusedError
    _missing_reason = RAG_RUN_TENANT_MISSING
    _mismatch_reason = RAG_RUN_TENANT_MISMATCH

    def _run_context(self, request: ToolExecutionRequest[InModelT]) -> ToolWiringContext:
        # RAG ports keep shared state (tenant stores, source coordinator) on the registered context.
        return effective_wiring_for_request(request, self._ctx)


class RagRunOwnerToolHandler(RagRunTenantToolHandler[InModelT, OutModelT]):
    """Run-tenant bound handler for tools that also record the run user as owner."""

    def _run_context(self, request: ToolExecutionRequest[InModelT]) -> ToolWiringContext:
        # Created before the per-call copy, so that the copy shares them.
        prepare_shared_rag_state(effective_wiring_for_request(request, self._ctx))
        return run_scoped_wiring(request, self._ctx)


class RagWiredStoreToolHandler(ServiceToolHandler[InModelT, OutModelT]):
    """
    Service handler for tools without a tenant argument that act on the wired store.

    The wired store's tenant is its manager's ``bound_scope.tenant_id``; it must be the
    run tenant. A store without a bound scope cannot prove its tenant and is refused.
    With ``_requires_wired_store`` a call without any wired store is refused as well.
    """

    _requires_wired_store = False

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
        elif self._requires_wired_store:
            raise RagRunTenantRefusedError(RAG_STORE_TENANT_UNBOUND)
        return service(ctx, request.input)
