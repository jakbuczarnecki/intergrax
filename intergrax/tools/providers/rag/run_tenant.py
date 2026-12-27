# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Run-tenant binding for RAG tools that accept a tenant argument (AFS-W7-05-P336)."""

from __future__ import annotations

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request
from intergrax.tools.tool_executor import InModelT, OutModelT

RAG_RUN_TENANT_MISSING = "rag_run_tenant_missing"
RAG_RUN_TENANT_MISMATCH = "rag_run_tenant_mismatch"


class RagRunTenantRefusedError(PermissionError):
    """A RAG tool call is not bound to the run's tenant; no backend was touched."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class RagRunTenantToolHandler(ServiceToolHandler[InModelT, OutModelT]):
    """
    Service handler whose ``tenant_id`` input is always the run's tenant.

    The tool argument is model/caller controlled and never selects a tenant: it may
    only be omitted or repeat the run tenant. Tenant values carried in ``metadata``
    or ``filters`` follow the same rule.
    """

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        run_tenant = (request.run_tenant_id or "").strip()
        if not run_tenant:
            raise RagRunTenantRefusedError(RAG_RUN_TENANT_MISSING)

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
