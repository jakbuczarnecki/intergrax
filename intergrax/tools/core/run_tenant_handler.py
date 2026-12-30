# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Catalog handler base for tools bound to the run's tenant (AFS-W7-10, EX-D4-04)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request
from intergrax.tools.registry.wiring import ToolWiringContext
from intergrax.tools.tool_executor import InModelT, OutModelT

RUN_TENANT_MISSING = "run_tenant_missing"
RUN_TENANT_MISMATCH = "run_tenant_mismatch"


class RunTenantRefusedError(PermissionError):
    """A tool call is not bound to the run's tenant; no backend was touched."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _asserted_tenants(fields: dict[str, Any]) -> list[Any]:
    """Every place a tool input can name a tenant: the field itself and its carriers."""
    carriers = [fields.get("metadata"), fields.get("filters")]
    carriers.extend(item.get("metadata") for item in fields.get("messages") or [])
    return [fields.get("tenant_id"), *((carrier or {}).get("tenant_id") for carrier in carriers)]


def run_scoped_wiring(
    request: ToolExecutionRequest[InModelT],
    registration: ToolWiringContext,
) -> ToolWiringContext:
    """Per-call wiring context that carries the run's tenant and canonical identity."""
    ctx = replace(
        effective_wiring_for_request(request, registration),
        run_tenant_id=request.run_tenant_id,
    )
    if request.run_identity is not None:
        # Registered handlers keep their composition-time context: the run's identity is per call.
        ctx = replace(ctx, extras={**ctx.extras, "request_identity": request.run_identity})
    return ctx


class RunTenantScopedToolHandler(ServiceToolHandler[InModelT, OutModelT]):
    """Service handler whose wiring context carries the run's tenant and canonical identity."""

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        service = type(self)._service
        ctx = run_scoped_wiring(request, self._ctx)
        return service(ctx, request.input)


class RunTenantBoundToolHandler(ServiceToolHandler[InModelT, OutModelT]):
    """
    Service handler whose ``tenant_id`` input is always the run's tenant.

    The tool argument is model/caller controlled and never selects a tenant: it may
    only be omitted or repeat the run tenant. A call without a run tenant is refused.
    """

    _refusal: ClassVar[type[RunTenantRefusedError]] = RunTenantRefusedError
    _missing_reason: ClassVar[str] = RUN_TENANT_MISSING
    _mismatch_reason: ClassVar[str] = RUN_TENANT_MISMATCH

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        run_tenant = (request.run_tenant_id or "").strip()
        if not run_tenant:
            raise self._refusal(self._missing_reason)
        for value in _asserted_tenants(request.input.model_dump()):
            if value is not None and value != "" and str(value).strip() != run_tenant:
                raise self._refusal(self._mismatch_reason)

        service = type(self)._service
        return service(self._run_context(request), request.input.model_copy(update={"tenant_id": run_tenant}))

    def _run_context(self, request: ToolExecutionRequest[InModelT]) -> ToolWiringContext:
        return run_scoped_wiring(request, self._ctx)
