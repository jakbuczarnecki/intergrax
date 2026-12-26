# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Catalog handler base for tools bound to the run's tenant (AFS-W7-10, EX-D4-04)."""

from __future__ import annotations

from dataclasses import replace

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request
from intergrax.tools.tool_executor import InModelT, OutModelT


class RunTenantScopedToolHandler(ServiceToolHandler[InModelT, OutModelT]):
    """Service handler whose wiring context carries the run's tenant and canonical identity."""

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        service = type(self)._service
        ctx = replace(
            effective_wiring_for_request(request, self._ctx),
            run_tenant_id=request.run_tenant_id,
        )
        if request.run_identity is not None:
            # Registered handlers keep their composition-time context: the run's identity is per call.
            ctx = replace(ctx, extras={**ctx.extras, "request_identity": request.run_identity})
        return service(ctx, request.input)
