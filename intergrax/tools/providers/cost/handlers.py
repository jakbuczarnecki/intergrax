# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from dataclasses import replace

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import (
    RUN_TENANT_MISMATCH,
    RunTenantBoundToolHandler,
    RunTenantRefusedError,
    RunTenantScopedToolHandler,
)
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.cost.contracts import (
    CostCheckQuotaInput,
    CostCheckQuotaOutput,
    CostForecastSpendInput,
    CostForecastSpendOutput,
    CostGetRunBudgetInput,
    CostGetRunBudgetOutput,
)
from intergrax.tools.providers.cost.service import (
    assert_run_tenant_is_not_scope_like,
    cost_check_quota,
    cost_forecast_spend,
    cost_get_run_budget,
    names_only_the_run_tenant,
)
from intergrax.tools.registry.tenant_binding import run_bound_tenant_id


class CostGetRunBudgetHandler(RunTenantBoundToolHandler[CostGetRunBudgetInput, CostGetRunBudgetOutput]):
    _service = cost_get_run_budget


class CostCheckQuotaHandler(ServiceToolHandler[CostCheckQuotaInput, CostCheckQuotaOutput]):
    _service = cost_check_quota

    def execute(self, request: ToolExecutionRequest[CostCheckQuotaInput]) -> CostCheckQuotaOutput:
        run_tenant = run_bound_tenant_id(replace(self._ctx, run_tenant_id=request.run_tenant_id))
        assert_run_tenant_is_not_scope_like(run_tenant)
        if not names_only_the_run_tenant(request.input.scope_id.strip(), run_tenant):
            raise RunTenantRefusedError(RUN_TENANT_MISMATCH)
        return super().execute(request)


class CostForecastSpendHandler(RunTenantScopedToolHandler[CostForecastSpendInput, CostForecastSpendOutput]):
    _service = cost_forecast_spend
