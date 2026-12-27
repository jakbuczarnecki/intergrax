# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from dataclasses import replace

from intergrax.runtime.architecture.cost_budget import BudgetScope
from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import (
    RUN_TENANT_MISMATCH,
    RunTenantBoundToolHandler,
    RunTenantRefusedError,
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
from intergrax.tools.providers.cost.service import cost_check_quota, cost_forecast_spend, cost_get_run_budget
from intergrax.tools.registry.tenant_binding import run_bound_tenant_id


class CostGetRunBudgetHandler(RunTenantBoundToolHandler[CostGetRunBudgetInput, CostGetRunBudgetOutput]):
    _service = cost_get_run_budget


def _names_only_the_run_tenant(scope_id: str, run_tenant: str) -> bool:
    """
    A quota ``scope_id`` carries no scope kind of its own, so a bare id is read as a tenant id
    (tenant fairness quotas use exactly that). Other scopes are named ``<budget scope>:<id>``.
    """
    if scope_id == run_tenant:
        return True
    kind, _, name = scope_id.partition(":")
    if not name:
        return False
    if kind == BudgetScope.TENANT.value:
        return name == run_tenant
    return kind in {scope.value for scope in BudgetScope}


class CostCheckQuotaHandler(ServiceToolHandler[CostCheckQuotaInput, CostCheckQuotaOutput]):
    _service = cost_check_quota

    def execute(self, request: ToolExecutionRequest[CostCheckQuotaInput]) -> CostCheckQuotaOutput:
        run_tenant = run_bound_tenant_id(replace(self._ctx, run_tenant_id=request.run_tenant_id))
        if not _names_only_the_run_tenant(request.input.scope_id.strip(), run_tenant):
            raise RunTenantRefusedError(RUN_TENANT_MISMATCH)
        return super().execute(request)


class CostForecastSpendHandler(ServiceToolHandler[CostForecastSpendInput, CostForecastSpendOutput]):
    _service = cost_forecast_spend
