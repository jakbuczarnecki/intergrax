# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.cost.contracts import (
    CostCheckQuotaInput,
    CostCheckQuotaOutput,
    CostForecastSpendInput,
    CostForecastSpendOutput,
    CostGetRunBudgetInput,
    CostGetRunBudgetOutput,
)
from intergrax.tools.providers.cost.service import cost_check_quota, cost_forecast_spend, cost_get_run_budget_for_run


class CostGetRunBudgetHandler(RunTenantScopedToolHandler[CostGetRunBudgetInput, CostGetRunBudgetOutput]):
    _service = cost_get_run_budget_for_run


class CostCheckQuotaHandler(ServiceToolHandler[CostCheckQuotaInput, CostCheckQuotaOutput]):
    _service = cost_check_quota


class CostForecastSpendHandler(ServiceToolHandler[CostForecastSpendInput, CostForecastSpendOutput]):
    _service = cost_forecast_spend
