# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import pytest
from intergrax.runtime.architecture.cost_budget import BudgetEnvelope, BudgetScope
from intergrax.runtime.architecture.cost_quota import QuotaResourceType, ResourceQuota
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.tools.core.run_tenant_handler import RUN_TENANT_MISMATCH, RUN_TENANT_MISSING, RunTenantRefusedError
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.cost.contracts import CostCheckQuotaInput, CostForecastSpendInput, CostGetRunBudgetInput
from intergrax.tools.providers.cost.handlers import (
    CostCheckQuotaHandler,
    CostForecastSpendHandler,
    CostGetRunBudgetHandler,
)
from intergrax.tools.providers.cost.service import cost_check_quota, cost_forecast_spend, cost_get_run_budget
from intergrax.tools.registry.wiring import ToolWiringContext

pytestmark = pytest.mark.unit


def test_cost_get_run_budget_returns_limits() -> None:
    ctx = ToolWiringContext(
        run_budget=RunBudget(max_total_tokens=1000, max_tool_calls=5),
        cost_envelopes=(BudgetEnvelope(scope=BudgetScope.TENANT, scope_id="t-1", limit_amount=10.0, spent_amount=2.0),),
    )
    out = cost_get_run_budget(ctx, CostGetRunBudgetInput(tenant_id="t-1"))
    assert out.configured is True
    assert out.max_total_tokens == 1000
    assert out.within_budget is True


def test_cost_check_quota_allows_request() -> None:
    ctx = ToolWiringContext(
        cost_quotas=(ResourceQuota(resource_type=QuotaResourceType.TOKENS, scope_id="agent-a", limit=100, used=10),)
    )
    out = cost_check_quota(
        ctx,
        CostCheckQuotaInput(resource_type="tokens", scope_id="agent-a", requested_units=5),
    )
    assert out.action == "allow"


def test_cost_forecast_spend_from_envelopes() -> None:
    ctx = ToolWiringContext(
        cost_envelopes=(
            BudgetEnvelope(scope=BudgetScope.TENANT, scope_id="t-1", limit_amount=100.0, spent_amount=80.0),
        ),
        run_tenant_id="t-1",
    )
    out = cost_forecast_spend(ctx, CostForecastSpendInput(growth_multiplier=1.2, baseline_spend_ratio=0.5))
    assert len(out.forecasts) == 1
    assert out.forecasts[0].projected_spend > 80.0


def test_cost_forecast_envelopes_not_configured() -> None:
    with pytest.raises(RuntimeError, match="cost_envelopes_not_configured"):
        cost_forecast_spend(ToolWiringContext(), CostForecastSpendInput())


def _request(params: object, run_tenant: str | None) -> ToolExecutionRequest:
    return ToolExecutionRequest(
        run_id="run-1", step_id="step/1", tool_id="cost.test", input=params, run_tenant_id=run_tenant
    )


@pytest.mark.parametrize("argument", ["", "tenant-a"])
def test_run_budget_envelope_is_the_run_tenants(argument: str) -> None:
    ctx = ToolWiringContext(
        run_budget=RunBudget(max_total_tokens=1000),
        cost_envelopes=(
            BudgetEnvelope(scope=BudgetScope.TENANT, scope_id="tenant-a", limit_amount=10.0, spent_amount=4.0),
            BudgetEnvelope(scope=BudgetScope.TENANT, scope_id="tenant-b", limit_amount=90.0, spent_amount=1.0),
        ),
    )

    out = CostGetRunBudgetHandler(ctx).execute(_request(CostGetRunBudgetInput(tenant_id=argument), "tenant-a"))

    assert out.remaining_amount == 6.0


def _declared_kind(scope_id: str) -> BudgetScope | None:
    prefix = scope_id.partition(":")[0]
    return BudgetScope(prefix) if ":" in scope_id and prefix in {scope.value for scope in BudgetScope} else None


def _quota_handler(*scope_ids: str) -> CostCheckQuotaHandler:
    quotas = tuple(
        ResourceQuota(
            resource_type=QuotaResourceType.TOKENS,
            scope_id=scope_id,
            scope_kind=_declared_kind(scope_id),
            limit=100,
            used=10,
        )
        for scope_id in scope_ids
    )
    return CostCheckQuotaHandler(ToolWiringContext(cost_quotas=quotas))


def _quota_input(scope_id: str) -> CostCheckQuotaInput:
    return CostCheckQuotaInput(resource_type="tokens", scope_id=scope_id, requested_units=5)


@pytest.mark.parametrize(
    "scope_id",
    ["tenant-a", " tenant-a ", "tenant:tenant-a", "agent:research", "application:app-1", "model:m-1", "tool:t-1"],
)
def test_quota_of_the_run_tenant_or_a_non_tenant_scope_is_readable(scope_id: str) -> None:
    handler = _quota_handler(scope_id.strip())

    assert handler.execute(_request(_quota_input(scope_id), "tenant-a")).action == "allow"


@pytest.mark.parametrize(
    "scope_id",
    ["tenant-b", "tenant:tenant-b", "tenant: tenant-a x", "TENANT:tenant-b", "other:tenant-b", "agent:", "   "],
)
def test_quota_of_another_tenant_is_refused(scope_id: str) -> None:
    handler = _quota_handler("tenant-b", "tenant:tenant-b", "other:tenant-b")

    with pytest.raises(RunTenantRefusedError) as refused:
        handler.execute(_request(_quota_input(scope_id), "tenant-a"))

    assert refused.value.reason == RUN_TENANT_MISMATCH


@pytest.mark.parametrize("run_tenant", [None, "  "], ids=["missing", "blank"])
def test_quota_check_without_a_run_tenant_is_refused(run_tenant: str | None) -> None:
    with pytest.raises(RunTenantRefusedError) as refused:
        _quota_handler("tenant-b").execute(_request(_quota_input("tenant-b"), run_tenant))

    assert refused.value.reason == RUN_TENANT_MISSING


def _forecast_handler() -> CostForecastSpendHandler:
    envelopes = tuple(
        BudgetEnvelope(scope=scope, scope_id=scope_id, limit_amount=100.0, spent_amount=40.0)
        for scope, scope_id in (
            (BudgetScope.TENANT, "tenant-a"),
            (BudgetScope.TENANT, "tenant-b"),
            (BudgetScope.AGENT, "research"),
        )
    )
    return CostForecastSpendHandler(ToolWiringContext(cost_envelopes=envelopes))


@pytest.mark.parametrize("run_tenant", ["tenant-a", "tenant-b"])
def test_forecast_shows_only_the_run_tenants_tenant_envelope(run_tenant: str) -> None:
    out = _forecast_handler().execute(_request(CostForecastSpendInput(), run_tenant))

    assert {item.scope_id for item in out.forecasts} == {f"tenant:{run_tenant}", "agent:research"}
    other = "tenant-b" if run_tenant == "tenant-a" else "tenant-a"
    assert all(item.scope_id != f"tenant:{other}" for item in out.anomalies)


def test_forecast_with_only_foreign_tenant_envelopes_is_empty() -> None:
    ctx = ToolWiringContext(
        cost_envelopes=(
            BudgetEnvelope(scope=BudgetScope.TENANT, scope_id="tenant-b", limit_amount=100.0, spent_amount=80.0),
        )
    )

    out = CostForecastSpendHandler(ctx).execute(_request(CostForecastSpendInput(), "tenant-a"))

    assert out.forecasts == []
    assert out.anomalies == []


@pytest.mark.parametrize("run_tenant", [None, "  "], ids=["missing", "blank"])
def test_forecast_without_a_run_tenant_is_refused(run_tenant: str | None) -> None:
    with pytest.raises(RunTenantRefusedError) as refused:
        _forecast_handler().execute(_request(CostForecastSpendInput(), run_tenant))

    assert refused.value.reason == RUN_TENANT_MISSING


@pytest.mark.parametrize("run_tenant", ["tenant:tenant-b", "agent:research", "application:a", "model:m", "tool:t"])
def test_a_run_tenant_that_reads_like_a_budget_scope_is_refused(run_tenant: str) -> None:
    with pytest.raises(RunTenantRefusedError) as quota:
        _quota_handler(run_tenant).execute(_request(_quota_input(run_tenant), run_tenant))
    with pytest.raises(RunTenantRefusedError) as forecast:
        _forecast_handler().execute(_request(CostForecastSpendInput(), run_tenant))

    assert quota.value.reason == forecast.value.reason == "run_tenant_reads_as_budget_scope"
