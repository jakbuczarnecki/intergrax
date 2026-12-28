# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42 REC-5: a quota is matched only under the scope kind it was declared with."""

from __future__ import annotations

import pytest
from intergrax.runtime.architecture.cost_budget import BudgetScope
from intergrax.runtime.architecture.cost_quota import QuotaResourceType, ResourceQuota
from intergrax.runtime.architecture.tenant_fairness_quota import TenantFairnessPool, build_tenant_fairness_quotas
from intergrax.tools.providers.cost.contracts import CostCheckQuotaInput
from intergrax.tools.providers.cost.service import cost_check_quota
from intergrax.tools.registry.wiring import ToolWiringContext

pytestmark = pytest.mark.unit


def _action(scope_id: str, kind: BudgetScope | None, asked: str) -> str:
    quota = ResourceQuota(
        resource_type=QuotaResourceType.TOKENS, scope_id=scope_id, scope_kind=kind, limit=100, used=10
    )
    ctx = ToolWiringContext(cost_quotas=(quota,))
    return cost_check_quota(ctx, CostCheckQuotaInput(resource_type="tokens", scope_id=asked, requested_units=5)).action


@pytest.mark.parametrize("kind", [None, BudgetScope.TENANT])
def test_tenant_quota_with_a_scope_like_name_is_not_read_as_that_scope(kind: BudgetScope | None) -> None:
    assert _action("agent:x", kind, "agent:x") == "deny"


@pytest.mark.parametrize("kind", [item for item in BudgetScope if item is not BudgetScope.TENANT])
def test_quota_is_read_under_its_own_kind(kind: BudgetScope) -> None:
    scope_id = f"{kind.value}:x"

    assert _action(scope_id, kind, scope_id) == "allow"


def test_quota_of_one_kind_is_not_read_under_another() -> None:
    assert _action("agent:x", BudgetScope.TOOL, "agent:x") == "deny"
    assert _action("tenant-a", BudgetScope.AGENT, "tenant-a") == "deny"


@pytest.mark.parametrize("kind", [None, BudgetScope.TENANT])
@pytest.mark.parametrize("scope_id", ["tenant-a", "tenant:tenant-a"])
def test_tenant_quota_stays_readable(kind: BudgetScope | None, scope_id: str) -> None:
    assert _action(scope_id, kind, scope_id) == "allow"


def test_tenant_fairness_quotas_are_of_the_tenant_kind() -> None:
    pool = TenantFairnessPool(resource_type=QuotaResourceType.TOKENS, pool_limit=10, tenant_ids=["tenant-a"])
    quotas = build_tenant_fairness_quotas([pool]).quotas

    assert quotas
    assert {quota.scope_kind for quota in quotas} == {BudgetScope.TENANT}
