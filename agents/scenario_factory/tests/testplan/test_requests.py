# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import pytest

from agents.scenario_factory.discovery.errors import ScopeMismatchError
from agents.scenario_factory.testplan import (
    TenantRuntimeRequests,
    parse_planning_request,
    plan_scenario_tests,
    to_eval_cases,
)

from .support import SCOPE, payload, plan_inputs


def _requests(tenant_id: str) -> TenantRuntimeRequests:
    return TenantRuntimeRequests(tenant_id=tenant_id, agent_id="matcher", user_id="operator-1")


def test_a_request_of_the_plan_stays_in_its_scope() -> None:
    plan = plan_scenario_tests(SCOPE, parse_planning_request(payload()))

    cases = to_eval_cases(plan, _requests(plan.tenant_id), plan_inputs(plan))

    assert cases
    assert {(c.runtime_request.tenant_id, c.runtime_request.workspace_id) for c in cases} == {
        (plan.tenant_id, plan.workspace_id)
    }


def test_another_tenant_is_refused() -> None:
    plan = plan_scenario_tests(SCOPE, parse_planning_request(payload()))

    with pytest.raises(ScopeMismatchError):
        _requests("tenant-other").build(plan, plan.test_cases[0])


def test_a_case_outside_the_plan_is_refused() -> None:
    plan = plan_scenario_tests(SCOPE, parse_planning_request(payload()))
    foreign = plan.test_cases[0].model_copy(update={"test_id": "AC-foreign:case"})

    with pytest.raises(ScopeMismatchError):
        _requests(plan.tenant_id).build(plan, foreign)
