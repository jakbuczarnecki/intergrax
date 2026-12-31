# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from dataclasses import replace

import pytest

from agents.scenario_factory.discovery.errors import ScopeMismatchError
from agents.scenario_factory.testplan import (
    CaseInput,
    PlanningInputError,
    TenantRuntimeRequests,
    admitted_message_tokens,
    message_tokens,
    parse_planning_request,
    plan_scenario_tests,
    to_eval_cases,
)

from .support import SCOPE, case_input, payload, plan_inputs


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


@pytest.mark.parametrize(
    ("media_type", "content"),
    [("text/plain", "zażółć " * 2000), ("application/pdf", "x" * 8000), ("text/plain", "x" * 20_000)],
    ids=["polish_text", "pdf", "plain_text"],
)
def test_an_input_the_context_budget_cannot_hold_is_refused(media_type: str, content: str) -> None:
    plan = plan_scenario_tests(SCOPE, parse_planning_request(payload()))
    case = next(item for item in plan.test_cases if item.fixture_ref)
    assert case.fixture_ref is not None
    oversized = replace(case_input(case.fixture_ref), media_type=media_type, content=content.encode())

    with pytest.raises(PlanningInputError) as refused:
        _requests(plan.tenant_id).build(plan, case, oversized)

    assert refused.value.code == "sfx.testplan.input_too_large"
    assert str(admitted_message_tokens()) in str(refused.value)
    assert str(len(oversized.content)) in str(refused.value)
    assert content[:20] not in str(refused.value)


def test_an_admitted_input_is_sent_whole() -> None:
    plan = plan_scenario_tests(SCOPE, parse_planning_request(payload()))
    case = next(item for item in plan.test_cases if item.fixture_ref)
    assert case.fixture_ref is not None
    received: CaseInput = replace(case_input(case.fixture_ref), content=b"y" * 4000)

    request = _requests(plan.tenant_id).build(plan, case, received)

    assert "y" * 4000 in request.message
    assert message_tokens(request.message) <= admitted_message_tokens()
