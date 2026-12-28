# © Artur Czarnecki. All rights reserved.

"""Case inputs in the platform request, and further cases of a criterion."""

from __future__ import annotations

import base64
import json

import pytest

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.testplan import (
    AcceptanceTruth,
    CaseInput,
    PlanningInputError,
    TenantRuntimeRequests,
    case_message,
    parse_planning_request,
    plan_scenario_tests,
)

from .support import SCOPE, case, case_input, criteria, payload, specification


def _truth(rows: list[dict]) -> dict:
    return {"specification_ref": specification().artifact_ref(), "criteria": rows, "eval_suites": []}


def _further(kind: str, count: int) -> list[dict]:
    return [case(f"input_{n:02d}", kind, f"input_{n:02d}", "ACCEPTED", f"Input {n}") for n in range(count)]


def test_text_and_binary_content_travel_as_untrusted_data() -> None:
    text = case_input("fixture.match")
    binary = CaseInput(ref=text.ref, media_type="application/pdf", content=b"%PDF-1.4 \xff")

    as_text = json.loads(case_message("Match the invoice", text))
    as_binary = json.loads(case_message("Match the invoice", binary))

    assert as_text["case"] == "Match the invoice"
    assert as_text["input"]["trust"] == "UNTRUSTED_DATA"
    assert (as_text["input"]["encoding"], as_text["input"]["content"]) == ("utf-8", "content of fixture.match")
    assert as_binary["input"]["encoding"] == "base64"
    assert base64.b64decode(as_binary["input"]["content"]) == binary.content


def test_a_case_that_names_a_fixture_is_not_sent_without_it() -> None:
    plan = plan_scenario_tests(SCOPE, parse_planning_request(payload()))
    requests = TenantRuntimeRequests(tenant_id=plan.tenant_id, agent_id="matcher", user_id="operator-1")

    with pytest.raises(PlanningInputError) as refused:
        requests.build(plan, plan.test_cases[0])

    assert refused.value.code == "sfx.testplan.input_missing"


def test_a_case_without_a_fixture_sends_its_description_only() -> None:
    rows = criteria()
    rows[0]["oracle"]["fixture_ref"] = None
    plan = plan_scenario_tests(SCOPE, parse_planning_request(payload(acceptance_truth=_truth(rows))))
    requests = TenantRuntimeRequests(tenant_id=plan.tenant_id, agent_id="matcher", user_id="operator-1")
    named = next(item for item in plan.test_cases if item.fixture_ref is None)

    assert requests.build(plan, named).message == named.description


def test_every_further_case_is_planned() -> None:
    rows = criteria()
    rows[0]["further_cases"] = _further("EVAL", 40)

    plan = plan_scenario_tests(SCOPE, parse_planning_request(payload(acceptance_truth=_truth(rows))))

    own = [item for item in plan.test_cases if item.test_id.startswith(f"{rows[0]['criterion_id']}:input_")]
    assert len(own) == 40


@pytest.mark.parametrize(
    ("further", "code"),
    [
        (_further("NEGATIVE", 1), "sfx.testplan.further_kind"),
        ([case("oracle", "POSITIVE", "again", "ACCEPTED", "Again")], "sfx.testplan.case_duplicate"),
    ],
)
def test_a_wrong_further_case_is_refused(further: list[dict], code: str) -> None:
    rows = criteria()
    rows[0]["further_cases"] = further

    with pytest.raises(PlanningInputError) as refused:
        plan_scenario_tests(SCOPE, parse_planning_request(payload(acceptance_truth=_truth(rows))))

    assert refused.value.code == code


def test_a_truth_without_further_cases_keeps_its_digest() -> None:
    truth = AcceptanceTruth.model_validate(_truth(criteria()))
    empty = AcceptanceTruth.model_validate(_truth([{**row, "further_cases": []} for row in criteria()]))

    assert canonical_digest(truth) == canonical_digest(empty)
    assert all("further_cases" not in row for row in truth.model_dump(mode="json")["criteria"])
