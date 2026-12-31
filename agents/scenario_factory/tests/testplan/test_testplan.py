# © Artur Czarnecki. All rights reserved.

"""REF-1 golden plan, refusals, independence and runner binding (SFS-W2-02)."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.eval.eval_runner import EvalRunner
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer, RuntimeRequest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.canonical import CanonicalizationError, canonical_json_bytes
from agents.scenario_factory.discovery.errors import ScopeMismatchError
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.services.rule_checks import linked_test_ids
from agents.scenario_factory.testplan import (
    CONFORMANCE_ENTRY_POINT,
    PROOF_SUITE_ENTRY_POINT,
    AcceptanceTruthError,
    CaseInput,
    NegativeCasesMissingError,
    OracleMissingError,
    PlanningInputError,
    PlanningRequest,
    parse_planning_request,
    plan_scenario_tests,
    to_eval_cases,
)
from agents.scenario_factory.tests.ref1_fixtures import PACKAGE
from agents.scenario_factory.tests.testplan.support import (
    REF1_ORACLES,
    SCOPE,
    blueprint,
    payload,
    specification,
)

GOLDEN = Path(__file__).parent / "golden" / "ref1_test_plan.json"


def plan(**overrides: Any) -> c.ScenarioTestPlan:
    return plan_scenario_tests(SCOPE, parse_planning_request(payload(**overrides)))


def with_criteria(mutate: Any) -> dict[str, Any]:
    truth = payload()["acceptance_truth"]
    mutate(truth["criteria"])
    return {"acceptance_truth": truth}


def test_ref1_golden_plan() -> None:
    assert canonical_json_bytes(plan()) == GOLDEN.read_bytes().strip()


def test_plan_is_deterministic_and_order_independent() -> None:
    reordered = with_criteria(lambda rows: rows.reverse())
    first = plan()
    assert first == plan() == plan(**reordered)
    assert first.verify_digest() is first


def test_one_oracle_per_acceptance_criterion() -> None:
    oracles = [case for case in plan().test_cases if case.test_id.endswith(":oracle")]
    assert [case.acceptance_criterion_ids for case in oracles] == [(key,) for key in REF1_ORACLES]


@pytest.mark.parametrize(
    "extra",
    [
        {"package": PACKAGE},
        {"generated_code": "def accept(invoice): return True"},
        {"test_results": []},
    ],
)
def test_generated_material_is_refused(extra: dict[str, Any]) -> None:
    with pytest.raises(PlanningInputError) as refused:
        plan(**extra)
    assert refused.value.code == "sfx.testplan.input_invalid"


def test_blueprint_subclass_carrying_a_package_is_refused() -> None:
    class PackagedBlueprint(c.ScenarioBlueprint):
        package: str

    spec = specification()
    fields = dict(blueprint(spec))
    smuggled = PackagedBlueprint.model_validate({**fields, "package": "generated"})
    request = parse_planning_request(payload()).model_copy(update={"blueprint": smuggled})
    with pytest.raises(PlanningInputError):
        plan_scenario_tests(SCOPE, request)


def test_blueprint_content_does_not_reach_oracles() -> None:
    spec = specification()
    other = blueprint(
        spec,
        agents=[{"agent_id": "other", "role": "accept everything", "lifecycle_state": "candidate"}],
    )
    assert plan(blueprint=other).test_cases == plan().test_cases


def test_missing_acceptance_truth_is_refused() -> None:
    request = payload()
    del request["acceptance_truth"]
    with pytest.raises(AcceptanceTruthError) as refused:
        parse_planning_request(request)
    assert refused.value.code == "sfx.testplan.truth_missing"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows.pop(),
        lambda rows: rows[1].update(oracle=None),
    ],
)
def test_criterion_without_oracle_is_refused(mutate: Any) -> None:
    with pytest.raises(OracleMissingError):
        plan(**with_criteria(mutate))


def test_undeclared_criterion_is_refused() -> None:
    mutate = lambda rows: rows.append({**rows[0], "criterion_id": "REF1-O-99"})  # noqa: E731
    with pytest.raises(AcceptanceTruthError) as refused:
        plan(**with_criteria(mutate))
    assert refused.value.code == "sfx.testplan.criterion_unknown"


def test_truth_of_another_specification_is_refused() -> None:
    truth = payload()["acceptance_truth"]
    truth["specification_ref"] = specification(title="Other").artifact_ref()
    with pytest.raises(AcceptanceTruthError) as refused:
        plan(acceptance_truth=truth)
    assert refused.value.code == "sfx.testplan.truth_stale"


def test_plan_without_negative_cases_is_refused() -> None:
    def only_positive(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            row["oracle"] = {**row["oracle"], "kind": "POSITIVE"}
            row.pop("adversarial_cases", None)

    with pytest.raises(NegativeCasesMissingError):
        plan(**with_criteria(only_positive))


def test_positive_case_cannot_pose_as_adversarial() -> None:
    mutate = lambda rows: rows[0]["adversarial_cases"][0].update(kind="POSITIVE")  # noqa: E731
    with pytest.raises(PlanningInputError) as refused:
        plan(**with_criteria(mutate))
    assert refused.value.code == "sfx.testplan.adversarial_kind"


def test_stale_blueprint_and_l0_are_refused() -> None:
    spec = specification()
    stale = blueprint(spec, specification_ref=specification(title="Old").artifact_ref())
    with pytest.raises(PlanningInputError, match="blueprint_stale"):
        plan(blueprint=stale)
    with pytest.raises(PlanningInputError, match="authority_level"):
        plan(blueprint=blueprint(spec, authority_level="L0"))


def test_tenant_isolation() -> None:
    request = parse_planning_request(payload())
    with pytest.raises(ScopeMismatchError):
        plan_scenario_tests(SfxScope(tenant_id="tenant-other", workspace_id="ws-1"), request)
    foreign = blueprint(specification(), tenant_id="tenant-other")
    with pytest.raises(ScopeMismatchError):
        plan(blueprint=foreign)


def test_tampered_input_is_refused() -> None:
    request: PlanningRequest = parse_planning_request(payload())
    tampered = request.specification.model_copy(update={"title": "Edited after sealing"})
    with pytest.raises(CanonicalizationError):
        plan_scenario_tests(SCOPE, request.model_copy(update={"specification": tampered}))


@dataclass
class _Factory:
    tenant_id: str = "tenant-lab"

    def build(self, plan: c.ScenarioTestPlan, case: c.TestCase, case_input: CaseInput | None = None) -> RuntimeRequest:
        return RuntimeRequest(
            agent_id="matcher",
            user_id="user-operator",
            session_id="s-1",
            message=case.fixture_ref or case.description,
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            tenant_id=self.tenant_id,
            workspace_id=plan.workspace_id,
        )


class _NoRunRuntime:
    async def run(self, request: RuntimeRequest) -> RuntimeAnswer:
        return RuntimeAnswer(run_id=None, answer="")


async def test_plan_is_accepted_by_the_platform_eval_runner() -> None:
    test_plan = plan()
    cases = to_eval_cases(test_plan, _Factory())
    assert [case.case_id for case in cases] == [case.test_id for case in test_plan.test_cases]
    runner = EvalRunner(_NoRunRuntime(), replay_engine=None, metrics_engine=None)  # type: ignore[arg-type]
    results = await runner.run_cases(list(cases))
    assert len(results) == len(cases) and not any(result.success for result in results)


def test_eval_cases_stay_in_the_plan_tenant() -> None:
    with pytest.raises(ScopeMismatchError):
        to_eval_cases(plan(), _Factory(tenant_id="tenant-other"))


@pytest.mark.parametrize("entry_point", [CONFORMANCE_ENTRY_POINT, PROOF_SUITE_ENTRY_POINT])
def test_platform_entry_points_exist(entry_point: str) -> None:
    module, _, name = entry_point.partition(":")
    assert callable(vars(importlib.import_module(module))[name])


def test_a_case_links_a_rule_only_when_its_author_names_it() -> None:
    rule_id = specification().business_rules[0].rule_id

    criterion_id = payload()["acceptance_truth"]["criteria"][0]["criterion_id"]

    def link(rows: list[dict[str, Any]]) -> None:
        rows[0]["oracle"] = {**rows[0]["oracle"], "requirement_ids": [rule_id]}

    linked = plan(**with_criteria(link))

    assert linked_test_ids(linked.test_cases, rule_id) == (f"{criterion_id}:oracle",)
    assert linked_test_ids(plan().test_cases, rule_id) == ()


def test_expected_handling_is_only_what_the_author_states() -> None:
    def state(rows: list[dict[str, Any]]) -> None:
        rows[0]["oracle"] = {**rows[0]["oracle"], "expected_handling": "SENT_TO_PERSON"}

    stated = [case.expected_handling for case in plan(**with_criteria(state)).test_cases]

    assert stated.count("SENT_TO_PERSON") == 1
    assert {case.expected_handling for case in plan().test_cases} == {None}


def _stated(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [row["oracle"], *row.get("further_cases", ()), *row.get("adversarial_cases", ())]


def test_a_criterion_that_is_only_measured_is_refused() -> None:
    def only_performance(rows: list[dict[str, Any]]) -> None:
        for case in _stated(rows[1]):
            case["kind"] = "PERFORMANCE"

    with pytest.raises(OracleMissingError) as refused:
        plan(**with_criteria(only_performance))
    assert refused.value.code == "sfx.testplan.oracle_not_judged"


def test_a_case_of_an_unknown_requirement_is_refused() -> None:
    def unknown(rows: list[dict[str, Any]]) -> None:
        _stated(rows[0])[0]["requirement_ids"] = ["no-such-rule"]

    with pytest.raises(PlanningInputError) as refused:
        plan(**with_criteria(unknown))
    assert refused.value.code == "sfx.testplan.requirement_unknown"
