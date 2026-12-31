# © Artur Czarnecki. All rights reserved.

"""REF-1 business verdict: oracle injection, verdict values, bindings and isolation (SFS-W2-07)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.contracts.resilience_policy import FailureClass

from agents.scenario_factory import contracts as c
from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.evaluation import (
    EvaluationInputError,
    EvaluationInputs,
    EvaluationMismatchError,
    ScenarioEvaluationService,
    ScenarioEvaluationVerdict,
    evaluate_run,
    overall_result,
)
from agents.scenario_factory.execution import RunRecordRefused
from agents.scenario_factory.execution.runner import _output_json
from agents.scenario_factory.persistence import SfxConflict, SfxNotFound, SfxScopeViolation
from agents.scenario_factory.reporting import verify_bundle
from agents.scenario_factory.tests.evaluation.support import (
    CANDIDATE_ID,
    MISSION_ID,
    OTHER_TENANT,
    SCOPE,
    World,
    engineering_output,
    world,
)
from agents.scenario_factory.tests.testplan.support import REF1_ORACLES, specification

GOLDEN = Path(__file__).parent / "golden" / "ref1_verdict.json"
SCHEMA = (
    Path(__file__).parents[4]
    / "docs/project/maintainers/qualification/scenario_factory_x/design/schemas/proposed"
    / "sfx.scenario_evaluation_verdict.v1.schema.json"
)
FIRST = "REF1-O-01:oracle"
CASES = [f"{key}:oracle" for key in REF1_ORACLES] + ["REF1-O-01:wrong_total"]


@pytest.fixture(params=["in_memory", "sqlite"])
def ref1(request: pytest.FixtureRequest, tmp_path: Path) -> World:
    return world(tmp_path, request.param)


def test_ref1_golden_verdict(ref1: World) -> None:
    result = ref1.service.evaluate(SCOPE, ref1.request(), ref1.run())
    assert canonical_json_bytes(result.verdict) == GOLDEN.read_bytes().strip()
    assert result.verdict.overall == "PASS"
    assert result.report.code_verdict == "PASSED"
    assert result.report.all_test_results_pass
    assert result.report.engineering_evidence_digests == ("sha256:" + "d" * 64, "sha256:" + "e" * 64)


def test_verdict_has_exactly_the_members_of_the_design_schema(ref1: World) -> None:
    verdict = ref1.service.evaluate(SCOPE, ref1.request(), ref1.run()).verdict
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    dumped = verdict.model_dump(mode="json")
    assert sorted(dumped) == sorted(schema["required"])
    assert sorted(dumped["criteria"][0]) == sorted(schema["properties"]["criteria"]["items"]["properties"])


@pytest.mark.parametrize("test_id", CASES)
def test_each_broken_oracle_turns_the_verdict(ref1: World, test_id: str) -> None:
    result = ref1.service.evaluate(SCOPE, ref1.request(), ref1.with_observation(test_id, output="BROKEN"))
    criterion_id = test_id.split(":")[0]
    assert result.verdict.overall == "FAIL"
    assert [item.criterion_id for item in result.verdict.criteria if item.result != "PASS"] == [criterion_id]
    (failed,) = [item for item in result.report.cases if item.result != "PASS"]
    assert (failed.test_id, failed.source, failed.failure_class) == (
        test_id,
        "ORACLE_COMPARISON",
        FailureClass.QUALITY_ERROR,
    )
    # A code pass is not a business pass.
    assert result.report.code_verdict == "PASSED"


def test_business_pass_does_not_hide_a_code_fail(ref1: World) -> None:
    result = ref1.service.evaluate(SCOPE, ref1.request(), ref1.run(code_verdict="FAILED"))
    assert (result.verdict.overall, result.report.code_verdict) == ("PASS", "FAILED")


@pytest.mark.parametrize(
    ("changes", "expected", "reason"),
    [
        ({"status": "NOT_RUN"}, "INSUFFICIENT_EVIDENCE", "case_not_run"),
        ({"evidence_refs": ()}, "INSUFFICIENT_EVIDENCE", "evidence_missing"),
        ({"output": None}, "INSUFFICIENT_EVIDENCE", "output_missing"),
        ({"status": "BLOCKED"}, "INSUFFICIENT_EVIDENCE", "block_reason_missing"),
        ({"status": "FAILED"}, "FAIL", "case_failed"),
        ({"output": {"outcome": "ACCEPTED"}}, "FAIL", "outcome_mismatch"),
    ],
)
def test_incomplete_observation_never_passes(
    ref1: World, changes: dict[str, object], expected: str, reason: str
) -> None:
    result = ref1.service.evaluate(SCOPE, ref1.request(), ref1.with_observation(FIRST, **changes))
    assert result.verdict.overall == expected
    assert [item.reason for item in result.report.cases if item.test_id == FIRST] == [reason]


def test_missing_observation_of_a_negative_case_never_passes(ref1: World) -> None:
    run = ref1.run()
    kept = tuple(item for item in run.observations if item.case_id != "REF1-O-02:oracle")
    result = ref1.service.evaluate(SCOPE, ref1.request(), replace(run, observations=kept))
    assert result.verdict.overall == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize(
    ("reason", "expected"),
    [("POLICY", "BLOCKED_POLICY"), ("ENVIRONMENT", "BLOCKED_ENVIRONMENT")],
)
def test_blocked_run(ref1: World, reason: str, expected: str) -> None:
    run = ref1.run(code_verdict="BLOCKED", blocked_reason=reason, observations=())
    result = ref1.service.evaluate(SCOPE, ref1.request(), run)
    assert result.verdict.overall == expected
    assert {item.result for item in result.verdict.criteria} == {expected}


def test_blocked_run_with_matching_outputs_is_not_a_pass(ref1: World) -> None:
    run = ref1.run(code_verdict="BLOCKED", blocked_reason="ENVIRONMENT")
    assert ref1.service.evaluate(SCOPE, ref1.request(), run).verdict.overall == "BLOCKED_ENVIRONMENT"


def test_precedence() -> None:
    assert overall_result(["PASS", "FAIL", "BLOCKED_POLICY"]) == "BLOCKED_POLICY"
    assert overall_result(["BLOCKED_ENVIRONMENT", "FAIL"]) == "FAIL"
    assert overall_result(["INSUFFICIENT_EVIDENCE", "BLOCKED_ENVIRONMENT"]) == "BLOCKED_ENVIRONMENT"
    assert overall_result(["PASS", "INSUFFICIENT_EVIDENCE"]) == "INSUFFICIENT_EVIDENCE"
    assert overall_result([]) == "INSUFFICIENT_EVIDENCE"


def test_replaced_truth_is_refused(ref1: World) -> None:
    rows = ref1.truth.model_dump()
    rows["criteria"][0]["oracle"]["expected_outcome"] = "ANYTHING"
    forged = type(ref1.truth).model_validate(rows)
    with pytest.raises(EvaluationMismatchError) as refused:
        ref1.service.evaluate(SCOPE, ref1.request(acceptance_truth=forged), ref1.run())
    assert refused.value.code == "sfx.evaluation.truth_mismatch"


def test_plan_without_the_negative_cases_of_the_truth_is_refused(ref1: World) -> None:
    fields = ref1.plan.model_dump(exclude={"canonical_digest"})
    fields["test_cases"] = [case for case in fields["test_cases"] if case["kind"] == "POSITIVE"]
    stripped = c.ScenarioTestPlan.sealed(**fields)
    run = ref1.run(test_plan_ref=stripped.artifact_ref(), test_plan_digest=stripped.canonical_digest)
    inputs = EvaluationInputs(
        mission=ref1.mission,
        plan=stripped,
        acceptance_truth=ref1.truth,
        candidate_id=CANDIDATE_ID,
        engineering_output=engineering_output(),
        report_artifact_id="sfx:ref1:evaluation-report:x",
        evaluated_at=ref1.request().evaluated_at,
        evaluated_by=ref1.request().evaluated_by,
    )
    with pytest.raises(EvaluationMismatchError) as refused:
        evaluate_run(SCOPE, inputs, run)
    assert refused.value.code == "sfx.evaluation.plan_truth_mismatch"


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"test_plan_digest": "sha256:" + "f" * 64}, "sfx.evaluation.plan_mismatch"),
        ({"package_tree_digest": "sha256:" + "f" * 64}, "sfx.evaluation.package_mismatch"),
    ],
)
def test_digest_mismatch_is_refused(ref1: World, changes: dict[str, str], code: str) -> None:
    with pytest.raises(EvaluationMismatchError) as refused:
        ref1.service.evaluate(SCOPE, ref1.request(), ref1.run(**changes))
    assert refused.value.code == code


def test_unplanned_case_is_refused(ref1: World) -> None:
    run = ref1.run()
    extra = replace(run.observations[0], case_id="REF1-O-99:oracle")
    with pytest.raises(EvaluationMismatchError):
        ref1.service.evaluate(SCOPE, ref1.request(), replace(run, observations=(*run.observations, extra)))


def test_duplicate_observation_is_refused(ref1: World) -> None:
    run = ref1.run()
    repeated = (*run.observations, run.observations[0])
    with pytest.raises(EvaluationInputError):
        ref1.service.evaluate(SCOPE, ref1.request(), replace(run, observations=repeated))


def test_tenant_isolation(ref1: World) -> None:
    with pytest.raises(SfxScopeViolation):
        ref1.service.evaluate(OTHER_TENANT, ref1.request(), ref1.run())
    # A caller of another tenant that relabels the run finds no mission in its own scope.
    with pytest.raises(SfxNotFound):
        ref1.service.evaluate(OTHER_TENANT, ref1.request(), ref1.run(tenant_id=OTHER_TENANT.tenant_id))
    ref1.service.evaluate(SCOPE, ref1.request(), ref1.run())
    assert ref1.service.verdict(OTHER_TENANT, "ref1", MISSION_ID, CANDIDATE_ID, "run-1") is None


def test_one_run_keeps_one_verdict(ref1: World) -> None:
    first = ref1.service.evaluate(SCOPE, ref1.request(), ref1.run())
    again = ref1.service.evaluate(SCOPE, ref1.request(), ref1.run())
    assert again == first
    with pytest.raises(SfxConflict):
        ref1.service.evaluate(SCOPE, ref1.request(), ref1.with_observation(FIRST, output="BROKEN"))
    stored = ref1.service.verdict(SCOPE, "ref1", MISSION_ID, CANDIDATE_ID, "run-1")
    assert isinstance(stored, ScenarioEvaluationVerdict)
    assert stored == first.verdict


def test_an_unrecorded_run_is_refused(ref1: World) -> None:
    records = ref1.service._records  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(RunRecordRefused):
        ScenarioEvaluationService(records).evaluate(SCOPE, ref1.request(), ref1.run())
    assert ref1.service.verdict(SCOPE, "ref1", MISSION_ID, CANDIDATE_ID, "run-1") is None


def test_a_completed_case_without_its_input_digest_is_insufficient(ref1: World) -> None:
    test_id = ref1.plan.test_cases[0].test_id
    run = ref1.with_observation(test_id, inputs=())

    result = ref1.service.evaluate(SCOPE, ref1.request(), run)

    case = next(item for item in result.report.cases if item.test_id == test_id)
    assert (case.result, case.reason) == ("INSUFFICIENT_EVIDENCE", "input_not_recorded")


def test_a_case_that_names_a_rule_and_its_handling_is_evaluated(tmp_path: Path) -> None:
    rule_id = specification().business_rules[0].rule_id
    stated = world(tmp_path, requirement_ids=[rule_id], expected_handling="SENT_TO_PERSON")
    result = stated.service.evaluate(SCOPE, stated.request(), stated.run())
    assert result.verdict.overall == "PASS"


@pytest.mark.parametrize(
    ("expected", "answer", "verdict"),
    [
        ('{"decision": "ACCEPTED", "lines": [1, 2]}', '{"lines":[1,2.0],"decision":"ACCEPTED"}', "PASS"),
        ('["a", "b"]', '["a","b"]', "PASS"),
        ('{"approved": true}', '{"approved": 1}', "FAIL"),
        ("[order 7] accepted", "[order 7] accepted", "PASS"),
        ('{"n": NaN}', '{"n": NaN}', "PASS"),
        ('{"n": 9007199254740993}', '{"n": 9007199254740993}', "PASS"),
        ('{"decision": "ACCEPTED"}', '{"decision": "REJECTED"}', "FAIL"),
    ],
)
def test_the_answer_and_the_expected_outcome_are_read_by_one_rule(
    tmp_path: Path, expected: str, answer: str, verdict: str
) -> None:
    stated = world(tmp_path, expected_outcome=expected)
    recorded = _output_json(answer)
    assert recorded is not None
    run = stated.with_observation(FIRST, output=json.loads(recorded))
    assert stated.service.evaluate(SCOPE, stated.request(), run).verdict.overall == verdict
    # The verifier runs without this package, so it repeats the rule.
    replayed = verify_bundle._same(json.loads(recorded), verify_bundle._expected_value(expected))
    assert replayed is (verdict == "PASS")
