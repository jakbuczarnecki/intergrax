# © Artur Czarnecki. All rights reserved.

"""Deterministic business oracle evaluation of one run; no model and no I/O.

Expected outcomes are read from the acceptance truth only, which must have the digest
locked in the mission. An output passes when its canonical JSON form equals that of the
expected outcome, the exact comparison ``intergrax.eval.EvalRunner`` applies.

Precedence of results, for a criterion and for the overall verdict (first present wins):
``BLOCKED_POLICY``, ``FAIL``, ``BLOCKED_ENVIRONMENT``, ``INSUFFICIENT_EVIDENCE``, ``PASS``.
A policy block outranks everything because nothing else of the run is admissible; a proven
business failure outranks an environment block or a gap.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from intergrax.contracts.resilience_policy import FailureClass
from pydantic import ValidationError

from agents.scenario_factory.canonical import CanonicalizationError, canonical_digest, canonical_json_bytes
from agents.scenario_factory.contracts import (
    EngineeringJobOutput,
    PrincipalRef,
    ScenarioTestPlan,
    TestCase,
)
from agents.scenario_factory.persistence import MissionRecord, SfxScope
from agents.scenario_factory.testplan import AcceptanceTruth

from .contracts import (
    CaseEvaluation,
    CriterionVerdict,
    EvaluationResult,
    ResultSource,
    ScenarioEvaluationReport,
    ScenarioEvaluationVerdict,
)
from .errors import EvaluationInputError, EvaluationMismatchError, EvaluationScopeError
from .ports import BlockedReason, RunObservation, RunUnderEvaluation

_PRECEDENCE: tuple[EvaluationResult, ...] = (
    "BLOCKED_POLICY",
    "FAIL",
    "BLOCKED_ENVIRONMENT",
    "INSUFFICIENT_EVIDENCE",
    "PASS",
)
_CODE_VERDICTS = frozenset({"PASSED", "FAILED", "BLOCKED", "ERROR"})
_STATUSES = frozenset({"COMPLETED", "FAILED", "BLOCKED", "NOT_RUN"})
_NEGATIVE_KINDS = frozenset({"NEGATIVE", "SECURITY"})


@dataclass(frozen=True, slots=True)
class EvaluationInputs:
    """``mission`` and ``plan`` must be the persisted records of the caller scope."""

    mission: MissionRecord
    plan: ScenarioTestPlan
    acceptance_truth: AcceptanceTruth
    candidate_id: str
    engineering_output: EngineeringJobOutput
    report_artifact_id: str
    evaluated_at: str
    evaluated_by: PrincipalRef


def overall_result(results: Iterable[EvaluationResult]) -> EvaluationResult:
    """Highest precedence result; no result at all is not a pass."""
    present = set(results)
    for item in _PRECEDENCE:
        if item in present:
            return item
    return "INSUFFICIENT_EVIDENCE"


def _require_bound(scope: SfxScope, inputs: EvaluationInputs, run: RunUnderEvaluation) -> str:
    """Refuse any scope, plan, truth or package mismatch and return the truth digest."""
    mission, plan, truth = inputs.mission, inputs.plan, inputs.acceptance_truth
    for name, tenant_id, workspace_id in (
        ("mission", mission.tenant_id, mission.workspace_id),
        ("test plan", plan.tenant_id, plan.workspace_id),
        ("run", run.tenant_id, run.workspace_id),
    ):
        if (tenant_id, workspace_id) != (scope.tenant_id, scope.workspace_id):
            raise EvaluationScopeError("sfx.evaluation.scope_mismatch", f"{name} is outside the caller scope")
    if not mission.scenario_id == plan.scenario_id == run.scenario_id:
        raise EvaluationScopeError("sfx.evaluation.scenario_mismatch", "mission, plan and run differ in scenario")
    mission.verify_digest()
    plan.verify_digest()
    if run.test_plan_ref != plan.artifact_ref() or run.test_plan_digest != plan.canonical_digest:
        raise EvaluationMismatchError("sfx.evaluation.plan_mismatch", "the run executed another test plan")
    if mission.acceptance_suite_digest is None:
        raise EvaluationInputError("sfx.evaluation.truth_not_locked", "the mission has no locked acceptance suite")
    if type(truth) is not AcceptanceTruth:
        raise EvaluationInputError("sfx.evaluation.truth_type", "acceptance truth must be the exact contract")
    truth_digest = canonical_digest(truth)
    if truth_digest != mission.acceptance_suite_digest:
        raise EvaluationMismatchError("sfx.evaluation.truth_mismatch", "acceptance truth is not the locked one")
    if run.package_tree_digest != inputs.engineering_output.generated_tree_digest:
        raise EvaluationMismatchError("sfx.evaluation.package_mismatch", "the run executed another package tree")
    return truth_digest


def _planned_cases(truth: AcceptanceTruth, plan: ScenarioTestPlan) -> dict[str, tuple[str, TestCase]]:
    """Cases rebuilt from the truth, refused unless the plan states exactly them."""
    expected: dict[str, tuple[str, TestCase]] = {}
    for criterion in truth.criteria:
        for case in criterion.stated_cases():
            test_id = f"{criterion.criterion_id}:{case.case_id}"
            if test_id in expected:
                raise EvaluationInputError("sfx.evaluation.case_duplicate", f"truth repeats case {test_id}")
            expected[test_id] = (
                criterion.criterion_id,
                TestCase(
                    test_id=test_id,
                    kind=case.kind,
                    description=case.description,
                    fixture_ref=case.fixture_ref,
                    expected_outcome=case.expected_outcome,
                    acceptance_criterion_ids=(criterion.criterion_id,),
                ),
            )
    planned = {case.test_id: case for case in plan.test_cases}
    if planned != {test_id: case for test_id, (_, case) in expected.items()} or (plan.eval_suites != truth.eval_suites):
        raise EvaluationMismatchError("sfx.evaluation.plan_truth_mismatch", "the plan does not state the truth")
    return expected


def _observations(run: RunUnderEvaluation, planned: Iterable[str]) -> dict[str, RunObservation]:
    if run.code_verdict not in _CODE_VERDICTS or run.blocked_reason not in (None, "POLICY", "ENVIRONMENT"):
        raise EvaluationInputError("sfx.evaluation.run_invalid", "unknown code verdict or blocked reason")
    known = set(planned)
    found: dict[str, RunObservation] = {}
    for observation in run.observations:
        if observation.case_id not in known:
            raise EvaluationMismatchError("sfx.evaluation.case_unplanned", "the run observed an unplanned case")
        if observation.case_id in found:
            raise EvaluationInputError("sfx.evaluation.observation_duplicate", "a case was observed twice")
        if observation.status not in _STATUSES:
            raise EvaluationInputError("sfx.evaluation.status_invalid", "unknown observation status")
        found[observation.case_id] = observation
    return found


def _matches(output: object, expected_outcome: str) -> bool:
    try:
        return canonical_json_bytes(output) == canonical_json_bytes(expected_outcome)
    except CanonicalizationError:
        return False


_Judgement = tuple[EvaluationResult, ResultSource, str, FailureClass | None]


def _blocked(reason: BlockedReason, source: ResultSource) -> _Judgement:
    if reason == "POLICY":
        return "BLOCKED_POLICY", source, "blocked_policy", FailureClass.POLICY_ERROR
    return "BLOCKED_ENVIRONMENT", source, "blocked_environment", FailureClass.DEPENDENCY_ERROR


def _judge(case: TestCase, observation: RunObservation | None, run: RunUnderEvaluation) -> _Judgement:
    if observation is None or observation.status == "NOT_RUN":
        if run.code_verdict == "BLOCKED" and run.blocked_reason is not None:
            return _blocked(run.blocked_reason, "RUN_BLOCK")
        reason = "observation_missing" if observation is None else "case_not_run"
        return "INSUFFICIENT_EVIDENCE", "RUN_OBSERVATION", reason, None
    if observation.status == "BLOCKED":
        if run.blocked_reason is not None:
            return _blocked(run.blocked_reason, "CASE_EXECUTION")
        # A run that also failed states no run-level block reason; the case may still state its own.
        return "INSUFFICIENT_EVIDENCE", "CASE_EXECUTION", observation.failure_cause or "block_reason_missing", None
    if not observation.evidence_refs:
        return "INSUFFICIENT_EVIDENCE", "EVIDENCE", "evidence_missing", None
    if observation.status == "FAILED":
        return "FAIL", "CASE_EXECUTION", observation.failure_cause or "case_failed", FailureClass.RUNTIME_ERROR
    received = tuple(item.fixture_ref for item in observation.inputs)
    if received != (() if case.fixture_ref is None else (case.fixture_ref,)):
        return "INSUFFICIENT_EVIDENCE", "EVIDENCE", "input_not_recorded", None
    if case.kind == "PERFORMANCE":
        # No approved target exists (OD-SFX-07); a performance case is measured, not matched.
        return "INSUFFICIENT_EVIDENCE", "ORACLE_COMPARISON", "performance_not_judged", None
    if observation.output is None:
        return "INSUFFICIENT_EVIDENCE", "RUN_OBSERVATION", "output_missing", None
    if not _matches(observation.output, case.expected_outcome):
        return "FAIL", "ORACLE_COMPARISON", "outcome_mismatch", FailureClass.QUALITY_ERROR
    return "PASS", "ORACLE_COMPARISON", "outcome_matched", None


def _case_evaluation(
    criterion_id: str,
    case: TestCase,
    observation: RunObservation | None,
    run: RunUnderEvaluation,
) -> CaseEvaluation:
    result, source, reason, failure_class = _judge(case, observation, run)
    try:
        return CaseEvaluation(
            test_id=case.test_id,
            criterion_id=criterion_id,
            kind=case.kind,
            result=result,
            source=source,
            reason=reason,
            failure_class=failure_class,
            evidence_refs=() if observation is None else tuple(set(observation.evidence_refs)),
            inputs=() if observation is None else tuple(observation.inputs),
        )
    except ValidationError as error:
        raise EvaluationInputError("sfx.evaluation.evidence_invalid", f"bad evidence of {case.test_id}") from error


def evaluate_run(
    scope: SfxScope,
    inputs: EvaluationInputs,
    run: RunUnderEvaluation,
) -> tuple[ScenarioEvaluationVerdict, ScenarioEvaluationReport]:
    """Judge every planned oracle of ``run`` and return the sealed verdict and report."""
    truth_digest = _require_bound(scope, inputs, run)
    planned = _planned_cases(inputs.acceptance_truth, inputs.plan)
    observed = _observations(run, planned)
    cases = tuple(
        _case_evaluation(criterion_id, case, observed.get(test_id), run)
        for test_id, (criterion_id, case) in sorted(planned.items())
    )
    criteria: list[CriterionVerdict] = []
    for criterion in inputs.acceptance_truth.criteria:
        own = [item for item in cases if item.criterion_id == criterion.criterion_id]
        result = overall_result(item.result for item in own)
        if criterion.oracle is None:
            result = overall_result((result, "INSUFFICIENT_EVIDENCE"))
        criteria.append(
            CriterionVerdict(
                criterion_id=criterion.criterion_id,
                result=result,
                evidence_refs=tuple({ref for item in own for ref in item.evidence_refs}),
            )
        )
    results: list[EvaluationResult] = [item.result for item in criteria]
    if not any(item.kind in _NEGATIVE_KINDS for item in cases):
        results.append("INSUFFICIENT_EVIDENCE")
    if run.code_verdict == "BLOCKED":
        results.append(
            "INSUFFICIENT_EVIDENCE" if run.blocked_reason is None else _blocked(run.blocked_reason, "RUN_BLOCK")[0]
        )
    verdict = ScenarioEvaluationVerdict.sealed(
        mission_id=inputs.mission.mission_id,
        candidate_id=inputs.candidate_id,
        run_id=run.run_id,
        criteria=criteria,
        overall=overall_result(results),
    )
    output = inputs.engineering_output
    report = ScenarioEvaluationReport.sealed(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        work_item_id=inputs.plan.work_item_id,
        scenario_id=inputs.plan.scenario_id,
        artifact_id=inputs.report_artifact_id,
        version=1,
        created_at=inputs.evaluated_at,
        created_by=inputs.evaluated_by,
        mission_id=verdict.mission_id,
        candidate_id=verdict.candidate_id,
        run_id=verdict.run_id,
        verdict_digest=verdict.canonical_digest,
        business_verdict=verdict.overall,
        code_verdict=run.code_verdict,
        blocked_reason=run.blocked_reason,
        test_plan_ref=inputs.plan.artifact_ref(),
        acceptance_truth_digest=truth_digest,
        package=output.package,
        package_tree_digest=run.package_tree_digest,
        engineering_evidence_digests=tuple(
            {item for item in (output.delivery_manifest_digest, output.evidence_bundle_digest) if item is not None}
        ),
        cases=cases,
        all_test_results_pass=all(item.result == "PASS" for item in cases),
    )
    return verdict, report
