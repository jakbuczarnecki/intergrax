# © Artur Czarnecki. All rights reserved.

"""What implements and what checks each business rule, read from recorded links only.

A link exists when a record states it: a capability binding names the requirement it implements and a
test case names the requirement ids it checks. Nothing is inferred from text.
"""

from __future__ import annotations

from typing import Final, Literal

from ..contracts import (
    BusinessScenarioSpecification,
    Identifier,
    ScenarioBlueprint,
    ScenarioTestPlan,
    SfxContractModel,
    TestCase,
    Timestamp,
)
from ..contracts.base import ArrayOf, PositiveInt
from ..evaluation.contracts import ScenarioEvaluationReport
from ..execution.recorded import RecordedSandboxRuns, SandboxRunRecord
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import EVALUATION_REPORT_KIND, SANDBOX_RUN_KIND, require_scenario_artifact
from ..testplan.planner import TEST_PLAN_KIND
from .support import stored_record

NOT_LINKED: Final = "no test case is linked"

RuleKind = Literal["BUSINESS_RULE", "DECISION_POINT"]
BindingStatus = Literal["REUSE", "NEEDS_NEW_ENGINEERING", "NOT_BOUND_YET"]


class RuleCheck(SfxContractModel):
    """One business rule or decision point with the records that implement and check it."""

    requirement_id: Identifier
    kind: RuleKind
    text: str
    binding_status: BindingStatus
    binding_id: Identifier | None
    reuse_class: str | None
    capability_id: Identifier | None
    test_ids: ArrayOf[Identifier]
    #: States plainly that no recorded link to a test case exists; ``None`` when one does.
    test_note: str | None


class FailedCase(SfxContractModel):
    test_id: Identifier
    outcome: str


class PreviousRunFailures(SfxContractModel):
    """Cases that did not pass in the last recorded run of an earlier version."""

    run_id: Identifier
    blueprint_version: PositiveInt | None
    finished_at: Timestamp
    cases: ArrayOf[FailedCase]


def rules_of(specification: BusinessScenarioSpecification) -> tuple[tuple[str, RuleKind, str], ...]:
    return (
        *((rule.rule_id, "BUSINESS_RULE", rule.statement) for rule in specification.business_rules),
        *((point.decision_id, "DECISION_POINT", point.description) for point in specification.decision_points),
    )


def test_plan_of(records: SfxArtifactStore, scope: SfxScope, blueprint: ScenarioBlueprint) -> ScenarioTestPlan | None:
    """The plan the blueprint names, else the latest plan derived for exactly this version."""
    if blueprint.test_plan_ref is not None:
        return stored_record(records, scope, blueprint.scenario_id, blueprint.test_plan_ref, ScenarioTestPlan)
    artifact_id = sfx_artifact_id(blueprint.scenario_id, TEST_PLAN_KIND)
    for plan in reversed(records.history(scope, artifact_id, ScenarioTestPlan)):
        if plan.blueprint_ref == blueprint.artifact_ref():
            return plan
    return None


def linked_test_ids(cases: tuple[TestCase, ...], requirement_id: str) -> tuple[str, ...]:
    return tuple(
        sorted(
            case.test_id
            for case in cases
            if requirement_id in case.requirement_ids or requirement_id in case.acceptance_criterion_ids
        )
    )


def rule_checks(
    specification: BusinessScenarioSpecification,
    blueprint: ScenarioBlueprint | None,
    plan: ScenarioTestPlan | None,
) -> tuple[RuleCheck, ...]:
    bindings = {} if blueprint is None else {item.requirement_id: item for item in blueprint.capability_bindings}
    cases = () if plan is None else plan.test_cases
    checks: list[RuleCheck] = []
    for requirement_id, kind, text in rules_of(specification):
        binding = bindings.get(requirement_id)
        status: BindingStatus = "NOT_BOUND_YET"
        if binding is not None:
            status = "NEEDS_NEW_ENGINEERING" if binding.resolution == "NEW_REQUIRED" else "REUSE"
        tests = linked_test_ids(cases, requirement_id)
        checks.append(
            RuleCheck(
                requirement_id=requirement_id,
                kind=kind,
                text=text,
                binding_status=status,
                binding_id=None if binding is None else binding.binding_id,
                reuse_class=None if binding is None else binding.resolution,
                capability_id=None if binding is None else binding.capability_id,
                test_ids=tests,
                test_note=None if tests else NOT_LINKED,
            )
        )
    return tuple(checks)


def recorded_runs(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> tuple[SandboxRunRecord, ...]:
    """Every sandbox run of the scenario, newest first."""
    runs = RecordedSandboxRuns(records)
    found: list[SandboxRunRecord] = []
    for artifact_id in records.scenario_artifact_ids(scope, scenario_id):
        if require_scenario_artifact(scenario_id, artifact_id) != SANDBOX_RUN_KIND:
            continue
        record = records.current(scope, artifact_id, SandboxRunRecord)
        if record is not None:
            found.append(runs.get(scope, scenario_id, record.run.run_id) or record)
    return tuple(sorted(found, key=lambda item: (item.finished_at, item.run.run_id), reverse=True))


def evaluation_reports(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str
) -> tuple[ScenarioEvaluationReport, ...]:
    found: list[ScenarioEvaluationReport] = []
    for artifact_id in records.scenario_artifact_ids(scope, scenario_id):
        if require_scenario_artifact(scenario_id, artifact_id) != EVALUATION_REPORT_KIND:
            continue
        report = records.current(scope, artifact_id, ScenarioEvaluationReport)
        if report is not None:
            found.append(report)
    return tuple(sorted(found, key=lambda item: (item.created_at, item.artifact_id)))


def failed_cases(run: SandboxRunRecord, reports: tuple[ScenarioEvaluationReport, ...]) -> tuple[FailedCase, ...]:
    """By the latest business evaluation of the run; without one, by what the sandbox observed."""
    of_run = [report for report in reports if report.run_id == run.run.run_id]
    if of_run:
        return tuple(
            FailedCase(test_id=case.test_id, outcome=case.result) for case in of_run[-1].cases if case.result != "PASS"
        )
    return tuple(
        FailedCase(test_id=item.case_id, outcome=item.status)
        for item in run.run.observations
        if item.status != "COMPLETED"
    )


def last_run_failures(
    records: SfxArtifactStore,
    scope: SfxScope,
    scenario_id: str,
    versions_by_digest: dict[str, int],
) -> PreviousRunFailures | None:
    """Failures of the newest run of any blueprint version named in ``versions_by_digest``."""
    for run in recorded_runs(records, scope, scenario_id):
        if run.run.blueprint_digest in versions_by_digest:
            return PreviousRunFailures(
                run_id=run.run.run_id,
                blueprint_version=versions_by_digest[run.run.blueprint_digest],
                finished_at=run.finished_at,
                cases=failed_cases(run, evaluation_reports(records, scope, scenario_id)),
            )
    return None
