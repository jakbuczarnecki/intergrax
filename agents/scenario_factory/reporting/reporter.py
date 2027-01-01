# © Artur Czarnecki. All rights reserved.

"""Business run report: CON-09 built only from recorded records and resolvable evidence.

Technical and business results stay apart. ``ScenarioRunReport.outcome`` states what the
code did; ``test_results`` and the business section repeat the recorded evaluation. Nothing
is judged again here.

Status of a recorded case result in CON-09 (only ``PASS`` ever becomes ``PASS``):
``PASS``→``PASS``, ``FAIL``→``FAIL``, ``INSUFFICIENT_EVIDENCE``→``ERROR``,
``BLOCKED_*``→``SKIPPED``. The exact recorded result stays in the evaluation report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import (
    ArtifactVersionRef,
    PrincipalRef,
    ScenarioBlueprint,
    ScenarioRunReport,
    ScenarioTestPlan,
    TestResult,
)
from agents.scenario_factory.contracts.base import SfxRecord
from agents.scenario_factory.evaluation import (
    ScenarioEvaluationReport,
    ScenarioEvaluationVerdict,
    evaluation_artifact_id,
)
from agents.scenario_factory.evaluation.service import REPORT_KIND, VERDICT_KIND
from agents.scenario_factory.execution import RecordedSandboxRuns, RunRecordRefused, SandboxRunResult
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import RUN_REPORT_KIND
from agents.scenario_factory.proof_level import require_proven

from .errors import ReportInputRefused, UntraceableFact
from .ports import RecordedRunFacts, ResolvedEvidence, RunEvidenceReader

_SAFE_SEGMENT = re.compile(r"[A-Za-z0-9._-]{1,100}")
_STATUS: dict[str, Literal["PASS", "FAIL", "SKIPPED", "ERROR"]] = {
    "PASS": "PASS",
    "FAIL": "FAIL",
    "INSUFFICIENT_EVIDENCE": "ERROR",
    "BLOCKED_POLICY": "SKIPPED",
    "BLOCKED_ENVIRONMENT": "SKIPPED",
}


@dataclass(frozen=True, slots=True)
class Fact:
    """One reported statement and the references it rests on."""

    name: str
    value: str
    sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RunReportRequest:
    mission_id: str
    candidate_id: str
    blueprint_ref: ArtifactVersionRef
    run: SandboxRunResult
    created_at: str
    created_by: PrincipalRef
    version: int = 1


@dataclass(frozen=True, slots=True)
class BusinessRunReport:
    """The CON-09 record and the recorded records it rests on."""

    run_report: ScenarioRunReport
    blueprint: ScenarioBlueprint
    test_plan: ScenarioTestPlan
    run_result: SandboxRunResult
    evaluation_report: ScenarioEvaluationReport
    verdict: ScenarioEvaluationVerdict
    facts: tuple[Fact, ...]
    evidence: tuple[ResolvedEvidence, ...]
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        require_proven(self.run_report.SCHEMA_ID, self.run_report.model_dump(mode="json", by_alias=True))

    @property
    def result_label(self) -> str | None:
        return self.run_result.result_label


def record_source(record: SfxRecord) -> str:
    """Reference to one sealed record by its digest."""
    return f"sfx-record:{record.SCHEMA_ID}:{record.canonical_digest}"


def _outcome(run: SandboxRunResult) -> Literal["SUCCEEDED", "FAILED", "PARTIAL", "ABORTED"]:
    if run.code_verdict == "PASSED":
        return "SUCCEEDED"
    if run.code_verdict == "BLOCKED":
        completed = any(item.status == "COMPLETED" for item in run.observations)
        return "PARTIAL" if completed else "ABORTED"
    return "FAILED"


def _proof_segment(run_id: str) -> str:
    if _SAFE_SEGMENT.fullmatch(run_id) and run_id.strip("."):
        return run_id
    return canonical_digest(run_id).removeprefix("sha256:")


class ScenarioRunReporter:
    def __init__(self, *, records: SfxArtifactStore, evidence: RunEvidenceReader) -> None:
        self._records = records
        self._evidence = evidence

    def report(self, scope: SfxScope, request: RunReportRequest) -> BusinessRunReport:
        """Build the report of one run; raises instead of omitting or filling a fact."""
        run = request.run
        scope.require(tenant_id=run.tenant_id, workspace_id=run.workspace_id)
        run.verify_digest()
        if run.environment_class not in (None, "LAB"):
            raise ReportInputRefused(
                "sfx.reporting.environment_class",
                f"the run report states LAB only and this run is {run.environment_class}; it is not reported",
            )
        try:
            RecordedSandboxRuns(self._records).require_recorded(scope, run)
        except RunRecordRefused as exc:
            raise ReportInputRefused(exc.code, "the run is not the recorded one") from exc
        blueprint, plan = self._design(scope, request)
        evaluation, verdict = self._evaluation(scope, request, plan)
        facts = self._run_facts(scope, run)

        resolved: dict[str, ResolvedEvidence] = {}
        run_source = record_source(run)
        evaluation_source = record_source(evaluation)
        verdict_source = record_source(verdict)
        statements: list[Fact] = []

        def state(name: str, value: str, record: str, refs: tuple[str, ...] = ()) -> None:
            for ref in refs:
                if ref not in resolved:
                    resolved[ref] = self._resolve(scope, ref)
            statements.append(Fact(name, value, (record, *sorted(set(refs)))))

        state("package.id", evaluation.package.package_id, evaluation_source)
        state("package.version", evaluation.package.package_version, evaluation_source)
        state("package.tree_digest", run.package_tree_digest, run_source)
        state("technical.code_verdict", run.code_verdict, run_source, run.evidence_refs)
        if run.result_label is not None:
            state("technical.result_label", run.result_label, run_source)
        for observation in run.observations:
            if observation.status == "COMPLETED" and not observation.evidence_refs:
                raise UntraceableFact("sfx.reporting.no_evidence", f"completed case {observation.case_id}")
            state(f"technical.case.{observation.case_id}", observation.status, run_source, observation.evidence_refs)

        state("business.overall", verdict.overall, verdict_source)
        for criterion in verdict.criteria:
            state(
                f"business.criterion.{criterion.criterion_id}",
                criterion.result,
                verdict_source,
                criterion.evidence_refs,
            )
        failures = {item.case_id: item.failure for item in run.observations}
        tests: list[TestResult] = []
        for case in evaluation.cases:
            if case.result in ("PASS", "FAIL") and not case.evidence_refs:
                raise UntraceableFact("sfx.reporting.no_evidence", f"judged case {case.test_id}")
            state(f"business.case.{case.test_id}", case.result, evaluation_source, case.evidence_refs)
            first = case.evidence_refs[0] if case.evidence_refs else None
            tests.append(
                TestResult(
                    test_id=case.test_id,
                    status=_STATUS[case.result],
                    evidence_ref=first,
                    failure=failures.get(case.test_id),
                )
            )

        state("run.started_at", facts.started_at, run_source, (facts.timing_evidence_ref,))
        state("run.finished_at", facts.finished_at, run_source, (facts.timing_evidence_ref,))
        state("run.measurement_sha", facts.measurement_sha, run_source, (facts.measurement_sha_evidence_ref,))
        measured = {name: value for name, value in facts.measurements.model_dump().items() if value is not None}
        if measured:
            if facts.measurements_evidence_ref is None:
                raise UntraceableFact("sfx.reporting.no_evidence", "measurements name no evidence")
            for name, value in measured.items():
                state(f"run.measurement.{name}", str(value), run_source, (facts.measurements_evidence_ref,))

        records = {record_source(item) for item in (blueprint, plan, run, evaluation, verdict)}
        report = ScenarioRunReport.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=blueprint.work_item_id,
            scenario_id=run.scenario_id,
            artifact_id=sfx_artifact_id(
                run.scenario_id, RUN_REPORT_KIND, canonical_digest(run.run_id).removeprefix("sha256:")
            ),
            version=request.version,
            created_at=request.created_at,
            created_by=request.created_by,
            blueprint_ref=request.blueprint_ref,
            package=evaluation.package,
            run_id=run.run_id,
            measurement_sha=facts.measurement_sha,
            authority_level="L2",
            environment_profile="LAB",
            started_at=facts.started_at,
            finished_at=facts.finished_at,
            outcome=_outcome(run),
            test_results=tuple(tests),
            measurements=facts.measurements,
            evidence_refs=tuple(records | set(resolved)),
            proof_artifact_path=f".tmp/proof/sfx/{_proof_segment(run.run_id)}/",
        )
        if report.started_at > report.finished_at:
            raise ReportInputRefused("sfx.reporting.timing", "the run finished before it started")
        return BusinessRunReport(
            run_report=report,
            blueprint=blueprint,
            test_plan=plan,
            run_result=run,
            evaluation_report=evaluation,
            verdict=verdict,
            facts=tuple(statements),
            evidence=tuple(resolved[ref] for ref in sorted(resolved)),
            limitations=_limitations(run, evaluation, measured),
        )

    def _design(self, scope: SfxScope, request: RunReportRequest) -> tuple[ScenarioBlueprint, ScenarioTestPlan]:
        run = request.run
        for ref, digest in ((request.blueprint_ref, run.blueprint_digest), (run.test_plan_ref, run.test_plan_digest)):
            if ref.canonical_digest != digest:
                raise ReportInputRefused("sfx.reporting.digest", "the run executed another artifact version")
            self._records.require_reference(scope, run.scenario_id, ref)
        bp_ref, plan_ref = request.blueprint_ref, run.test_plan_ref
        blueprint = self._records.get(scope, bp_ref.artifact_id, bp_ref.version, ScenarioBlueprint)
        plan = self._records.get(scope, plan_ref.artifact_id, plan_ref.version, ScenarioTestPlan)
        if blueprint is None or plan is None:
            raise ReportInputRefused("sfx.reporting.record_missing", "blueprint or test plan is not in scope")
        if plan.blueprint_ref != blueprint.artifact_ref():
            raise ReportInputRefused("sfx.reporting.plan_stale", "the plan was made for another blueprint")
        return blueprint, plan

    def _evaluation(
        self, scope: SfxScope, request: RunReportRequest, plan: ScenarioTestPlan
    ) -> tuple[ScenarioEvaluationReport, ScenarioEvaluationVerdict]:
        run = request.run
        ids = (request.mission_id, request.candidate_id, run.run_id)
        report = self._records.current(
            scope, evaluation_artifact_id(run.scenario_id, REPORT_KIND, *ids), ScenarioEvaluationReport
        )
        verdict = self._records.current(
            scope, evaluation_artifact_id(run.scenario_id, VERDICT_KIND, *ids), ScenarioEvaluationVerdict
        )
        if report is None or verdict is None:
            raise ReportInputRefused("sfx.reporting.not_evaluated", "the run has no recorded evaluation")
        report.verify_digest()
        verdict.verify_digest()
        agrees = (
            report.tenant_id == scope.tenant_id
            and report.workspace_id == scope.workspace_id
            and report.verdict_digest == verdict.canonical_digest
            and report.run_id == verdict.run_id == run.run_id
            and report.business_verdict == verdict.overall
            and report.code_verdict == run.code_verdict
            and report.blocked_reason == run.blocked_reason
            and report.package_tree_digest == run.package_tree_digest
            and report.test_plan_ref == run.test_plan_ref
            and {case.test_id for case in report.cases} == {case.test_id for case in plan.test_cases}
        )
        if not agrees:
            raise ReportInputRefused("sfx.reporting.evaluation_mismatch", "the evaluation is of another run")
        return report, verdict

    def _run_facts(self, scope: SfxScope, run: SandboxRunResult) -> RecordedRunFacts:
        facts = self._evidence.run_facts(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            scenario_id=run.scenario_id,
            run_id=run.run_id,
        )
        if facts is None:
            raise UntraceableFact("sfx.reporting.no_run_facts", "no recorded timing and measurement facts")
        if facts.tenant_id != scope.tenant_id or facts.run_id != run.run_id:
            raise ReportInputRefused("sfx.reporting.scope", "run facts of another tenant or run")
        return facts

    def _resolve(self, scope: SfxScope, ref: str) -> ResolvedEvidence:
        found = self._evidence.resolve(tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, evidence_ref=ref)
        if found is None or found.evidence_ref != ref:
            raise UntraceableFact("sfx.reporting.unresolved", f"evidence {ref} does not resolve")
        if found.tenant_id != scope.tenant_id:
            raise UntraceableFact("sfx.reporting.foreign_evidence", f"evidence {ref} is of another tenant")
        return found


def _limitations(
    run: SandboxRunResult, evaluation: ScenarioEvaluationReport, measured: dict[str, object]
) -> tuple[str, ...]:
    notes = ["Sandbox L2 run in a LAB environment; NOT PRODUCTION."]
    if run.result_label is not None:
        notes.append(f"{run.result_label}: the package is a generated scaffold, not a proof of concept.")
    if not measured:
        notes.append("No performance, token or cost measurement was recorded.")
    open_cases = sum(1 for case in evaluation.cases if case.result not in ("PASS", "FAIL"))
    if open_cases:
        notes.append(f"{open_cases} planned case(s) have no PASS or FAIL result.")
    return tuple(notes)
