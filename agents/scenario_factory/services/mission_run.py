# © Artur Czarnecki. All rights reserved.

"""Candidate declaration and comparison, delegated submit and the report of one run."""

from __future__ import annotations

from ..candidates import CandidateComparisonService, ComparisonRequest
from ..canonical import canonical_digest
from ..contracts import (
    BusinessScenarioSpecification,
    EngineeringHandoffRequest,
    ScenarioBlueprint,
    ScenarioRunReport,
    ScenarioTestPlan,
)
from ..execution import RecordedSandboxRuns
from ..intake.secrets import holds_secret_value
from ..persistence import (
    CandidateIteration,
    MissionStore,
    SfxTransitionRejected,
    sfx_artifact_id,
    version_id,
)
from ..persistence.scope import RUN_REPORT_KIND
from ..reporting import RecordedRunEvidence, RunReportRequest, ScenarioRunReporter
from . import commands as c
from .delivery import BuildRecords
from .errors import SfxError, SfxPolicyError
from .layer import SfxResult
from .lifecycle import ScenarioProgress
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .support import (
    actor_of,
    blueprint_approval,
    command_operation,
    current_blueprint_ref,
    human_approver,
    principal_of,
    record_result,
    scope_of,
    stored_record,
    view_result,
)


def _declare_metrics(ports: SfxPorts, command: c.DeclareMetricsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    declaration = CandidateComparisonService(bound(ports.records, "records")).declare_metrics(
        scope,
        command.scenario_id,
        command.mission_id,
        work_item_id=command.work_item_id,
        rules=command.rules,
        declared_at=ports.clock().isoformat(),
        declared_by=actor_of(context),
    )
    return record_result("sfx.declare_metrics", declaration)


def _compare(ports: SfxPorts, command: c.CompareCandidatesCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    outcome = CandidateComparisonService(bound(ports.records, "records")).compare(
        scope,
        ComparisonRequest(
            scenario_id=command.scenario_id,
            mission_id=command.mission_id,
            work_item_id=command.work_item_id,
            comparison_id=command.comparison_id,
            declaration_digest=command.declaration_digest,
            compared_at=ports.clock().isoformat(),
            compared_by=actor_of(context),
        ),
    )
    return record_result("sfx.compare_candidates", outcome.report)


def _submit_delegated(ports: SfxPorts, command: c.SubmitDelegatedCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    adapter = bound(ports.delegated, "delegated engineering")(actor_of(context))
    records = bound(ports.records, "records")
    request = command.request
    scope.require(tenant_id=request.tenant_id, workspace_id=request.workspace_id)
    c.require_own_authorship(request.created_by, principal_of(context))
    scenario_id = request.scenario_id
    # One lifecycle per scenario: further mission candidates join the build that is already open.
    progress = ScenarioProgress(ports, scope, scenario_id, actor_of(context))
    progress.require("APPROVED", "BUILDING")
    stored = records.get(scope, request.artifact_id, request.version, EngineeringHandoffRequest)
    if stored is not None and stored != request:
        raise SfxError("sfx.persistence.conflict", "another handoff request is stored under this version")
    job_ref = adapter.submit_delegated(
        tenant_id=scope.tenant_id,
        mission_id=command.mission_id,
        candidate_id=command.candidate_id,
        request=request,
        blueprint=stored_record(records, scope, scenario_id, request.blueprint_ref, ScenarioBlueprint),
        specification=stored_record(
            records, scope, scenario_id, command.specification_ref, BusinessScenarioSpecification
        ),
        test_plan=stored_record(records, scope, scenario_id, command.test_plan_ref, ScenarioTestPlan),
        use=command.use,
    )
    BuildRecords(ports).submitted(
        scope, request, job_ref, actor_of(context), reason="delegated engineering submission accepted"
    )
    return view_result("sfx.submit_delegated", "sfx.sef_job_ref.v1", job_ref)


def _record_iteration(ports: SfxPorts, command: c.RecordIterationCommand, context: SfxRequestContext) -> SfxResult:
    """The iteration of a human-led candidate, bound to the records of its delivered job.

    A bounded autonomous mission is refused: its iterations are recorded by the driver under the grant.
    """
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    records = bound(ports.records, "records")
    missions = MissionStore(records)
    scenario_id = command.scenario_id
    mission = missions.mission(scope, scenario_id, command.mission_id)
    if mission is None:
        raise SfxError("sfx.persistence.not_found", "no such mission in the caller scope")
    if mission.execution_mode == "BOUNDED_AUTONOMOUS" or mission.goal_digest is None:
        raise SfxPolicyError("sfx.policy.mission_mode", "only a human-led mission with a locked goal is recorded here")
    hypothesis = command.improvement_hypothesis
    if hypothesis is not None and holds_secret_value(hypothesis, field_name="improvement_hypothesis"):
        raise SfxPolicyError("sfx.policy.secret_value", "the improvement hypothesis holds a secret value")
    job = bound(ports.jobs, "engineering jobs").job(scope, scenario_id, command.job_id)
    if job.job_state != "SUCCEEDED" or job.output is None:
        raise SfxTransitionRejected("the job has no delivery to iterate on")
    request = stored_record(records, scope, scenario_id, job.handoff_request_ref, EngineeringHandoffRequest)
    blueprint = stored_record(records, scope, scenario_id, request.blueprint_ref, ScenarioBlueprint)
    if current_blueprint_ref(records, scope, scenario_id) != request.blueprint_ref:
        raise SfxTransitionRejected("the job built a superseded blueprint")
    blueprint_approval(ports, scope, request.approval_ref, blueprint)
    if blueprint.specification_ref.canonical_digest != mission.goal_digest:
        raise SfxTransitionRejected("the blueprint is not of the goal the mission locked")
    history = missions.candidate_history(scope, scenario_id, command.mission_id, command.candidate_id)
    bindings = {
        "phase": "BUILD_BOUND",
        "goal_digest": mission.goal_digest,
        "blueprint_digest": blueprint.canonical_digest,
        "engineering_job_id": command.job_id,
        "handoff_request_ref": version_id(request.artifact_id, request.version),
        "improvement_hypothesis": hypothesis,
    }
    if history:
        latest = dict(history[-1])
        if all(latest[name] == value for name, value in bindings.items()):
            return record_result("sfx.record_iteration", history[-1])
    record = CandidateIteration.sealed(
        mission_id=command.mission_id,
        candidate_id=command.candidate_id,
        candidate_revision=len(history) + 1,
        **{name: value for name, value in bindings.items() if value is not None},
    )
    missions.append_iteration(
        scope,
        record,
        scenario_id=scenario_id,
        work_item_id=request.work_item_id,
        principal_id=principal_of(context),
        at=ports.clock(),
    )
    return record_result("sfx.record_iteration", record)


def _run_report(ports: SfxPorts, command: c.RunReportCommand, context: SfxRequestContext) -> SfxResult:
    """The stored report of the recorded run; it is composed and persisted once."""
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    artifact_id = sfx_artifact_id(
        command.scenario_id, RUN_REPORT_KIND, canonical_digest(command.run_id).removeprefix("sha256:")
    )
    existing = records.current(scope, artifact_id, ScenarioRunReport)
    if existing is not None:
        if existing.blueprint_ref != command.blueprint_ref:
            raise SfxError("sfx.persistence.conflict", "the run is already reported against another blueprint")
        return record_result("sfx.run_report", existing)
    recorded = RecordedSandboxRuns(records).get(scope, command.scenario_id, command.run_id)
    if recorded is None:
        raise SfxError("sfx.persistence.not_found", "no recorded run with this id in the caller scope")
    reporter = ScenarioRunReporter(
        records=records,
        evidence=RecordedRunEvidence(records, bound(ports.run_evidence, "platform run evidence")),
    )
    report = reporter.report(
        scope,
        RunReportRequest(
            mission_id=command.mission_id,
            candidate_id=command.candidate_id,
            blueprint_ref=command.blueprint_ref,
            run=recorded.run,
            created_at=ports.clock().isoformat(),
            created_by=actor_of(context),
        ),
    )
    records.append_envelope(scope, report.run_report)
    return record_result("sfx.run_report", report.run_report)


MISSION_RUN_OPERATIONS = (
    command_operation("sfx.declare_metrics", "L1", c.DeclareMetricsCommand, _declare_metrics),
    command_operation("sfx.compare_candidates", "L2", c.CompareCandidatesCommand, _compare),
    command_operation("sfx.submit_delegated", "L2", c.SubmitDelegatedCommand, _submit_delegated),
    command_operation("sfx.run_report", "L1", c.RunReportCommand, _run_report),
    command_operation("sfx.record_iteration", "L2", c.RecordIterationCommand, _record_iteration),
)
