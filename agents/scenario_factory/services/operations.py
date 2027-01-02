# © Artur Czarnecki. All rights reserved.

"""The catalog operations beyond the artifact ones, one handler each over existing services.

Further areas add their ``Operation`` rows in their own modules of this package. Every handler takes the
tenant and the principal from the caller's context only.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

from intergrax.contracts.collaborative_work import WorkArtifactVersionRef
from pydantic import BaseModel, ValidationError

from ..audit_export.errors import AuditExportRefused
from ..audit_export.operations import AUDIT_EXPORT_OPERATIONS
from ..blueprint import BlueprintError, blueprint_contributors, compose_sandbox_profile
from ..candidates import CandidateError
from ..canonical import canonical_digest
from ..catalog.errors import CatalogError
from ..catalog.family_operations import FAMILY_OPERATIONS
from ..contracts import (
    BusinessScenarioSpecification,
    EngineeringHandoffRequest,
    EngineeringJobRecord,
    PrincipalRef,
    ScenarioBlueprint,
    ScenarioLifecycleRecord,
    ScenarioTestPlan,
    SfxSessionState,
)
from ..customer.errors import CustomerRefused
from ..customer.operations import CUSTOMER_OPERATIONS
from ..customer_model.errors import CustomerModelRefused
from ..customer_model.operations import CUSTOMER_MODEL_OPERATIONS
from ..deployment.errors import DeploymentRefused
from ..deployment.operations import DEPLOYMENT_OPERATIONS
from ..discovery.errors import DiscoveryError
from ..dossier.errors import DossierError
from ..engineering import EngineeringHandoffError
from ..engineering.agentic.adapter import SubmitEvidence
from ..engineering.tree_digest import tree_files
from ..evaluation import EvaluationError, EvaluationRequest
from ..execution import ApprovedPackageRun, DeliveredPackage, ExecutionRefused, RecordedSandboxRuns
from ..handover.errors import HandoverRefused
from ..handover.operations import HANDOVER_OPERATIONS
from ..intake import IntakeRefused
from ..intake.dataplane_operations import DATA_PLANE_OPERATIONS
from ..jobs import SfxJobConfigurationError
from ..links.errors import LinkRefused
from ..links.operations import LINK_OPERATIONS
from ..measurement.errors import MeasurementRefused
from ..mission.step_job import MISSION_STEP_PREFIX, MissionStepView
from ..model_configuration.errors import ModelConfigurationError
from ..monitoring.errors import MonitoringRefused
from ..persistence import (
    MissionStore,
    SfxArtifactStore,
    SfxPersistenceError,
    SfxScope,
    SfxTransitionRejected,
)
from ..regeneration.errors import RegenerationRefused
from ..regeneration.operations import REGENERATION_OPERATIONS
from ..register.errors import RegisterRefused
from ..register.operations import REGISTER_OPERATIONS
from ..reporting import ReportingError
from ..resolution.errors import ResolutionError
from ..resolution.strategy_decision import require_strategy_decision
from ..safety import GateRequest
from ..specification.validator import SpecificationInvalidError
from ..takeover.errors import TakeoverRefused
from ..takeover.operations import TAKEOVER_OPERATIONS
from ..testplan import ScenarioPlanError, plan_scenario_tests
from . import commands as c
from .access import require_member
from .approval_reads import APPROVAL_READ_OPERATIONS, DECIDABLE_STATES, rejection_summary
from .catalog import CORE_CATALOG, OperationCatalog
from .certification import CERTIFICATION_OPERATIONS
from .delivery import DELIVERY_OPERATIONS, BuildRecords
from .derived import complete_record
from .errors import SfxError, SfxPolicyError
from .history_reads import HISTORY_READ_OPERATIONS
from .interview_reads import INTERVIEW_READ_OPERATIONS
from .layer import CORE_HANDLERS, OperationHandler, SfxResult, SfxServiceLayer
from .lifecycle import ScenarioProgress
from .mission_run import MISSION_RUN_OPERATIONS, pending_evaluation_build
from .model_operations import MODEL_OPERATIONS
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .product import PRODUCT_OPERATIONS
from .reads import READ_OPERATIONS
from .registration import PACKAGE_OPERATIONS
from .results import SessionOpenedView
from .run_doors import RUN_OPERATIONS
from .steps import STEP_OPERATIONS
from .support import (
    Operation,
    actor_of,
    blueprint_approval,
    command_operation,
    human_approver,
    job_workspace,
    principal_of,
    record_result,
    scope_of,
    stored_record,
    view_result,
)

#: Refusals of the owning services; each carries a stable ``sfx.*`` ``code``.
_OWNER_REFUSALS = (
    BlueprintError,
    CandidateError,
    AuditExportRefused,
    CatalogError,
    CustomerModelRefused,
    CustomerRefused,
    DeploymentRefused,
    DiscoveryError,
    HandoverRefused,
    DossierError,
    EngineeringHandoffError,
    EvaluationError,
    ExecutionRefused,
    IntakeRefused,
    LinkRefused,
    MeasurementRefused,
    MonitoringRefused,
    ModelConfigurationError,
    RegenerationRefused,
    RegisterRefused,
    ReportingError,
    ResolutionError,
    ScenarioPlanError,
    SfxJobConfigurationError,
    SfxPersistenceError,
    TakeoverRefused,
)


@dataclass(frozen=True)
class _JobContext:
    records: SfxArtifactStore
    job: EngineeringJobRecord
    request: EngineeringHandoffRequest
    blueprint: ScenarioBlueprint
    root: Path


def _job_context(ports: SfxPorts, scope: SfxScope, command: c.JobCommand) -> _JobContext:
    records = bound(ports.records, "records")
    job = bound(ports.jobs, "engineering jobs").job(scope, command.scenario_id, command.job_id)
    request = stored_record(records, scope, command.scenario_id, job.handoff_request_ref, EngineeringHandoffRequest)
    blueprint = stored_record(records, scope, command.scenario_id, request.blueprint_ref, ScenarioBlueprint)
    return _JobContext(records, job, request, blueprint, job_workspace(ports, scope, command.job_id))


# Sessions.


def _open_session(ports: SfxPorts, command: c.OpenSessionCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    session = asyncio.run(
        bound(ports.sessions, "sessions").open(
            scope,
            session_id=command.session_id,
            scenario_id=command.scenario_id,
            work_item_id=command.work_item_id,
            user_id=principal_of(context),
        )
    )
    view = SessionOpenedView(session_id=command.session_id, scenario_id=command.scenario_id, user_id=session.user_id)
    return view_result("sfx.open_session", "sfx.session_opened.v1", view)


def _save_session(ports: SfxPorts, command: c.SaveSessionCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    state = command.state
    c.require_own_authorship(state.created_by, principal_of(context))
    if state.door != context.door:
        raise SfxPolicyError("sfx.policy.door_mismatch", "the state names another door")
    asyncio.run(bound(ports.sessions, "sessions").save_state(scope, state))
    return record_result("sfx.save_session", state)


def _resume_session(ports: SfxPorts, command: c.ScenarioCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    resumed = asyncio.run(bound(ports.sessions, "sessions").resume(scope, command.scenario_id))
    return record_result("sfx.resume_session", resumed.state)


# Blueprint approval and test plan.


@dataclass(frozen=True)
class _ReviewedBlueprint:
    """What a decision on the current blueprint version is made from."""

    arguments: dict[str, Any]
    progress: ScenarioProgress
    head: ScenarioLifecycleRecord | None


def _reviewed_blueprint(
    ports: SfxPorts,
    command: c.ApproveBlueprintCommand | c.RejectBlueprintCommand,
    context: SfxRequestContext,
) -> _ReviewedBlueprint:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    records = bound(ports.records, "records")
    stored = records.require_reference(scope, command.scenario_id, command.blueprint_ref)
    blueprint = stored_record(records, scope, command.scenario_id, command.blueprint_ref, ScenarioBlueprint)
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    head = progress.require(*DECIDABLE_STATES)
    current = records.current(scope, blueprint.artifact_id, ScenarioBlueprint)
    if current is None or current.artifact_ref() != command.blueprint_ref:
        raise SfxTransitionRejected("only the current blueprint version is decided")
    arguments: dict[str, Any] = {
        "approval_kind": "BLUEPRINT_APPROVAL",
        "artifact": blueprint,
        "reviewed_digest": command.reviewed_digest,
        "version_ref": WorkArtifactVersionRef(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=stored.work_item_id,
            work_artifact_id=stored.work_artifact_id,
            work_artifact_version_id=stored.work_artifact_version_id,
        ),
        "decision_proposal": command.decision_proposal,
        "approver": evidence,
        "principal": principal,
        "contributors": blueprint_contributors(records, scope, blueprint),
        "reason": command.reason,
    }
    return _ReviewedBlueprint(arguments, progress, head)


def _approve_blueprint(ports: SfxPorts, command: c.ApproveBlueprintCommand, context: SfxRequestContext) -> SfxResult:
    reviewed = _reviewed_blueprint(ports, command, context)
    progress, head = reviewed.progress, reviewed.head
    scope = scope_of(context, command.workspace_id)
    require_strategy_decision(bound(ports.records, "records"), ports.approvals, scope, command.scenario_id)
    approval = bound(ports.approvals, "approvals").approve(**reviewed.arguments)
    if head is not None:
        if head.to == "BLUEPRINTED":
            progress.advance(
                head,
                "APPROVED",
                subject=command.blueprint_ref,
                binding=approval.binding_id,
                intervention="DESIGNED_APPROVAL",
                reason="a human approved the blueprint",
            )
        elif head.to == "APPROVED":
            progress.revise(
                head,
                subject=command.blueprint_ref,
                binding=approval.binding_id,
                intervention="DESIGNED_APPROVAL",
                reason="a human approved a new blueprint version",
            )
    return record_result("sfx.approve_blueprint", approval)


def _reject_blueprint(ports: SfxPorts, command: c.RejectBlueprintCommand, context: SfxRequestContext) -> SfxResult:
    """A rejection moves no lifecycle state and makes no binding; a new version is needed."""
    reviewed = _reviewed_blueprint(ports, command, context)
    artifact: ScenarioBlueprint = reviewed.arguments["artifact"]
    rejection = bound(ports.approvals, "approvals").reject(**reviewed.arguments)
    view = rejection_summary(artifact, rejection, current=True)
    return view_result("sfx.reject_blueprint", "sfx.rejection_view.v1", view)


def _plan_tests(ports: SfxPorts, command: c.PlanTestsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    blueprint = command.planning.blueprint
    c.require_own_authorship(command.planning.created_by, principal_of(context))
    stored_record(records, scope, blueprint.scenario_id, blueprint.artifact_ref(), ScenarioBlueprint)
    blueprint_approval(ports, scope, command.approval_ref, blueprint)
    plan = plan_scenario_tests(scope, command.planning)
    if records.get(scope, plan.artifact_id, plan.version, type(plan)) != plan:
        records.append(scope, plan)
    return record_result("sfx.plan_tests", plan)


# Engineering jobs.


def _submit_engineering(ports: SfxPorts, command: c.SubmitEngineeringCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    # Only an attributable human starts engineering work: no system actor, no API key.
    human_approver(context, scope.tenant_id)
    request = command.request
    scope.require(tenant_id=request.tenant_id, workspace_id=request.workspace_id)
    c.require_own_authorship(request.created_by, principal_of(context))
    records = bound(ports.records, "records")
    jobs = bound(ports.jobs, "engineering jobs")
    worker = bound(ports.job_worker_principal_id, "engineering job worker")
    progress = ScenarioProgress(ports, scope, request.scenario_id, actor_of(context), context.door)
    progress.require_submittable(request.artifact_ref())
    if records.get(scope, request.artifact_id, request.version, EngineeringHandoffRequest) != request:
        records.append(scope, request)
    job = jobs.submit(
        scope,
        scenario_id=request.scenario_id,
        handoff_request_ref=request.artifact_ref(),
        submitted_by=actor_of(context),
        assignee_principal_id=worker,
    )
    progress.follow_job(job)
    return record_result("sfx.submit_engineering", job)


def _show_job(ports: SfxPorts, command: c.JobCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    job = bound(ports.jobs, "engineering jobs").job(scope, command.scenario_id, command.job_id)
    return record_result("sfx.show_job", job)


def _run_mission_step(ports: SfxPorts, command: c.JobCommand, scope: SfxScope) -> SfxResult:
    steps = bound(ports.mission_steps, "mission steps")
    worker = bound(ports.job_worker_principal_id, "engineering job worker")
    mission_id = command.job_id.removeprefix(MISSION_STEP_PREFIX)
    result = steps.step(
        scope,
        command.scenario_id,
        mission_id,
        worker=PrincipalRef(principal_id=worker, actor_kind="SYSTEM"),
    )
    view = MissionStepView.sealed(
        tenant_id=scope.tenant_id,
        scenario_id=command.scenario_id,
        mission_id=mission_id,
        action=result.action,
        state=result.state,
        candidate_id=result.candidate_id,
        stop_code=None if result.decision is None else result.decision.code.value,
    )
    return record_result("sfx.run_job", view)


def _run_job(ports: SfxPorts, command: c.JobCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    if command.job_id.startswith(MISSION_STEP_PREFIX):
        return _run_mission_step(ports, command, scope)
    jobs = bound(ports.jobs, "engineering jobs")
    worker = bound(ports.job_worker_principal_id, "engineering job worker")
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    # An acceptance that was interrupted is recorded before the job moves on.
    progress.follow_job(jobs.job(scope, command.scenario_id, command.job_id))
    root = job_workspace(ports, scope, command.job_id)
    root.mkdir(parents=True, exist_ok=True)
    job = jobs.run(
        scope,
        scenario_id=command.scenario_id,
        job_id=command.job_id,
        worker=PrincipalRef(principal_id=worker, actor_kind="SYSTEM"),
        workspace_root=root,
    )
    progress.follow_job(job)
    return record_result("sfx.run_job", job)


# Safety, sandbox and evaluation.


def _check_safety(ports: SfxPorts, command: c.JobCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    job = _job_context(ports, scope, command)
    output = bound(job.job.output, "a delivered engineering output")
    profile = compose_sandbox_profile(
        job.blueprint,
        bound(ports.sandbox_budgets, "sandbox budgets"),
        authority_level=ports.sandbox_authority_level,
    )
    report = bound(ports.safety, "safety gates").judge(
        GateRequest(
            workspace_root=job.root,
            tree_root=job.root,
            expected_tree_digest=output.generated_tree_digest,
            sandbox_profile=profile,
            declared_files=tuple(sorted(tree_files(job.root))),
        )
    )
    record = bound(ports.recorded_safety, "safety record").record(
        scope,
        report,
        package_tree_digest=output.generated_tree_digest,
        scenario_id=command.scenario_id,
        work_item_id=job.blueprint.work_item_id,
        created_by=actor_of(context),
        created_at=ports.clock().isoformat(),
    )
    return record_result("sfx.check_safety", record)


def _run_sandbox(ports: SfxPorts, command: c.RunSandboxCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    runner = bound(ports.sandbox, "sandbox runner")
    runtimes = bound(ports.sandbox_runtime, "sandbox runtime")
    job = _job_context(ports, scope, command)
    output = bound(job.job.output, "a delivered engineering output")
    profile = compose_sandbox_profile(
        job.blueprint,
        bound(ports.sandbox_budgets, "sandbox budgets"),
        authority_level=ports.sandbox_authority_level,
    )
    runtime = runtimes(
        scope.tenant_id,
        DeliveredPackage(
            package_id=output.package.package_id,
            package_root=job.root,
            mode=job.job.mode,
            generated_tree_digest=output.generated_tree_digest,
            budgets=profile.budgets,
        ),
    )
    plan = stored_record(job.records, scope, command.scenario_id, command.test_plan_ref, ScenarioTestPlan)
    order = ApprovedPackageRun(
        run_id=command.run_id,
        blueprint=job.blueprint,
        test_plan=plan,
        approval=blueprint_approval(ports, scope, job.request.approval_ref, job.blueprint),
        contributors=blueprint_contributors(job.records, scope, job.blueprint),
        sandbox_profile=profile,
        package=output,
        package_root=job.root,
        result_label="SCAFFOLD_NOT_A_POC" if job.job.mode == "DETERMINISTIC_SCAFFOLD" else None,
    )
    result = asyncio.run(runner.run(scope, order, runtime))
    return record_result("sfx.run_sandbox", result)


def _evaluate_run(ports: SfxPorts, command: c.EvaluateRunCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    evaluation = bound(ports.evaluation, "evaluation")
    job = bound(ports.jobs, "engineering jobs").job(scope, command.scenario_id, command.job_id)
    recorded = RecordedSandboxRuns(records).get(scope, command.scenario_id, command.run_id)
    if recorded is None:
        raise SfxError("sfx.persistence.not_found", "no sandbox run of this id in the caller scope")
    mission = MissionStore(records).mission(scope, command.scenario_id, command.mission_id)
    if mission is None or mission.acceptance_suite_digest != canonical_digest(command.acceptance_truth):
        raise SfxPolicyError(
            "sfx.policy.acceptance_suite_mismatch",
            "the acceptance truth is not the suite the mission locked",
            pointer="/acceptance_truth",
        )
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    head = progress.require("BUILT", "SANDBOX_TESTED", "SANDBOX_CERTIFIED", "ADMISSION_DOSSIER_READY")
    if head is not None and head.to == "BUILT":
        built = head.engineering_job_ref
        if built is None or built.artifact_id != job.artifact_id:
            raise SfxTransitionRejected("this job is not the current build of the scenario")
    record_on_candidate = pending_evaluation_build(ports, scope, command)
    persisted = evaluation.evaluate(
        scope,
        EvaluationRequest(
            mission_id=command.mission_id,
            candidate_id=command.candidate_id,
            acceptance_truth=command.acceptance_truth,
            engineering_output=bound(job.output, "a delivered engineering output"),
            evaluated_at=ports.clock().isoformat(),
            evaluated_by=actor_of(context),
        ),
        recorded.run,
    )
    if head is not None and head.to == "BUILT":
        progress.advance(
            head,
            "SANDBOX_TESTED",
            subject=persisted.report.artifact_ref(),
            job=job.artifact_ref(),
            reason="recorded sandbox run evaluated",
        )
    # Repeating the operation repairs a verdict stored without its candidate revision.
    if record_on_candidate is not None:
        record_on_candidate(context, persisted, recorded.measurements.latency_p50_ms)
    return record_result("sfx.evaluate_run", persisted.verdict)


def _show_verdict(ports: SfxPorts, command: c.ShowVerdictCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    verdict = bound(ports.evaluation, "evaluation").verdict(
        scope, command.scenario_id, command.mission_id, command.candidate_id, command.run_id
    )
    if verdict is None:
        raise SfxError("sfx.persistence.not_found", "no verdict for this run in the caller scope")
    return record_result("sfx.show_verdict", verdict)


# Agentic handoff. The adapter keeps it off unless the host enables it.


def _prepare_draft(ports: SfxPorts, command: c.DraftEngineeringCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    adapter = bound(ports.agentic, "agentic engineering")
    records = bound(ports.records, "records")
    draft = adapter.prepare_draft(
        tenant_id=scope.tenant_id,
        approval_ref=command.approval_ref,
        blueprint=stored_record(records, scope, command.scenario_id, command.blueprint_ref, ScenarioBlueprint),
        specification=stored_record(
            records, scope, command.scenario_id, command.specification_ref, BusinessScenarioSpecification
        ),
        test_plan=stored_record(records, scope, command.scenario_id, command.test_plan_ref, ScenarioTestPlan),
    )
    return view_result("sfx.prepare_engineering_draft", "sfx.sef_intent_draft.v1", draft)


def _submit_agentic(ports: SfxPorts, command: c.SubmitAgenticCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    adapter = bound(ports.agentic, "agentic engineering")
    records = bound(ports.records, "records")
    request = command.request
    scope.require(tenant_id=request.tenant_id, workspace_id=request.workspace_id)
    c.require_own_authorship(request.created_by, principal_of(context))
    scenario_id = request.scenario_id
    progress = ScenarioProgress(ports, scope, scenario_id, actor_of(context), context.door)
    progress.require_submittable(request.artifact_ref())
    stored = records.get(scope, request.artifact_id, request.version, EngineeringHandoffRequest)
    if stored is not None and stored != request:
        raise SfxError("sfx.persistence.conflict", "another handoff request is stored under this version")
    job_ref = adapter.submit(
        tenant_id=scope.tenant_id,
        request=request,
        blueprint=stored_record(records, scope, scenario_id, request.blueprint_ref, ScenarioBlueprint),
        specification=stored_record(
            records, scope, scenario_id, command.specification_ref, BusinessScenarioSpecification
        ),
        test_plan=stored_record(records, scope, scenario_id, command.test_plan_ref, ScenarioTestPlan),
        evidence=SubmitEvidence(context=context, approver=evidence, principal=principal),
    )
    BuildRecords(ports).submitted(
        scope, request, job_ref, actor_of(context), reason="agentic engineering submission accepted"
    )
    return view_result("sfx.submit_agentic_handoff", "sfx.sef_job_ref.v1", job_ref)


_COMMAND_OPERATIONS = (
    command_operation("sfx.open_session", "L1", c.OpenSessionCommand, _open_session),
    replace(
        command_operation("sfx.save_session", "L1", c.SaveSessionCommand, _save_session),
        derived=(("state",), SfxSessionState),
    ),
    command_operation("sfx.resume_session", "L0", c.ScenarioCommand, _resume_session, writes=False),
    command_operation("sfx.approve_blueprint", "L2", c.ApproveBlueprintCommand, _approve_blueprint),
    command_operation("sfx.reject_blueprint", "L2", c.RejectBlueprintCommand, _reject_blueprint),
    command_operation("sfx.plan_tests", "L1", c.PlanTestsCommand, _plan_tests),
    command_operation("sfx.submit_engineering", "L2", c.SubmitEngineeringCommand, _submit_engineering),
    command_operation("sfx.show_job", "L0", c.JobCommand, _show_job, writes=False),
    command_operation("sfx.run_job", "L2", c.JobCommand, _run_job),
    command_operation("sfx.check_safety", "L1", c.JobCommand, _check_safety),
    command_operation("sfx.run_sandbox", "L2", c.RunSandboxCommand, _run_sandbox),
    command_operation("sfx.evaluate_run", "L2", c.EvaluateRunCommand, _evaluate_run),
    command_operation("sfx.show_verdict", "L0", c.ShowVerdictCommand, _show_verdict, writes=False),
    command_operation("sfx.prepare_engineering_draft", "L1", c.DraftEngineeringCommand, _prepare_draft, writes=False),
    command_operation("sfx.submit_agentic_handoff", "L2", c.SubmitAgenticCommand, _submit_agentic),
)

_OPERATIONS: tuple[Operation, ...] = (
    *_COMMAND_OPERATIONS,
    *MISSION_RUN_OPERATIONS,
    *RUN_OPERATIONS,
    *PACKAGE_OPERATIONS,
    *PRODUCT_OPERATIONS,
    *CERTIFICATION_OPERATIONS,
    *DELIVERY_OPERATIONS,
    *READ_OPERATIONS,
    *HISTORY_READ_OPERATIONS,
    *INTERVIEW_READ_OPERATIONS,
    *STEP_OPERATIONS,
    *APPROVAL_READ_OPERATIONS,
    *MODEL_OPERATIONS,
    *DEPLOYMENT_OPERATIONS,
    *CUSTOMER_MODEL_OPERATIONS,
    *HANDOVER_OPERATIONS,
    *LINK_OPERATIONS,
    *REGISTER_OPERATIONS,
    *REGENERATION_OPERATIONS,
    *TAKEOVER_OPERATIONS,
    *FAMILY_OPERATIONS,
    *DATA_PLANE_OPERATIONS,
    *CUSTOMER_OPERATIONS,
    *AUDIT_EXPORT_OPERATIONS,
)

#: Input model of every operation added here, for door schemas.
COMMAND_TYPES: dict[str, type[BaseModel]] = {item.descriptor.operation_id: item.input_type for item in _OPERATIONS}
#: Where an operation's input holds a record whose derived members may be omitted.
DERIVED_INPUTS: dict[str, tuple[str, ...]] = {
    item.descriptor.operation_id: item.derived[0] for item in _OPERATIONS if item.derived is not None
}

SERVICE_CATALOG: OperationCatalog = CORE_CATALOG.extended(*(item.descriptor for item in _OPERATIONS))


def _guarded(
    handle: Callable[[SfxPorts, Any, SfxRequestContext], SfxResult],
    ports: SfxPorts,
    command: Any,
    context: SfxRequestContext,
) -> SfxResult:
    """Turn every refusal of an owner that carries a stable ``sfx.*`` code into ``SfxError``."""
    try:
        return handle(ports, command, context)
    except ValidationError as error:
        raise SfxError("sfx.validation.failed", "the input does not satisfy the operation") from error
    except SpecificationInvalidError as error:
        issue = error.issues[0]
        raise SfxError("sfx.specification.invalid", f"{issue.code}: {issue.message}", pointer=issue.pointer) from error
    except _OWNER_REFUSALS as error:
        code = str(error.code)
        message = str(error).removeprefix(f"{code}: ")
        refusal = SfxPolicyError if code.startswith(("sfx.policy.", "sfx.approval.")) else SfxError
        raise refusal(code, message) from error


def build_service_layer(ports: SfxPorts) -> SfxServiceLayer:
    """The one service layer of a host: the artifact operations plus those above."""
    handlers = dict(CORE_HANDLERS)
    for item in _OPERATIONS:
        handlers[item.descriptor.operation_id] = OperationHandler(
            load=item.load,
            run_as=partial(_guarded, item.handle, ports),
            complete=None if item.derived is None else partial(complete_record, *item.derived),
        )
    return SfxServiceLayer(SERVICE_CATALOG, handlers, guard=partial(require_member, ports))


__all__ = ["COMMAND_TYPES", "DERIVED_INPUTS", "SERVICE_CATALOG", "build_service_layer"]
