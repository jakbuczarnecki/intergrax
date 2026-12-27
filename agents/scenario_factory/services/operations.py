# © Artur Czarnecki. All rights reserved.

"""The catalog operations beyond the artifact ones, one handler each over existing services.

A later area adds its operations as further ``_Operation`` rows. Every handler takes the
tenant and the principal from the caller's context only.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import CollaborativePrincipal, PrincipalKind, WorkArtifactVersionRef
from intergrax.contracts.human_approver import HumanApproverAuthMode, HumanApproverEvidence
from pydantic import BaseModel, ValidationError

from ..blueprint import BlueprintError, compose_sandbox_profile
from ..canonical import canonical_digest
from ..contracts import (
    BusinessScenarioSpecification,
    EngineeringHandoffRequest,
    EngineeringJobRecord,
    PrincipalRef,
    ScenarioBlueprint,
    ScenarioTestPlan,
)
from ..contracts.base import ArtifactVersionRef, AuthorityLevel, SfxRecord
from ..discovery.errors import DiscoveryError, Scope
from ..engineering import EngineeringHandoffError, generated_tree_digest
from ..engineering.agentic.adapter import SubmitEvidence
from ..engineering.tree_digest import tree_files
from ..evaluation import EvaluationError, EvaluationRequest
from ..execution import ApprovedPackageRun, ExecutionRefused, SandboxRunResult
from ..jobs import SfxJobConfigurationError
from ..persistence import SfxArtifactStore, SfxPersistenceError, SfxScope, sfx_artifact_id
from ..safety import GateRequest
from ..testplan import ScenarioPlanError, plan_scenario_tests
from . import commands as c
from .approvals import RecordedBlueprintApprovals, blueprint_contributors
from .catalog import CORE_CATALOG, OperationCatalog, SfxOperation
from .errors import SfxError, SfxPolicyError
from .layer import CORE_HANDLERS, OperationHandler, SfxResult, SfxServiceLayer
from .policy import SfxRequestContext
from .ports import SfxPorts, bound

_SANDBOX_RUN_KIND = "sandbox-run"
#: Refusals of the owning services; each carries a stable ``sfx.*`` ``code``.
_OWNER_REFUSALS = (
    BlueprintError,
    DiscoveryError,
    EngineeringHandoffError,
    EvaluationError,
    ExecutionRefused,
    ScenarioPlanError,
    SfxJobConfigurationError,
    SfxPersistenceError,
)


def _principal(context: SfxRequestContext) -> str:
    if context.principal_id is None:
        raise SfxPolicyError("sfx.policy.principal_required", "no authenticated principal")
    return context.principal_id


def _actor(context: SfxRequestContext) -> PrincipalRef:
    return PrincipalRef(principal_id=_principal(context), actor_kind=context.actor_kind)


def _scope(context: SfxRequestContext, workspace_id: str) -> SfxScope:
    _principal(context)
    if context.tenant_id is None:
        raise SfxPolicyError("sfx.policy.principal_required", "no authenticated tenant")
    return SfxScope(context.tenant_id, workspace_id)


def _human_approver(context: SfxRequestContext, tenant_id: str) -> tuple[HumanApproverEvidence, CollaborativePrincipal]:
    """OD-SFX-17: only an identity-provider authenticated human; an API key never approves."""
    principal_id = _principal(context)
    if context.credential != "IDP_BEARER" or context.actor_kind != "HUMAN":
        raise SfxPolicyError("sfx.policy.approver_not_attributable", "this door and credential record no approval")
    evidence = HumanApproverEvidence(
        tenant_id=tenant_id,
        user_id=principal_id,
        principal_type=PrincipalType.USER,
        auth_subject=principal_id,
        auth_mode=HumanApproverAuthMode.IDENTITY_PROVIDER,
    )
    principal = CollaborativePrincipal(
        principal_id=principal_id, principal_kind=PrincipalKind.HUMAN, tenant_id=tenant_id
    )
    return evidence, principal


def _record(operation_id: str, record: SfxRecord) -> SfxResult:
    return SfxResult(operation_id, record.SCHEMA_ID, record.canonical_digest, record.model_dump(mode="json"), None)


def _view(operation_id: str, schema_id: str, value: BaseModel) -> SfxResult:
    return SfxResult(operation_id, schema_id, canonical_digest(value), value.model_dump(mode="json"), None)


def _stored[RecordT: SfxRecord](
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, ref: ArtifactVersionRef, record_type: type[RecordT]
) -> RecordT:
    """The exact referenced version of the caller's scenario, or a refusal."""
    if ref.schema_id != record_type.SCHEMA_ID:
        raise SfxError("sfx.validation.failed", f"the reference does not name a {record_type.SCHEMA_ID}")
    records.require_reference(scope, scenario_id, ref)
    record = records.get(scope, ref.artifact_id, ref.version, record_type)
    if record is None:
        raise SfxError("sfx.persistence.not_found", "referenced artifact version does not exist in the caller scope")
    return record


def _approval(ports: SfxPorts, scope: SfxScope, approval_ref: str, blueprint: ScenarioBlueprint) -> Any:
    source = RecordedBlueprintApprovals(bound(ports.records, "records"), bound(ports.approvals, "approvals"))
    approval = source.resolve_approval(
        tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, approval_ref=approval_ref
    )
    if approval is None or approval.approved_artifact_digest != blueprint.canonical_digest:
        raise SfxPolicyError("sfx.approval.missing", "no valid human approval covers this blueprint")
    return approval


def _workspace(ports: SfxPorts, scope: SfxScope, job_id: str) -> Path:
    key = canonical_digest([scope.tenant_id, scope.workspace_id, job_id]).partition(":")[2]
    return bound(ports.workspace_root, "workspace root") / key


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
    request = _stored(records, scope, command.scenario_id, job.handoff_request_ref, EngineeringHandoffRequest)
    blueprint = _stored(records, scope, command.scenario_id, request.blueprint_ref, ScenarioBlueprint)
    return _JobContext(records, job, request, blueprint, _workspace(ports, scope, command.job_id))


# Sessions.


def _open_session(ports: SfxPorts, command: c.OpenSessionCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    session = asyncio.run(
        bound(ports.sessions, "sessions").open(
            scope,
            session_id=command.session_id,
            scenario_id=command.scenario_id,
            work_item_id=command.work_item_id,
            user_id=_principal(context),
        )
    )
    value = {"session_id": command.session_id, "scenario_id": command.scenario_id, "user_id": session.user_id}
    return SfxResult("sfx.open_session", "sfx.session_opened.v1", canonical_digest(value), value, None)


def _save_session(ports: SfxPorts, command: c.SaveSessionCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    state = command.state
    c.require_own_authorship(state.created_by, _principal(context))
    if state.door != context.door:
        raise SfxPolicyError("sfx.policy.door_mismatch", "the state names another door")
    asyncio.run(bound(ports.sessions, "sessions").save_state(scope, state))
    return _record("sfx.save_session", state)


def _resume_session(ports: SfxPorts, command: c.ScenarioCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    resumed = asyncio.run(bound(ports.sessions, "sessions").resume(scope, command.scenario_id))
    return _record("sfx.resume_session", resumed.state)


# Blueprint approval and test plan.


def _approve_blueprint(ports: SfxPorts, command: c.ApproveBlueprintCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    evidence, principal = _human_approver(context, scope.tenant_id)
    records = bound(ports.records, "records")
    stored = records.require_reference(scope, command.scenario_id, command.blueprint_ref)
    blueprint = _stored(records, scope, command.scenario_id, command.blueprint_ref, ScenarioBlueprint)
    approval = bound(ports.approvals, "approvals").approve(
        approval_kind="BLUEPRINT_APPROVAL",
        artifact=blueprint,
        reviewed_digest=command.reviewed_digest,
        version_ref=WorkArtifactVersionRef(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=stored.work_item_id,
            work_artifact_id=stored.work_artifact_id,
            work_artifact_version_id=stored.work_artifact_version_id,
        ),
        decision_proposal=command.decision_proposal,
        approver=evidence,
        principal=principal,
        contributors=blueprint_contributors(records, scope, blueprint),
    )
    return _record("sfx.approve_blueprint", approval)


def _plan_tests(ports: SfxPorts, command: c.PlanTestsCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    records = bound(ports.records, "records")
    blueprint = command.planning.blueprint
    c.require_own_authorship(command.planning.created_by, _principal(context))
    _stored(records, scope, blueprint.scenario_id, blueprint.artifact_ref(), ScenarioBlueprint)
    _approval(ports, scope, command.approval_ref, blueprint)
    plan = plan_scenario_tests(Scope(scope.tenant_id, scope.workspace_id), command.planning)
    records.append(scope, plan)
    return _record("sfx.plan_tests", plan)


# Engineering jobs.


def _submit_engineering(ports: SfxPorts, command: c.SubmitEngineeringCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    request = command.request
    scope.require(tenant_id=request.tenant_id, workspace_id=request.workspace_id)
    c.require_own_authorship(request.created_by, _principal(context))
    records = bound(ports.records, "records")
    jobs = bound(ports.jobs, "engineering jobs")
    worker = bound(ports.job_worker_principal_id, "engineering job worker")
    if records.get(scope, request.artifact_id, request.version, EngineeringHandoffRequest) != request:
        records.append(scope, request)
    job = jobs.submit(
        scope,
        scenario_id=request.scenario_id,
        handoff_request_ref=request.artifact_ref(),
        submitted_by=_actor(context),
        assignee_principal_id=worker,
    )
    return _record("sfx.submit_engineering", job)


def _show_job(ports: SfxPorts, command: c.JobCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    job = bound(ports.jobs, "engineering jobs").job(scope, command.scenario_id, command.job_id)
    return _record("sfx.show_job", job)


def _run_job(ports: SfxPorts, command: c.JobCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    jobs = bound(ports.jobs, "engineering jobs")
    worker = bound(ports.job_worker_principal_id, "engineering job worker")
    jobs.job(scope, command.scenario_id, command.job_id)
    root = _workspace(ports, scope, command.job_id)
    root.mkdir(parents=True, exist_ok=True)
    job = jobs.run(
        scope,
        scenario_id=command.scenario_id,
        job_id=command.job_id,
        worker=PrincipalRef(principal_id=worker, actor_kind="SYSTEM"),
        workspace_root=root,
    )
    return _record("sfx.run_job", job)


# Safety, sandbox and evaluation.


def _check_safety(ports: SfxPorts, command: c.CheckSafetyCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    job = _job_context(ports, scope, command)
    output = bound(job.job.output, "a delivered engineering output")
    profile = compose_sandbox_profile(job.blueprint, command.budgets, authority_level=command.authority_level)
    report = bound(ports.safety, "safety gates").judge(
        GateRequest(
            workspace_root=job.root,
            tree_root=job.root,
            expected_tree_digest=generated_tree_digest(job.root),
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
        created_by=_actor(context),
        created_at=ports.clock().isoformat(),
    )
    return _record("sfx.check_safety", record)


def _run_sandbox(ports: SfxPorts, command: c.RunSandboxCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    runner = bound(ports.sandbox, "sandbox runner")
    runtime = bound(ports.sandbox_runtime, "sandbox runtime")(scope.tenant_id)
    job = _job_context(ports, scope, command)
    output = bound(job.job.output, "a delivered engineering output")
    artifact_id = sfx_artifact_id(
        command.scenario_id, _SANDBOX_RUN_KIND, canonical_digest(command.run_id).partition(":")[2]
    )
    if job.records.current_version_number(scope, artifact_id):
        raise SfxError("sfx.persistence.conflict", "this run id already has a result")
    plan = _stored(job.records, scope, command.scenario_id, command.test_plan_ref, ScenarioTestPlan)
    order = ApprovedPackageRun(
        run_id=command.run_id,
        blueprint=job.blueprint,
        test_plan=plan,
        approval=_approval(ports, scope, job.request.approval_ref, job.blueprint),
        contributors=blueprint_contributors(job.records, scope, job.blueprint),
        sandbox_profile=compose_sandbox_profile(job.blueprint, command.budgets, authority_level="L2"),
        package=output,
        package_root=job.root,
        result_label="SCAFFOLD_NOT_A_POC" if job.job.mode == "DETERMINISTIC_SCAFFOLD" else None,
    )
    result = asyncio.run(runner.run(Scope(scope.tenant_id, scope.workspace_id), order, runtime))
    job.records.publish(
        scope,
        result,
        work_item_id=job.blueprint.work_item_id,
        artifact_id=artifact_id,
        version=1,
        at=ports.clock(),
        principal_id=_principal(context),
    )
    return _record("sfx.run_sandbox", result)


def _evaluate_run(ports: SfxPorts, command: c.EvaluateRunCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    records = bound(ports.records, "records")
    evaluation = bound(ports.evaluation, "evaluation")
    job = bound(ports.jobs, "engineering jobs").job(scope, command.scenario_id, command.job_id)
    artifact_id = sfx_artifact_id(
        command.scenario_id, _SANDBOX_RUN_KIND, canonical_digest(command.run_id).partition(":")[2]
    )
    run = records.current(scope, artifact_id, SandboxRunResult)
    if run is None:
        raise SfxError("sfx.persistence.not_found", "no sandbox run of this id in the caller scope")
    persisted = evaluation.evaluate(
        scope,
        EvaluationRequest(
            mission_id=command.mission_id,
            candidate_id=command.candidate_id,
            acceptance_truth=command.acceptance_truth,
            engineering_output=bound(job.output, "a delivered engineering output"),
            evaluated_at=ports.clock().isoformat(),
            evaluated_by=_actor(context),
        ),
        run,
    )
    return _record("sfx.evaluate_run", persisted.verdict)


def _show_verdict(ports: SfxPorts, command: c.ShowVerdictCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    verdict = bound(ports.evaluation, "evaluation").verdict(
        scope, command.scenario_id, command.mission_id, command.candidate_id, command.run_id
    )
    if verdict is None:
        raise SfxError("sfx.persistence.not_found", "no verdict for this run in the caller scope")
    return _record("sfx.show_verdict", verdict)


# Agentic handoff. The adapter keeps it off unless the host enables it.


def _prepare_draft(ports: SfxPorts, command: c.DraftEngineeringCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    adapter = bound(ports.agentic, "agentic engineering")
    records = bound(ports.records, "records")
    draft = adapter.prepare_draft(
        tenant_id=scope.tenant_id,
        approval_ref=command.approval_ref,
        blueprint=_stored(records, scope, command.scenario_id, command.blueprint_ref, ScenarioBlueprint),
        specification=_stored(
            records, scope, command.scenario_id, command.specification_ref, BusinessScenarioSpecification
        ),
        test_plan=_stored(records, scope, command.scenario_id, command.test_plan_ref, ScenarioTestPlan),
    )
    return _view("sfx.prepare_engineering_draft", "sfx.sef_intent_draft.v1", draft)


def _submit_agentic(ports: SfxPorts, command: c.SubmitAgenticCommand, context: SfxRequestContext) -> SfxResult:
    scope = _scope(context, command.workspace_id)
    evidence, principal = _human_approver(context, scope.tenant_id)
    adapter = bound(ports.agentic, "agentic engineering")
    records = bound(ports.records, "records")
    request = command.request
    scope.require(tenant_id=request.tenant_id, workspace_id=request.workspace_id)
    c.require_own_authorship(request.created_by, _principal(context))
    scenario_id = request.scenario_id
    job_ref = adapter.submit(
        tenant_id=scope.tenant_id,
        request=request,
        blueprint=_stored(records, scope, scenario_id, request.blueprint_ref, ScenarioBlueprint),
        specification=_stored(records, scope, scenario_id, command.specification_ref, BusinessScenarioSpecification),
        test_plan=_stored(records, scope, scenario_id, command.test_plan_ref, ScenarioTestPlan),
        evidence=SubmitEvidence(context=context, approver=evidence, principal=principal),
    )
    return _view("sfx.submit_agentic_handoff", "sfx.sef_job_ref.v1", job_ref)


@dataclass(frozen=True)
class _Operation:
    operation_id: str
    level: AuthorityLevel
    command: type[c.Command]
    handle: Callable[[SfxPorts, Any, SfxRequestContext], SfxResult]
    writes: bool = True


_OPERATIONS = (
    _Operation("sfx.open_session", "L1", c.OpenSessionCommand, _open_session),
    _Operation("sfx.save_session", "L1", c.SaveSessionCommand, _save_session),
    _Operation("sfx.resume_session", "L0", c.ScenarioCommand, _resume_session, writes=False),
    _Operation("sfx.approve_blueprint", "L2", c.ApproveBlueprintCommand, _approve_blueprint),
    _Operation("sfx.plan_tests", "L1", c.PlanTestsCommand, _plan_tests),
    _Operation("sfx.submit_engineering", "L2", c.SubmitEngineeringCommand, _submit_engineering),
    _Operation("sfx.show_job", "L0", c.JobCommand, _show_job, writes=False),
    _Operation("sfx.run_job", "L2", c.JobCommand, _run_job),
    _Operation("sfx.check_safety", "L1", c.CheckSafetyCommand, _check_safety),
    _Operation("sfx.run_sandbox", "L2", c.RunSandboxCommand, _run_sandbox),
    _Operation("sfx.evaluate_run", "L2", c.EvaluateRunCommand, _evaluate_run),
    _Operation("sfx.show_verdict", "L0", c.ShowVerdictCommand, _show_verdict, writes=False),
    _Operation("sfx.prepare_engineering_draft", "L1", c.DraftEngineeringCommand, _prepare_draft, writes=False),
    _Operation("sfx.submit_agentic_handoff", "L2", c.SubmitAgenticCommand, _submit_agentic),
)

#: Input model of every operation added here, for door schemas.
COMMAND_TYPES: dict[str, type[c.Command]] = {item.operation_id: item.command for item in _OPERATIONS}


def _service_catalog() -> OperationCatalog:
    return CORE_CATALOG.extended(
        *(
            SfxOperation(
                operation_id=item.operation_id,
                level=item.level,
                modes=("ASSISTED", "MANUAL"),
                offline=False,
                writes_shared_state=item.writes,
            )
            for item in _OPERATIONS
        )
    )


SERVICE_CATALOG = _service_catalog()


def _guarded(
    handle: Callable[[SfxPorts, Any, SfxRequestContext], SfxResult],
    ports: SfxPorts,
    command: c.Command,
    context: SfxRequestContext,
) -> SfxResult:
    """Turn every refusal of an owner that carries a stable ``sfx.*`` code into ``SfxError``."""
    try:
        return handle(ports, command, context)
    except ValidationError as error:
        raise SfxError("sfx.validation.failed", "the input does not satisfy the operation") from error
    except _OWNER_REFUSALS as error:
        code = error.code
        message = str(error).removeprefix(f"{code}: ")
        refusal = SfxPolicyError if code.startswith(("sfx.policy.", "sfx.approval.")) else SfxError
        raise refusal(code, message) from error


def build_service_layer(ports: SfxPorts) -> SfxServiceLayer:
    """The one service layer of a host: the artifact operations plus those above."""
    handlers = dict(CORE_HANDLERS)
    for item in _OPERATIONS:
        handlers[item.operation_id] = OperationHandler(
            load=partial(c.load_command, item.command),
            run_as=partial(_guarded, item.handle, ports),
        )
    return SfxServiceLayer(SERVICE_CATALOG, handlers)


__all__ = ["COMMAND_TYPES", "SERVICE_CATALOG", "build_service_layer"]
