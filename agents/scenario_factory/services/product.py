# © Artur Czarnecki. All rights reserved.

"""The start of the product path, over the services that own each artifact.

A scenario is opened from a problem statement, discovery runs turn by turn, and the
specification, the blueprint and the mission are stored. No record is written by a second path.
"""

from __future__ import annotations

import base64
import binascii
from functools import partial
from typing import Any

from ..blueprint import compose_blueprint, compose_integration_plan
from ..canonical import canonical_digest
from ..catalog.reuse import PROBLEM_KIND
from ..contracts import (
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    DiscoveryRecord,
    IntegrationSetupPlan,
    ScenarioBlueprint,
    ScenarioLifecycleRecord,
    SfxArtifactRecord,
    SfxContractModel,
)
from ..discovery.assumptions import assist_turn
from ..discovery.interview import confirm_assumption, edit_record, next_question, start_discovery, submit_answer
from ..discovery.ports import DiscoveryRecords
from ..dossier.export import DossierExportService
from ..intake import IntakeScope, SourceIntakeService, SourceUpload
from ..links.gate import require_link_declaration
from ..persistence import (
    LifecycleStore,
    MissionRecord,
    MissionStore,
    SfxScope,
    SfxTransitionRejected,
    sfx_artifact_id,
)
from ..persistence.scope import CATALOG_WORK_ITEM, CUSTOMER_MODEL_WORK_ITEM, MODEL_CONFIGURATION_WORK_ITEM
from ..resolution.resolver import resolve_capabilities
from ..resolution.strategy_decision import require_strategy_decision
from ..specification.author import compose_specification
from ..specification.validation_record import (
    SpecificationFinding,
    SpecificationValidationRecord,
    validation_artifact_id,
)
from ..specification.validator import SpecificationInvalidError
from . import commands as c
from .discovery_models import turn_model
from .errors import SfxError
from .layer import SfxResult
from .lifecycle import ScenarioProgress
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .support import (
    actor_of,
    command_operation,
    current_blueprint_ref,
    human_approver,
    principal_of,
    record_result,
    scope_of,
    stored_record,
    view_result,
)

LIFECYCLE_KIND = "lifecycle"
DISCOVERY_KIND = "discovery"
SPECIFICATION_KIND = "specification"
INTEGRATION_PLAN_KIND = "integration-plan"
RESOLUTION_KIND = "capability-resolution"
BLUEPRINT_KIND = "blueprint"
INTAKE_KIND = "source-intake"


class DiscoveryTurnView(SfxContractModel):
    """The stored discovery record and the question that is now open."""

    discovery: DiscoveryRecord
    next_question_id: str | None
    next_question_text: str | None


_WRITE_MEMBERS = {"version", "created_at", "canonical_digest"}


def _same_content(stored: SfxArtifactRecord | None, record: SfxArtifactRecord) -> bool:
    """True when the same author stores what is stored already: a repeated request, not a new version."""
    return stored is not None and (
        stored.model_dump(exclude=_WRITE_MEMBERS) == record.model_dump(exclude=_WRITE_MEMBERS)
    )


def current_problem(ports: SfxPorts, scope: SfxScope, scenario_id: str) -> BusinessProblemStatement:
    problem = bound(ports.records, "records").current(
        scope, sfx_artifact_id(scenario_id, PROBLEM_KIND), BusinessProblemStatement
    )
    if problem is None:
        raise SfxError("sfx.persistence.not_found", "no problem statement for this scenario in the caller scope")
    return problem


def _current_specification(ports: SfxPorts, scope: SfxScope, scenario_id: str) -> BusinessScenarioSpecification:
    specification = bound(ports.records, "records").current(
        scope, sfx_artifact_id(scenario_id, SPECIFICATION_KIND), BusinessScenarioSpecification
    )
    if specification is None:
        raise SfxError("sfx.persistence.not_found", "no specification for this scenario in the caller scope")
    return specification


def _discovered(
    ports: SfxPorts, progress: ScenarioProgress, head: ScenarioLifecycleRecord, scope: SfxScope, scenario_id: str
) -> ScenarioLifecycleRecord:
    discovery = bound(ports.records, "records").current(
        scope, sfx_artifact_id(scenario_id, DISCOVERY_KIND), DiscoveryRecord
    )
    if discovery is None:
        raise SfxError("sfx.persistence.not_found", "discovery has not started")
    return progress.advance(
        head,
        "DISCOVERED",
        subject=discovery.artifact_ref(),
        intervention="DESIGNED_ANSWER",
        reason="every discovery question is answered or asked",
    )


def _open_scenario(ports: SfxPorts, command: c.OpenScenarioCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    lifecycle_id = sfx_artifact_id(command.scenario_id, LIFECYCLE_KIND)
    at = ports.clock()
    actor = actor_of(context)
    problem_id = sfx_artifact_id(command.scenario_id, PROBLEM_KIND)
    stored = records.current(scope, problem_id, BusinessProblemStatement)
    opened = records.current_version_number(scope, lifecycle_id) != 0
    if opened and stored is None:
        raise SfxError("sfx.persistence.conflict", "the scenario already exists")
    envelope = {
        "tenant_id": scope.tenant_id,
        "workspace_id": scope.workspace_id,
        "work_item_id": command.work_item_id,
        "scenario_id": command.scenario_id,
        "version": 1,
        "created_at": at.isoformat() if stored is None else stored.created_at,
        "created_by": actor if stored is None else stored.created_by,
    }
    problem = BusinessProblemStatement.sealed(
        **envelope,
        artifact_id=problem_id,
        problem_text_untrusted=command.problem_text_untrusted,
        language=command.language,
        domain=command.domain,
        business_objective=command.business_objective,
        stakeholders=command.stakeholders,
        constraints=command.constraints,
        success_criteria=command.success_criteria,
        data_classification=command.data_classification,
        source_door=context.door if stored is None else stored.source_door,
    )
    if command.work_item_id in (CATALOG_WORK_ITEM, MODEL_CONFIGURATION_WORK_ITEM, CUSTOMER_MODEL_WORK_ITEM):
        raise SfxError("sfx.persistence.scope_violation", "this work item id is reserved", pointer="/work_item_id")
    if stored is None:
        principal_id = principal_of(context)
        # An interrupted opening with this request leaves an empty work item; any other one is refused.
        mark = f"sfx.open_scenario:{canonical_digest(command.model_dump(mode='json'))}"
        if not records.is_unused_work_item(scope, command.work_item_id, principal_id=principal_id, title=mark):
            records.open_scenario(
                scope, work_item_id=command.work_item_id, principal_id=principal_id, at=at, title=mark
            )
        records.append(scope, problem)
    elif problem.canonical_digest != stored.canonical_digest or stored.created_by != actor:
        # Only the author repeats or finishes an opening, and only with the same statement.
        raise SfxError("sfx.persistence.conflict", "the scenario already exists with another problem statement")
    if opened:
        return record_result("sfx.open_scenario", problem)
    LifecycleStore(records, approvals=ports.decision_approvals).append(
        scope,
        ScenarioLifecycleRecord.sealed(
            **(envelope | {"created_at": at.isoformat(), "created_by": actor}),
            artifact_id=lifecycle_id,
            event_kind="TRANSITION",
            sequence=1,
            previous_record_digest=None,
            from_state=None,
            to="DRAFT",
            actor=actor,
            intervention_class="DESIGNED_ANSWER",
            subject_artifact_ref=problem.artifact_ref(),
            evidence_refs=(problem.canonical_digest,),
            decision_binding_ref=None,
            engineering_job_ref=None,
            legacy_lifecycle_projection="DESIGN",
            reason="opened from a problem statement",
            door=context.door,
        ),
    )
    return record_result("sfx.open_scenario", problem)


def _intake_sources(ports: SfxPorts, command: c.IntakeSourcesCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    problem = current_problem(ports, scope, command.scenario_id)
    try:
        uploads = [
            SourceUpload(
                source_id=item.source_id,
                source_kind=item.source_kind,
                origin=item.origin,
                data_classification=item.data_classification,
                allowed_use_scope=item.allowed_use_scope,
                content=base64.b64decode(item.content_base64, validate=True),
                retention_policy_ref=item.retention_policy_ref,
            )
            for item in command.sources
        ]
    except (binascii.Error, ValueError):
        raise SfxError("sfx.validation.failed", "a source content is not base64") from None
    # Without a composed scanner every source stays quarantined.
    service = SourceIntakeService(
        content_store=bound(ports.content_store, "artifact content store"), scanner=ports.malware_scanner
    )
    authorized = IntakeScope(scope.tenant_id, scope.workspace_id, command.mission_id)
    manifest = service.intake(authorized=authorized, requested=authorized, uploads=uploads).manifest
    artifact_id = sfx_artifact_id(command.scenario_id, INTAKE_KIND, command.mission_id)
    stored = records.current(scope, artifact_id, type(manifest))
    if stored is not None and stored.canonical_digest == manifest.canonical_digest:
        return record_result("sfx.intake_sources", stored)
    records.publish(
        scope,
        manifest,
        work_item_id=problem.work_item_id,
        artifact_id=artifact_id,
        version=records.current_version_number(scope, artifact_id) + 1,
        at=ports.clock(),
        principal_id=principal_of(context),
    )
    return record_result("sfx.intake_sources", manifest)


def _discovery_turn(ports: SfxPorts, command: c.DiscoveryTurnCommand, context: SfxRequestContext) -> SfxResult:
    """The deterministic interview; a composed model adds assumptions a person has to confirm."""
    scope = scope_of(context, command.workspace_id)
    interview_scope = scope
    stored = bound(ports.discovery_records, "discovery records")
    problem = current_problem(ports, scope, command.scenario_id)
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    progress.head()
    artifact_id = sfx_artifact_id(command.scenario_id, DISCOVERY_KIND)
    record = stored.load_discovery(tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, artifact_id=artifact_id)
    if command.action == "START":
        if record is not None:
            if (record.version, record.created_by) != (1, actor_of(context)):
                raise SfxError("sfx.persistence.conflict", "discovery has already started")
            return _discovery_view(ports, progress, scope, problem, record, "sfx.discovery_turn")
        record = start_discovery(
            interview_scope,
            problem,
            artifact_id=artifact_id,
            created_by=actor_of(context),
            created_at=ports.clock().isoformat(),
        )
    else:
        if record is None:
            raise SfxError("sfx.persistence.not_found", "discovery has not started")
        if command.question_id is None:
            raise SfxError("sfx.validation.failed", "an answer names its question", pointer="/question_id")
        turn = partial(
            submit_answer,
            interview_scope,
            problem,
            record,
            question_id=command.question_id,
            question_text=command.question_text,
            answer=command.answer,
            answered_by=actor_of(context),
            created_at=ports.clock().isoformat(),
        )
        asked = next_question(interview_scope, problem, record)
        # Refuses what may not be answered before any model sees it.
        record = turn()
        answer = command.answer
        if asked is not None and answer is not None and answer.strip():
            # Refuses a data class the assigned provider may not receive, before any text is sent.
            chosen = turn_model(ports, scope, problem.data_classification)
            if chosen is not None:
                outcome = assist_turn(
                    chosen.adapter,
                    problem,
                    asked,
                    answer,
                    run_id=f"{artifact_id}@{record.version}",
                    max_tokens=chosen.max_output_tokens,
                    classify=chosen.classify,
                )
                use = outcome.use.model_copy(update={"configuration_version": chosen.configuration_version})
                record = turn(assumptions=outcome.assumptions, model_use=use)
    return keep_discovery(ports, stored, progress, scope, problem, record, "sfx.discovery_turn")


def keep_discovery(
    ports: SfxPorts,
    stored: DiscoveryRecords,
    progress: ScenarioProgress,
    scope: SfxScope,
    problem: BusinessProblemStatement,
    record: DiscoveryRecord,
    operation_id: str,
) -> SfxResult:
    """Append one discovery version and move a completed interview on."""
    stored.append_discovery(record)
    return _discovery_view(ports, progress, scope, problem, record, operation_id)


def _discovery_view(
    ports: SfxPorts,
    progress: ScenarioProgress,
    scope: SfxScope,
    problem: BusinessProblemStatement,
    record: DiscoveryRecord,
    operation_id: str,
) -> SfxResult:
    question = next_question(scope, problem, record)
    head = progress.head()
    if question is None and head is not None and head.to == "DRAFT":
        _discovered(ports, progress, head, scope, record.scenario_id)
    view = DiscoveryTurnView(
        discovery=record,
        next_question_id=None if question is None else question.question_id,
        next_question_text=None if question is None else question.text,
    )
    return view_result(operation_id, "sfx.discovery_turn_view.v1", view)


def open_discovery(
    ports: SfxPorts, command: c.ScenarioCommand, context: SfxRequestContext
) -> tuple[SfxScope, DiscoveryRecords, ScenarioProgress, BusinessProblemStatement, DiscoveryRecord]:
    scope = scope_of(context, command.workspace_id)
    stored = bound(ports.discovery_records, "discovery records")
    problem = current_problem(ports, scope, command.scenario_id)
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    progress.head()
    record = stored.load_discovery(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        artifact_id=sfx_artifact_id(command.scenario_id, DISCOVERY_KIND),
    )
    if record is None:
        raise SfxError("sfx.persistence.not_found", "discovery has not started")
    return scope, stored, progress, problem, record


def _confirm_assumption(ports: SfxPorts, command: c.ConfirmAssumptionCommand, context: SfxRequestContext) -> SfxResult:
    scope, stored, progress, problem, record = open_discovery(ports, command, context)
    record = confirm_assumption(
        scope,
        problem,
        record,
        fact_id=command.fact_id,
        confirmed_by=actor_of(context),
        created_at=ports.clock().isoformat(),
    )
    return keep_discovery(ports, stored, progress, scope, problem, record, "sfx.confirm_assumption")


def _edit_discovery(ports: SfxPorts, command: c.EditDiscoveryCommand, context: SfxRequestContext) -> SfxResult:
    scope, stored, progress, problem, record = open_discovery(ports, command, context)
    record = edit_record(
        scope,
        problem,
        record,
        edited_by=actor_of(context),
        created_at=ports.clock().isoformat(),
        set_facts=command.set_facts,
        remove_facts=command.remove_facts,
        open_questions=command.open_questions,
    )
    return keep_discovery(ports, stored, progress, scope, problem, record, "sfx.edit_discovery")


def _record_validation(
    ports: SfxPorts,
    context: SfxRequestContext,
    scope: SfxScope,
    problem: BusinessProblemStatement,
    specification_version: int,
    error: SpecificationInvalidError | None,
    digest: str | None,
) -> None:
    """Append the verdict of one validation attempt; the draft itself is not stored here."""
    records = bound(ports.records, "records")
    artifact_id = validation_artifact_id(problem.scenario_id)
    issues = () if error is None else error.issues
    records.append_envelope(
        scope,
        SpecificationValidationRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=problem.work_item_id,
            scenario_id=problem.scenario_id,
            artifact_id=artifact_id,
            version=records.current_version_number(scope, artifact_id) + 1,
            created_at=ports.clock().isoformat(),
            created_by=actor_of(context),
            specification_version=specification_version,
            result="VALID" if error is None else "INVALID",
            findings=tuple(SpecificationFinding(pointer=item.pointer, code=item.code) for item in issues),
            specification_digest=digest,
        ),
    )


def specification_draft_of(
    ports: SfxPorts, command: c.PreviewSpecificationCommand, context: SfxRequestContext
) -> tuple[SfxScope, BusinessProblemStatement, DiscoveryRecord, dict[str, Any]]:
    """What storing this input would compose from: the same records and the same arguments."""
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    problem = current_problem(ports, scope, command.scenario_id)
    discovery = records.current(scope, sfx_artifact_id(command.scenario_id, DISCOVERY_KIND), DiscoveryRecord)
    if discovery is None:
        raise SfxError("sfx.persistence.not_found", "discovery has not started")
    artifact_id = sfx_artifact_id(command.scenario_id, SPECIFICATION_KIND)
    arguments: dict[str, Any] = {
        "artifact_id": artifact_id,
        "version": records.current_version_number(scope, artifact_id) + 1,
        "scenario_slug": command.scenario_slug,
        "created_by": actor_of(context),
        "created_at": ports.clock().isoformat(),
        "edits": command.edits,
    }
    return scope, problem, discovery, arguments


def _require_replaced(name: str, stored: SfxArtifactRecord | None, expected: int | None) -> None:
    """A caller that names the version it worked from replaces that version and no newer one."""
    current = 0 if stored is None else stored.version
    if expected is not None and expected != current:
        raise SfxError(
            "sfx.persistence.conflict",
            f"the {name} changed meanwhile: this change was made from version {expected}, the current one is {current}",
            pointer="/expected_version",
        )


def _store_specification(
    ports: SfxPorts, command: c.StoreSpecificationCommand, context: SfxRequestContext
) -> SfxResult:
    scope, problem, discovery, arguments = specification_draft_of(ports, command, context)
    if command.discovery_version not in (None, discovery.version):
        raise SfxError(
            "sfx.persistence.conflict",
            f"the interview changed meanwhile: it is now at version {discovery.version}",
            pointer="/discovery_version",
        )
    records = bound(ports.records, "records")
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    head = progress.head()
    if head is not None and head.to == "DRAFT" and next_question(scope, problem, discovery) is not None:
        raise SfxTransitionRejected("discovery is not complete")
    version: int = arguments["version"]
    stored = records.current(scope, arguments["artifact_id"], BusinessScenarioSpecification)
    try:
        specification = compose_specification(scope, problem, discovery, **arguments)
    except SpecificationInvalidError as error:
        _require_replaced("specification", stored, command.expected_version)
        _record_validation(ports, context, scope, problem, version, error, None)
        raise
    if stored is not None and _same_content(stored, specification):
        specification = stored
    else:
        _require_replaced("specification", stored, command.expected_version)
        records.append(scope, specification)
    verdict = records.current(scope, validation_artifact_id(command.scenario_id), SpecificationValidationRecord)
    if verdict is None or verdict.specification_digest != specification.canonical_digest:
        _record_validation(ports, context, scope, problem, specification.version, None, specification.canonical_digest)
    if head is not None and not progress.names(specification.artifact_ref()):
        if head.to == "DRAFT":
            head = _discovered(ports, progress, head, scope, command.scenario_id)
        if head.to == "DISCOVERED":
            progress.advance(
                head,
                "SPECIFIED",
                subject=specification.artifact_ref(),
                intervention="DESIGNED_ANSWER",
                reason="specification stored",
            )
        else:
            progress.revise(head, subject=specification.artifact_ref(), reason="new specification version")
    return record_result("sfx.store_specification", specification)


def _store_blueprint(ports: SfxPorts, command: c.StoreBlueprintCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    require_strategy_decision(records, ports.approvals, scope, command.scenario_id)
    specification = _current_specification(ports, scope, command.scenario_id)
    if command.specification_version not in (None, specification.version):
        raise SfxError(
            "sfx.persistence.conflict",
            f"the specification changed meanwhile: it is now at version {specification.version}",
            pointer="/specification_version",
        )
    # A customer with other scenarios states its links, or that there are none, before a blueprint exists.
    link_ref = require_link_declaration(records, scope, specification)
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    head = progress.require(
        "SPECIFIED",
        "BLUEPRINTED",
        "APPROVED",
        "BUILDING",
        "BUILT",
        "SANDBOX_TESTED",
        "SANDBOX_CERTIFIED",
        "ADMISSION_DOSSIER_READY",
    )
    report_id = sfx_artifact_id(command.scenario_id, RESOLUTION_KIND)
    at = ports.clock()
    report = resolve_capabilities(
        specification,
        command.claims,
        bound(ports.capability_catalog, "capability catalog"),
        artifact_id=report_id,
        version=records.current_version_number(scope, report_id) + 1,
        created_at=at,
        created_by=actor_of(context),
    ).report
    resolved = records.current(scope, report_id, type(report))
    if resolved is not None and _same_content(resolved, report):
        report = resolved
    blueprint_id = sfx_artifact_id(command.scenario_id, BLUEPRINT_KIND)
    stored = records.current(scope, blueprint_id, ScenarioBlueprint)
    blueprint = compose_blueprint(
        specification,
        report,
        agents=command.agents,
        tools=command.tools,
        configuration_refs=command.configuration_refs,
        artifact_id=blueprint_id,
        created_at=at,
        created_by=actor_of(context),
        previous=stored,
        link_declaration_ref=link_ref,
    )
    if stored is not None and _same_content(stored, blueprint):
        blueprint = stored
    else:
        _require_replaced("blueprint", stored, command.expected_version)
        if report is not resolved:
            records.append(scope, report)
        records.append(scope, blueprint)
    if head is not None and not progress.names(blueprint.artifact_ref()):
        if head.to in ("SPECIFIED", "SANDBOX_TESTED"):
            # From SANDBOX_TESTED this is the improvement loop: a new version that needs a new approval.
            progress.advance(
                head,
                "BLUEPRINTED",
                subject=blueprint.artifact_ref(),
                intervention="DESIGNED_ANSWER",
                reason="blueprint stored",
            )
        else:
            progress.revise(head, subject=blueprint.artifact_ref(), reason="new blueprint version")
    return record_result("sfx.store_blueprint", blueprint)


def _store_mission(ports: SfxPorts, command: c.StoreMissionCommand, context: SfxRequestContext) -> SfxResult:
    """The first mission revision: a human locks the goal and the acceptance suite."""
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    records = bound(ports.records, "records")
    specification = _current_specification(ports, scope, command.scenario_id)
    if command.acceptance_truth.specification_ref != specification.artifact_ref():
        raise SfxError(
            "sfx.validation.failed",
            "the acceptance truth is not of the current specification",
            pointer="/acceptance_truth/specification_ref",
        )
    mission = MissionRecord.sealed(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        scenario_id=command.scenario_id,
        mission_id=command.mission_id,
        lifecycle_phase="GOAL_LOCKED",
        execution_mode=command.execution_mode,
        goal_digest=specification.canonical_digest,
        acceptance_suite_digest=canonical_digest(command.acceptance_truth),
        created_at=ports.clock().isoformat(),
        created_by=principal_of(context),
    )
    missions = MissionStore(records)
    history = missions.mission_history(scope, command.scenario_id, command.mission_id)
    moment = {"created_at", "canonical_digest"}
    if history and history[0].model_dump(exclude=moment) == mission.model_dump(exclude=moment):
        # The same lock again, after a lost answer: its first revision is the answer.
        return record_result("sfx.store_mission", history[0])
    missions.append_mission(scope, mission, work_item_id=specification.work_item_id, expected_version=0)
    return record_result("sfx.store_mission", mission)


def _store_integration_plan(
    ports: SfxPorts, command: c.StoreIntegrationPlanCommand, context: SfxRequestContext
) -> SfxResult:
    """The integration setup of the current blueprint; repeating the same setup returns the stored plan."""
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    blueprint = stored_record(records, scope, command.scenario_id, command.blueprint_ref, ScenarioBlueprint)
    if current_blueprint_ref(records, scope, command.scenario_id) != command.blueprint_ref:
        raise SfxError("sfx.persistence.conflict", "the plan is not of the current blueprint version")
    specification = stored_record(
        records, scope, command.scenario_id, blueprint.specification_ref, BusinessScenarioSpecification
    )
    plan_id = sfx_artifact_id(command.scenario_id, INTEGRATION_PLAN_KIND)
    stored = records.current(scope, plan_id, IntegrationSetupPlan)
    plan = compose_integration_plan(
        specification,
        blueprint,
        command.integrations,
        artifact_id=plan_id,
        version=1 if stored is None else stored.version + 1,
        created_at=ports.clock(),
        created_by=actor_of(context),
    )
    if stored is not None and (stored.blueprint_ref, stored.integrations) == (plan.blueprint_ref, plan.integrations):
        return record_result("sfx.store_integration_plan", stored)
    _require_replaced("integration plan", stored, command.expected_version)
    records.append(scope, plan)
    return record_result("sfx.store_integration_plan", plan)


def _approve_dossier_export(
    ports: SfxPorts, command: c.ApproveDossierExportCommand, context: SfxRequestContext
) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    progress = ScenarioProgress(ports, scope, command.scenario_id, actor_of(context), context.door)
    head = progress.require("SANDBOX_CERTIFIED", "ADMISSION_DOSSIER_READY")
    service = DossierExportService(bound(ports.records, "records"), bound(ports.approvals, "approvals"))
    reference = service.approve_export(
        scope,
        scenario_id=command.scenario_id,
        dossier_ref=command.dossier_ref,
        reviewed_digest=command.reviewed_digest,
        decision_proposal=command.decision_proposal,
        approver=evidence,
        principal=principal,
        reason=command.reason,
    )
    if head is not None and head.to == "SANDBOX_CERTIFIED":
        progress.advance(
            head,
            "ADMISSION_DOSSIER_READY",
            subject=command.dossier_ref,
            binding=reference.binding_id,
            intervention="DESIGNED_APPROVAL",
            reason="a human released the dossier for export",
        )
    return record_result("sfx.approve_dossier_export", reference)


PRODUCT_OPERATIONS = (
    command_operation("sfx.approve_dossier_export", "L2", c.ApproveDossierExportCommand, _approve_dossier_export),
    command_operation("sfx.open_scenario", "L1", c.OpenScenarioCommand, _open_scenario),
    command_operation("sfx.intake_sources", "L1", c.IntakeSourcesCommand, _intake_sources),
    command_operation("sfx.discovery_turn", "L1", c.DiscoveryTurnCommand, _discovery_turn),
    command_operation("sfx.confirm_assumption", "L1", c.ConfirmAssumptionCommand, _confirm_assumption),
    command_operation("sfx.edit_discovery", "L1", c.EditDiscoveryCommand, _edit_discovery),
    command_operation("sfx.store_specification", "L1", c.StoreSpecificationCommand, _store_specification),
    command_operation("sfx.store_blueprint", "L1", c.StoreBlueprintCommand, _store_blueprint),
    command_operation("sfx.store_mission", "L2", c.StoreMissionCommand, _store_mission),
    command_operation("sfx.store_integration_plan", "L1", c.StoreIntegrationPlanCommand, _store_integration_plan),
)
