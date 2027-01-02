# © Artur Czarnecki. All rights reserved.

"""Workspace reads for the Studio client: scenarios, artifacts, versions, approvals, diff.

Read only. Every value is taken from stored records and platform read contracts of the caller's
tenant and workspace; lists are ordered by a stable key and paged by a bounded ``limit``. An approval
is a decision binding; rejections and pending versions are read by ``approval_reads``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Final, Literal, Protocol, runtime_checkable

from intergrax.contracts.collaborative_decision_binding import CollaborativeDecisionBinding
from intergrax.contracts.decision_record import DecisionProposalRef
from pydantic import Field, TypeAdapter

from ..backtest.contracts import BackTestRecord
from ..blueprint.diff import BlueprintDiff, BlueprintState, semantic_diff
from ..contracts import (
    ApprovalKind,
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    CapabilityResolutionReport,
    DiscoveryRecord,
    HumanApprover,
    Identifier,
    IntegrationSetupPlan,
    LifecycleState,
    PrincipalRef,
    ScenarioAdmissionDossier,
    ScenarioBlueprint,
    ScenarioLifecycleRecord,
    ScenarioQualificationRecord,
    ScenarioRunReport,
    ScenarioTestPlan,
    ScenarioValueReport,
    SfxContractModel,
    Timestamp,
)
from ..contracts.base import ArrayOf, ArtifactVersionRef, Digest, NonNegativeInt, PositiveInt, SfxArtifactRecord
from ..deployment.incident_contracts import IncidentRecord
from ..evaluation.contracts import ScenarioEvaluationReport
from ..monitoring.contracts import ProductionAlert, ProductionEvaluationRecord, ProductionIndicatorPlan
from ..persistence import SfxArtifactStore, SfxIntegrityError, SfxScope, sfx_artifact_id
from ..persistence.approval_subject import ApprovalSubject
from ..persistence.lifecycle import LifecycleStore
from ..persistence.scope import (
    ADMISSION_DOSSIER_KIND,
    BACK_TEST_RUN_KIND,
    DIAGNOSIS_SCHEDULE_KIND,
    EVALUATION_REPORT_KIND,
    INCIDENT_RECORD_KIND,
    INDICATOR_PLAN_KIND,
    LIFECYCLE_KIND,
    PRODUCTION_ALERT_KIND,
    PRODUCTION_EVALUATION_KIND,
    RUN_REPORT_KIND,
    SAFETY_REPORT_KIND,
    VALUE_REPORT_KIND,
    require_scenario_artifact,
)
from ..safety.recorded import SafetyReportRecord
from ..scheduling.contracts import DiagnosisSchedule
from ..testplan.planner import TEST_PLAN_KIND
from . import commands as c
from .certification import QUALIFICATION_KIND
from .errors import SfxError
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .product import (
    BLUEPRINT_KIND,
    DISCOVERY_KIND,
    INTEGRATION_PLAN_KIND,
    PROBLEM_KIND,
    RESOLUTION_KIND,
    SPECIFICATION_KIND,
    current_problem,
)
from .support import Operation, command_operation, record_result, scope_of, stored_record, view_result

MAX_PAGE: Final = 100
PageLimit = Annotated[int, Field(ge=1, le=MAX_PAGE)]
DEFAULT_PAGE: Final = 50
TIMESTAMP_ADAPTER: Final = TypeAdapter(Timestamp)

#: Kinds whose versions are listed; other artifacts are named by ``sfx.list_artifacts`` only.
_VERSIONED: Final[dict[str, type[SfxArtifactRecord]]] = {
    LIFECYCLE_KIND: ScenarioLifecycleRecord,
    PROBLEM_KIND: BusinessProblemStatement,
    DISCOVERY_KIND: DiscoveryRecord,
    SPECIFICATION_KIND: BusinessScenarioSpecification,
    RESOLUTION_KIND: CapabilityResolutionReport,
    INTEGRATION_PLAN_KIND: IntegrationSetupPlan,
    BLUEPRINT_KIND: ScenarioBlueprint,
    TEST_PLAN_KIND: ScenarioTestPlan,
    QUALIFICATION_KIND: ScenarioQualificationRecord,
    ADMISSION_DOSSIER_KIND: ScenarioAdmissionDossier,
    RUN_REPORT_KIND: ScenarioRunReport,
    VALUE_REPORT_KIND: ScenarioValueReport,
    SAFETY_REPORT_KIND: SafetyReportRecord,
    EVALUATION_REPORT_KIND: ScenarioEvaluationReport,
    DIAGNOSIS_SCHEDULE_KIND: DiagnosisSchedule,
    INCIDENT_RECORD_KIND: IncidentRecord,
    INDICATOR_PLAN_KIND: ProductionIndicatorPlan,
    PRODUCTION_EVALUATION_KIND: ProductionEvaluationRecord,
    PRODUCTION_ALERT_KIND: ProductionAlert,
    BACK_TEST_RUN_KIND: BackTestRecord,
}
#: The models ``sfx.read_version`` answers with.
VERSIONED_TYPES: Final = tuple(_VERSIONED.values())
_APPROVABLE: Final[dict[str, ApprovalKind]] = {
    BLUEPRINT_KIND: "BLUEPRINT_APPROVAL",
    QUALIFICATION_KIND: "SANDBOX_CERTIFICATION",
    ADMISSION_DOSSIER_KIND: "DOSSIER_EXPORT",
}


@runtime_checkable
class RecordedReasonReader(Protocol):
    """Read side of the decision owner: the words recorded with one person's approval."""

    def recorded_reason(self, proposal: DecisionProposalRef, *, approver_principal_id: str) -> str | None: ...


class ListScenariosCommand(c.Command):
    after_scenario_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class ListArtifactsCommand(c.ScenarioCommand):
    after_artifact_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class ListVersionsCommand(c.ScenarioCommand):
    artifact_id: Identifier
    after_version: NonNegativeInt = 0
    limit: PageLimit = DEFAULT_PAGE


class ReadVersionCommand(c.ScenarioCommand):
    artifact_id: Identifier
    version: PositiveInt


class ListApprovalsCommand(c.Command):
    scenario_id: Identifier | None = None
    after_binding_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class DiffBlueprintCommand(c.ScenarioCommand):
    from_version: PositiveInt
    to_version: PositiveInt


class ScenarioSummary(SfxContractModel):
    scenario_id: Identifier
    work_item_id: Identifier
    state: LifecycleState
    #: From the newest specification, else from the problem statement; ``None`` when neither is stored.
    title: str | None
    #: Sequence and digest of the newest lifecycle record.
    version: PositiveInt
    digest: Digest
    last_step: str | None
    last_actor: PrincipalRef
    updated_at: Timestamp


class ScenarioListView(SfxContractModel):
    workspace_id: Identifier
    scenarios: ArrayOf[ScenarioSummary]
    #: ``None`` on the last page.
    next_after_scenario_id: Identifier | None


class ArtifactSummary(SfxContractModel):
    artifact_id: Identifier
    kind: str
    latest_version: PositiveInt


class ArtifactListView(SfxContractModel):
    scenario_id: Identifier
    artifacts: ArrayOf[ArtifactSummary]
    next_after_artifact_id: Identifier | None


class VersionSummary(SfxContractModel):
    artifact_ref: ArtifactVersionRef
    created_by: PrincipalRef
    created_at: Timestamp
    #: Decision bindings that name exactly this version.
    approval_binding_refs: ArrayOf[Identifier]


class VersionListView(SfxContractModel):
    scenario_id: Identifier
    artifact_id: Identifier
    versions: ArrayOf[VersionSummary]
    next_after_version: PositiveInt | None


class ApprovalSummary(SfxContractModel):
    binding_id: Identifier
    scenario_id: Identifier
    work_item_id: Identifier
    approval_kind: ApprovalKind
    artifact_ref: ArtifactVersionRef
    approver: HumanApprover
    decided_at: Timestamp
    #: ``UNVERIFIED``: the platform decision records do not confirm this binding.
    verdict: Literal["APPROVED", "UNVERIFIED"]
    reason: str | None
    #: ``SUPERSEDED``: a newer version of the approved artifact exists.
    status: Literal["CURRENT", "SUPERSEDED"]


class ApprovalListView(SfxContractModel):
    workspace_id: Identifier
    approvals: ArrayOf[ApprovalSummary]
    next_after_binding_id: Identifier | None


def page_of[ItemT](items: Sequence[ItemT], limit: int) -> tuple[Sequence[ItemT], ItemT | None]:
    """The first ``limit`` items and, when more follow, the last one returned."""
    page = items[:limit]
    return page, page[-1] if len(items) > limit else None


def records_of(ports: SfxPorts) -> SfxArtifactStore:
    return bound(ports.records, "records")


def work_item_ids_of(ports: SfxPorts, scope: SfxScope) -> tuple[str, ...]:
    items = bound(ports.work_items, "work items").list_for_workspace(
        tenant_id=scope.tenant_id, workspace_id=scope.workspace_id
    )
    return tuple(sorted(item.work_item_id for item in items))


def split_artifact_id(artifact_id: str) -> tuple[str, str] | None:
    """``(scenario_id, kind)`` of an SFX artifact id, ``None`` for any other artifact."""
    segments = artifact_id.split(":")
    if len(segments) < 3 or segments[0] != "sfx":
        return None
    return segments[1], segments[2]


def _title(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> str | None:
    specification = records.current(
        scope, sfx_artifact_id(scenario_id, SPECIFICATION_KIND), BusinessScenarioSpecification
    )
    if specification is not None:
        return specification.title
    problem = records.current(scope, sfx_artifact_id(scenario_id, PROBLEM_KIND), BusinessProblemStatement)
    return None if problem is None else problem.business_objective[:200]


def _list_scenarios(ports: SfxPorts, command: ListScenariosCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = records_of(ports)
    found: dict[str, str] = {}
    for work_item_id in work_item_ids_of(ports, scope):
        for artifact_id in records.artifact_ids(scope, work_item_id):
            parsed = split_artifact_id(artifact_id)
            if parsed is not None and artifact_id == sfx_artifact_id(parsed[0], LIFECYCLE_KIND):
                found[parsed[0]] = work_item_id
    after = command.after_scenario_id
    ordered = [item for item in sorted(found) if after is None or item > after]
    page, last = page_of(ordered, command.limit)
    lifecycle = LifecycleStore(records)
    summaries: list[ScenarioSummary] = []
    for scenario_id in page:
        head = lifecycle.current(scope, scenario_id)
        if head is None:
            raise SfxIntegrityError("a lifecycle artifact has no record")
        summaries.append(
            ScenarioSummary(
                scenario_id=scenario_id,
                work_item_id=found[scenario_id],
                state=head.to,
                title=_title(records, scope, scenario_id),
                version=head.sequence,
                digest=head.canonical_digest,
                last_step=head.reason,
                last_actor=head.actor,
                updated_at=head.created_at,
            )
        )
    view = ScenarioListView(workspace_id=scope.workspace_id, scenarios=tuple(summaries), next_after_scenario_id=last)
    return view_result("sfx.list_scenarios", "sfx.scenario_list_view.v1", view)


def _scenario_artifacts(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> tuple[str, ...]:
    artifact_ids = records.scenario_artifact_ids(scope, scenario_id)
    if not artifact_ids:
        raise SfxError("sfx.persistence.not_found", "the scenario has no record in the caller scope")
    return artifact_ids


def _list_artifacts(ports: SfxPorts, command: ListArtifactsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = records_of(ports)
    after = command.after_artifact_id
    ordered = [
        item for item in _scenario_artifacts(records, scope, command.scenario_id) if after is None or item > after
    ]
    page, last = page_of(ordered, command.limit)
    view = ArtifactListView(
        scenario_id=command.scenario_id,
        artifacts=tuple(
            ArtifactSummary(
                artifact_id=artifact_id,
                kind=require_scenario_artifact(command.scenario_id, artifact_id),
                latest_version=records.current_version_number(scope, artifact_id),
            )
            for artifact_id in page
        ),
        next_after_artifact_id=last,
    )
    return view_result("sfx.list_artifacts", "sfx.artifact_list_view.v1", view)


def bindings_of(ports: SfxPorts, scope: SfxScope, work_item_id: str) -> tuple[CollaborativeDecisionBinding, ...]:
    return bound(ports.decision_bindings, "decision bindings").list_for_work_item(
        tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, work_item_id=work_item_id
    )


def _versioned_type(scenario_id: str, artifact_id: str) -> type[SfxArtifactRecord]:
    record_type = _VERSIONED.get(require_scenario_artifact(scenario_id, artifact_id))
    if record_type is None:
        raise SfxError("sfx.validation.failed", "versions of this kind are not read here", pointer="/artifact_id")
    return record_type


def _read_version(ports: SfxPorts, command: ReadVersionCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    record_type = _versioned_type(command.scenario_id, command.artifact_id)
    record = records_of(ports).get(scope, command.artifact_id, command.version, record_type)
    if record is None:
        raise SfxError("sfx.persistence.not_found", "the version does not exist in the caller scope")
    return record_result("sfx.read_version", record)


def _list_versions(ports: SfxPorts, command: ListVersionsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = records_of(ports)
    record_type = _versioned_type(command.scenario_id, command.artifact_id)
    history = records.history(scope, command.artifact_id, record_type)
    if not history:
        raise SfxError("sfx.persistence.not_found", "the artifact has no version in the caller scope")
    page, last = page_of([item for item in history if item.version > command.after_version], command.limit)
    approved: dict[str, list[str]] = {}
    for work_item_id in sorted({item.work_item_id for item in page}):
        for binding in bindings_of(ports, scope, work_item_id):
            version = binding.work_artifact_version
            if version is not None:
                approved.setdefault(version.work_artifact_version_id, []).append(binding.binding_id)
    view = VersionListView(
        scenario_id=command.scenario_id,
        artifact_id=command.artifact_id,
        versions=tuple(
            VersionSummary(
                artifact_ref=item.artifact_ref(),
                created_by=item.created_by,
                created_at=item.created_at,
                approval_binding_refs=tuple(sorted(approved.get(f"{item.artifact_id}:v{item.version}", ()))),
            )
            for item in page
        ),
        next_after_version=None if last is None else last.version,
    )
    return view_result("sfx.list_versions", "sfx.version_list_view.v1", view)


def approval_summary(
    ports: SfxPorts, scope: SfxScope, binding: CollaborativeDecisionBinding, artifact_id: str, number: int
) -> ApprovalSummary:
    records = records_of(ports)
    parsed = split_artifact_id(artifact_id)
    assert parsed is not None
    scenario_id, kind = parsed
    record = records.get(scope, artifact_id, number, _VERSIONED[kind])
    if record is None:
        raise SfxIntegrityError("a decision binding names a missing version")
    approval_kind = _APPROVABLE[kind]
    approver = binding.created_by_principal_id
    proposal = binding.decision_proposal
    subject = ApprovalSubject(
        approval_kind=approval_kind,
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        work_item_id=binding.work_item_id,
        scenario_id=scenario_id,
        artifact_id=artifact_id,
        version=number,
        digest=record.canonical_digest,
    )
    reader = bound(ports.decision_approvals, "decision records")
    verified = reader.is_approved(scope, proposal, subject=subject, approver_principal_id=approver)
    reason = None
    if verified and isinstance(reader, RecordedReasonReader):
        reason = reader.recorded_reason(proposal, approver_principal_id=approver)
    return ApprovalSummary(
        binding_id=binding.binding_id,
        scenario_id=scenario_id,
        work_item_id=binding.work_item_id,
        approval_kind=approval_kind,
        artifact_ref=record.artifact_ref(),
        approver=HumanApprover(principal_id=approver, actor_kind="HUMAN"),
        decided_at=TIMESTAMP_ADAPTER.validate_python(binding.created_at),
        verdict="APPROVED" if verified else "UNVERIFIED",
        reason=reason,
        status="CURRENT" if records.current_version_number(scope, artifact_id) == number else "SUPERSEDED",
    )


def bound_version(binding: CollaborativeDecisionBinding, scenario_id: str | None) -> tuple[str, int] | None:
    """The approvable SFX version a binding names; ``None`` for every other binding."""
    version = binding.work_artifact_version
    if version is None:
        return None
    parsed = split_artifact_id(version.work_artifact_id)
    if parsed is None or parsed[1] not in _APPROVABLE or scenario_id not in (None, parsed[0]):
        return None
    number = version.work_artifact_version_id.removeprefix(f"{version.work_artifact_id}:v")
    if not number.isdigit() or int(number) < 1:
        return None
    return version.work_artifact_id, int(number)


def _list_approvals(ports: SfxPorts, command: ListApprovalsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    if command.scenario_id is not None:
        current_problem(ports, scope, command.scenario_id)
    found: list[tuple[CollaborativeDecisionBinding, str, int]] = []
    for work_item_id in work_item_ids_of(ports, scope):
        for binding in bindings_of(ports, scope, work_item_id):
            version = bound_version(binding, command.scenario_id)
            if version is not None:
                found.append((binding, *version))
    found.sort(key=lambda item: (item[0].created_at, item[0].binding_id))
    if command.after_binding_id is not None:
        position = next(
            (index for index, item in enumerate(found) if item[0].binding_id == command.after_binding_id), None
        )
        if position is None:
            raise SfxError(
                "sfx.persistence.not_found", "no such approval in the caller scope", pointer="/after_binding_id"
            )
        found = found[position + 1 :]
    page, last = page_of(found, command.limit)
    view = ApprovalListView(
        workspace_id=scope.workspace_id,
        approvals=tuple(approval_summary(ports, scope, *item) for item in page),
        next_after_binding_id=None if last is None else last[0].binding_id,
    )
    return view_result("sfx.list_approvals", "sfx.approval_list_view.v1", view)


def _diff_blueprint(ports: SfxPorts, command: DiffBlueprintCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = records_of(ports)
    artifact_id = sfx_artifact_id(command.scenario_id, BLUEPRINT_KIND)

    def state(number: int) -> BlueprintState:
        blueprint = records.get(scope, artifact_id, number, ScenarioBlueprint)
        if blueprint is None:
            raise SfxError("sfx.persistence.not_found", "the blueprint version does not exist in the caller scope")
        return BlueprintState(
            specification=stored_record(
                records, scope, command.scenario_id, blueprint.specification_ref, BusinessScenarioSpecification
            ),
            report=stored_record(
                records, scope, command.scenario_id, blueprint.resolution_report_ref, CapabilityResolutionReport
            ),
            blueprint=blueprint,
        )

    diff: BlueprintDiff = semantic_diff(state(command.from_version), state(command.to_version))
    return view_result("sfx.diff_blueprint", "sfx.blueprint_diff.v1", diff)


READ_OPERATIONS: Final[tuple[Operation, ...]] = (
    command_operation("sfx.list_scenarios", "L0", ListScenariosCommand, _list_scenarios, writes=False),
    command_operation("sfx.list_artifacts", "L0", ListArtifactsCommand, _list_artifacts, writes=False),
    command_operation("sfx.list_versions", "L0", ListVersionsCommand, _list_versions, writes=False),
    command_operation("sfx.read_version", "L0", ReadVersionCommand, _read_version, writes=False),
    command_operation("sfx.list_approvals", "L0", ListApprovalsCommand, _list_approvals, writes=False),
    command_operation("sfx.diff_blueprint", "L0", DiffBlueprintCommand, _diff_blueprint, writes=False),
)
