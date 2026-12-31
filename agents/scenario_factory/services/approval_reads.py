# © Artur Czarnecki. All rights reserved.

"""What an approver reads: pending versions, rejections and the package of one blueprint version.

Read only, from stored records and the platform decision records. No approval request is stored, so
"pending" is computed: the current blueprint version of a scenario that has no final decision.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final, Literal, Protocol, runtime_checkable

from intergrax.contracts.decision_record import DecisionProposalRef

from ..blueprint import blueprint_contributors
from ..contracts import (
    AuthorityLevel,
    BusinessRule,
    BusinessScenarioSpecification,
    DecisionPoint,
    DiscoveryRecord,
    DiscoveryTurn,
    HumanApprover,
    Identifier,
    InferredFact,
    IntegrationSetupPlan,
    LifecycleState,
    PrincipalRef,
    RequiredIntegration,
    ScenarioBlueprint,
    ScenarioTestPlan,
    SfxContractModel,
    Timestamp,
)
from ..contracts.base import ArrayOf, ArtifactVersionRef, PositiveInt
from ..evaluation.contracts import ScenarioEvaluationVerdict
from ..execution import RecordedSandboxRuns
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.approval_subject import ApprovalSubject, RecordedRejection, approval_proposal
from ..persistence.lifecycle import LifecycleStore
from ..persistence.scope import EVALUATION_VERDICT_KIND, require_scenario_artifact
from ..specification import specification_notices
from ..specification.statement_sources import StatementSource, statement_sources
from . import commands as c
from .errors import SfxError
from .interview_reads import PreviewIssue, current_interview, issue_views, specification_history
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .product import BLUEPRINT_KIND, INTEGRATION_PLAN_KIND, current_problem
from .reads import (
    DEFAULT_PAGE,
    TIMESTAMP_ADAPTER,
    ApprovalSummary,
    PageLimit,
    approval_summary,
    bindings_of,
    bound_version,
    page_of,
    records_of,
    split_artifact_id,
    work_item_ids_of,
)
from .rule_checks import PreviousRunFailures, RuleCheck, last_run_failures, rule_checks, test_plan_of
from .support import Operation, command_operation, scope_of, stored_record, view_result

#: Lifecycle states in which the current blueprint version takes a decision.
DECIDABLE_STATES: Final[tuple[LifecycleState, ...]] = (
    "BLUEPRINTED",
    "APPROVED",
    "BUILDING",
    "BUILT",
    "SANDBOX_TESTED",
    "SANDBOX_CERTIFIED",
    "ADMISSION_DOSSIER_READY",
)
#: ``UNCONFIRMED``: the decision records do not confirm the stored approval of this version.
#: ``EARLIER_VERSION``: only an earlier version is approved.
BlueprintDecision = Literal["APPROVED", "REJECTED", "UNCONFIRMED", "EARLIER_VERSION", "PENDING"]
_BLUEPRINT_APPROVAL: Final = "BLUEPRINT_APPROVAL"


@runtime_checkable
class RejectionReader(Protocol):
    """Read side of the decision owner: the final rejection of one proposal."""

    def rejection(self, proposal: DecisionProposalRef) -> RecordedRejection | None: ...


class ListRejectionsCommand(c.Command):
    scenario_id: Identifier | None = None
    after_rejection_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class ListPendingApprovalsCommand(c.Command):
    after_scenario_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class ReadApprovalPackageCommand(c.ScenarioCommand):
    #: The blueprint version.
    version: PositiveInt


class RejectionSummary(SfxContractModel):
    rejection_id: Identifier
    scenario_id: Identifier
    work_item_id: Identifier
    artifact_ref: ArtifactVersionRef
    rejected_by: HumanApprover
    decided_at: Timestamp
    reason: str
    #: ``SUPERSEDED``: a newer version of the rejected artifact exists.
    status: Literal["CURRENT", "SUPERSEDED"]


class RejectionListView(SfxContractModel):
    workspace_id: Identifier
    rejections: ArrayOf[RejectionSummary]
    next_after_rejection_id: Identifier | None


class PendingApproval(SfxContractModel):
    scenario_id: Identifier
    work_item_id: Identifier
    artifact_ref: ArtifactVersionRef
    scenario_slug: str
    authority_level: AuthorityLevel
    author: PrincipalRef
    created_at: Timestamp
    #: ``None``: the scenario has no lifecycle record.
    lifecycle_state: LifecycleState | None


class PendingApprovalListView(SfxContractModel):
    workspace_id: Identifier
    pending: ArrayOf[PendingApproval]
    next_after_scenario_id: Identifier | None


class ApprovalPackageView(SfxContractModel):
    """One blueprint version as its approver reads it; every value is a stored record's."""

    scenario_id: Identifier
    #: Its digest is the one a decision names.
    artifact_ref: ArtifactVersionRef
    status: Literal["CURRENT", "SUPERSEDED"]
    authority_level: AuthorityLevel
    author: PrincipalRef
    #: Every author of the design; none of them decides on it.
    contributors: ArrayOf[PrincipalRef]
    approvals: ArrayOf[ApprovalSummary]
    rejection: RejectionSummary | None
    #: Decision points that need no person.
    automatic_decision_points: ArrayOf[DecisionPoint]
    business_rules: ArrayOf[BusinessRule]
    #: ``None``: the discovery record of the specification is not stored.
    unconfirmed_facts: ArrayOf[InferredFact] | None
    unconfirmed_turns: ArrayOf[DiscoveryTurn] | None
    required_integrations: ArrayOf[RequiredIntegration]
    integration_plan: IntegrationSetupPlan | None
    #: The newest approved version before this one; ``sfx.diff_blueprint`` compares them.
    previous_approved_ref: ArtifactVersionRef | None
    #: Rules, decision points and criteria no person wrote or confirmed, as
    #: ``sfx.read_statement_sources`` reports them for this specification version.
    unconfirmed_statements: ArrayOf[StatementSource]
    #: Where the specification says less or something else than the discovery answers; ``None``: the
    #: discovery record is not stored.
    specification_notices: ArrayOf[PreviewIssue] | None
    test_plan: ScenarioTestPlan | None
    #: Per business rule and decision point: what implements it and which test cases check it.
    rule_checks: ArrayOf[RuleCheck]
    #: Cases that did not pass in the last run of the previous version; ``None``: it was not run.
    previous_run: PreviousRunFailures | None
    #: The evaluation verdict of the newest sandbox run of this version.
    last_verdict: ScenarioEvaluationVerdict | None


def _unconfirmed_statements(
    ports: SfxPorts, scope: SfxScope, scenario_id: str, specification: BusinessScenarioSpecification
) -> tuple[StatementSource, ...]:
    history = specification_history(ports, scope, scenario_id, specification.version)
    found = statement_sources(
        current_problem(ports, scope, scenario_id), history, current_interview(ports, scope, scenario_id)
    )
    return tuple(item for item in found if item.source != "ANSWERED")


def _rejections(ports: SfxPorts) -> RejectionReader:
    reader = bound(ports.decision_approvals, "decision records")
    if not isinstance(reader, RejectionReader):
        raise SfxError("sfx.port.unbound", "no implementation of decision records is composed into this host")
    return reader


def rejection_summary(blueprint: ScenarioBlueprint, rejection: RecordedRejection, *, current: bool) -> RejectionSummary:
    return RejectionSummary(
        rejection_id=rejection.record_id,
        scenario_id=blueprint.scenario_id,
        work_item_id=blueprint.work_item_id,
        artifact_ref=blueprint.artifact_ref(),
        rejected_by=HumanApprover(principal_id=rejection.principal_id, actor_kind="HUMAN"),
        decided_at=TIMESTAMP_ADAPTER.validate_python(rejection.decided_at),
        reason=rejection.reason,
        status="CURRENT" if current else "SUPERSEDED",
    )


def _rejection_of(ports: SfxPorts, blueprint: ScenarioBlueprint) -> RecordedRejection | None:
    subject = ApprovalSubject(
        approval_kind=_BLUEPRINT_APPROVAL,
        tenant_id=blueprint.tenant_id,
        workspace_id=blueprint.workspace_id,
        work_item_id=blueprint.work_item_id,
        scenario_id=blueprint.scenario_id,
        artifact_id=blueprint.artifact_id,
        version=blueprint.version,
        digest=blueprint.canonical_digest,
    )
    return _rejections(ports).rejection(approval_proposal(subject))


def _blueprints(ports: SfxPorts, scope: SfxScope, scenario_id: str | None) -> Iterator[tuple[str, str]]:
    """``(scenario_id, artifact_id)`` of every blueprint of the caller's workspace."""
    records = records_of(ports)
    for work_item_id in work_item_ids_of(ports, scope):
        for artifact_id in records.artifact_ids(scope, work_item_id):
            parsed = split_artifact_id(artifact_id)
            if parsed is None or scenario_id not in (None, parsed[0]):
                continue
            if artifact_id == sfx_artifact_id(parsed[0], BLUEPRINT_KIND):
                yield parsed[0], artifact_id


def _approvals_of(
    ports: SfxPorts, scope: SfxScope, artifact_id: str, work_item_id: str
) -> Iterator[tuple[int, ApprovalSummary]]:
    """``(version, approval)`` of every binding of this artifact on the work item."""
    for binding in bindings_of(ports, scope, work_item_id):
        version = bound_version(binding, None)
        if version is not None and version[0] == artifact_id:
            yield version[1], approval_summary(ports, scope, binding, *version)


def blueprint_decision(ports: SfxPorts, scope: SfxScope, blueprint: ScenarioBlueprint) -> BlueprintDecision | None:
    """What people decided on the current blueprint version; ``None``: this host cannot read decisions."""
    if ports.decision_bindings is None or not isinstance(ports.decision_approvals, RejectionReader):
        return None
    approvals = tuple(_approvals_of(ports, scope, blueprint.artifact_id, blueprint.work_item_id))
    of_current = [item.verdict for number, item in approvals if number == blueprint.version]
    if "APPROVED" in of_current:
        return "APPROVED"
    if _rejection_of(ports, blueprint) is not None:
        return "REJECTED"
    if of_current:
        return "UNCONFIRMED"
    if any(item.verdict == "APPROVED" for number, item in approvals if number < blueprint.version):
        return "EARLIER_VERSION"
    return "PENDING"


def _list_rejections(ports: SfxPorts, command: ListRejectionsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    if command.scenario_id is not None:
        current_problem(ports, scope, command.scenario_id)
    records = records_of(ports)
    found: list[RejectionSummary] = []
    for _, artifact_id in _blueprints(ports, scope, command.scenario_id):
        history = records.history(scope, artifact_id, ScenarioBlueprint)
        for blueprint in history:
            rejection = _rejection_of(ports, blueprint)
            if rejection is not None:
                found.append(rejection_summary(blueprint, rejection, current=blueprint.version == len(history)))
    found.sort(key=lambda item: (item.decided_at, item.rejection_id))
    if command.after_rejection_id is not None:
        position = next(
            (index for index, item in enumerate(found) if item.rejection_id == command.after_rejection_id), None
        )
        if position is None:
            raise SfxError(
                "sfx.persistence.not_found", "no such rejection in the caller scope", pointer="/after_rejection_id"
            )
        found = found[position + 1 :]
    page, last = page_of(found, command.limit)
    view = RejectionListView(
        workspace_id=scope.workspace_id,
        rejections=tuple(page),
        next_after_rejection_id=None if last is None else last.rejection_id,
    )
    return view_result("sfx.list_rejections", "sfx.rejection_list_view.v1", view)


def _pending(
    ports: SfxPorts, scope: SfxScope, records: SfxArtifactStore, scenario_id: str, artifact_id: str
) -> PendingApproval | None:
    blueprint = records.current(scope, artifact_id, ScenarioBlueprint)
    if blueprint is None:
        return None
    head = LifecycleStore(records).current(scope, scenario_id)
    if head is not None and head.to not in DECIDABLE_STATES:
        return None
    if _rejection_of(ports, blueprint) is not None:
        return None
    approvals = _approvals_of(ports, scope, artifact_id, blueprint.work_item_id)
    if any(number == blueprint.version and item.verdict == "APPROVED" for number, item in approvals):
        return None
    return PendingApproval(
        scenario_id=scenario_id,
        work_item_id=blueprint.work_item_id,
        artifact_ref=blueprint.artifact_ref(),
        scenario_slug=blueprint.scenario_slug,
        authority_level=blueprint.authority_level,
        author=blueprint.created_by,
        created_at=blueprint.created_at,
        lifecycle_state=None if head is None else head.to,
    )


def _list_pending(ports: SfxPorts, command: ListPendingApprovalsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = records_of(ports)
    after = command.after_scenario_id
    pending: list[PendingApproval] = []
    for scenario_id, artifact_id in sorted(_blueprints(ports, scope, None)):
        if after is not None and scenario_id <= after:
            continue
        item = _pending(ports, scope, records, scenario_id, artifact_id)
        if item is not None:
            pending.append(item)
        if len(pending) > command.limit:
            break
    page, last = page_of(pending, command.limit)
    view = PendingApprovalListView(
        workspace_id=scope.workspace_id,
        pending=tuple(page),
        next_after_scenario_id=None if last is None else last.scenario_id,
    )
    return view_result("sfx.list_pending_approvals", "sfx.pending_approval_list_view.v1", view)


def _integration_plan(
    records: SfxArtifactStore, scope: SfxScope, blueprint: ScenarioBlueprint
) -> IntegrationSetupPlan | None:
    """The plan the blueprint names, otherwise the newest one made of this version."""
    if blueprint.integration_plan_ref is not None:
        return stored_record(
            records, scope, blueprint.scenario_id, blueprint.integration_plan_ref, IntegrationSetupPlan
        )
    artifact_id = sfx_artifact_id(blueprint.scenario_id, INTEGRATION_PLAN_KIND)
    for plan in reversed(records.history(scope, artifact_id, IntegrationSetupPlan)):
        if plan.blueprint_ref == blueprint.artifact_ref():
            return plan
    return None


def _last_verdict(
    records: SfxArtifactStore, scope: SfxScope, blueprint: ScenarioBlueprint
) -> ScenarioEvaluationVerdict | None:
    runs = RecordedSandboxRuns(records)
    found: list[tuple[str, str, ScenarioEvaluationVerdict]] = []
    for artifact_id in records.scenario_artifact_ids(scope, blueprint.scenario_id):
        if require_scenario_artifact(blueprint.scenario_id, artifact_id) != EVALUATION_VERDICT_KIND:
            continue
        verdict = records.current(scope, artifact_id, ScenarioEvaluationVerdict)
        if verdict is None:
            continue
        recorded = runs.get(scope, blueprint.scenario_id, verdict.run_id)
        if recorded is not None and recorded.run.blueprint_digest == blueprint.canonical_digest:
            found.append((recorded.finished_at, artifact_id, verdict))
    return max(found, key=lambda item: item[:2])[2] if found else None


def _read_package(ports: SfxPorts, command: ReadApprovalPackageCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = records_of(ports)
    artifact_id = sfx_artifact_id(command.scenario_id, BLUEPRINT_KIND)
    blueprint = records.get(scope, artifact_id, command.version, ScenarioBlueprint)
    if blueprint is None:
        raise SfxError("sfx.persistence.not_found", "the blueprint version does not exist in the caller scope")
    specification = stored_record(
        records, scope, command.scenario_id, blueprint.specification_ref, BusinessScenarioSpecification
    )
    discovery_ref = specification.discovery_record_ref
    discovery = records.get(scope, discovery_ref.artifact_id, discovery_ref.version, DiscoveryRecord)
    current = records.current_version_number(scope, artifact_id) == blueprint.version
    rejection = _rejection_of(ports, blueprint)
    approvals: list[ApprovalSummary] = []
    previous: dict[int, ArtifactVersionRef] = {}
    history = records.history(scope, artifact_id, ScenarioBlueprint)
    for work_item_id in sorted({item.work_item_id for item in history}):
        for number, approval in _approvals_of(ports, scope, artifact_id, work_item_id):
            if number == blueprint.version:
                approvals.append(approval)
            elif number < blueprint.version and approval.verdict == "APPROVED":
                previous[number] = approval.artifact_ref
    test_plan = test_plan_of(records, scope, blueprint)
    earlier = {item.canonical_digest: item.version for item in history if item.version == blueprint.version - 1}
    view = ApprovalPackageView(
        scenario_id=command.scenario_id,
        artifact_ref=blueprint.artifact_ref(),
        status="CURRENT" if current else "SUPERSEDED",
        authority_level=blueprint.authority_level,
        author=blueprint.created_by,
        contributors=blueprint_contributors(records, scope, blueprint),
        approvals=tuple(sorted(approvals, key=lambda item: (item.decided_at, item.binding_id))),
        rejection=None if rejection is None else rejection_summary(blueprint, rejection, current=current),
        automatic_decision_points=tuple(
            point for point in specification.decision_points if not point.requires_human_approval
        ),
        business_rules=specification.business_rules,
        unconfirmed_facts=None
        if discovery is None
        else tuple(fact for fact in discovery.inferred_facts if fact.source == "INFERRED"),
        unconfirmed_turns=None
        if discovery is None
        else tuple(turn for turn in discovery.turns if turn.answer_kind == "INFERRED_UNCONFIRMED"),
        required_integrations=specification.integrations_required,
        integration_plan=_integration_plan(records, scope, blueprint),
        previous_approved_ref=previous[max(previous)] if previous else None,
        unconfirmed_statements=_unconfirmed_statements(ports, scope, command.scenario_id, specification),
        specification_notices=None
        if discovery is None
        else issue_views(
            specification_notices(
                specification.model_dump(mode="json"),
                problem=current_problem(ports, scope, command.scenario_id),
                discovery=discovery,
            )
        ),
        test_plan=test_plan,
        rule_checks=rule_checks(specification, blueprint, test_plan),
        previous_run=last_run_failures(records, scope, command.scenario_id, earlier),
        last_verdict=_last_verdict(records, scope, blueprint),
    )
    return view_result("sfx.read_approval_package", "sfx.approval_package_view.v1", view)


APPROVAL_READ_OPERATIONS: Final[tuple[Operation, ...]] = (
    command_operation("sfx.list_rejections", "L0", ListRejectionsCommand, _list_rejections, writes=False),
    command_operation("sfx.list_pending_approvals", "L0", ListPendingApprovalsCommand, _list_pending, writes=False),
    command_operation("sfx.read_approval_package", "L0", ReadApprovalPackageCommand, _read_package, writes=False),
)
