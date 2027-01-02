# © Artur Czarnecki. All rights reserved.

"""Doors of the customer map, the repeated diagnosis and the choice of the next step (SFP-S13-01, SFP-S16-06).

The map and the proposal are computed on each read. Opening the chosen scenario stays with
``sfx.open_opportunity_scenario``; these doors have no second way to do it.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from ..contracts import Identifier, SfxContractModel
from ..contracts.base import ArrayOf, ArtifactVersionRef, Digest, PositiveInt
from ..customer_map import CustomerMapBuilder, CustomerMapRefused, NextStepService, Rediagnosis
from ..customer_map.contracts import (
    DiagnosisDelta,
    MapLink,
    MapResult,
    MapTerm,
    NextStepCandidate,
    RediagnosisRequest,
    UncoveredNeed,
)
from ..customer_map.rediagnosis import attempts, stored_comparison
from ..customer_model import CustomerModelService
from ..customer_model.errors import CustomerModelRefused
from ..deployment.errors import DeploymentRefused
from ..discovery.finding_service import DiagnosticFindingService
from ..portfolio import PortfolioService
from ..register.build import ScenarioRegisterBuilder
from ..register.contracts import RegisteredScenario, RegisterGap
from ..register.errors import RegisterRefused
from . import commands as c
from .case_inputs import ReleasedFixtures
from .errors import SfxError
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .reads import DEFAULT_PAGE, PageLimit
from .support import Operation, actor_of, command_operation, human_approver, record_result, scope_of, view_result


class ReadCustomerMapCommand(c.Command):
    #: The last scenario id of the previous page; the map is paged by scenario, ordered by id.
    after_scenario_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class RequestRediagnosisCommand(c.Command):
    #: The stored value record with basis MEASURED that states the effect.
    effect_ref: ArtifactVersionRef
    effect_scenario_id: Identifier
    diagnosis_scenario_id: Identifier
    deployment_id: Identifier


class CompareRediagnosisCommand(c.Command):
    effect_ref: ArtifactVersionRef
    diagnosis_scenario_id: Identifier


class ReadRediagnosisCommand(c.Command):
    effect_ref: ArtifactVersionRef
    diagnosis_scenario_id: Identifier
    #: The last history version of the previous page.
    after_version: PositiveInt | None = None
    limit: PageLimit = DEFAULT_PAGE


class ListNextStepsCommand(c.Command):
    #: The rank of the last candidate of the previous page.
    after_rank: PositiveInt | None = None
    limit: PageLimit = DEFAULT_PAGE


class ChooseNextStepCommand(c.Command):
    #: The digest of the whole proposal the person read.
    proposal_digest: Digest
    opportunity_id: Identifier
    reason: c.Reason


class CustomerMapPageView(SfxContractModel):
    schema_version: str = "sfx.customer_map_page.v1"
    map_digest: Digest
    complete: bool
    scenarios: ArrayOf[RegisteredScenario]
    links: ArrayOf[MapLink]
    results: ArrayOf[MapResult]
    #: What belongs to the customer rather than to one scenario is on the first page only.
    uncovered_needs: ArrayOf[UncoveredNeed]
    terms: ArrayOf[MapTerm]
    gaps: ArrayOf[RegisterGap]
    next_after_scenario_id: Identifier | None


class RediagnosisView(SfxContractModel):
    schema_version: str = "sfx.rediagnosis_view.v1"
    #: Every attempt and every refusal, oldest first; one attempt may have two records.
    history: ArrayOf[RediagnosisRequest]
    comparison: DiagnosisDelta | None
    next_after_version: PositiveInt | None


class NextStepPageView(SfxContractModel):
    schema_version: str = "sfx.next_step_page.v1"
    proposal_digest: Digest
    ordering_rule: str
    statement: str
    candidates: ArrayOf[NextStepCandidate]
    next_after_rank: PositiveInt | None


def _refusing[CommandT: c.Command](
    handle: Callable[[SfxPorts, CommandT, SfxRequestContext], SfxResult],
) -> Callable[[SfxPorts, CommandT, SfxRequestContext], SfxResult]:
    @wraps(handle)
    def run(ports: SfxPorts, command: CommandT, context: SfxRequestContext) -> SfxResult:
        try:
            return handle(ports, command, context)
        except (CustomerMapRefused, DeploymentRefused, CustomerModelRefused, RegisterRefused) as refusal:
            code = str(refusal.code)
            raise SfxError(code, str(refusal).removeprefix(f"{code}: ")) from refusal

    return run


def _findings(ports: SfxPorts) -> tuple[DiagnosticFindingService, Any]:
    records = bound(ports.records, "records")
    inputs = ReleasedFixtures(records, bound(ports.content_store, "content store"))
    return DiagnosticFindingService(records=records, inputs=inputs), inputs


def _portfolio(ports: SfxPorts) -> PortfolioService:
    return PortfolioService(
        records=bound(ports.records, "records"),
        findings=_findings(ports)[0],
        approvals=bound(ports.approvals, "approvals"),
    )


def _register(ports: SfxPorts) -> ScenarioRegisterBuilder:
    return ScenarioRegisterBuilder(
        records=bound(ports.records, "records"),
        connections=bound(ports.connections, "tenant connections"),
        approvals=bound(ports.integration_approvals, "integration use approvals"),
    )


def _rediagnosis(ports: SfxPorts) -> Rediagnosis:
    findings, inputs = _findings(ports)
    return Rediagnosis(
        records=bound(ports.records, "records"),
        starter=bound(ports.rediagnosis_starter, "the starter of scheduled diagnoses"),
        journal=bound(ports.suspensions, "the deployment journal").journal,
        findings=findings,
        inputs=inputs,
        clock=ports.clock,
    )


def _next_steps(ports: SfxPorts) -> NextStepService:
    return NextStepService(
        records=bound(ports.records, "records"), register=_register(ports), portfolio=_portfolio(ports)
    )


def _read_map(ports: SfxPorts, command: ReadCustomerMapCommand, context: SfxRequestContext) -> SfxResult:
    records = bound(ports.records, "records")
    drawn = CustomerMapBuilder(
        records=records,
        register=_register(ports),
        portfolio=_portfolio(ports),
        model=CustomerModelService(records=records, approvals=bound(ports.approvals, "approvals")),
        board=ports.suspensions,
    ).build(scope_of(context, command.workspace_id))
    ids = sorted({item.scenario_id for item in drawn.scenarios})
    start = 0
    if command.after_scenario_id is not None:
        if command.after_scenario_id not in ids:
            raise SfxError("sfx.validation.failed", "no such entry to continue after", pointer="/after_scenario_id")
        start = ids.index(command.after_scenario_id) + 1
    page = set(ids[start : start + command.limit])
    first = start == 0
    view = CustomerMapPageView(
        map_digest=drawn.canonical_digest,
        complete=drawn.complete,
        scenarios=tuple(item for item in drawn.scenarios if item.scenario_id in page),
        links=tuple(item for item in drawn.links if item.user_scenario_id in page),
        results=tuple(item for item in drawn.results if item.scenario_id in page),
        uncovered_needs=drawn.uncovered_needs if first else (),
        terms=drawn.terms if first else (),
        gaps=drawn.gaps if first else (),
        next_after_scenario_id=ids[start + command.limit - 1] if len(ids) > start + command.limit else None,
    )
    return view_result("sfx.read_customer_map", view.schema_version, view)


def _request(ports: SfxPorts, command: RequestRediagnosisCommand, context: SfxRequestContext) -> SfxResult:
    record = _rediagnosis(ports).request(
        scope_of(context, command.workspace_id),
        effect_ref=command.effect_ref,
        effect_scenario_id=command.effect_scenario_id,
        diagnosis_scenario_id=command.diagnosis_scenario_id,
        deployment_id=command.deployment_id,
        requested_by=actor_of(context),
    )
    return record_result("sfx.request_rediagnosis", record)


def _compare(ports: SfxPorts, command: CompareRediagnosisCommand, context: SfxRequestContext) -> SfxResult:
    record = _rediagnosis(ports).compare(
        scope_of(context, command.workspace_id),
        effect_ref=command.effect_ref,
        diagnosis_scenario_id=command.diagnosis_scenario_id,
        compared_by=actor_of(context),
    )
    return record_result("sfx.compare_rediagnosis", record)


def _read_rediagnosis(ports: SfxPorts, command: ReadRediagnosisCommand, context: SfxRequestContext) -> SfxResult:
    records = bound(ports.records, "records")
    scope = scope_of(context, command.workspace_id)
    asked = {"effect_ref": command.effect_ref, "diagnosis_scenario_id": command.diagnosis_scenario_id}
    found = [item for item in attempts(records, scope, **asked) if item.version > (command.after_version or 0)]
    page = tuple(found[: command.limit])
    view = RediagnosisView(
        history=page,
        comparison=stored_comparison(records, scope, **asked),
        next_after_version=page[-1].version if len(found) > len(page) else None,
    )
    return view_result("sfx.read_rediagnosis", view.schema_version, view)


def _list_next_steps(ports: SfxPorts, command: ListNextStepsCommand, context: SfxRequestContext) -> SfxResult:
    proposal = _next_steps(ports).propose(scope_of(context, command.workspace_id))
    found = [item for item in proposal.candidates if item.rank > (command.after_rank or 0)]
    page = tuple(found[: command.limit])
    view = NextStepPageView(
        proposal_digest=proposal.canonical_digest,
        ordering_rule=proposal.ordering_rule,
        statement=proposal.statement,
        candidates=page,
        next_after_rank=page[-1].rank if len(found) > len(page) else None,
    )
    return view_result("sfx.list_next_steps", view.schema_version, view)


def _choose(ports: SfxPorts, command: ChooseNextStepCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    decision = _next_steps(ports).choose(
        scope,
        proposal_digest=command.proposal_digest,
        opportunity_id=command.opportunity_id,
        reason=command.reason,
        approver=evidence,
        principal=principal,
        decided_at=ports.clock(),
    )
    return record_result("sfx.choose_next_step", decision)


CUSTOMER_MAP_OPERATIONS: tuple[Operation, ...] = (
    command_operation("sfx.read_customer_map", "L0", ReadCustomerMapCommand, _refusing(_read_map), writes=False),
    command_operation("sfx.request_rediagnosis", "L1", RequestRediagnosisCommand, _refusing(_request)),
    command_operation("sfx.compare_rediagnosis", "L1", CompareRediagnosisCommand, _refusing(_compare)),
    command_operation("sfx.read_rediagnosis", "L0", ReadRediagnosisCommand, _refusing(_read_rediagnosis), writes=False),
    command_operation("sfx.list_next_steps", "L0", ListNextStepsCommand, _refusing(_list_next_steps), writes=False),
    command_operation("sfx.choose_next_step", "L2", ChooseNextStepCommand, _refusing(_choose)),
)
