# © Artur Czarnecki. All rights reserved.

"""Doors of the opportunity portfolio: list, decide, and open the scenario of an accepted one (SFP-S13-01).

Taking a diagnostic run into the portfolio stays internal: it is the follow-up of a recorded run.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from ..contracts import Identifier, SfxContractModel
from ..contracts.base import ArrayOf, DataClassification, NonNegativeInt
from ..discovery.finding_service import DiagnosticFindingService
from ..portfolio import OpportunityBuildEntry, PortfolioEntry, PortfolioService
from ..portfolio.contracts import Choice
from ..testplan import CaseInput
from . import commands as c
from .errors import SfxError
from .layer import SfxResult
from .policy import SfxRequestContext
from .portfolio_described import OpportunityDescription, describe
from .ports import SfxPorts, bound
from .reads import DEFAULT_PAGE, PageLimit
from .support import Operation, command_operation, human_approver, record_result, scope_of, view_result


class ListOpportunitiesCommand(c.Command):
    #: The last opportunity id of the previous page; the list is ordered by id.
    after_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class DecideOpportunityCommand(c.Command):
    opportunity_id: Identifier
    choice: Choice
    reason: c.Reason


class OpenOpportunityScenarioCommand(c.Command):
    """What the diagnosis cannot know about the new scenario."""

    opportunity_id: Identifier
    language: str
    domain: str
    business_objective: str
    data_classification: DataClassification


class OpportunityPageView(SfxContractModel):
    schema_version: str = "sfx.opportunity_page.v1"
    entries: ArrayOf[PortfolioEntry]
    hypotheses_not_listed: NonNegativeInt
    statement: str
    next_after_id: Identifier | None
    #: One per entry of this page, in the same order.
    described: ArrayOf[OpportunityDescription]


class _NoRunData:
    """Listing and deciding read stored records only; reading run data here is a wiring fault."""

    def resolve(
        self, *, tenant_id: str, workspace_id: str, scenario_id: str, fixture_refs: Collection[str]
    ) -> Mapping[str, CaseInput]:
        raise SfxError("sfx.port.unbound", "no implementation of run data is composed into this host")


def _findings(ports: SfxPorts) -> DiagnosticFindingService:
    return DiagnosticFindingService(records=bound(ports.records, "records"), inputs=_NoRunData())


def _portfolio(ports: SfxPorts) -> PortfolioService:
    return PortfolioService(
        records=bound(ports.records, "records"),
        findings=_findings(ports),
        approvals=bound(ports.approvals, "approvals"),
    )


def _list(ports: SfxPorts, command: ListOpportunitiesCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    portfolio = _portfolio(ports).rebuild(scope)
    ids = [item.opportunity_id for item in portfolio.entries]
    start = 0
    if command.after_id is not None:
        if command.after_id not in ids:
            raise SfxError("sfx.validation.failed", "no such entry to continue after", pointer="/after_id")
        start = ids.index(command.after_id) + 1
    end = start + command.limit
    view = OpportunityPageView(
        entries=portfolio.entries[start:end],
        hypotheses_not_listed=portfolio.hypotheses_not_listed,
        statement=portfolio.statement,
        next_after_id=ids[end - 1] if len(ids) > end else None,
        described=describe(
            bound(ports.records, "records"), _findings(ports), scope, tuple(portfolio.entries[start:end])
        ),
    )
    return view_result("sfx.list_opportunities", view.schema_version, view)


def _decide(ports: SfxPorts, command: DecideOpportunityCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    decision = _portfolio(ports).decide(
        scope,
        opportunity_id=command.opportunity_id,
        choice=command.choice,
        reason=command.reason,
        approver=evidence,
        principal=principal,
        decided_at=ports.clock(),
    )
    return record_result("sfx.decide_opportunity", decision)


def _open_scenario(ports: SfxPorts, command: OpenOpportunityScenarioCommand, context: SfxRequestContext) -> SfxResult:
    # Imported here: the build opens the scenario through the service layer that holds this operation.
    from .opportunity_build import OpportunityBuildOrder, open_scenario_from_opportunity

    order = OpportunityBuildOrder(
        opportunity_id=command.opportunity_id,
        language=command.language,
        domain=command.domain,
        business_objective=command.business_objective,
        data_classification=command.data_classification,
    )
    build: OpportunityBuildEntry = open_scenario_from_opportunity(ports, _portfolio(ports), order, context)
    return record_result("sfx.open_opportunity_scenario", build)


PORTFOLIO_OPERATIONS: tuple[Operation, ...] = (
    command_operation("sfx.list_opportunities", "L0", ListOpportunitiesCommand, _list, writes=False),
    command_operation("sfx.decide_opportunity", "L2", DecideOpportunityCommand, _decide),
    command_operation("sfx.open_opportunity_scenario", "L1", OpenOpportunityScenarioCommand, _open_scenario),
)
