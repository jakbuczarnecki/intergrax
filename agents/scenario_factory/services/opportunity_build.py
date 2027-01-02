# © Artur Czarnecki. All rights reserved.

"""From an accepted opportunity into scenario building (SFP-S8-09), over the existing intake path.

The new scenario is opened and its discovery started through the service layer. What the diagnosis
knows (problem, evidence references, amounts with their basis, customer scope) is added as ``INFERRED``
facts that a person confirms with ``sfx.confirm_assumption``. No approval is copied and nothing is built.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from agents.scenario_factory.contracts import BusinessProblemStatement
from agents.scenario_factory.contracts.base import DataClassification
from agents.scenario_factory.discovery.findings import DiagnosticFinding
from agents.scenario_factory.discovery.interview import add_proposals
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import OPPORTUNITY_BUILD_KIND
from agents.scenario_factory.portfolio.contracts import OpportunityBuildEntry, OpportunityDecision, PortfolioEntry
from agents.scenario_factory.portfolio.service import NOT_A_VALUE_CLAIM, PortfolioService

from . import commands as c
from .access import require_member
from .errors import SfxError, SfxPolicyError
from .operations import SERVICE_CATALOG, build_service_layer
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .product import DISCOVERY_KIND, current_problem
from .support import actor_of, scope_of

PROPOSAL_PREFIX = "proposal."
MAX_PROBLEM = 20000
MAX_EVIDENCE = 20


@dataclass(frozen=True, slots=True)
class OpportunityBuildOrder:
    """What the diagnosis cannot know about the new scenario; the caller states it."""

    opportunity_id: str
    language: str
    domain: str
    business_objective: str
    data_classification: DataClassification


def open_scenario_from_opportunity(
    ports: SfxPorts, portfolio: PortfolioService, order: OpportunityBuildOrder, context: SfxRequestContext
) -> OpportunityBuildEntry:
    """Open the scenario that answers an accepted opportunity; a repeated call returns the same one."""
    require_member(ports, SERVICE_CATALOG.get("sfx.open_scenario"), context)
    if context.actor_kind != "HUMAN":
        raise SfxPolicyError("sfx.policy.person_required", "only a person takes an opportunity into building")
    assert context.workspace_id is not None  # require_member refuses a request without a workspace
    scope = scope_of(context, context.workspace_id)
    decision = portfolio.require_accepted(scope, order.opportunity_id)
    found = portfolio.entry(scope, order.opportunity_id)
    if found.changed_since_decision:
        raise SfxError(
            "sfx.portfolio.superseded",
            f"the amounts of {order.opportunity_id} changed after the decision; ask a person to decide again",
        )
    existing = portfolio.build_of(scope, found)
    if existing is not None:
        return existing
    findings = portfolio.findings_of(scope, found)
    return _open(ports, portfolio, order, context, scope, found, decision, findings)


def _open(
    ports: SfxPorts,
    portfolio: PortfolioService,
    order: OpportunityBuildOrder,
    context: SfxRequestContext,
    scope: SfxScope,
    found: PortfolioEntry,
    decision: OpportunityDecision,
    findings: Sequence[DiagnosticFinding],
) -> OpportunityBuildEntry:
    # The ids follow from the opportunity, so an interrupted call continues the same work item.
    scenario_id = f"scenario-{found.opportunity_id}"
    work_item_id = f"work-{found.opportunity_id}"
    statements = "\n".join(dict.fromkeys(finding.statement for finding in findings))
    layer = build_service_layer(ports)
    opening = c.OpenScenarioCommand(
        workspace_id=scope.workspace_id,
        scenario_id=scenario_id,
        work_item_id=work_item_id,
        problem_text_untrusted=f"Losses found by diagnosis:\n{statements}"[:MAX_PROBLEM],
        language=order.language,
        domain=order.domain,
        business_objective=order.business_objective,
        data_classification=order.data_classification,
    )
    layer.invoke("sfx.open_scenario", opening.model_dump_json().encode(), context)
    problem = current_problem(ports, scope, scenario_id)
    _prefill(ports, context, scope, problem, found, findings, statements)
    build = OpportunityBuildEntry.sealed(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        work_item_id=work_item_id,
        scenario_id=scenario_id,
        artifact_id=sfx_artifact_id(scenario_id, OPPORTUNITY_BUILD_KIND),
        version=1,
        created_at=ports.clock().isoformat(),
        created_by=actor_of(context),
        opportunity_id=found.opportunity_id,
        decision_ref=decision.artifact_ref(),
        loss_keys=found.loss_keys,
        amounts=decision.amounts,
        findings=found.findings,
        problem_statement_ref=problem.artifact_ref(),
    )
    portfolio.record_build(scope, build)
    return build


def _prefill(
    ports: SfxPorts,
    context: SfxRequestContext,
    scope: SfxScope,
    problem: BusinessProblemStatement,
    found: PortfolioEntry,
    findings: Sequence[DiagnosticFinding],
    statements: str,
) -> None:
    stored = bound(ports.discovery_records, "discovery records")
    artifact_id = sfx_artifact_id(problem.scenario_id, DISCOVERY_KIND)
    keys = {"tenant_id": scope.tenant_id, "workspace_id": scope.workspace_id, "artifact_id": artifact_id}
    record = stored.load_discovery(**keys)
    if record is None:
        start = c.DiscoveryTurnCommand(workspace_id=scope.workspace_id, scenario_id=problem.scenario_id, action="START")
        build_service_layer(ports).invoke("sfx.discovery_turn", start.model_dump_json().encode(), context)
        record = stored.load_discovery(**keys)
    if record is None:
        raise SfxError("sfx.persistence.not_found", "discovery did not start; run the call again")
    if any(fact.fact_id.startswith(PROPOSAL_PREFIX) for fact in record.inferred_facts):
        return
    stored.append_discovery(
        add_proposals(
            scope,
            problem,
            record,
            proposals=_proposals(scope, found, findings, statements),
            proposed_by=actor_of(context),
            created_at=ports.clock().isoformat(),
        )
    )


def _proposals(
    scope: SfxScope, found: PortfolioEntry, findings: Sequence[DiagnosticFinding], statements: str
) -> dict[str, str]:
    runs = ", ".join(sorted({item.run_id for item in found.findings}))
    proposals = {f"{PROPOSAL_PREFIX}problem": f"The problem to solve: {statements}"}
    evidence = [
        f"Evidence: finding {item.finding_id} of diagnostic run {item.run_id} (scenario {item.scenario_id}), "
        f"line {item.line_id}, digest {item.finding_digest}"
        for item in found.findings
    ]
    for number, text in enumerate(evidence[:MAX_EVIDENCE], start=1):
        proposals[f"{PROPOSAL_PREFIX}evidence-{number}"] = text
    if len(evidence) > MAX_EVIDENCE:
        proposals[f"{PROPOSAL_PREFIX}evidence-more"] = (
            f"{len(evidence) - MAX_EVIDENCE} more evidence references are in the build entry of this scenario"
        )
    for item in found.amounts:
        proposals[f"{PROPOSAL_PREFIX}amount-{item.currency}"] = (
            f"Loss {item.amount} {item.currency}. Basis: recomputed from the data of diagnostic runs {runs}. "
            f"{NOT_A_VALUE_CLAIM}"
        )
    owners = ", ".join(sorted({finding.owner for finding in findings}))
    proposals[f"{PROPOSAL_PREFIX}customer-scope"] = (
        f"Customer scope: tenant {scope.tenant_id}, workspace {scope.workspace_id}; process owners: {owners}"
    )
    return proposals
