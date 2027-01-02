# © Artur Czarnecki. All rights reserved.

"""The doors of scenario links (SFP-S13-01, SFP-S16-02): propose, read, confirm.

The read names the other scenarios of the customer and what each offers, so a person can declare
links or state that there are none, both for the specification version that person saw. A link is
retired by confirming the declaration without it; there is no other removal.
"""

from __future__ import annotations

from typing import Final

from ..contracts import BusinessScenarioSpecification, SfxContractModel
from ..contracts.base import ArrayOf, ArtifactVersionRef, Identifier
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..register.build import ScenarioRegisterBuilder
from ..register.membership import live_scenarios
from ..services import commands as c
from ..services.errors import SfxError
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.reads import DEFAULT_PAGE, PageLimit, page_of
from ..services.support import command_operation, human_approver, record_result, scope_of, view_result
from .contracts import OfferedPort, ScenarioLink, ScenarioLinkDeclaration, UsedOutput
from .service import confirm_links, propose_links, used_outputs
from .sources import current_declaration, offered_by


class LinkScenarioQuery(c.ScenarioCommand):
    pass


class ReadLinksQuery(c.ScenarioCommand):
    """``after_scenario_id`` and ``limit`` page the other scenarios."""

    after_scenario_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class ConfirmLinksCommand(c.ScenarioCommand):
    #: The specification version the person saw; a newer one refuses the confirmation.
    specification_ref: ArtifactVersionRef
    offers: ArrayOf[OfferedPort]
    uses: ArrayOf[ScenarioLink]
    states_no_links: bool
    #: Exactly the scenarios a changed output would affect, once a refusal named them.
    accepted_dependents: ArrayOf[Identifier] = ()


class LinkProposalsView(SfxContractModel):
    scenario_id: Identifier
    specification_ref: ArtifactVersionRef
    proposals: ArrayOf[ScenarioLink]


class OtherScenario(SfxContractModel):
    scenario_id: Identifier
    #: The declared outputs; without a declaration those of its specification.
    offers: ArrayOf[OfferedPort]


class LinkDeclarationView(SfxContractModel):
    scenario_id: Identifier
    #: ``None``: no person has confirmed anything yet.
    declaration: ScenarioLinkDeclaration | None
    #: The current specification, which a confirmation names; ``None``: not specified yet.
    specification_ref: ArtifactVersionRef | None
    #: The declaration covers that version; otherwise publishing a design asks for a new one.
    declared_for_current: bool
    other_scenarios: ArrayOf[OtherScenario]
    next_after_scenario_id: Identifier | None
    #: What a change of this scenario's outputs would affect; not paged.
    used_outputs: ArrayOf[UsedOutput]


def _propose(ports: SfxPorts, command: LinkScenarioQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    register = ScenarioRegisterBuilder(
        records=records,
        connections=bound(ports.connections, "connections"),
        approvals=bound(ports.use_approvals, "integration use approvals"),
    ).build(scope)
    key = sfx_artifact_id(command.scenario_id, "specification")
    specification = records.current(scope, key, BusinessScenarioSpecification)
    if specification is None:
        raise SfxError("sfx.links.no_specification", "the scenario has no specification; store it first")
    view = LinkProposalsView(
        scenario_id=command.scenario_id,
        specification_ref=specification.artifact_ref(),
        proposals=propose_links(register, specification),
    )
    return view_result("sfx.links_propose", "sfx.link_proposals_view.v1", view)


def _read(ports: SfxPorts, command: ReadLinksQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    declaration = current_declaration(records, scope, command.scenario_id)
    key = sfx_artifact_id(command.scenario_id, "specification")
    specification = records.current(scope, key, BusinessScenarioSpecification)
    reference = None if specification is None else specification.artifact_ref()
    after = command.after_scenario_id or ""
    others = [item for item in live_scenarios(records, scope) if item != command.scenario_id and item > after]
    page, last = page_of(others, command.limit)
    view = LinkDeclarationView(
        scenario_id=command.scenario_id,
        declaration=declaration,
        specification_ref=reference,
        declared_for_current=declaration is not None and declaration.specification_ref == reference,
        other_scenarios=tuple(_other(records, scope, item) for item in page),
        next_after_scenario_id=last,
        used_outputs=used_outputs(records, scope, command.scenario_id),
    )
    return view_result("sfx.links_read", "sfx.link_declaration_view.v1", view)


def _other(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> OtherScenario:
    offers = offered_by(records, scope, scenario_id, current_declaration(records, scope, scenario_id))
    return OtherScenario(scenario_id=scenario_id, offers=tuple(offers[key] for key in sorted(offers)))


def _confirm(ports: SfxPorts, command: ConfirmLinksCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    declaration = confirm_links(
        bound(ports.records, "records"),
        scope,
        scenario_id=command.scenario_id,
        offers=tuple(command.offers),
        uses=tuple(command.uses),
        states_no_links=command.states_no_links,
        approver=evidence,
        principal=principal,
        at=ports.clock(),
        accepted_dependents=tuple(command.accepted_dependents),
        reviewed_specification=command.specification_ref,
    )
    return record_result("sfx.links_confirm", declaration)


LINK_OPERATIONS: Final = (
    command_operation("sfx.links_propose", "L0", LinkScenarioQuery, _propose, writes=False),
    command_operation("sfx.links_read", "L0", ReadLinksQuery, _read, writes=False),
    command_operation("sfx.links_confirm", "L2", ConfirmLinksCommand, _confirm),
)
