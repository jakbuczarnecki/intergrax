# © Artur Czarnecki. All rights reserved.

"""Proposals from the register and the confirmation of links by a person (SFP-S16-02)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from intergrax.contracts.collaborative_work import CollaborativePrincipal
from intergrax.contracts.human_approver import HumanApproverEvidence
from pydantic import ValidationError

from ..blueprint.approval import require_human_approver
from ..contracts import BusinessScenarioSpecification, PrincipalRef
from ..contracts.base import ArtifactVersionRef
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..register.contracts import CustomerScenarioRegister
from ..register.membership import live_scenarios
from .check import check_links
from .contracts import (
    OfferedPort,
    PortKind,
    ScenarioLink,
    ScenarioLinkDeclaration,
    UsedOutput,
)
from .dependents import declarations
from .errors import LinkRefused
from .graph import with_dependents
from .graph_record import publish_graph, read_graph
from .sources import current_declaration, declaration_id, edges_of

_WRITE_MEMBERS = {"version", "created_at", "canonical_digest"}


def propose_links(
    register: CustomerScenarioRegister, specification: BusinessScenarioSpecification
) -> tuple[ScenarioLink, ...]:
    """Every registered output that has the name of an input; deterministic, and decides nothing."""
    if (register.tenant_id, register.workspace_id) != (specification.tenant_id, specification.workspace_id):
        raise LinkRefused("sfx.links.other_customer", "the register is of another customer; build this customer's one")
    inputs = {item.input_id for item in specification.inputs}
    found = {
        (scenario.scenario_id, output.item_id): ScenarioLink(
            source_scenario_id=scenario.scenario_id,
            output_id=output.item_id,
            kind="RESULT",
            meaning=output.description,
            input_id=output.item_id,
        )
        for scenario in register.scenarios
        if scenario.scenario_id != specification.scenario_id and not scenario.retired
        for output in scenario.produces or ()
        if output.item_id in inputs
    }
    return tuple(found[key] for key in sorted(found))


def broken_by(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, offers: Sequence[OfferedPort]
) -> tuple[str, ...]:
    """Every scenario, direct and indirect, that a declaration with ``offers`` would break."""
    every = declarations(records, scope)
    offered = {port.output_id: (port.kind, port.meaning) for port in offers}
    direct = [
        user
        for user, declaration in every.items()
        if user != scenario_id
        and any(
            link.source_scenario_id == scenario_id and offered.get(link.output_id) != (link.kind, link.meaning)
            for link in declaration.uses
        )
    ]
    return tuple(item for item in with_dependents(edges_of(every), direct) if item != scenario_id)


def used_outputs(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> tuple[UsedOutput, ...]:
    """Each output others use, as they confirmed it, with everyone a change of it would affect.

    Offers that no longer hold an entry's output, kind and meaning affect its scenarios; the union
    over such entries is what ``confirm_links`` would ask the person to accept.
    """
    every = declarations(records, scope)
    users: dict[tuple[str, PortKind, str], set[str]] = {}
    for user, declaration in every.items():
        for link in declaration.uses:
            if user != scenario_id and link.source_scenario_id == scenario_id:
                users.setdefault((link.output_id, link.kind, link.meaning), set()).add(user)
    edges = edges_of(every)
    return tuple(
        UsedOutput(
            output_id=output_id,
            kind=kind,
            meaning=meaning,
            affected=tuple(item for item in with_dependents(edges, direct) if item != scenario_id),
        )
        for (output_id, kind, meaning), direct in sorted(users.items())
    )


def confirm_links(
    records: SfxArtifactStore,
    scope: SfxScope,
    *,
    scenario_id: str,
    offers: tuple[OfferedPort, ...],
    uses: tuple[ScenarioLink, ...],
    states_no_links: bool,
    approver: HumanApproverEvidence,
    principal: CollaborativePrincipal,
    at: datetime,
    accepted_dependents: tuple[str, ...] = (),
    reviewed_specification: ArtifactVersionRef | None = None,
) -> ScenarioLinkDeclaration:
    """Store the links a person confirms; ``approver`` and ``principal`` come from the door.

    A change that breaks a link is refused with the names of all dependents until the same
    person's request names exactly them in ``accepted_dependents``.
    """
    require_human_approver(approver, principal, scope.tenant_id)
    specification = records.current(scope, sfx_artifact_id(scenario_id, "specification"), BusinessScenarioSpecification)
    if specification is None:
        raise LinkRefused("sfx.links.no_specification", f"scenario {scenario_id} has no specification; store it first")
    if reviewed_specification is not None and reviewed_specification != specification.artifact_ref():
        raise LinkRefused(
            "sfx.links.stale_specification",
            f"scenario {scenario_id} is at specification version {specification.version}; read it again and confirm",
        )
    current = current_declaration(records, scope, scenario_id)
    artifact_id = declaration_id(scenario_id)
    try:
        declaration = ScenarioLinkDeclaration.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=specification.work_item_id,
            scenario_id=scenario_id,
            artifact_id=artifact_id,
            version=1 if current is None else current.version + 1,
            created_at=at.isoformat(),
            created_by=PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN"),
            specification_ref=specification.artifact_ref(),
            offers=offers,
            uses=uses,
            states_no_links=states_no_links,
        )
    except ValidationError as error:
        first = error.errors()[0]
        place = "/".join(str(part) for part in first["loc"])
        raise LinkRefused("sfx.links.invalid", f"{place}: {first['msg']}") from error
    if current is not None and current.model_dump(exclude=_WRITE_MEMBERS) == declaration.model_dump(
        exclude=_WRITE_MEMBERS
    ):
        return current
    # Read before the check: a confirmation that publishes after this makes ours lose the publication.
    graph_version, confirmed = read_graph(records, scope)
    others = tuple(item for item in live_scenarios(records, scope) if item != scenario_id)
    check_links(records, scope, specification, declaration.offers, declaration.uses, others=others, confirmed=confirmed)
    affected = broken_by(records, scope, scenario_id, declaration.offers)
    if affected and tuple(sorted(set(accepted_dependents))) != affected:
        raise LinkRefused(
            "sfx.links.breaks_dependents",
            f"this change of a declared output affects {', '.join(affected)}; "
            "accept the change by naming exactly these scenarios",
            dependents=affected,
        )
    publish_graph(
        records,
        scope,
        {**confirmed, scenario_id: frozenset(link.source_scenario_id for link in declaration.uses)},
        read_version=graph_version,
        author=declaration.created_by,
        at=at,
    )
    records.append_envelope(scope, declaration)
    return declaration
