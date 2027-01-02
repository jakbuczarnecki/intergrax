# © Artur Czarnecki. All rights reserved.

"""The blueprint gate of SFP-S16-02: a customer with other scenarios gets no blueprint without a statement."""

from __future__ import annotations

from ..contracts import BusinessScenarioSpecification
from ..contracts.base import ArtifactVersionRef
from ..persistence import SfxArtifactStore, SfxScope
from ..register.membership import live_scenarios
from .check import check_links
from .errors import LinkRefused
from .sources import current_declaration


def require_link_declaration(
    records: SfxArtifactStore, scope: SfxScope, specification: BusinessScenarioSpecification
) -> ArtifactVersionRef | None:
    """The reference the blueprint carries; ``None`` only when there is nothing to declare against.

    Which other scenarios exist comes from the register, never from the caller.
    """
    scenario_id = specification.scenario_id
    others = tuple(item for item in live_scenarios(records, scope) if item != scenario_id)
    declaration = current_declaration(records, scope, scenario_id)
    if declaration is None or declaration.specification_ref != specification.artifact_ref():
        if not others:
            return None
        raise LinkRefused(
            "sfx.links.undeclared",
            f"this customer has {len(others)} other scenarios; a person declares the links of specification "
            f"version {specification.version}, or states that there are none",
        )
    check_links(records, scope, specification, declaration.offers, declaration.uses, others=others)
    return declaration.artifact_ref()
