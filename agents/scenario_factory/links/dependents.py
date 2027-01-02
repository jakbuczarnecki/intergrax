# © Artur Czarnecki. All rights reserved.

"""Who depends on a scenario, by the confirmed declarations (SFP-S16-02)."""

from __future__ import annotations

from ..persistence import SfxArtifactStore, SfxScope
from .contracts import ScenarioLinkDeclaration
from .graph import with_dependents
from .sources import declarations_of, declared_scenarios, edges_of


def declarations(records: SfxArtifactStore, scope: SfxScope) -> dict[str, ScenarioLinkDeclaration]:
    return declarations_of(records, scope, declared_scenarios(records, scope))


def dependents_of(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> tuple[str, ...]:
    """Every scenario, direct and indirect, that uses something of ``scenario_id``."""
    every = declarations(records, scope)
    edges = edges_of(every)
    direct = [user for user, sources in edges.items() if user != scenario_id and scenario_id in sources]
    return tuple(item for item in with_dependents(edges, direct) if item != scenario_id)
