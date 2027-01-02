# © Artur Czarnecki. All rights reserved.

"""What the links are checked against: the register's scenarios and their stored records."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from ..contracts import BusinessScenarioSpecification
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import LINK_DECLARATION_KIND
from ..register.sources import UNREADABLE
from .contracts import OfferedPort, ScenarioLinkDeclaration
from .errors import LinkRefused
from .graph import Edges

#: The artifact kind under which the product path stores a specification.
_SPECIFICATION_KIND = "specification"


def declaration_id(scenario_id: str) -> str:
    return sfx_artifact_id(scenario_id, LINK_DECLARATION_KIND)


def _read[T](scenario_id: str, load: Callable[[], T]) -> T:
    try:
        return load()
    except UNREADABLE as error:
        raise LinkRefused(
            "sfx.links.source_unreadable", f"a record of scenario {scenario_id} cannot be read; restore it first"
        ) from error


def current_declaration(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> ScenarioLinkDeclaration | None:
    key = declaration_id(scenario_id)
    return _read(scenario_id, lambda: records.current(scope, key, ScenarioLinkDeclaration))


def declarations_of(
    records: SfxArtifactStore, scope: SfxScope, scenario_ids: Iterable[str]
) -> dict[str, ScenarioLinkDeclaration]:
    found = {scenario_id: current_declaration(records, scope, scenario_id) for scenario_id in scenario_ids}
    return {scenario_id: item for scenario_id, item in found.items() if item is not None}


def edges_of(declarations: dict[str, ScenarioLinkDeclaration]) -> Edges:
    return {
        scenario_id: frozenset(link.source_scenario_id for link in item.uses)
        for scenario_id, item in declarations.items()
    }


def declared_scenarios(records: SfxArtifactStore, scope: SfxScope) -> tuple[str, ...]:
    """Every scenario that has a declaration, retired ones too: a change names everyone who declared a use."""
    suffix = declaration_id("x").removeprefix("sfx:x")
    return tuple(key.split(":")[1] for key in records.workspace_artifact_ids(scope) if key.endswith(suffix))


def offered_by(
    records: SfxArtifactStore,
    scope: SfxScope,
    scenario_id: str,
    declaration: ScenarioLinkDeclaration | None,
) -> dict[str, OfferedPort]:
    """The declared outputs; a scenario without a declaration offers the outputs of its specification."""
    if declaration is not None:
        return {port.output_id: port for port in declaration.offers}
    key = sfx_artifact_id(scenario_id, _SPECIFICATION_KIND)
    specification = _read(scenario_id, lambda: records.current(scope, key, BusinessScenarioSpecification))
    if specification is None:
        return {}
    return {
        item.output_id: OfferedPort(output_id=item.output_id, kind="RESULT", meaning=item.description)
        for item in specification.outputs
    }
