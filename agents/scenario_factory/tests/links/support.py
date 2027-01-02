# © Artur Czarnecki. All rights reserved.

"""Synthetic scenarios of one customer with named inputs and outputs (tests only)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.links import OfferedPort, ScenarioLink, ScenarioLinkDeclaration, confirm_links
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.tests.blueprint.support import evidence, principal
from agents.scenario_factory.tests.register.support import AT, SCOPE, World
from agents.scenario_factory.tests.test_sfx_contracts import build


def open_world(tmp_path: Path) -> Iterator[World]:
    built = World(tmp_path)
    yield built
    built.close()


def specify(
    world: World,
    scenario_id: str,
    *,
    inputs: tuple[str, ...] = ("invoice",),
    outputs: tuple[str, ...] = ("decision",),
    version: int = 1,
    scope: SfxScope = SCOPE,
    **changes: Any,
) -> c.BusinessScenarioSpecification:
    """A lifecycle at ``SPECIFIED`` and the specification the links are declared for."""
    if version == 1:
        world.state(scope, scenario_id, "SPECIFIED")
    artifact_id = sfx_artifact_id(scenario_id, "specification")
    record = build(
        c.BusinessScenarioSpecification,
        **world._envelope(scope, scenario_id, artifact_id, version=version),
        inputs=[
            {"input_id": item, "description": f"the {item}", "data_classification": "CONFIDENTIAL"} for item in inputs
        ],
        outputs=[{"output_id": item, "description": f"the {item}"} for item in outputs],
        **changes,
    )
    assert isinstance(record, c.BusinessScenarioSpecification)
    return world.put(scope, record)


def offer(output_id: str, meaning: str | None = None, kind: str = "RESULT") -> OfferedPort:
    return OfferedPort(output_id=output_id, kind=kind, meaning=meaning or f"the {output_id}")  # type: ignore[arg-type]


def use(source: str, output_id: str, input_id: str | None = "invoice", meaning: str | None = None) -> ScenarioLink:
    return ScenarioLink(
        source_scenario_id=source,
        output_id=output_id,
        kind="RESULT",
        meaning=meaning or f"the {output_id}",
        input_id=input_id,
    )


def confirm(
    world: World,
    scenario_id: str,
    *,
    offers: tuple[OfferedPort, ...] = (),
    uses: tuple[ScenarioLink, ...] = (),
    scope: SfxScope = SCOPE,
    **changes: Any,
) -> ScenarioLinkDeclaration:
    arguments: dict[str, Any] = {
        "states_no_links": not uses,
        "approver": evidence(),
        "principal": principal(),
        "at": AT,
        **changes,
    }
    return confirm_links(world.records, scope, scenario_id=scenario_id, offers=offers, uses=uses, **arguments)
