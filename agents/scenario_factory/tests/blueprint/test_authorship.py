# © Artur Czarnecki. All rights reserved.

"""Whose hand is in a design: exactly the versions a person decides on (OD-SFX-18)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import blueprint_contributors
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope
from agents.scenario_factory.tests.blueprint.support import composed

pytestmark = pytest.mark.unit


class _History:
    """Three versions of each artifact, every one by another person."""

    def history(self, _scope: SfxScope, artifact_id: str, _model: type) -> tuple[Any, ...]:
        kind = "design" if artifact_id == "bp-1" else "requirements"
        return tuple(
            SimpleNamespace(
                version=number,
                created_by=c.PrincipalRef(principal_id=f"{kind}-{number}", actor_kind="HUMAN"),
            )
            for number in (1, 2, 3)
        )

    def require_reference(self, _scope: SfxScope, _scenario_id: str, ref: c.ArtifactVersionRef) -> Any:
        return SimpleNamespace(created_by_principal_id=f"requirements-{ref.version}")


def _contributors(blueprint: c.ScenarioBlueprint) -> set[str]:
    people = blueprint_contributors(cast(SfxArtifactStore, _History()), SfxScope("t", "w"), blueprint)
    return {person.principal_id for person in people}


def test_an_author_of_a_later_version_is_no_contributor_of_an_earlier_one() -> None:
    first = composed().blueprint
    assert (first.version, first.specification_ref.version) == (1, 1)

    assert _contributors(first) == {"design-1", "requirements-1"}


def test_every_earlier_author_stays_a_contributor() -> None:
    second = composed(previous=composed().blueprint).blueprint
    assert second.version == 2

    assert _contributors(second) == {"design-1", "design-2", "requirements-1"}
