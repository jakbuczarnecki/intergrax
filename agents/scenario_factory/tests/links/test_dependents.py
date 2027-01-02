# © Artur Czarnecki. All rights reserved.

"""SFP-S16-02: retiring or suspending names every dependent first; concurrent confirmations close no circle."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.catalog import CatalogError, ScenarioCatalog
from agents.scenario_factory.links import LinkRefused, dependents_of, service
from agents.scenario_factory.links.contracts import ScenarioLinkDeclaration
from agents.scenario_factory.persistence import sfx_artifact_id
from agents.scenario_factory.persistence.scope import CATALOG_WORK_ITEM
from agents.scenario_factory.tests.links.support import confirm, offer, specify, use
from agents.scenario_factory.tests.ref1_fixtures import build
from agents.scenario_factory.tests.register.support import AT, AUTHOR, SCOPE, World

pytestmark = pytest.mark.unit


def _chain(world: World) -> None:
    """``scn-b`` uses ``scn-a``; ``scn-c`` uses ``scn-b``."""
    specify(world, "scn-a", outputs=("invoice",))
    specify(world, "scn-b", outputs=("invoice",))
    specify(world, "scn-c")
    confirm(world, "scn-a", offers=(offer("invoice"),))
    confirm(world, "scn-b", offers=(offer("invoice"),), uses=(use("scn-a", "invoice"),))
    confirm(world, "scn-c", uses=(use("scn-b", "invoice"),))


def _retire(world: World, scenario_id: str, *, accepted: tuple[str, ...] = (), state: str = "retired") -> object:
    return ScenarioCatalog(world.records).set_listing_state(
        SCOPE,
        package_id=f"pkg.{scenario_id}",
        package_version="1.0.0",
        state=state,  # type: ignore[arg-type]
        reason="replaced",
        replacement_package_id=None,
        actor=c.PrincipalRef(principal_id=AUTHOR.principal_id, actor_kind="HUMAN"),
        at=AT,
        accepted_dependents=accepted,
    )


def _listed(world: World, scenario_id: str, version: str = "1.0.0") -> None:
    artifact_id = sfx_artifact_id(scenario_id, "catalog-entry", version.replace(".", "-"))
    entry = world.records.current_version_number(SCOPE, artifact_id)
    assert entry == 0
    record = build(
        c.ScenarioCatalogEntry,
        **world._envelope(SCOPE, scenario_id, artifact_id, work_item_id=CATALOG_WORK_ITEM),
        scenario_work_item_id="wi-1",
        package_id=f"pkg.{scenario_id}",
        package_version=version,
        listing_state="listed",
        deprecation=None,
        qualification_record_ref=None,
    )
    world.put(SCOPE, record)


def test_retiring_names_every_dependent_before_it_is_accepted(world: World) -> None:
    _chain(world)
    _listed(world, "scn-a")

    assert dependents_of(world.records, SCOPE, "scn-a") == ("scn-b", "scn-c")
    for accepted in ((), ("scn-b",), ("scn-b", "scn-c", "scn-x")):
        with pytest.raises(CatalogError) as refused:
            _retire(world, "scn-a", accepted=accepted)
        assert refused.value.code == "sfx.catalog.dependents"
        assert "scn-b, scn-c" in refused.value.message
    entry = ScenarioCatalog(world.records).lookup(SCOPE, "pkg.scn-a", "1.0.0")
    assert entry is not None and entry.listing_state == "listed"

    _retire(world, "scn-a", accepted=("scn-c", "scn-b"))
    entry = ScenarioCatalog(world.records).lookup(SCOPE, "pkg.scn-a", "1.0.0")
    assert entry is not None and entry.listing_state == "retired"


def test_deprecating_or_retiring_one_of_two_versions_asks_nothing(world: World) -> None:
    _chain(world)
    _listed(world, "scn-a")
    _listed(world, "scn-a", "2.0.0")

    _retire(world, "scn-a")  # version 2.0.0 stays, so the scenario is not retired
    ScenarioCatalog(world.records).set_listing_state(
        SCOPE,
        package_id="pkg.scn-a",
        package_version="2.0.0",
        state="deprecated",
        reason="old",
        replacement_package_id=None,
        actor=AUTHOR,
        at=AT,
    )


def _interleave(world: World, monkeypatch: pytest.MonkeyPatch, other: Callable[[], Any], *, after_mark: bool) -> None:
    """Run ``other`` once inside a confirmation, before or after it published the link graph."""
    done: list[bool] = []

    def once() -> None:
        if not done:
            done.append(True)
            other()

    if after_mark:
        original_append = world.records.append_envelope

        def append(scope: Any, record: Any) -> None:
            if isinstance(record, ScenarioLinkDeclaration):
                once()
            original_append(scope, record)

        monkeypatch.setattr(world.records, "append_envelope", append)
    else:
        original_publish = service.publish_graph

        def publish(*arguments: Any, **options: Any) -> None:
            once()
            original_publish(*arguments, **options)

        monkeypatch.setattr(service, "publish_graph", publish)


@pytest.mark.parametrize(("after_mark", "code"), [(False, "sfx.links.concurrent"), (True, "sfx.links.circle")])
def test_two_confirmations_at_once_cannot_close_a_circle(
    world: World, monkeypatch: pytest.MonkeyPatch, after_mark: bool, code: str
) -> None:
    specify(world, "scn-a", outputs=("invoice",))
    specify(world, "scn-b", outputs=("invoice",))
    refusals: list[str] = []

    def first() -> None:
        confirm(world, "scn-a", offers=(offer("invoice"),), uses=(use("scn-b", "invoice"),))

    def second() -> None:
        try:
            confirm(world, "scn-b", offers=(offer("invoice"),), uses=(use("scn-a", "invoice"),))
        except LinkRefused as refused:
            refusals.append(refused.code)

    _interleave(world, monkeypatch, second, after_mark=after_mark)
    try:
        first()
    except LinkRefused as refused:
        refusals.append(refused.code)

    assert refusals == [code]
    assert dependents_of(world.records, SCOPE, "scn-a") == () or dependents_of(world.records, SCOPE, "scn-b") == ()
