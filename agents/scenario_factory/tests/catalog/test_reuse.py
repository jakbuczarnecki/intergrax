# © Artur Czarnecki. All rights reserved.

"""Clone: a new draft with lineage that inherits no authority and never crosses a tenant."""

from __future__ import annotations

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.catalog import CatalogError, ScenarioCatalog, ScenarioCloneLineage, ScenarioReuse
from agents.scenario_factory.persistence import LifecycleStore, SfxArtifactStore, SfxConflict
from agents.scenario_factory.persistence.scope import require_scenario_artifact
from agents.scenario_factory.tests.catalog.support import ACTOR, FOREIGN, SCOPE, World, later
from agents.scenario_factory.tests.catalog.test_catalog import list_ref1


def clone(world: World, scope: object = SCOPE, **overrides: object):
    entry = list_ref1_entry(world)
    arguments: dict[str, object] = {
        "package_id": entry.package_id,
        "package_version": entry.package_version,
        "scenario_id": "ref1-copy",
        "work_item_id": "wi-copy",
        "door": "STUDIO",
        "actor": ACTOR,
        "at": later(2),
        **overrides,
    }
    return ScenarioReuse(world.records, ScenarioCatalog(world.records)).clone(scope, **arguments)  # type: ignore[arg-type]


def list_ref1_entry(world: World) -> c.ScenarioCatalogEntry:
    return ScenarioCatalog(world.records).entries(SCOPE, include_retired=True)[0]


def listed_world() -> World:
    world = World()
    list_ref1(world, world.chain())
    return world


def test_a_clone_is_a_draft_with_recorded_lineage() -> None:
    world = listed_world()
    cloned = clone(world)
    assert cloned.lifecycle.to == "DRAFT" and cloned.lifecycle.from_state is None
    assert cloned.lineage.source_scenario_id == "ref1"
    assert cloned.lineage.problem_ref == cloned.problem.artifact_ref()
    assert cloned.problem.scenario_id == "ref1-copy"
    assert LifecycleStore(world.records).history(SCOPE, "ref1-copy") == (cloned.lifecycle,)


def test_a_clone_inherits_no_approval_verdict_qualification_champion_or_secret() -> None:
    world = listed_world()
    clone(world)
    kinds = {
        require_scenario_artifact("ref1-copy", artifact_id)
        for artifact_id in world.records.artifact_ids(SCOPE, "wi-copy")
    }
    assert kinds == {"problem-statement", "clone-lineage", "lifecycle"}


def test_a_clone_never_crosses_a_tenant() -> None:
    world = listed_world()
    with pytest.raises(CatalogError, match="not_found"):
        clone(world, scope=FOREIGN)


@pytest.mark.parametrize("overrides", [{"scenario_id": "ref1"}, {"work_item_id": "sfx-catalog"}])
def test_a_clone_needs_a_new_scenario(overrides: dict[str, object]) -> None:
    with pytest.raises(CatalogError, match="not_new"):
        clone(listed_world(), **overrides)


def test_a_clone_does_not_write_into_an_existing_work_item() -> None:
    with pytest.raises(SfxConflict):
        clone(listed_world(), work_item_id="wi-1")


def test_a_repeated_clone_finishes_the_interrupted_one(monkeypatch: pytest.MonkeyPatch) -> None:
    world = listed_world()
    append = LifecycleStore.append
    pending = [True]

    def interrupted(self: LifecycleStore, *arguments: object) -> None:
        if pending:
            pending.clear()
            raise ConnectionError("the process dies before the lifecycle record")
        append(self, *arguments)  # type: ignore[arg-type]

    monkeypatch.setattr(LifecycleStore, "append", interrupted)
    with pytest.raises(ConnectionError):
        clone(world)

    cloned = clone(world)

    assert LifecycleStore(world.records).history(SCOPE, "ref1-copy") == (cloned.lifecycle,)
    assert cloned.lineage.problem_ref == cloned.problem.artifact_ref()


def test_the_same_clone_again_returns_the_stored_one() -> None:
    world = listed_world()
    first = clone(world)

    assert clone(world) == first
    assert LifecycleStore(world.records).history(SCOPE, "ref1-copy") == (first.lifecycle,)


def retire(world: World) -> None:
    entry = list_ref1_entry(world)
    ScenarioCatalog(world.records).set_listing_state(
        SCOPE,
        package_id=entry.package_id,
        package_version=entry.package_version,
        state="retired",
        reason="replaced",
        replacement_package_id=None,
        actor=ACTOR,
        at=later(3),
    )


def test_a_clone_is_returned_again_after_its_package_was_retired() -> None:
    world = listed_world()
    first = clone(world)
    retire(world)

    assert clone(world) == first
    with pytest.raises(CatalogError, match="retired"):
        clone(world, scenario_id="ref1-other", work_item_id="wi-other")
    with pytest.raises(CatalogError, match="retired"):
        clone(world, actor=c.PrincipalRef(principal_id="user-other", actor_kind="HUMAN"))


def test_a_clone_interrupted_before_its_lineage_is_not_finished_from_a_retired_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = listed_world()
    append = SfxArtifactStore.append_envelope

    def interrupted(self: SfxArtifactStore, scope: object, record: object) -> None:
        if isinstance(record, ScenarioCloneLineage):
            raise ConnectionError("the process dies before the lineage")
        append(self, scope, record)  # type: ignore[arg-type]

    monkeypatch.setattr(SfxArtifactStore, "append_envelope", interrupted)
    with pytest.raises(ConnectionError):
        clone(world)
    monkeypatch.undo()
    retire(world)

    with pytest.raises(CatalogError, match="retired"):
        clone(world)
    assert ScenarioReuse(world.records, ScenarioCatalog(world.records)).lineage(SCOPE, "ref1-copy") is None


def interrupted_before_the_problem(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test double of a process that dies after the work item is created."""
    append = SfxArtifactStore.append_envelope
    pending = [True]

    def interrupted(self: SfxArtifactStore, *arguments: object) -> None:
        if pending:
            pending.clear()
            raise ConnectionError("the process dies before the problem statement")
        append(self, *arguments)  # type: ignore[arg-type]

    monkeypatch.setattr(SfxArtifactStore, "append_envelope", interrupted)
    with pytest.raises(ConnectionError):
        clone(world)
    assert world.records.artifact_ids(SCOPE, "wi-copy") == ()


def test_the_same_actor_finishes_a_clone_interrupted_after_the_work_item(monkeypatch: pytest.MonkeyPatch) -> None:
    world = listed_world()
    interrupted_before_the_problem(world, monkeypatch)

    cloned = clone(world)

    assert LifecycleStore(world.records).history(SCOPE, "ref1-copy") == (cloned.lifecycle,)
    assert cloned.problem.work_item_id == "wi-copy"


def test_another_actor_does_not_take_over_an_interrupted_clone(monkeypatch: pytest.MonkeyPatch) -> None:
    world = listed_world()
    interrupted_before_the_problem(world, monkeypatch)
    other = c.PrincipalRef(principal_id="user-other", actor_kind="HUMAN")

    with pytest.raises(SfxConflict):
        clone(world, actor=other)
    assert world.records.artifact_ids(SCOPE, "wi-copy") == ()


def test_a_clone_interrupted_for_another_request_is_not_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    world = listed_world()
    interrupted_before_the_problem(world, monkeypatch)

    with pytest.raises(SfxConflict):
        clone(world, scenario_id="ref1-other")
    assert world.records.artifact_ids(SCOPE, "wi-copy") == ()


def test_a_work_item_that_holds_records_takes_no_second_clone() -> None:
    world = listed_world()
    clone(world)
    held = world.records.artifact_ids(SCOPE, "wi-copy")

    with pytest.raises(SfxConflict):
        clone(world, scenario_id="ref1-other")
    assert world.records.artifact_ids(SCOPE, "wi-copy") == held


def test_a_named_work_item_of_the_same_actor_is_not_an_interrupted_clone() -> None:
    world = listed_world()
    world.records.open_scenario(
        SCOPE, work_item_id="wi-copy", principal_id=ACTOR.principal_id, at=later(1), title="opened by hand"
    )

    with pytest.raises(SfxConflict):
        clone(world)
