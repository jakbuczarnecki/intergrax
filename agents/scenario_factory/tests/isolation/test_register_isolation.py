# © Artur Czarnecki. All rights reserved.

"""SFP-S16-01 under SFP-S7-08: the register and reuse show nothing of another customer; the probe is tested."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope
from agents.scenario_factory.register import RegisterRefused, ScenarioRegisterBuilder, declare_owner
from agents.scenario_factory.tests.register.support import AT, AUTHOR, FOREIGN, SCOPE, WORK_ITEM, World

pytestmark = pytest.mark.unit

PLANTED = ("victim-payroll", "tenant-other", "9.9.9")


@pytest.fixture(params=["in_memory", "sqlite"])
def world(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[World]:
    built = World(tmp_path, request.param)
    yield built
    built.close()


class _EveryPartition(SfxArtifactStore):
    """A store without a tenant filter: lists and reads the victim's records too."""

    def __init__(self, inner: SfxArtifactStore) -> None:
        super().__init__(
            work_items=inner._work_items,
            artifacts=inner._artifacts,
            versions=inner._versions,
            publication=inner._publication,
            content=inner._content,
            decision_bindings=inner._bindings,
        )

    def workspace_artifact_ids(self, scope: SfxScope) -> tuple[str, ...]:
        return tuple(sorted({*super().workspace_artifact_ids(scope), *super().workspace_artifact_ids(FOREIGN)}))

    def current(self, scope: SfxScope, artifact_id: str, record_type: type[Any]) -> Any:
        found = super().current(scope, artifact_id, record_type)
        return found if found is not None else super().current(FOREIGN, artifact_id, record_type)


def _violations(world: World, builder: ScenarioRegisterBuilder) -> list[str]:
    """The register and every refusal about the victim's scenario, searched for the victim's data."""
    found: list[str] = []
    text = builder.build(SCOPE).model_dump_json()
    found += [f"register: {value}" for value in PLANTED if value in text]
    attacks = {
        "owner": lambda: declare_owner(
            world.records,
            SCOPE,
            scenario_id="victim-payroll",
            work_item_id=WORK_ITEM,
            customer_owner=AUTHOR,
            actor=AUTHOR,
            at=AT,
        ),
        "use": lambda: world.reuse().require_use(SCOPE, "mine", "victim-payroll", "erp", ("read_orders",)),
    }
    for name, attack in attacks.items():
        with pytest.raises(RegisterRefused) as refused:
            attack()
        # The caller's own request names the scenario; nothing beyond that may appear.
        found += [f"{name}: {value}" for value in PLANTED[1:] if value in str(refused.value)]
    return found


def _plant(world: World) -> None:
    world.scenario(SCOPE, "mine")
    world.scenario(FOREIGN, "victim-payroll", version="9.9.9")
    world.deployed(FOREIGN, "victim-payroll", version="9.9.9")
    world.qualified(FOREIGN, "victim-payroll")


def test_zero_cross_tenant_reads_through_the_register(world: World) -> None:
    world.scenario(SCOPE, "mine")
    alone = world.register()
    world.scenario(FOREIGN, "victim-payroll", version="9.9.9")
    world.deployed(FOREIGN, "victim-payroll", version="9.9.9")
    world.qualified(FOREIGN, "victim-payroll")

    assert _violations(world, world.builder()) == []
    assert world.register() == alone


def test_a_seeded_violation_is_caught_by_the_probe(world: World) -> None:
    _plant(world)
    leaking = ScenarioRegisterBuilder(
        records=_EveryPartition(world.records), connections=world.connections, approvals=world.approvals
    )

    assert "register: victim-payroll" in _violations(world, leaking)
