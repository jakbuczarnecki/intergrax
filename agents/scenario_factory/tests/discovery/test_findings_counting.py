# © Artur Czarnecki. All rights reserved.

"""SFP-S8-02: the same loss is counted once."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from agents.scenario_factory.discovery.errors import DiscoveryError
from agents.scenario_factory.discovery.finding_report import render_findings_report
from agents.scenario_factory.discovery.finding_service import FindingDraft
from agents.scenario_factory.tests.discovery.finding_support import (
    ERP_LAYOUT,
    RUN_ID,
    World,
    build_world,
    draft,
    overcharge,
    ref,
    term,
)
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> World:
    return build_world(tmp_path)


def totals(world: World) -> dict[str, str]:
    found = world.service.report(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID)
    return {item.currency: item.amount for item in found.totals}


def duplicate_payment(finding_id: str, source: str, paid: str, evidence: str) -> FindingDraft:
    factors = ("qty", "price") if source == "erp" else ("amount",)
    return draft(
        finding_id,
        "500",
        {"second": (term(source, paid, *factors),)},
        refs=(ref(source, paid), ref(source, evidence)),
        statement="Paid twice",
    )


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_the_same_payment_named_in_another_order_is_counted_once(world: World, order: tuple[int, int]) -> None:
    items = (duplicate_payment("f1", "erp", "E3", "E4"), duplicate_payment("f2", "erp", "E4", "E3"))
    for index in order:
        world.record(items[index])

    found = world.service.report(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID)

    assert totals(world) == {"EUR": "500"}
    assert [(line.finding_id, line.counted, line.counted_in) for line in found.lines] == [
        ("f1", True, "f1/second"),
        ("f2", False, "f1/second"),
    ]


def test_the_same_loss_seen_in_two_systems_is_counted_once(world: World) -> None:
    world.record(duplicate_payment("f1", "erp", "E4", "E3"))
    world.record(duplicate_payment("f2", "bank", "B2", "B1"))

    found = world.service.report(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID)

    assert totals(world) == {"EUR": "500"}
    assert "counted in f1/second" in render_findings_report(found)


def test_partly_overlapping_findings_count_each_loss_once(world: World) -> None:
    world.record(draft("f1", "15.3", {"a": overcharge("E1"), "b": overcharge("E2")}))
    world.record(draft("f2", "500.3", {"b": overcharge("E2"), "c": (term("erp", "E3", "qty", "price"),)}))

    found = world.service.report(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID)

    assert totals(world) == {"EUR": "515.3"}
    assert [(line.finding_id, line.line_id, line.counted) for line in found.lines] == [
        ("f1", "a", True),
        ("f1", "b", True),
        ("f2", "b", False),
        ("f2", "c", True),
    ]


def test_one_finding_cannot_count_the_same_item_twice(world: World) -> None:
    item = draft("f1", "1000", {"x": (term("erp", "E3", "qty", "price"),), "y": (term("bank", "B1", "amount"),)})

    with pytest.raises(DiscoveryError) as caught:
        world.record(item)
    assert caught.value.code == "sfx.finding.counted_twice"


def test_a_source_is_read_one_way_in_a_run(world: World) -> None:
    world.record(duplicate_payment("f1", "erp", "E3", "E4"))
    other = ERP_LAYOUT.model_copy(update={"identity_columns": ("line_id",)})
    item = replace(duplicate_payment("f2", "erp", "E4", "E3"), layouts=(other,))

    with pytest.raises(DiscoveryError) as caught:
        world.record(item)
    assert caught.value.code == "sfx.finding.layout_conflict"
