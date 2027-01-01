# © Artur Czarnecki. All rights reserved.

"""SFP-S15-02: every listed scenario has a record in the factory."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.scenario_factory.canonical import parse_json_strict
from agents.scenario_factory.takeover import scenario_list as s
from agents.scenario_factory.takeover.records import REQUIRED_GROUPS, ScenarioTakeoverRecord

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[4]
_ROWS = [row for row in s.load_list(_REPO / s.LIST_FILE).rows if row.disposition != "LEFT_OUT"]


def test_twenty_one_scenarios_are_included() -> None:
    assert len(_ROWS) == 21


@pytest.mark.parametrize("row", _ROWS, ids=lambda row: row.path.rsplit("/", 1)[-1])
def test_the_record_of_each_scenario_is_intact_sourced_and_asks(row: s.ScenarioRow) -> None:
    assert row.factory_record is not None
    assert s.record_problem(_REPO, row) is None
    data = parse_json_strict((_REPO / row.factory_record).read_bytes())
    record = ScenarioTakeoverRecord.model_validate(data).verify_digest()

    assert {source.origin for source in record.sources} == set(row.description_sources)
    assert all(source.origin.endswith(".md") for source in record.sources)
    stated = {item.group for item in record.statements}
    assert {item.group for item in record.open_questions} == set(REQUIRED_GROUPS) - stated
    assert record.given_by.principal_id
    assert record.capability_match == "NOT_MEASURED"
