# © Artur Czarnecki. All rights reserved.

"""The phase B portfolio map stays complete against the specification and the tree."""

from __future__ import annotations

import csv
import re

import pytest
from tests.unit.docs.public_link_integrity import REPO_ROOT

pytestmark = pytest.mark.unit

SPECIFICATION = (
    REPO_ROOT / "docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md"
)
PORTFOLIO = REPO_ROOT / "docs/project/maintainers/qualification/intelligence_x/II_PHASE_B_PORTFOLIO.csv"

COLUMNS = ["task", "clause_id", "clause", "evidence_kind", "tests", "command_group", "needs", "state", "note"]
STATES = frozenset({"TEST_EXISTS", "PARTIAL", "MISSING", "NOT_A_TEST"})
NEEDS = frozenset({"none", "live model", "PostgreSQL", "sealed population", "second process", "independent reviewer"})
DECISION_ID = re.compile(r"DEC-\d+|U-\d+|GATE-II-[A-Z]+|ENV-QUALIFIED|IIS-W0-08")
TASK_HEADING = re.compile(r"^#{2,6} .*?\b(IIS-W[1-8]-\d{2})\b", re.MULTILINE)


def _rows() -> list[dict[str, str]]:
    with PORTFOLIO.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == COLUMNS
        return list(reader)


def _values(cell: str) -> list[str]:
    return [value for value in cell.split("; ") if value]


def test_every_specified_task_is_mapped() -> None:
    specified = set(TASK_HEADING.findall(SPECIFICATION.read_text(encoding="utf-8")))
    assert {task[4:6] for task in specified} == {f"W{wave}" for wave in range(1, 9)}
    assert {row["task"] for row in _rows()} == specified


def test_clause_rows_are_unique() -> None:
    keys = [(row["task"], row["clause_id"]) for row in _rows()]
    assert len(keys) == len(set(keys))


def test_states_and_needs_come_from_the_closed_sets() -> None:
    for row in _rows():
        key = (row["task"], row["clause_id"])
        assert row["state"] in STATES, key
        needs = _values(row["needs"])
        assert needs, key
        assert all(need in NEEDS or DECISION_ID.fullmatch(need) for need in needs), key


def test_named_tests_exist() -> None:
    for row in _rows():
        for reference in _values(row["tests"]):
            file_name, _, node = reference.partition("::")
            path = REPO_ROOT / file_name
            assert path.is_file(), reference
            if node:
                assert re.search(rf"def {re.escape(node)}\(", path.read_text(encoding="utf-8")), reference


def test_rows_claiming_evidence_name_a_test_and_gaps_say_why() -> None:
    for row in _rows():
        key = (row["task"], row["clause_id"])
        if row["state"] in {"TEST_EXISTS", "PARTIAL"}:
            assert _values(row["tests"]), key
        if row["state"] in {"PARTIAL", "MISSING"}:
            assert row["note"], key
