# © Artur Czarnecki. All rights reserved.

"""PT-R02: the enterprise debt register check reports seeded register defects."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from scripts.governance.check_enterprise_debt_register import check_register_dir

_TRACKED = Path(__file__).resolve().parents[3] / "docs/project/maintainers/qualification/enterprise_debt_register"

Row = dict[str, Any]


def _read_rows(directory: Path) -> list[Row]:
    text = (directory / "register.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _write_rows(directory: Path, rows: list[object]) -> None:
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (directory / "register.jsonl").write_text(text, encoding="utf-8")


def _write_counts(directory: Path, total: int, by_basis: int) -> None:
    payload = {"rows_total": total, "rows_by_basis": {"SEED": by_basis}}
    (directory / "reconciliation.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def register(tmp_path: Path) -> Path:
    """A two-row copy of the tracked register with matching counts."""
    for name in ("register_schema.json", "owner_vocabulary.proposed.json"):
        shutil.copy(_TRACKED / name, tmp_path / name)
    _write_rows(tmp_path, list(_read_rows(_TRACKED)[:2]))
    _write_counts(tmp_path, 2, 2)
    return tmp_path


def _mutate_first_row(directory: Path, changes: Row) -> None:
    rows = _read_rows(directory)
    rows[0].update(changes)
    _write_rows(directory, list(rows))


def _assert_finding(directory: Path, fragment: str) -> None:
    findings = check_register_dir(directory)

    assert any(fragment in finding for finding in findings), findings


def test_unmodified_copy_has_no_findings(register: Path) -> None:
    assert check_register_dir(register) == []


def test_tracked_register_has_no_findings() -> None:
    assert check_register_dir(_TRACKED) == []


def test_row_that_is_not_an_object_is_a_finding(register: Path) -> None:
    _write_rows(register, [_read_rows(register)[0], []])

    _assert_finding(register, "line 2: not a JSON object")


def test_missing_required_field_is_a_finding(register: Path) -> None:
    rows = _read_rows(register)
    del rows[0]["title"]
    _write_rows(register, list(rows))

    _assert_finding(register, "'title' is a required property")


def test_lifecycle_condition_is_enforced(register: Path) -> None:
    rows = _read_rows(register)
    rows[0]["lifecycle_state"] = "CLOSED"
    rows[0].pop("closed_by", None)  # the first row may already be CLOSED with its closure fields
    _write_rows(register, list(rows))

    _assert_finding(register, "'closed_by' is a required property")


def test_duplicate_reg_id_is_a_finding(register: Path) -> None:
    _mutate_first_row(register, {"reg_id": _read_rows(register)[1]["reg_id"]})

    _assert_finding(register, "duplicate reg_id")


def test_duplicate_live_origin_id_is_a_finding(register: Path) -> None:
    _mutate_first_row(register, {"origin": _read_rows(register)[1]["origin"]})

    _assert_finding(register, "duplicate origin.id")


def test_superseded_row_may_repeat_an_origin_id(register: Path) -> None:
    _mutate_first_row(
        register,
        {
            "origin": _read_rows(register)[1]["origin"],
            "lifecycle_state": "SUPERSEDED",
        },
    )

    assert not any("duplicate origin.id" in finding for finding in check_register_dir(register))


@pytest.mark.parametrize(("total", "by_basis"), [(3, 2), (2, 3)], ids=["total", "basis-sum"])
def test_count_mismatch_is_a_finding(register: Path, total: int, by_basis: int) -> None:
    _write_counts(register, total, by_basis)

    _assert_finding(register, "reconciliation counts differ")


def test_self_reviewed_closure_is_a_finding(register: Path) -> None:
    _mutate_first_row(
        register,
        {"lifecycle_state": "CLOSED", "closed_by": "same", "reviewed_by": "same"},
    )

    _assert_finding(register, "reviewed_by must differ from closed_by")


def test_unknown_owner_ref_is_a_finding(register: Path) -> None:
    _mutate_first_row(register, {"owner_ref": "NOBODY-SEEDED"})

    _assert_finding(register, "unknown owner_ref 'NOBODY-SEEDED'")
