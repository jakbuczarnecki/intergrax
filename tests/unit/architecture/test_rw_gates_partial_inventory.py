# © Artur Czarnecki. All rights reserved.

"""NT-DEBT-04-1 — PDC debt register PARTIAL rows (Table B) carry one owner and one disposition."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_TABLE_B_DOC = (
    _REPO / "docs" / "project" / "maintainers" / "qualification" / "PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md"
)

_REQUIRED_COLUMNS = ("EXCEPTION_ID", "ARCH_FREEZE_IMPACT", "REMEDIATION", "OWNER")


def load_pdc_partial_debt_table_b(path: Path = _TABLE_B_DOC) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    start = text.find("## 3. Table B")
    end = text.find("## 4. Table C")
    if start < 0 or end < 0:
        raise ValueError("canonical Table B section missing")
    section = text[start:end]
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if not cells or cells[0] == "EXCEPTION_ID":
            header = cells
            continue
        if header is None or set(cells) <= {"---"} or all(set(cell) <= {"-"} for cell in cells):
            continue
        if len(cells) != len(header):
            continue
        rows.append(dict(zip(header, cells, strict=True)))
    return rows


def validate_pdc_partial_inventory(entries: list[dict[str, str]]) -> list[str]:
    violations: list[str] = []
    if not entries:
        return ["PARTIAL inventory empty"]
    if len(entries) != 13:
        violations.append(f"PARTIAL inventory expected 13 rows, got {len(entries)}")
    for column in _REQUIRED_COLUMNS:
        for entry in entries:
            value = entry.get(column, "").strip()
            if not value:
                violations.append(f"{entry.get('EXCEPTION_ID', '?')}: missing {column}")
    by_id: dict[str, set[str]] = {}
    for entry in entries:
        exc_id = entry.get("EXCEPTION_ID", "").strip()
        if not re.fullmatch(r"PDC-D[1-8]-R\d{3}", exc_id):
            violations.append(f"invalid EXCEPTION_ID: {exc_id!r}")
            continue
        owner = entry.get("OWNER", "").strip()
        by_id.setdefault(exc_id, set()).add(owner)
    for exc_id, owners in by_id.items():
        if len(owners) > 1:
            violations.append(f"{exc_id}: multiple owners {sorted(owners)}")
    if len(by_id) != len(entries):
        violations.append("duplicate EXCEPTION_ID rows with conflicting ownership")
    return violations


def test_nt_debt_04_1_canonical_partial_inventory_passes() -> None:
    entries = load_pdc_partial_debt_table_b()
    assert validate_pdc_partial_inventory(entries) == []


def test_nt_debt_04_1_refuses_missing_owner() -> None:
    entries = load_pdc_partial_debt_table_b()
    broken = deepcopy(entries)
    broken[0]["OWNER"] = ""
    violations = validate_pdc_partial_inventory(broken)
    assert any("missing OWNER" in item for item in violations)


def test_nt_debt_04_1_refuses_missing_disposition(tmp_path: Path) -> None:
    entries = load_pdc_partial_debt_table_b()
    broken = deepcopy(entries)
    broken[0]["ARCH_FREEZE_IMPACT"] = ""
    assert any("missing ARCH_FREEZE_IMPACT" in item for item in validate_pdc_partial_inventory(broken))


def test_nt_debt_04_1_refuses_missing_remediation_owner_node() -> None:
    entries = load_pdc_partial_debt_table_b()
    broken = deepcopy(entries)
    broken[0]["REMEDIATION"] = ""
    assert any("missing REMEDIATION" in item for item in validate_pdc_partial_inventory(broken))


def test_nt_debt_04_1_refuses_multiple_owners_for_same_id() -> None:
    entries = load_pdc_partial_debt_table_b()
    duplicate = deepcopy(entries)
    second = deepcopy(entries[0])
    second["OWNER"] = "conflicting owner"
    duplicate.append(second)
    violations = validate_pdc_partial_inventory(duplicate)
    assert any("multiple owners" in item or "duplicate EXCEPTION_ID" in item for item in violations)
