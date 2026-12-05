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
_PDC_DEBT_REGISTER = (
    _REPO
    / "docs"
    / "project"
    / "maintainers"
    / "qualification"
    / "platform_domain_completeness"
    / "PDC_DEBT_REGISTER.md"
)

_REQUIRED_COLUMNS = ("EXCEPTION_ID", "ARCH_FREEZE_IMPACT", "REMEDIATION", "OWNER")
_CANONICAL_ROW_ID = re.compile(r"PDC-D[1-8]-R\d{3}")


def load_canonical_partial_row_identities(
    path: Path = _PDC_DEBT_REGISTER,
) -> tuple[frozenset[str], list[str]]:
    violations: list[str] = []
    text = path.read_text(encoding="utf-8")
    start = text.find("## 13.")
    if start < 0:
        return frozenset(), ["canonical PDC debt register section 13 missing"]
    section = text[start:]
    header: list[str] | None = None
    identities: set[str] = set()
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if not cells or cells[0] == "Row":
            header = cells
            continue
        if header is None or set(cells) <= {"---"} or all(set(cell) <= {"-"} for cell in cells):
            continue
        if len(cells) != len(header):
            violations.append("canonical section 13: malformed debt row table")
            continue
        identities.update(_CANONICAL_ROW_ID.findall(cells[0]))
    if not identities and not violations:
        violations.append("canonical section 13: no PARTIAL row identities found")
    elif len(identities) != 13:
        violations.append(f"canonical section 13 expected 13 row identities, got {len(identities)}")
    return frozenset(identities), violations


def load_pdc_partial_debt_table_b(path: Path = _TABLE_B_DOC) -> tuple[list[dict[str, str]], list[str]]:
    text = path.read_text(encoding="utf-8")
    start = text.find("## 3. Table B")
    end = text.find("## 4. Table C")
    if start < 0 or end < 0:
        raise ValueError("canonical Table B section missing")
    section = text[start:end]
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    parse_violations: list[str] = []
    for line_no, line in enumerate(section.splitlines(), start=1):
        if not line.startswith("|"):
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if not cells or cells[0] == "EXCEPTION_ID":
            header = cells
            continue
        if header is None or set(cells) <= {"---"} or all(set(cell) <= {"-"} for cell in cells):
            continue
        if len(cells) != len(header):
            parse_violations.append(
                f"malformed Table B row (line {line_no}): column count {len(cells)} != {len(header)}"
            )
            continue
        rows.append(dict(zip(header, cells, strict=True)))
    return rows, parse_violations


def validate_pdc_partial_inventory(
    entries: list[dict[str, str]],
    parse_violations: list[str] | None = None,
) -> list[str]:
    violations: list[str] = list(parse_violations or ())
    if not entries and not violations:
        return ["PARTIAL inventory empty"]
    if len(entries) != 13:
        violations.append(f"PARTIAL inventory expected 13 rows, got {len(entries)}")
    for column in _REQUIRED_COLUMNS:
        for entry in entries:
            value = entry.get(column, "").strip()
            if not value:
                violations.append(f"{entry.get('EXCEPTION_ID', '?')}: missing {column}")
    row_count_by_id: dict[str, int] = {}
    for entry in entries:
        exc_id = entry.get("EXCEPTION_ID", "").strip()
        if exc_id:
            row_count_by_id[exc_id] = row_count_by_id.get(exc_id, 0) + 1
    for exc_id, count in row_count_by_id.items():
        if count > 1:
            violations.append(f"{exc_id}: duplicate EXCEPTION_ID row")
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
    expected, canonical_violations = load_canonical_partial_row_identities()
    violations.extend(canonical_violations)
    if expected and not canonical_violations:
        observed = {entry.get("EXCEPTION_ID", "").strip() for entry in entries}
        observed.discard("")
        for missing in sorted(expected - observed):
            violations.append(f"missing canonical identifier: {missing}")
        for unexpected in sorted(observed - expected):
            violations.append(f"unexpected identifier: {unexpected}")
    return violations


def test_nt_debt_04_1_canonical_partial_inventory_passes() -> None:
    entries, parse_issues = load_pdc_partial_debt_table_b()
    assert validate_pdc_partial_inventory(entries, parse_issues) == []


def test_nt_debt_04_1_refuses_missing_owner() -> None:
    entries, _parse = load_pdc_partial_debt_table_b()
    broken = deepcopy(entries)
    broken[0]["OWNER"] = ""
    violations = validate_pdc_partial_inventory(broken)
    assert any("missing OWNER" in item for item in violations)


def test_nt_debt_04_1_refuses_missing_disposition(tmp_path: Path) -> None:
    entries, _parse = load_pdc_partial_debt_table_b()
    broken = deepcopy(entries)
    broken[0]["ARCH_FREEZE_IMPACT"] = ""
    assert any("missing ARCH_FREEZE_IMPACT" in item for item in validate_pdc_partial_inventory(broken))


def test_nt_debt_04_1_refuses_missing_remediation_owner_node() -> None:
    entries, _parse = load_pdc_partial_debt_table_b()
    broken = deepcopy(entries)
    broken[0]["REMEDIATION"] = ""
    assert any("missing REMEDIATION" in item for item in validate_pdc_partial_inventory(broken))


def test_nt_debt_04_1_refuses_multiple_owners_for_same_id() -> None:
    entries, _parse = load_pdc_partial_debt_table_b()
    duplicate = deepcopy(entries)
    second = deepcopy(entries[0])
    second["OWNER"] = "conflicting owner"
    duplicate.append(second)
    violations = validate_pdc_partial_inventory(duplicate)
    assert any("multiple owners" in item for item in violations)


def test_nt_debt_04_1_refuses_malformed_table_row(tmp_path: Path) -> None:
    canonical = _TABLE_B_DOC.read_text(encoding="utf-8")
    marker = "| PDC-D1-R009 |"
    assert marker in canonical
    broken = canonical.replace(marker, "| PDC-D1-R009 | extra |", 1)
    path = tmp_path / "broken.md"
    path.write_text(broken, encoding="utf-8")
    entries, parse_issues = load_pdc_partial_debt_table_b(path)
    violations = validate_pdc_partial_inventory(entries, parse_issues)
    assert any("malformed Table B row" in item for item in violations)


def test_nt_debt_04_1_duplicate_id_refusal() -> None:
    entries, _parse = load_pdc_partial_debt_table_b()
    duplicate = deepcopy(entries)
    duplicate.append(deepcopy(entries[0]))
    violations = validate_pdc_partial_inventory(duplicate)
    assert any("duplicate EXCEPTION_ID" in item for item in violations)


def test_nt_debt_04_1_refuses_replaced_canonical_identity() -> None:
    entries, _parse = load_pdc_partial_debt_table_b()
    substituted = deepcopy(entries)
    replaced_id = substituted[0]["EXCEPTION_ID"]
    substituted[0]["EXCEPTION_ID"] = "PDC-D1-R999"
    assert len(substituted) == 13
    violations = validate_pdc_partial_inventory(substituted)
    assert any(f"missing canonical identifier: {replaced_id}" in item for item in violations)
    assert any("unexpected identifier: PDC-D1-R999" in item for item in violations)


def test_nt_debt_04_1_refuses_extra_canonical_identity() -> None:
    entries, _parse = load_pdc_partial_debt_table_b()
    extra = deepcopy(entries)
    extra.append(deepcopy(entries[0]))
    extra[-1]["EXCEPTION_ID"] = "PDC-D8-R001"
    violations = validate_pdc_partial_inventory(extra)
    assert any("unexpected identifier: PDC-D8-R001" in item for item in violations)


def test_nt_debt_04_1_refuses_missing_canonical_identity() -> None:
    entries, _parse = load_pdc_partial_debt_table_b()
    removed = deepcopy(entries[1:])
    violations = validate_pdc_partial_inventory(removed)
    assert any("missing canonical identifier:" in item for item in violations)


def test_nt_debt_04_1_refuses_canonical_section_absent(tmp_path: Path) -> None:
    dent = tmp_path / "empty_register.md"
    dent.write_text("# no section 13\n", encoding="utf-8")
    expected, parse_issues = load_canonical_partial_row_identities(dent)
    assert not expected
    assert any("section 13" in item for item in parse_issues)
