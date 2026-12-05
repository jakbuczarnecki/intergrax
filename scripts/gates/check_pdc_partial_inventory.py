# © Artur Czarnecki. All rights reserved.

"""PDC debt register PARTIAL inventory gate (FRZ-DEBT-04)."""

from __future__ import annotations

import re
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_QUALIFICATION = _REPO / "docs" / "project" / "maintainers" / "qualification"
TABLE_B_DOC = _QUALIFICATION / "PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md"
PDC_DEBT_REGISTER = _QUALIFICATION / "platform_domain_completeness" / "PDC_DEBT_REGISTER.md"
PDC_EXCEPTION_REGISTER = _QUALIFICATION / "platform_domain_completeness" / "PDC_EXCEPTION_REGISTER.md"

_REQUIRED_COLUMNS = ("EXCEPTION_ID", "ARCH_FREEZE_IMPACT", "REMEDIATION", "OWNER")
_CANONICAL_ROW_ID = re.compile(r"PDC-D[1-8]-R\d{3}")


def load_canonical_partial_row_identities(
    path: Path = PDC_DEBT_REGISTER,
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


def load_pdc_partial_debt_table_b(path: Path = TABLE_B_DOC) -> tuple[list[dict[str, str]], list[str]]:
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
    register_path: Path = PDC_DEBT_REGISTER,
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
    expected, canonical_violations = load_canonical_partial_row_identities(register_path)
    violations.extend(canonical_violations)
    if expected and not canonical_violations:
        observed = {entry.get("EXCEPTION_ID", "").strip() for entry in entries}
        observed.discard("")
        for missing in sorted(expected - observed):
            violations.append(f"missing canonical identifier: {missing}")
        for unexpected in sorted(observed - expected):
            violations.append(f"unexpected identifier: {unexpected}")
    return violations


def check_pdc_partial_inventory(
    *,
    register_path: Path = PDC_DEBT_REGISTER,
    exception_register_path: Path = PDC_EXCEPTION_REGISTER,
    table_b_path: Path = TABLE_B_DOC,
) -> list[str]:
    entries, parse_violations = load_pdc_partial_debt_table_b(table_b_path)
    return validate_pdc_partial_inventory(entries, parse_violations, register_path)
