# © Artur Czarnecki. All rights reserved.

"""NT-DEBT-04-1 — PDC debt register PARTIAL rows (Table B) carry one owner and one disposition."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from scripts.gates.check_pdc_partial_inventory import (
    PDC_DEBT_REGISTER,
    TABLE_B_DOC,
    check_pdc_partial_inventory,
    load_canonical_partial_row_identities,
    load_pdc_partial_debt_table_b,
    validate_pdc_partial_inventory,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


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
    canonical = TABLE_B_DOC.read_text(encoding="utf-8")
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


def _register_with(tmp_path: Path, line: str) -> Path:
    canonical = PDC_DEBT_REGISTER.read_text(encoding="utf-8")
    changed = tmp_path / "register.md"
    changed.write_text(canonical.replace("## 13.", f"{line}\n\n## 13.", 1), encoding="utf-8")
    return changed


def test_nt_debt_04_3_undisposed_partial_declaration_fails(tmp_path: Path) -> None:
    register = _register_with(tmp_path, "| F-D1-99 | DEBT: synthetic; keeps row PDC-D1-R999 PARTIAL |")

    violations = check_pdc_partial_inventory(register_path=register)

    assert "undisposed PARTIAL declaration: PDC-D1-R999" in violations


def test_unmodified_register_has_no_violation() -> None:
    assert check_pdc_partial_inventory() == []


def test_backticked_partial_is_a_declaration(tmp_path: Path) -> None:
    register = _register_with(tmp_path, "| F-D1-99 | row PDC-D1-R999 stays `PARTIAL` |")

    assert "undisposed PARTIAL declaration: PDC-D1-R999" in check_pdc_partial_inventory(register_path=register)


def test_shorthand_ids_after_a_full_id_are_each_reported(tmp_path: Path) -> None:
    register = _register_with(tmp_path, "| F-D1-99 | rows PDC-D1-R997, R998, R999 PARTIAL |")

    violations = check_pdc_partial_inventory(register_path=register)

    for row in ("PDC-D1-R997", "PDC-D1-R998", "PDC-D1-R999"):
        assert f"undisposed PARTIAL declaration: {row}" in violations


def test_one_cell_with_a_disposed_and_an_undisposed_row(tmp_path: Path) -> None:
    register = _register_with(tmp_path, "| F-D1-99 | rows PDC-D1-R009 and PDC-D1-R999 PARTIAL |")

    violations = check_pdc_partial_inventory(register_path=register)

    assert "undisposed PARTIAL declaration: PDC-D1-R999" in violations
    assert "undisposed PARTIAL declaration: PDC-D1-R009" not in violations


def test_exception_row_for_another_finding_disposes_nothing(tmp_path: Path) -> None:
    register = _register_with(tmp_path, "| F-D6-99 | row PDC-D6-R020 PARTIAL |")

    assert "undisposed PARTIAL declaration: PDC-D6-R020" in check_pdc_partial_inventory(register_path=register)


def test_shorthand_without_a_full_id_is_unreadable(tmp_path: Path) -> None:
    register = _register_with(tmp_path, "| F-D1-99 | row R999 PARTIAL |")

    violations = check_pdc_partial_inventory(register_path=register)

    assert any(item.startswith("unreadable PARTIAL declaration: line ") for item in violations)


def test_register_without_any_declaration_fails(tmp_path: Path) -> None:
    canonical = PDC_DEBT_REGISTER.read_text(encoding="utf-8")
    silent = tmp_path / "register.md"
    silent.write_text(canonical[canonical.index("## 13.") :], encoding="utf-8")

    violations = check_pdc_partial_inventory(register_path=silent)

    assert "register declares no PARTIAL rows outside section 13" in violations
