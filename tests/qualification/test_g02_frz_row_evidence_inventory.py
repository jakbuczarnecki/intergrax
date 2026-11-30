# © Artur Czarnecki. All rights reserved.

"""NT-G02-01 — FRZ evidence surface inventory integrity vs GA2R qualification completeness."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INVENTORY_PATH = _REPO_ROOT / "governance/qualification/frz_evidence_surface_inventory.v1.json"
_GA2R_PATH = (
    _REPO_ROOT / "docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_GA2R_RESULT.json"
)
_BINDINGS_PATH = _REPO_ROOT / "docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json"
_RW_PLAN_PATH = _REPO_ROOT / "docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json"


def _load_inventory() -> dict[str, Any]:
    raw = json.loads(_INVENTORY_PATH.read_text(encoding="utf-8"))
    assert raw.get("schema_version") == "frz_evidence_surface_inventory.v1"
    assert raw.get("owner_ticket") == "T-IGX-046-G"
    return raw


def _load_ga2r_rows() -> dict[str, dict[str, Any]]:
    data = json.loads(_GA2R_PATH.read_text(encoding="utf-8"))
    return {row["frz_id"]: row for row in data["rows"]}


def _load_code_fix_rows() -> dict[str, dict[str, Any]]:
    bindings = json.loads(_BINDINGS_PATH.read_text(encoding="utf-8"))
    return dict(bindings["code_fix_rows"])


def _rw_plan_frz_ids() -> set[str]:
    data = json.loads(_RW_PLAN_PATH.read_text(encoding="utf-8"))

    def walk(node: object, out: set[str]) -> None:
        if isinstance(node, dict):
            if frz_id := node.get("frz_id"):
                if isinstance(frz_id, str) and frz_id.startswith("FRZ-"):
                    out.add(frz_id)
            for value in node.values():
                walk(value, out)
        elif isinstance(node, list):
            for item in node:
                walk(item, out)

    ids: set[str] = set()
    walk(data, ids)
    return ids


def _inventory_frz_ids(inventory: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for family in inventory["families"]:
        for frz_id in family["frz_rows"]:
            ids.add(frz_id)
    return ids


@dataclass(frozen=True, slots=True)
class _FrzClassification:
    frz_id: str
    in_rw_plan: bool
    in_code_fix: bool
    in_ga2r: bool


def _classify_inventory_frz(
    frz_id: str, *, rw_plan: set[str], code_fix: set[str], ga2r: set[str]
) -> _FrzClassification:
    return _FrzClassification(
        frz_id=frz_id,
        in_rw_plan=frz_id in rw_plan,
        in_code_fix=frz_id in code_fix,
        in_ga2r=frz_id in ga2r,
    )


def _negative_test_owners(code_fix_row: dict[str, Any]) -> set[str]:
    owners: set[str] = set()
    for entry in code_fix_row.get("negative_tests", []):
        owner = entry.get("owner_ticket")
        if owner:
            owners.add(owner)
    return owners


def validate_inventory_paths(inventory: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for family in inventory["families"]:
        for key in ("gate_inventory", "companion"):
            rel = family.get(key)
            if not rel:
                continue
            path = _REPO_ROOT / rel
            if not path.is_file():
                missing.append(rel)
    return missing


def validate_frz_id_canonical(
    frz_id: str,
    *,
    rw_plan: set[str],
    code_fix: set[str],
) -> list[str]:
    errors: list[str] = []
    if frz_id not in rw_plan:
        errors.append(f"unknown canonical FRZ id (not in RW plan): {frz_id}")
    return errors


def validate_ga2r_owner_binding(
    frz_id: str,
    ga2r_row: dict[str, Any],
    code_fix_row: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    due = ga2r_row.get("due_ticket")
    owners = _negative_test_owners(code_fix_row)
    if not owners:
        errors.append(f"{frz_id}: CODE_FIX binding has no negative_test owner_ticket")
        return errors
    status = ga2r_row.get("status")
    if (due is None or (isinstance(due, str) and not str(due).strip())) and status in (
        "EVIDENCE_MISSING",
        "RED_FIRST_OUT",
        "OPEN",
    ):
        errors.append(f"{frz_id}: missing due_ticket on GA2R row")
        return errors
    if due is None or (isinstance(due, str) and not str(due).strip()):
        return errors
    if due not in owners:
        errors.append(f"{frz_id}: due_ticket {due!r} not in owners {sorted(owners)}")
    return errors


def validate_inventory_cannot_promote_evidence_missing(
    frz_id: str,
    ga2r_row: dict[str, Any],
) -> list[str]:
    if ga2r_row.get("status") == "PASS" and frz_id in _load_code_fix_rows():
        return [f"{frz_id}: inventory alone cannot promote row to PASS"]
    return []


def validate_qualification_completeness_zero_missing(
    ga2r_rows: dict[str, dict[str, Any]],
) -> list[str]:
    missing = [fid for fid, row in ga2r_rows.items() if row.get("status") == "EVIDENCE_MISSING"]
    if missing:
        return [f"unresolved EVIDENCE_MISSING remains: {missing[:5]}"]
    return []


def validate_frz_qualification_binding_gaps(
    inventory: dict[str, Any],
    *,
    code_fix: dict[str, dict[str, Any]],
    ga2r: dict[str, dict[str, Any]],
) -> list[str]:
    """Unresolved qualification evidence: inventory CODE_FIX rows with no GA2R record."""
    inv_ids = _inventory_frz_ids(inventory)
    gaps: list[str] = []
    for frz_id in sorted(inv_ids):
        if frz_id in code_fix and frz_id not in ga2r:
            gaps.append(f"{frz_id}: CODE_FIX inventory row missing GA2R record")
    return gaps


def validate_frz_inventory_integrity(
    inventory: dict[str, Any],
    *,
    rw_plan: set[str],
    code_fix: dict[str, dict[str, Any]],
    ga2r: dict[str, dict[str, Any]],
) -> list[str]:
    """Shared inventory integrity: canonical identities and owner bindings for bound rows."""
    errors: list[str] = []
    errors.extend(validate_inventory_paths(inventory))
    inv_ids = _inventory_frz_ids(inventory)
    code_fix_keys = set(code_fix)
    for frz_id in sorted(inv_ids):
        errors.extend(validate_frz_id_canonical(frz_id, rw_plan=rw_plan, code_fix=code_fix_keys))
        if frz_id not in code_fix or frz_id not in ga2r:
            continue
        errors.extend(validate_ga2r_owner_binding(frz_id, ga2r[frz_id], code_fix[frz_id]))
        errors.extend(validate_inventory_cannot_promote_evidence_missing(frz_id, ga2r[frz_id]))
    return errors


def validate_frz_inventory_and_qualification(
    inventory: dict[str, Any],
    *,
    rw_plan: set[str],
    code_fix: dict[str, dict[str, Any]],
    ga2r: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Same validation path for canonical inventory and seeded negative controls."""
    integrity = validate_frz_inventory_integrity(inventory, rw_plan=rw_plan, code_fix=code_fix, ga2r=ga2r)
    gaps = validate_frz_qualification_binding_gaps(inventory, code_fix=code_fix, ga2r=ga2r)
    return integrity, gaps


def test_nt_g02_01_inventory_integrity_paths_and_identities() -> None:
    """INVENTORY_INTEGRITY: declared evidence paths exist on disk."""
    inventory = _load_inventory()
    missing = validate_inventory_paths(inventory)
    assert missing == [], missing


def test_nt_g02_01_inventory_frz_ids_are_canonical_not_regex_only() -> None:
    """Canonical identity = RW-PLAN / CODE_FIX membership, not ID format alone."""
    inventory = _load_inventory()
    inv_ids = _inventory_frz_ids(inventory)
    rw_plan = _rw_plan_frz_ids()
    code_fix = set(_load_code_fix_rows())
    ga2r = set(_load_ga2r_rows())
    unknown: list[str] = []
    outside_code_fix: list[str] = []
    for frz_id in sorted(inv_ids):
        cls = _classify_inventory_frz(frz_id, rw_plan=rw_plan, code_fix=code_fix, ga2r=ga2r)
        if not cls.in_rw_plan:
            unknown.append(frz_id)
        elif not cls.in_code_fix:
            outside_code_fix.append(frz_id)
    assert unknown == [], f"unknown canonical FRZ rows: {unknown}"
    assert outside_code_fix, "expected family rows outside GA2R CODE_FIX inventory"
    assert set(outside_code_fix).issubset(rw_plan - code_fix)


def test_nt_g02_01_canonical_inventory_integrity_passes() -> None:
    inventory = _load_inventory()
    integrity, gaps = validate_frz_inventory_and_qualification(
        inventory,
        rw_plan=_rw_plan_frz_ids(),
        code_fix=_load_code_fix_rows(),
        ga2r=_load_ga2r_rows(),
    )
    assert integrity == [], integrity
    assert gaps


def test_nt_g02_01_ga2r_owner_bindings_match_code_fix_negative_tests() -> None:
    """Ownership boundary: GA2R due_ticket aligns with CODE_FIX negative-test owners."""
    inventory = _load_inventory()
    errors = validate_frz_inventory_integrity(
        inventory,
        rw_plan=_rw_plan_frz_ids(),
        code_fix=_load_code_fix_rows(),
        ga2r=_load_ga2r_rows(),
    )
    binding_errors = [e for e in errors if "due_ticket" in e or "missing GA2R" in e or "negative_test" in e]
    assert binding_errors == [], binding_errors


def test_nt_g02_01_evidence_missing_not_auto_pass_from_inventory() -> None:
    """QUALIFICATION_COMPLETENESS: EVIDENCE_MISSING cannot be upgraded to PASS by inventory alone."""
    ga2r = _load_ga2r_rows()
    frz_id = "FRZ-BND-06"
    seeded = {**ga2r[frz_id], "status": "EVIDENCE_MISSING", "due_ticket": "T-IGX-043-J"}
    assert validate_inventory_cannot_promote_evidence_missing(frz_id, seeded) == []
    poisoned_pass = {**seeded, "status": "PASS"}
    assert validate_inventory_cannot_promote_evidence_missing(frz_id, poisoned_pass)


def test_nt_g02_01_zero_unresolved_evidence_missing_is_valid_future_state() -> None:
    """A future GA2R snapshot with zero EVIDENCE_MISSING rows is allowed."""
    ga2r = _load_ga2r_rows()
    synthetic = {fid: {**row, "status": "PASS"} for fid, row in ga2r.items()}
    assert validate_qualification_completeness_zero_missing(synthetic) == []


def test_nt_g02_01_evidence_missing_does_not_imply_inventory_corruption() -> None:
    ga2r = _load_ga2r_rows()
    inventory = _load_inventory()
    integrity, gaps = validate_frz_inventory_and_qualification(
        inventory,
        rw_plan=_rw_plan_frz_ids(),
        code_fix=_load_code_fix_rows(),
        ga2r=ga2r,
    )
    assert integrity == []
    assert gaps
    assert validate_qualification_completeness_zero_missing(ga2r)


def test_nt_g02_01_seeded_unknown_frz_id_refused() -> None:
    inventory = _load_inventory()
    poisoned = json.loads(json.dumps(inventory))
    poisoned["families"][0]["frz_rows"].append("FRZ-UNKNOWN-999")
    errors = validate_frz_inventory_integrity(
        poisoned,
        rw_plan=_rw_plan_frz_ids(),
        code_fix=_load_code_fix_rows(),
        ga2r=_load_ga2r_rows(),
    )
    assert any("FRZ-UNKNOWN-999" in e for e in errors)


def test_nt_g02_01_seeded_missing_ga2r_for_code_fix_row_refused() -> None:
    inventory = _load_inventory()
    ga2r = _load_ga2r_rows()
    without_bnd06 = {k: v for k, v in ga2r.items() if k != "FRZ-BND-06"}
    _, gaps = validate_frz_inventory_and_qualification(
        inventory,
        rw_plan=_rw_plan_frz_ids(),
        code_fix=_load_code_fix_rows(),
        ga2r=without_bnd06,
    )
    assert any("FRZ-BND-06" in e and "missing GA2R" in e for e in gaps)


def test_nt_g02_01_seeded_ownership_mismatch_refused() -> None:
    inventory = _load_inventory()
    code_fix = _load_code_fix_rows()
    ga2r = _load_ga2r_rows()
    poisoned_ga2r = dict(ga2r)
    frz_id = "FRZ-BND-05"
    poisoned_ga2r[frz_id] = {**ga2r[frz_id], "due_ticket": "T-IGX-999-Z"}
    errors = validate_frz_inventory_integrity(
        inventory,
        rw_plan=_rw_plan_frz_ids(),
        code_fix=code_fix,
        ga2r=poisoned_ga2r,
    )
    assert any(frz_id in e for e in errors)


def test_nt_g02_01_legitimate_non_code_fix_frz_id_allowed() -> None:
    inventory = _load_inventory()
    inv_ids = _inventory_frz_ids(inventory)
    assert inv_ids - set(_load_code_fix_rows())
    assert (
        validate_frz_inventory_integrity(
            inventory,
            rw_plan=_rw_plan_frz_ids(),
            code_fix=_load_code_fix_rows(),
            ga2r=_load_ga2r_rows(),
        )
        == []
    )


def test_nt_g02_01_seeded_invalid_evidence_path_refused() -> None:
    inventory = _load_inventory()
    poisoned = json.loads(json.dumps(inventory))
    poisoned["families"][0]["gate_inventory"] = "tests/unit/__g02_seeded_missing_evidence__.py"
    errors = validate_frz_inventory_integrity(
        poisoned,
        rw_plan=_rw_plan_frz_ids(),
        code_fix=_load_code_fix_rows(),
        ga2r=_load_ga2r_rows(),
    )
    assert any("__g02_seeded_missing_evidence__" in e for e in errors)
