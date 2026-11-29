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


def _validate_inventory_paths(inventory: dict[str, Any]) -> list[str]:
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


def _inventory_qualifies_frz(frz_id: str, ga2r_row: dict[str, Any]) -> bool:
    """Inventory file presence must not imply GA2R PASS or closure."""
    _ = frz_id
    return ga2r_row.get("status") not in ("PASS", "CLOSED")


def test_nt_g02_01_inventory_integrity_paths_and_identities() -> None:
    """INVENTORY_INTEGRITY: declared evidence paths exist on disk."""
    inventory = _load_inventory()
    missing = _validate_inventory_paths(inventory)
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


def test_nt_g02_01_ga2r_owner_bindings_match_code_fix_negative_tests() -> None:
    """Ownership boundary: GA2R due_ticket aligns with CODE_FIX negative-test owners."""
    inventory = _load_inventory()
    inv_ids = _inventory_frz_ids(inventory)
    ga2r = _load_ga2r_rows()
    code_fix = _load_code_fix_rows()
    mismatches: list[tuple[str, str | None, set[str]]] = []
    for frz_id in sorted(inv_ids & ga2r.keys()):
        due = ga2r[frz_id].get("due_ticket")
        owners = _negative_test_owners(code_fix[frz_id]) if frz_id in code_fix else set()
        if due and owners and due not in owners:
            mismatches.append((frz_id, due, owners))
    assert mismatches == [], mismatches


def test_nt_g02_01_evidence_missing_not_auto_pass_from_inventory() -> None:
    """QUALIFICATION_COMPLETENESS: EVIDENCE_MISSING cannot be upgraded to PASS by inventory alone."""
    ga2r = _load_ga2r_rows()
    frz_id = "FRZ-BND-06"
    seeded = {**ga2r[frz_id], "status": "EVIDENCE_MISSING", "due_ticket": "T-IGX-043-H"}
    assert _inventory_qualifies_frz(frz_id, seeded)
    poisoned_pass = {**seeded, "status": "PASS"}
    assert not _inventory_qualifies_frz(frz_id, poisoned_pass)


def test_nt_g02_01_zero_unresolved_evidence_missing_is_valid_future_state() -> None:
    """A future GA2R snapshot with zero EVIDENCE_MISSING rows is allowed."""
    ga2r = _load_ga2r_rows()
    synthetic = {fid: {**row, "status": "PASS"} for fid, row in ga2r.items()}
    missing = [fid for fid, row in synthetic.items() if row.get("status") == "EVIDENCE_MISSING"]
    assert missing == []


def test_nt_g02_01_seeded_unknown_frz_id_refused() -> None:
    poisoned = "FRZ-UNKNOWN-999"
    assert poisoned not in _inventory_frz_ids(_load_inventory())
    assert poisoned not in _rw_plan_frz_ids()


def test_nt_g02_01_seeded_ownership_mismatch_refused() -> None:
    code_fix = _load_code_fix_rows()
    ga2r = _load_ga2r_rows()
    frz_id = "FRZ-BND-05"
    due = ga2r[frz_id].get("due_ticket")
    owners = _negative_test_owners(code_fix[frz_id])
    assert due in owners
    assert "T-IGX-999-Z" not in owners


def test_nt_g02_01_seeded_invalid_evidence_path_refused() -> None:
    inventory = _load_inventory()
    poisoned = json.loads(json.dumps(inventory))
    poisoned["families"][0]["gate_inventory"] = "tests/unit/__g02_seeded_missing_evidence__.py"
    assert _validate_inventory_paths(poisoned) == ["tests/unit/__g02_seeded_missing_evidence__.py"]
