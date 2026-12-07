# © Artur Czarnecki. All rights reserved.

"""NT-G02-01 — FRZ evidence surface inventory integrity vs GA2R qualification completeness."""

from __future__ import annotations

import ast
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
_GA2R_JSON_SEGMENT = "RED_FIRST_GA2R_RESULT.json"
_GA2R_CANONICAL_REL = (
    "docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_GA2R_RESULT.json"
)
_NON_ACCEPTED_RED_DISPOSITIONS = frozenset({"RED_FIRST_OUT", "RED_FIRST_LATER_WAVE"})
_GA2R_SCHEMA_ID = "af2.red_first_ga2r.v1"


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


def _load_code_fix_inventory() -> dict[str, dict[str, Any]]:
    data = json.loads(_RW_PLAN_PATH.read_text(encoding="utf-8"))
    rows = data.get("code_fix_inventory")
    if not isinstance(rows, list):
        msg = "rw_plan.v1.json missing code_fix_inventory list"
        raise AssertionError(msg)
    return {str(row["frz_id"]): row for row in rows if isinstance(row, dict) and row.get("frz_id")}


def _parse_evidence_ref(ref: object) -> tuple[str | None, str | None]:
    if not ref or not isinstance(ref, str):
        return None, None
    text = ref.strip()
    if "::" in text:
        path_part, anchor = text.split("::", 1)
        if not path_part or not anchor:
            return None, None
        return path_part.replace("\\", "/"), anchor
    if "#" not in text:
        return None, None
    path_part, anchor = text.split("#", 1)
    if not path_part or not anchor or anchor.strip() != anchor:
        return None, None
    return path_part.replace("\\", "/"), anchor


def _evidence_ref_targets_ga2r(ref: object) -> bool:
    if not ref or not isinstance(ref, str):
        return False
    text = ref.strip().replace("\\", "/")
    if "#" not in text:
        return False
    path_part, anchor = text.split("#", 1)
    if not path_part or not anchor or anchor.strip() != anchor:
        return False
    return path_part == _GA2R_CANONICAL_REL


def _normalize_frz_table_cell(cell: str) -> str:
    text = cell.strip()
    if text.startswith("`") and text.endswith("`") and len(text) >= 2:
        text = text[1:-1].strip()
    return text


def _markdown_table_has_frz_row(content: str, frz_id: str) -> bool:
    for line in content.splitlines():
        if not line.startswith("|"):
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if not cells or cells[0] == "Row" or all(set(cell) <= {"-"} for cell in cells):
            continue
        if _normalize_frz_table_cell(cells[0]) == frz_id:
            return True
    return False


def _pytest_target_function_name(node_id: str) -> str:
    base = node_id.strip()
    if "[" in base:
        base = base.split("[", 1)[0]
    if "::" in base:
        base = base.rsplit("::", 1)[-1]
    return base


def _python_module_defines_function(path: Path, function_name: str) -> bool:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            return True
    return False


def _ga2r_index_from_file(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != _GA2R_SCHEMA_ID:
        return {}
    rows = payload.get("rows")
    if not isinstance(rows, list):
        return {}
    return {str(row["frz_id"]): row for row in rows if isinstance(row, dict) and row.get("frz_id")}


def _validate_historical_evidence_anchor(frz_id: str, path: Path, anchor: str) -> list[str]:
    if not path.is_file():
        return [f"{frz_id}: historical evidence path missing: {path.as_posix()}"]
    if path.suffix == ".json":
        index = _ga2r_index_from_file(path)
        if index:
            if anchor not in index or anchor != frz_id:
                return [f"{frz_id}: invalid referenced row identity {anchor!r} in {path.name}"]
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return [f"{frz_id}: historical evidence JSON invalid: {path.name}"]
        if isinstance(payload, dict):
            rows = payload.get("rows")
            if not isinstance(rows, list):
                rows = payload.get("results")
            if isinstance(rows, list):
                keyed = {str(r.get("frz_id")): r for r in rows if isinstance(r, dict) and r.get("frz_id")}
                if anchor not in keyed:
                    return [f"{frz_id}: invalid referenced row identity {anchor!r}"]
                if anchor != frz_id:
                    return [f"{frz_id}: invalid referenced row identity {anchor!r}"]
                return []
        return [f"{frz_id}: historical evidence JSON missing row table"]
    content = path.read_text(encoding="utf-8")
    if anchor != frz_id:
        return [f"{frz_id}: invalid referenced row identity {anchor!r} in historical record"]
    if path.suffix.lower() == ".md":
        if not _markdown_table_has_frz_row(content, frz_id):
            return [f"{frz_id}: invalid referenced row identity {anchor!r} in historical record"]
        return []
    return [f"{frz_id}: unsupported historical evidence format: {path.name}"]


def _validate_pytest_evidence_ref(frz_id: str, rel_path: str, node_id: str) -> list[str]:
    path = _REPO_ROOT / rel_path
    if not path.is_file():
        return [f"{frz_id}: missing historical evidence path: {rel_path}"]
    fn_name = _pytest_target_function_name(node_id)
    if not _python_module_defines_function(path, fn_name):
        return [f"{frz_id}: invalid referenced test node {node_id!r}"]
    return []


def validate_canonical_owner_binding(
    frz_id: str,
    canonical_row: dict[str, Any],
    code_fix_row: dict[str, Any],
) -> list[str]:
    owners = _negative_test_owners(code_fix_row)
    if not owners:
        return [f"{frz_id}: CODE_FIX binding has no negative_test owner_ticket"]
    owner = canonical_row.get("owner_ticket")
    if owner and owner not in owners:
        return [f"{frz_id}: canonical owner_ticket {owner!r} not in owners {sorted(owners)}"]
    return []


def validate_effective_evidence_reference(
    frz_id: str,
    canonical_row: dict[str, Any],
    ga2r: dict[str, dict[str, Any]],
) -> list[str]:
    ref = canonical_row.get("red_first_evidence_ref")
    status = canonical_row.get("red_first_status")
    if not ref or not isinstance(ref, str):
        return [f"{frz_id}: missing effective evidence reference"]
    if status in _NON_ACCEPTED_RED_DISPOSITIONS and status != "RED_FIRST_OUT":
        return []
    if _evidence_ref_targets_ga2r(ref):
        rel, anchor = _parse_evidence_ref(ref)
        if rel is None or anchor is None:
            return [f"{frz_id}: malformed GA2R evidence reference"]
        ga2r_row = ga2r.get(frz_id)
        if ga2r_row is None:
            return [f"{frz_id}: missing required GA2R record for GA2R evidence ref"]
        if anchor != frz_id:
            return [f"{frz_id}: invalid referenced row identity {anchor!r} in GA2R ref"]
        ga2r_status = ga2r_row.get("status")
        if ga2r_status is None or (isinstance(ga2r_status, str) and not str(ga2r_status).strip()):
            return [f"{frz_id}: missing GA2R status for GA2R evidence ref"]
        if status == "EVIDENCE_MISSING":
            if ga2r_status != "EVIDENCE_MISSING":
                return [f"{frz_id}: incompatible GA2R disposition {ga2r_status!r} for EVIDENCE_MISSING"]
            return []
        if status == "RED_AT_PREFIX":
            if ga2r_status in _NON_ACCEPTED_RED_DISPOSITIONS or ga2r_status == "EVIDENCE_MISSING":
                return [f"{frz_id}: incompatible GA2R disposition {ga2r_status!r} for RED_AT_PREFIX"]
            if ga2r_status != "RED_AT_PREFIX":
                return [f"{frz_id}: incompatible GA2R disposition {ga2r_status!r} for RED_AT_PREFIX"]
        return []
    rel, anchor = _parse_evidence_ref(ref)
    if rel is None:
        return [f"{frz_id}: malformed effective evidence reference"]
    if "::" in ref:
        node = anchor or ""
        return _validate_pytest_evidence_ref(frz_id, rel, node)
    if anchor is None:
        return [f"{frz_id}: malformed effective evidence reference"]
    path = _REPO_ROOT / rel
    return _validate_historical_evidence_anchor(frz_id, path, anchor)


def _expected_unresolved_evidence_missing(
    inventory: dict[str, Any],
    *,
    code_fix: dict[str, dict[str, Any]],
    canonical: dict[str, dict[str, Any]],
    ga2r: dict[str, dict[str, Any]],
) -> set[str]:
    unresolved: set[str] = set()
    for frz_id in sorted(_inventory_frz_ids(inventory) & set(code_fix)):
        if canonical.get(frz_id, {}).get("red_first_status") == "EVIDENCE_MISSING":
            unresolved.add(frz_id)
        elif ga2r.get(frz_id, {}).get("status") == "EVIDENCE_MISSING":
            unresolved.add(frz_id)
    return unresolved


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


def validate_unresolved_qualification_findings(
    inventory: dict[str, Any],
    *,
    code_fix: dict[str, dict[str, Any]],
    canonical: dict[str, dict[str, Any]],
    ga2r: dict[str, dict[str, Any]],
) -> list[str]:
    """Unresolved qualification obligations distinct from inventory malformation."""
    findings: list[str] = []
    for frz_id in sorted(_inventory_frz_ids(inventory) & set(code_fix)):
        canon_status = canonical.get(frz_id, {}).get("red_first_status")
        ga2r_status = ga2r.get(frz_id, {}).get("status")
        if canon_status == "EVIDENCE_MISSING":
            findings.append(f"{frz_id}: unresolved EVIDENCE_MISSING (canonical)")
        elif ga2r_status == "EVIDENCE_MISSING":
            findings.append(f"{frz_id}: unresolved EVIDENCE_MISSING (GA2R)")
    return findings


def validate_frz_inventory_integrity(
    inventory: dict[str, Any],
    *,
    rw_plan: set[str],
    code_fix: dict[str, dict[str, Any]],
    canonical: dict[str, dict[str, Any]],
    ga2r: dict[str, dict[str, Any]],
) -> list[str]:
    """Shared inventory integrity: canonical identities and effective evidence bindings."""
    errors: list[str] = []
    errors.extend(validate_inventory_paths(inventory))
    inv_ids = _inventory_frz_ids(inventory)
    code_fix_keys = set(code_fix)
    for frz_id in sorted(inv_ids):
        errors.extend(validate_frz_id_canonical(frz_id, rw_plan=rw_plan, code_fix=code_fix_keys))
        if frz_id not in code_fix:
            continue
        canonical_row = canonical.get(frz_id)
        if canonical_row is None:
            errors.append(f"{frz_id}: CODE_FIX inventory row missing canonical code_fix_inventory entry")
            continue
        errors.extend(validate_canonical_owner_binding(frz_id, canonical_row, code_fix[frz_id]))
        errors.extend(validate_effective_evidence_reference(frz_id, canonical_row, ga2r))
        if frz_id in ga2r and _evidence_ref_targets_ga2r(canonical_row.get("red_first_evidence_ref")):
            errors.extend(validate_ga2r_owner_binding(frz_id, ga2r[frz_id], code_fix[frz_id]))
            errors.extend(validate_inventory_cannot_promote_evidence_missing(frz_id, ga2r[frz_id]))
    return errors


def validate_frz_inventory_and_qualification(
    inventory: dict[str, Any],
    *,
    rw_plan: set[str],
    code_fix: dict[str, dict[str, Any]],
    canonical: dict[str, dict[str, Any]] | None = None,
    ga2r: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Same validation path for canonical inventory and seeded negative controls."""
    canon = canonical if canonical is not None else _load_code_fix_inventory()
    integrity = validate_frz_inventory_integrity(
        inventory, rw_plan=rw_plan, code_fix=code_fix, canonical=canon, ga2r=ga2r
    )
    unresolved = validate_unresolved_qualification_findings(inventory, code_fix=code_fix, canonical=canon, ga2r=ga2r)
    return integrity, unresolved


def _validation_sources(
    ga2r: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "rw_plan": _rw_plan_frz_ids(),
        "code_fix": _load_code_fix_rows(),
        "canonical": _load_code_fix_inventory(),
        "ga2r": _load_ga2r_rows() if ga2r is None else ga2r,
    }


def _unresolved_frz_ids(findings: list[str]) -> set[str]:
    return {finding.split(":", 1)[0] for finding in findings}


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
    ctx = _validation_sources()
    integrity, unresolved = validate_frz_inventory_and_qualification(inventory, **ctx)
    assert integrity == [], integrity
    expected = _expected_unresolved_evidence_missing(
        inventory, code_fix=ctx["code_fix"], canonical=ctx["canonical"], ga2r=ctx["ga2r"]
    )
    assert _unresolved_frz_ids(unresolved) == expected
    if expected:
        assert unresolved


def test_nt_g02_01_ga2r_owner_bindings_match_code_fix_negative_tests() -> None:
    """Ownership boundary: GA2R due_ticket aligns with CODE_FIX negative-test owners."""
    inventory = _load_inventory()
    ctx = _validation_sources()
    errors = validate_frz_inventory_integrity(inventory, **ctx)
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


def _ga2r_with_seeded_missing_row() -> dict:
    """GA2R rows with one row forced unresolved, independent of how many are open today."""
    ga2r = _load_ga2r_rows()
    excluded = {"FRZ-PLG-06", "FRZ-OWN-02", "FRZ-CTR-01"}
    canonical = _load_code_fix_inventory()
    in_scope = _inventory_frz_ids(_load_inventory()) & set(_validation_sources()["code_fix"]) - excluded
    # A canonical RED_AT_PREFIX row may not be contradicted by GA2R, so seed any other row.
    frz_id = sorted(i for i in in_scope if canonical.get(i, {}).get("red_first_status") != "RED_AT_PREFIX")[0]
    return {**ga2r, frz_id: {**ga2r.get(frz_id, {}), "status": "EVIDENCE_MISSING"}}


def test_nt_g02_01_evidence_missing_does_not_imply_inventory_corruption() -> None:
    inventory = _load_inventory()
    ctx = _validation_sources(ga2r=_ga2r_with_seeded_missing_row())
    integrity, unresolved = validate_frz_inventory_and_qualification(inventory, **ctx)
    assert integrity == []
    assert unresolved
    assert validate_qualification_completeness_zero_missing(ctx["ga2r"])


def test_nt_g02_01_seeded_unknown_frz_id_refused() -> None:
    inventory = _load_inventory()
    poisoned = json.loads(json.dumps(inventory))
    poisoned["families"][0]["frz_rows"].append("FRZ-UNKNOWN-999")
    errors = validate_frz_inventory_integrity(poisoned, **_validation_sources())
    assert any("FRZ-UNKNOWN-999" in e for e in errors)


def test_nt_g02_01_seeded_missing_ga2r_for_code_fix_row_refused() -> None:
    inventory = _load_inventory()
    ga2r = _load_ga2r_rows()
    without_bnd05 = {k: v for k, v in ga2r.items() if k != "FRZ-BND-05"}
    integrity, _ = validate_frz_inventory_and_qualification(inventory, **_validation_sources(ga2r=without_bnd05))
    assert any("FRZ-BND-05" in e and "GA2R" in e for e in integrity)


def test_nt_g02_01_seeded_ownership_mismatch_refused() -> None:
    inventory = _load_inventory()
    ga2r = _load_ga2r_rows()
    poisoned_ga2r = dict(ga2r)
    frz_id = "FRZ-BND-05"
    poisoned_ga2r[frz_id] = {**ga2r[frz_id], "due_ticket": "T-IGX-999-Z"}
    ctx = _validation_sources(ga2r=poisoned_ga2r)
    errors = validate_frz_inventory_integrity(inventory, **ctx)
    assert any(frz_id in e for e in errors)


def test_nt_g02_01_legitimate_non_code_fix_frz_id_allowed() -> None:
    inventory = _load_inventory()
    inv_ids = _inventory_frz_ids(inventory)
    assert inv_ids - set(_load_code_fix_rows())
    assert validate_frz_inventory_integrity(inventory, **_validation_sources()) == []


def test_nt_g02_01_seeded_invalid_evidence_path_refused() -> None:
    inventory = _load_inventory()
    poisoned = json.loads(json.dumps(inventory))
    poisoned["families"][0]["gate_inventory"] = "tests/unit/__g02_seeded_missing_evidence__.py"
    errors = validate_frz_inventory_integrity(poisoned, **_validation_sources())
    assert any("__g02_seeded_missing_evidence__" in e for e in errors)


def test_nt_g02_01_historical_v5_evidence_does_not_require_duplicate_ga2r_entry() -> None:
    inventory = _load_inventory()
    ga2r = _ga2r_with_seeded_missing_row()
    historical = {k: v for k, v in ga2r.items() if k not in {"FRZ-PLG-06", "FRZ-OWN-02", "FRZ-CTR-01"}}
    integrity, unresolved = validate_frz_inventory_and_qualification(inventory, **_validation_sources(ga2r=historical))
    assert integrity == []
    assert unresolved


def test_nt_g02_01_red_first_out_remains_distinct_from_red_at_prefix() -> None:
    canonical = _load_code_fix_inventory()
    row = canonical["FRZ-PLG-07"]
    assert row["red_first_status"] == "RED_FIRST_OUT"
    assert "RED_FIRST_GA2R_RESULT.json" not in row["red_first_evidence_ref"]


def test_nt_g02_01_seeded_missing_historical_evidence_path_refused() -> None:
    inventory = _load_inventory()
    canonical = _load_code_fix_inventory()
    poisoned = dict(canonical)
    poisoned["FRZ-PLG-06"] = {
        **canonical["FRZ-PLG-06"],
        "red_first_evidence_ref": "tests/unit/__g02_seeded_missing_evidence__.py#FRZ-PLG-06",
    }
    ctx = _validation_sources()
    ctx["canonical"] = poisoned
    integrity, _ = validate_frz_inventory_and_qualification(inventory, **ctx)
    assert any("FRZ-PLG-06" in e and "missing" in e for e in integrity)


def test_nt_g02_01_seeded_invalid_referenced_row_identity_refused() -> None:
    inventory = _load_inventory()
    canonical = _load_code_fix_inventory()
    poisoned = dict(canonical)
    poisoned["FRZ-CTR-01"] = {
        **canonical["FRZ-CTR-01"],
        "red_first_evidence_ref": (
            "docs/project/maintainers/qualification/arch_freeze_program/continuation/"
            "RED_FIRST_V5_RESULT.json#FRZ-NOT-REAL"
        ),
    }
    ctx = _validation_sources()
    ctx["canonical"] = poisoned
    integrity, _ = validate_frz_inventory_and_qualification(inventory, **ctx)
    assert any("FRZ-CTR-01" in e and "invalid referenced row identity" in e for e in integrity)


def test_nt_g02_01_seeded_canonical_owner_mismatch_refused() -> None:
    inventory = _load_inventory()
    canonical = _load_code_fix_inventory()
    poisoned = dict(canonical)
    poisoned["FRZ-OWN-03"] = {**canonical["FRZ-OWN-03"], "owner_ticket": "T-IGX-999-Z"}
    ctx = _validation_sources()
    ctx["canonical"] = poisoned
    integrity, _ = validate_frz_inventory_and_qualification(inventory, **ctx)
    assert any("FRZ-OWN-03" in e and "canonical owner_ticket" in e for e in integrity)


def test_nt_g02_01_markdown_anchor_without_table_row_refused(tmp_path: Path) -> None:
    md = tmp_path / "seeded_v5_anchor.md"
    md.write_text(
        "# disposition\n\nMention of FRZ-PLG-99 in prose without a table row.\n",
        encoding="utf-8",
    )
    errors = _validate_historical_evidence_anchor("FRZ-PLG-99", md, "FRZ-PLG-99")
    assert errors
    assert any("invalid referenced row identity" in item for item in errors)


def test_nt_g02_01_markdown_frz_id_only_in_prose_refused(tmp_path: Path) -> None:
    md = tmp_path / "seeded_v5_prose.md"
    md.write_text(
        "# disposition\n\n| Row | note |\n| --- | --- |\n| `FRZ-OTHER` | x |\n\nFRZ-PLG-99 appears only here.\n",
        encoding="utf-8",
    )
    errors = _validate_historical_evidence_anchor("FRZ-PLG-99", md, "FRZ-PLG-99")
    assert errors


def test_nt_g02_01_markdown_valid_table_row_accepted(tmp_path: Path) -> None:
    frz_id = "FRZ-PLG-99"
    md = tmp_path / "seeded_v5_valid.md"
    md.write_text(
        f"# disposition\n\n| Row | note |\n| --- | --- |\n| `{frz_id}` | seeded |\n",
        encoding="utf-8",
    )
    assert _validate_historical_evidence_anchor(frz_id, md, frz_id) == []


def test_nt_g02_01_ga2r_red_at_prefix_with_evidence_missing_refused() -> None:
    canonical = _load_code_fix_inventory()
    ga2r = _load_ga2r_rows()
    frz_id = "FRZ-BND-05"
    row = {**canonical[frz_id], "red_first_status": "RED_AT_PREFIX"}
    poisoned_ga2r = {**ga2r[frz_id], "status": "EVIDENCE_MISSING"}
    errors = validate_effective_evidence_reference(frz_id, row, {frz_id: poisoned_ga2r})
    assert any("incompatible GA2R disposition" in item for item in errors)


def test_nt_g02_01_ga2r_missing_status_refused() -> None:
    canonical = _load_code_fix_inventory()
    ga2r = _load_ga2r_rows()
    frz_id = "FRZ-BND-05"
    row = canonical[frz_id]
    poisoned_ga2r = {**ga2r[frz_id], "status": ""}
    errors = validate_effective_evidence_reference(frz_id, row, {frz_id: poisoned_ga2r})
    assert any("missing GA2R status" in item for item in errors)


def test_nt_g02_01_ga2r_matching_status_accepted() -> None:
    canonical = _load_code_fix_inventory()
    ga2r = _load_ga2r_rows()
    frz_id = "FRZ-BND-05"
    row = canonical[frz_id]
    assert validate_effective_evidence_reference(frz_id, row, ga2r) == []


def test_nt_g02_01_pytest_name_only_in_comment_refused(tmp_path: Path) -> None:
    mod = tmp_path / "mod.py"
    mod.write_text(
        '# def test_only_in_comment():\n"""test_only_in_comment"""\nx = "test_only_in_comment"\n',
        encoding="utf-8",
    )
    assert not _python_module_defines_function(mod, "test_only_in_comment")
    mod.write_text("def test_only_in_comment():\n    assert True\n", encoding="utf-8")
    assert _python_module_defines_function(mod, "test_only_in_comment")


def test_nt_g02_01_pytest_parametrized_node_resolves_function_name() -> None:
    node = "test_nt_plg_02_external_structural_plugin_registers_without_core_patch[param]"
    assert _pytest_target_function_name(node) == (
        "test_nt_plg_02_external_structural_plugin_registers_without_core_patch"
    )
    path_part = "tests/unit/applications/test_nt_plg_red_first_probes.py"
    node_id = "test_nt_plg_02_external_structural_plugin_registers_without_core_patch"
    assert _validate_pytest_evidence_ref("FRZ-PLG-02", path_part, node_id) == []


def test_nt_g02_01_fully_settled_synthetic_inventory_passes() -> None:
    inventory = {
        "schema_version": "frz_evidence_surface_inventory.v1",
        "owner_ticket": "T-IGX-046-G",
        "families": [
            {
                "family_id": "SYN",
                "frz_rows": ["FRZ-PLG-07"],
                "gate_inventory": "tests/qualification/ebh_6/_family_l9_evidence.py",
            }
        ],
    }
    ctx = _validation_sources(ga2r={})
    integrity, unresolved = validate_frz_inventory_and_qualification(inventory, **ctx)
    assert integrity == []
    assert unresolved == []
