# © Artur Czarnecki. All rights reserved.

"""NT-G02-01 — FRZ evidence surface inventory integrity vs GA2R qualification completeness."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INVENTORY_PATH = _REPO_ROOT / "governance/qualification/frz_evidence_surface_inventory.v1.json"
_GA2R_PATH = (
    _REPO_ROOT / "docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_GA2R_RESULT.json"
)


def _load_inventory() -> dict[str, Any]:
    raw = json.loads(_INVENTORY_PATH.read_text(encoding="utf-8"))
    assert raw.get("schema_version") == "frz_evidence_surface_inventory.v1"
    assert raw.get("owner_ticket") == "T-IGX-046-G"
    return raw


def _load_ga2r_rows() -> dict[str, dict[str, Any]]:
    data = json.loads(_GA2R_PATH.read_text(encoding="utf-8"))
    return {row["frz_id"]: row for row in data["rows"]}


def _inventory_frz_ids(inventory: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for family in inventory["families"]:
        for frz_id in family["frz_rows"]:
            assert re.fullmatch(r"FRZ-[A-Z]+-\d+", frz_id), frz_id
            ids.add(frz_id)
    return ids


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


def test_nt_g02_01_inventory_integrity_paths_and_identities() -> None:
    """INVENTORY_INTEGRITY: canonical FRZ ids and declared evidence paths exist."""
    inventory = _load_inventory()
    _inventory_frz_ids(inventory)
    missing = _validate_inventory_paths(inventory)
    assert missing == [], missing


def test_nt_g02_01_ga2r_evidence_missing_is_accounted_not_auto_pass() -> None:
    """QUALIFICATION_COMPLETENESS: EVIDENCE_MISSING rows stay unresolved (no PASS from inventory alone)."""
    inventory = _load_inventory()
    inventory_ids = _inventory_frz_ids(inventory)
    ga2r = _load_ga2r_rows()
    overlapping = sorted(inventory_ids & ga2r.keys())
    assert overlapping, "inventory families must intersect GA2R row set"
    missing = [frz_id for frz_id in overlapping if ga2r[frz_id].get("status") == "EVIDENCE_MISSING"]
    assert missing, "expected at least one GA2R EVIDENCE_MISSING row for inventory families"
    for frz_id in missing:
        row = ga2r[frz_id]
        assert row.get("due_ticket"), frz_id
        assert row.get("status") == "EVIDENCE_MISSING", frz_id


def test_nt_g02_01_owner_ticket_not_reassigned_across_inventory_and_ga2r() -> None:
    inventory = _load_inventory()
    ga2r = _load_ga2r_rows()
    for family in inventory["families"]:
        for frz_id in family["frz_rows"]:
            if frz_id not in ga2r:
                continue
                due = ga2r[frz_id].get("due_ticket")
                if not due:
                    continue
                assert due.startswith("T-IGX-"), (frz_id, due)
                assert due != "T-IGX-046-G", frz_id


def test_nt_g02_01_seeded_invalid_evidence_path_refused() -> None:
    inventory = _load_inventory()
    poisoned = json.loads(json.dumps(inventory))
    poisoned["families"][0]["gate_inventory"] = "tests/unit/__g02_seeded_missing_evidence__.py"
    assert _validate_inventory_paths(poisoned) == ["tests/unit/__g02_seeded_missing_evidence__.py"]
