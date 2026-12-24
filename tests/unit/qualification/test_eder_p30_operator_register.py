# © Artur Czarnecki. All rights reserved.
"""AFS-W2-03-P30 (PR B): the Operator-tier EDER register edits are exact, covered, and keep the open holders."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from scripts.governance.check_enterprise_debt_register import check_register_dir
from scripts.qualification import ec_register_triage as gate

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
QUAL = ROOT / "docs/project/maintainers/qualification"
TRIAGE = QUAL / "arch_freeze_program/eder_triage"
EDITS = TRIAGE / "EDER_REGISTER_EDITS_AFS_W2_03_P30_B.jsonl"
REGISTER = QUAL / "enterprise_debt_register/register.jsonl"
OPEN = {"INGESTED", "TRIAGED", "PLANNED", "IN_PROGRESS", "VERIFYING", "REOPENED"}
DISPOSED_LATER_MARKERS = ("w2_03_final", "OD-AF-40-W7-EDER-ROW-RULINGS-OPTION-A", "OD-AF-56-EDER-RESIDUALS-AND-DF-040")


def _open_or_disposed_final(row: dict[str, Any]) -> bool:
    return row["lifecycle_state"] in OPEN or any(m in str(row.get("closure_evidence")) for m in DISPOSED_LATER_MARKERS)


COUNTS = {"C7": 2, "C5": 83, "WITHDRAWN": 45, "SUPERSEDED": 41, "HIGH": 25, "EXC": 11, "OPD04": 6, "OPD03": 5}


def _superseded() -> set[tuple[str, str, str]]:
    """Edit fields later re-set by the merged AFS-W2-03-P67 B2 agent-set disposition (PR #2068, 8d35a86a6e)."""
    data = json.loads((TRIAGE / "EDER_P30_EDITS_SUPERSEDED_BY_P67.json").read_text(encoding="utf-8"))
    return {tuple(t) for t in data["triples"]}


def _edits() -> list[dict[str, Any]]:
    return [json.loads(x) for x in EDITS.read_text(encoding="utf-8").splitlines() if x.strip()]


def _rows() -> dict[str, dict[str, Any]]:
    text = REGISTER.read_text(encoding="utf-8")
    return {json.loads(x)["reg_id"]: json.loads(x) for x in text.split("\n") if x.strip()}


def _tool() -> Any:
    path = TRIAGE / "apply_eder_operator_register_p30_b.py"
    spec = importlib.util.spec_from_file_location("apply_p30_b", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _by_group() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for e in _edits():
        for g in e["group"].split("+"):
            out.setdefault(g, []).append(e)
    return out


def test_counts_per_group_and_every_edit_names_its_covering_decision() -> None:
    edits = _edits()
    assert len(edits) == len({e["reg_id"] for e in edits}) == 218
    assert {g: len(v) for g, v in _by_group().items()} == COUNTS
    assert all(e["covers"].startswith("Operator decision of 2026-12-14") for e in edits)


def test_register_carries_the_edits_and_left_out_rows_stay_open() -> None:
    rows = _rows()
    for e in _edits():
        row = rows[e["reg_id"]]
        expected = {k: v for k, v in e["set"].items() if ("B", e["reg_id"], k) not in _superseded()}
        assert all(row[k] == v for k, v in expected.items()), e["reg_id"]
    left = json.loads((TRIAGE / "EDER_P30_B_LEFT_OUT.json").read_text(encoding="utf-8"))
    for rid in left:
        assert _open_or_disposed_final(rows[rid]), rid


def test_withdrawals_stand_only_while_their_holder_row_is_open() -> None:
    rows = _rows()
    withdrawn = _by_group()["WITHDRAWN"]
    assert any(e["holders"] for e in withdrawn)
    for e in withdrawn:
        assert rows[e["reg_id"]]["lifecycle_state"] == "WITHDRAWN"
        for h in e["holders"]:
            assert _open_or_disposed_final(rows[h]), (e["reg_id"], h)
            assert h in e["set"]["closure_evidence"]


def test_survivors_exist_stay_open_and_the_debt_stays_on_them() -> None:
    rows = _rows()
    for e in _by_group()["SUPERSEDED"]:
        row = rows[e["reg_id"]]
        assert row["superseded_by"] in row["linked_reg_ids"]
        assert _open_or_disposed_final(rows[row["superseded_by"]]), e["reg_id"]


def test_high_rows_are_owner_rated_and_never_withdrawn_or_superseded() -> None:
    rows = _rows()
    for e in _by_group()["HIGH"]:
        row = rows[e["reg_id"]]
        assert row["severity"] == "HIGH" and row["severity_source"] == "OWNER_RATED"
        assert row["lifecycle_state"] not in {"WITHDRAWN", "SUPERSEDED"}


def test_exceptions_name_scope_trigger_and_keep_severity_and_impact() -> None:
    rows = _rows()
    for e in _by_group()["EXC"] + _by_group()["OPD03"]:
        row = rows[e["reg_id"]]
        assert row["lifecycle_state"] == row["disposition"] == "EXCEPTION_ACCEPTED"
        assert row["frz_arch_freeze_impact"] in {"BLOCKS", "CONDITIONS", "NONE"}
        assert "scoped:" in row["exception_scope_ref"] and row["review_by_or_reopen"]
        assert "effective only by the Operator's own merge" in row["accepting_authority"]
        assert "severity" not in e["set"] and "frz_arch_freeze_impact" not in e["set"]


def test_the_record_lists_every_left_out_row() -> None:
    left = json.loads((TRIAGE / "EDER_P30_B_LEFT_OUT.json").read_text(encoding="utf-8"))
    assert {"EDER-F-0015", "EDER-F-0059"} <= set(left)
    record = (TRIAGE / "EDER_OPERATOR_REGISTER_RECORD_AFS_W2_03_P30_B.md").read_text(encoding="utf-8")
    assert all(rid in record for rid in left)
    assert "effective only by the Operator's own merge" in record


def test_gates_and_tool() -> None:
    assert check_register_dir(REGISTER.parent) == []
    assert gate.main(["--check", str(REGISTER.parent)]) == 0
    changed, problems = _tool().plan(_edits(), _rows())
    assert changed == {} and len(problems) == 218
    lists = json.loads((TRIAGE / "EDER_P30_B_LISTS.json").read_text(encoding="utf-8"))
    assert lists["c2_NEWLY_CONFIRMED_SLOT"]["ids"] == []


def test_c7_owner_and_blocks_limitations_carry_their_notes() -> None:
    rows = _rows()
    for rid in ("EDER-D-0040", "EDER-D-0419"):
        assert rows[rid]["owner_ref"] == "ARCH-FREEZE" and "AFS-W2-03" in rows[rid]["owner_raw"]
    for rid in ("EDER-F-0019", "EDER-F-0097"):
        scope = rows[rid]["exception_scope_ref"]
        assert "lost evidence only" in scope and "no FRZ row" in scope and "independent audit" in scope
    for e in _by_group()["OPD03"]:
        assert "Specific trigger taken from the row: reopen when" in e["set"]["review_by_or_reopen"]
