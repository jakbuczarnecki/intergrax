# © Artur Czarnecki. All rights reserved.
"""AFS-W2-03-P30 (PR A): the agent-tier register edits only fill or raise, and the decision record is quoted."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from scripts.governance import check_enterprise_debt_register as schema_gate
from scripts.qualification import ec_register_triage as gate

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
QUAL = ROOT / "docs/project/maintainers/qualification"
TRIAGE = QUAL / "arch_freeze_program/eder_triage"
EDITS = TRIAGE / "EDER_REGISTER_EDITS_AFS_W2_03_P30_A.jsonl"
REGISTER = QUAL / "enterprise_debt_register/register.jsonl"
RECORD = TRIAGE / "EDER_OPERATOR_DECISION_RECORD_AFS_W2_03_P30.md"
ALLOWED = {
    "needs_independent_audit",
    "needs_independent_audit_reason",
    "frz_arch_freeze_impact",
    "current_head_evidence",
}
FILLED = {
    "needs_independent_audit": {"no", "yes"},
    "frz_arch_freeze_impact": {"NONE", "CONDITIONS", "BLOCKS"},
}
# EDER-F-0204 is excepted by the Operator-tier PR (P30 B), so it is not listed here
# EDER-F-0136: bound to AFS-W3-18 and set PLANNED by the merged P80 application (PR #2079, 89ffea2e2b)
STILL_OPEN = {"EDER-D-0083": "TRIAGED", "EDER-D-0082": "INGESTED", "EDER-F-0136": "PLANNED"}


def _tool(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, TRIAGE / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _superseded() -> set[tuple[str, str, str]]:
    """Edit fields later re-set by the merged AFS-W2-03-P67 B2 agent-set disposition (PR #2068, 8d35a86a6e)."""
    data = json.loads((TRIAGE / "EDER_P30_EDITS_SUPERSEDED_BY_P67.json").read_text(encoding="utf-8"))
    return {tuple(t) for t in data["triples"]}


def _edits() -> list[dict[str, Any]]:
    return [json.loads(x) for x in EDITS.read_text(encoding="utf-8").splitlines() if x.strip()]


def _rows() -> dict[str, dict[str, Any]]:
    lines = [x for x in REGISTER.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {json.loads(x)["reg_id"]: json.loads(x) for x in lines}


def test_edits_only_fill_or_raise_and_touch_no_state_owner_or_criterion() -> None:
    edits = _edits()
    ids = [e["reg_id"] for e in edits]
    assert len(ids) == len(set(ids)) == 118
    for e in edits:
        assert set(e["set"]) <= ALLOWED, e["reg_id"]
        for field, allowed in FILLED.items():
            if field in e["set"]:
                assert e["set"][field] in allowed


def test_register_carries_the_edits_and_states_did_not_move_to_operator_tier() -> None:
    rows = _rows()
    for e in _edits():
        expected = {k: v for k, v in e["set"].items() if ("A", e["reg_id"], k) not in _superseded()}
        assert all(rows[e["reg_id"]][k] == v for k, v in expected.items()), e["reg_id"]
    assert all("lifecycle_state" not in e["set"] for e in _edits())  # the gate derives states; no edit sets one
    # later Operator-tier PRs (P30 B) add EXCEPTION_ACCEPTED, SUPERSEDED and WITHDRAWN rows; the 156 of P18/P27 stay
    assert sum(1 for r in rows.values() if r["lifecycle_state"] == "EXCEPTION_ACCEPTED") >= 156
    assert sum(1 for r in rows.values() if r["lifecycle_state"] == "CLOSED") >= 82
    for rid, state in STILL_OPEN.items():
        # the AFS-W2-03 final application (w2_03_final bucket records) may dispose a row that was still open here
        final = "w2_03_final" in str(rows[rid].get("closure_evidence"))
        assert rows[rid]["lifecycle_state"] == state or final, rid
    assert gate.main(["--check", str(REGISTER.parent)]) == 0
    assert schema_gate.check_register_dir(REGISTER.parent) == []  # the CI check enterprise-debt-register
    assert {r["severity_source"] for r in rows.values()} <= {"AUDIT_FINDING", "REGISTER_TOKEN", "OWNER_RATED", "NONE"}


def test_the_tool_refuses_a_second_application_and_a_changed_row() -> None:
    tool = _tool("apply_eder_agent_edits_p30")
    rows = _rows()
    changed, problems = tool.plan(_edits(), rows)
    assert changed == {} and len(problems) == 118
    rid = _edits()[0]["reg_id"]
    bad_row = dict(rows[rid], title="changed")
    _, bad = tool.plan([e for e in _edits() if e["reg_id"] == rid], {rid: bad_row})
    assert bad and "changed since" in bad[0]


def test_d0083_has_evidence_and_is_not_closed_and_the_record_quotes_the_decision() -> None:
    rows = _rows()
    row = rows["EDER-D-0083"]
    assert any("2026-12-11T02:29:18+01:00" in x and "not a closure" in x for x in row["current_head_evidence"])
    assert "w2_03_final" in str(row.get("closure_evidence")) or (
        not row.get("closure_evidence") and not row.get("closed_at_sha")
    )  # closed only by the AFS-W2-03 final application (bucket record), never by P30
    text = RECORD.read_text(encoding="utf-8")
    assert "Rozstrzygam decyzje z opublikowanego pakietu EDER P28" in text
    assert "I decide the items of the published EDER P28 package" in text
    assert "blank or missing projected tenant is NOT refused" in text
    assert "F-0015 is NOT accepted" in text.replace("EDER-F-0015", "F-0015")
    for rel in (
        "scripts/enterprise_audit/iiac_baseline_promotion.py",
        "scripts/maintenance/check_closed_world_tier_gate.py",
        "tests/unit/architecture/test_closed_world_tier_gate.py",
    ):
        assert (ROOT / rel).is_file(), rel


MUST_NOT_BE_NO = (
    "0202 0203 0224 0257 0259 0262 0267 0277 0284 0288 0390 0400 0403 0417 0435 0455 0456 "
    "0457 0458 0514 0517 0524 0528 0532 0533 0548 0549 0551"
).split()


def test_every_audit_need_edit_has_a_class_reason_and_audit_subject_rows_are_not_no() -> None:
    for e in _edits():
        if "needs_independent_audit" in e["set"]:
            reason = e["set"].get("needs_independent_audit_reason", "")
            assert reason.startswith("AFS-W2-03-P30 class "), e["reg_id"]
            cls = reason.split()[2].rstrip(":")
            assert cls in {"Y1", "Y2", "N1", "N2", "N3"}, e["reg_id"]
            assert (e["set"]["needs_independent_audit"] == "yes") == cls.startswith("Y"), e["reg_id"]
    rows = _rows()
    for n in MUST_NOT_BE_NO:
        assert rows[f"EDER-D-{n}"]["needs_independent_audit"] == "yes", n
    record = RECORD.read_text(encoding="utf-8")
    assert "2a. Audit-need classes" in record
