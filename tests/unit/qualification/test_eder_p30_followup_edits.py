"""AFS-W2-03-P30 follow-up: evidence-only register edits, the rows left to PR 2020 are untouched."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRIAGE = ROOT / "docs/project/maintainers/qualification/arch_freeze_program/eder_triage"
EDITS = TRIAGE / "EDER_REGISTER_EDITS_AFS_W2_03_P30_FOLLOWUP.jsonl"
REGISTER = ROOT / "docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl"
PR2020_ROWS = (
    "D-0403 D-0408 D-0077 D-0081 D-0240 D-0234 D-0524 D-0528 D-0532 D-0206 D-0236 D-0459 "
    "F-0120 F-0143 F-0187 F-0189 F-0193 F-0194"
).split()
DECIDED_FINAL = "w2_03_final"  # closure_evidence marker of rows disposed by the AFS-W2-03 final application
# edit rows whose appended line was replaced later (AFS-W2-03-P67 PR 2068, final application PR 2189)
REPLACED_BY_FINAL = frozenset(
    f"EDER-{n}"
    for n in (
        "D-0011 D-0012 D-0070 F-0010 F-0030 F-0044 F-0048 F-0057 F-0085 F-0086 F-0089 F-0095 F-0109 F-0130 F-0234"
    ).split()
)
STAY_OPEN = ("EDER-D-0070", "EDER-D-0740", "EDER-D-0742", "EDER-F-0098")


def _edits() -> list[dict]:
    return [json.loads(x) for x in EDITS.read_text(encoding="utf-8").splitlines() if x.strip()]


def _rows() -> dict[str, dict]:
    text = REGISTER.read_text(encoding="utf-8")
    return {json.loads(x)["reg_id"]: json.loads(x) for x in text.splitlines() if x.strip()}


def test_edits_only_append_one_evidence_line_and_leave_pr2020_rows_alone() -> None:
    edits = _edits()
    assert len(edits) == 20
    ids = {e["reg_id"] for e in edits}
    assert not ids & {f"EDER-{n}" for n in PR2020_ROWS}
    rows = _rows()
    for e in edits:
        assert set(e["set"]) == {"current_head_evidence"}, e["reg_id"]
        line = e["set"]["current_head_evidence"][-1]
        row = rows[e["reg_id"]]
        if line not in row.get("current_head_evidence", []):
            # only a row disposed later by the AFS-W2-03 final application (PR 2189, 26e8fa20c6) may have had
            # its evidence replaced; it must carry the final-application record marker and a closed/accepted state
            assert e["reg_id"] in REPLACED_BY_FINAL, e["reg_id"]
            assert DECIDED_FINAL in str(row.get("closure_evidence")), e["reg_id"]
            assert row["lifecycle_state"] in {"CLOSED", "EXCEPTION_ACCEPTED"}, e["reg_id"]
        assert "independently verified" not in line.lower(), e["reg_id"]


def test_rows_with_a_run_or_an_audit_need_stay_open() -> None:
    rows = _rows()
    for rid in STAY_OPEN:
        if "w2_03_final" in str(rows[rid].get("closure_evidence")):
            continue  # disposed later by the AFS-W2-03 final application (bucket record, rulings record)
        assert rows[rid]["lifecycle_state"] not in {"CLOSED", "EXCEPTION_ACCEPTED"}, rid


def test_record_names_the_missing_audit_records_and_the_runs() -> None:
    record = (TRIAGE / "EDER_AGENT_FOLLOWUP_RECORD_AFS_W2_03_P30.md").read_text(encoding="utf-8")
    assert "do not exist in the repository" in record
    runs = (TRIAGE / "EDER_P30_FOLLOWUP_GATE_RUNS.txt").read_text(encoding="utf-8")
    assert "7 passed" in runs and "249 passed, 1 skipped" in runs
