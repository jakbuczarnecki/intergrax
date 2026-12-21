# © Artur Czarnecki. All rights reserved.
"""AFS-W2-03-P27: the final EDER register edits are exact, scoped, and left out what must stay out."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest
from scripts.qualification import ec_register_triage as gate
from scripts.qualification import eder_freeze_counters as eder

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
QUAL = ROOT / "docs/project/maintainers/qualification"
TRIAGE = QUAL / "arch_freeze_program/eder_triage"
EDITS = TRIAGE / "EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl"
REGISTER = QUAL / "enterprise_debt_register/register.jsonl"
OLD = "ac2e9d148130d1129a61792fe2a944ecb607e743"
NEW = "0f87e79c0332c7134a6492b402ba0cbe6b279fa4"
SHA_REF = re.compile(r"[^\s@]+@[0-9a-f]{40}\b")
DISPOSED_LATER_MARKERS = ("w2_03_final", "OD-AF-40-W7-EDER-ROW-RULINGS-OPTION-A")
EXPECTED = {"SHAFIX": 101, "F1": 17, "F1X": 19, "RATIFY": 16, "D0171": 1, "Q": 2}
LEFT_OUT = {
    "EDER-D-0740": "TRIAGED",  # live defect D-0742: the STATE-X suite does not collect
    "EDER-D-0742": "TRIAGED",
    "EDER-D-0364": "TRIAGED",  # triaged by the AFS-W2-03 B2 agent set
    "EDER-D-0371": "TRIAGED",
    "EDER-F-0116": "TRIAGED",  # Q4: code guard, not an exception
}
NEEDED = (
    "closure_evidence", "closed_at_sha", "closed_by", "reviewed_by",
    "acceptance_record", "accepting_authority", "exception_scope_ref", "review_by_or_reopen",
)  # fmt: skip
GUARDED = (
    "severity", "frz_arch_freeze_impact", "needs_independent_audit",
    "closure_condition", "reopen_condition", "owner_ref",
)  # fmt: skip


def _tool() -> Any:
    spec = importlib.util.spec_from_file_location("apply_p27", TRIAGE / "apply_eder_operator_decisions_p27.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _edits() -> list[dict[str, Any]]:
    return [json.loads(x) for x in EDITS.read_text(encoding="utf-8").splitlines() if x.strip()]


def _rows() -> dict[str, dict[str, Any]]:
    lines = [x for x in REGISTER.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {json.loads(x)["reg_id"]: json.loads(x) for x in lines}


def _record(name: str) -> str:
    return (TRIAGE / name).read_text(encoding="utf-8")


def test_edit_groups_and_nothing_that_must_stay_out() -> None:
    edits = _edits()
    ids = [e["reg_id"] for e in edits]
    assert len(ids) == len(set(ids)) == 156
    for group, count in EXPECTED.items():
        assert sum(1 for e in edits if e["group"] == group) == count, group
    assert not set(ids) & set(LEFT_OUT)
    for e in edits:
        assert not set(e["set"]) & set(GUARDED), e["reg_id"]
        if e["group"] == "SHAFIX":
            assert set(e["set"]) <= {"acceptance_record", "closed_at_sha", "closure_evidence", "source_evidence"}
            assert OLD not in json.dumps(e["set"]) and NEW in e["set"]["closed_at_sha"]


def test_committed_register_matches_the_edits_and_left_out_rows_are_untouched() -> None:
    rows = _rows()
    for e in _edits():
        row = rows[e["reg_id"]]
        assert row["lifecycle_state"] == "EXCEPTION_ACCEPTED", e["reg_id"]
        assert all(row[k] == v for k, v in e["set"].items()), e["reg_id"]
        assert all(row.get(f) for f in NEEDED) and SHA_REF.search(row["acceptance_record"])
        assert OLD not in json.dumps(row) and "{SIGNER}" not in json.dumps(row)
    for rid, state in LEFT_OUT.items():
        # a left-out row may later be disposed by the AFS-W2-03 final application (rulings record of 2026-12-18)
        final = any(m in str(rows[rid].get("closure_evidence")) for m in DISPOSED_LATER_MARKERS)
        assert rows[rid]["lifecycle_state"] == state or final, rid
    # later Operator-tier PRs (P30 B) add further EXCEPTION_ACCEPTED rows; the 156 of P18/P27 stay accepted
    accepted = sum(1 for r in rows.values() if r["lifecycle_state"] == "EXCEPTION_ACCEPTED")
    assert accepted >= 156
    counts = eder.counters(list(rows.values()), None)["freeze_disposition"]
    assert counts[eder.ACCEPTED_RESIDUAL] == accepted and counts[eder.FIXED] >= 82 and counts.get(eder.DEFERRED, 0) == 0
    assert gate.main(["--check", str(REGISTER.parent)]) == 0


def test_the_tool_refuses_a_second_application_and_a_changed_row() -> None:
    tool = _tool()
    rows = _rows()
    changed, problems = tool.plan(_edits(), rows)
    assert changed == {} and len(problems) == 156
    row = dict(rows["EDER-D-0731"], severity="HIGH")
    _, bad = tool.plan([e for e in _edits() if e["reg_id"] == "EDER-D-0731"], {"EDER-D-0731": row})
    assert bad and "changed since" in bad[0]
    ghost = dict(_edits()[0], reg_id="EDER-Z-9999")
    assert "not in the register" in tool.plan([ghost], rows)[1][0]


def test_decision_records_carry_the_operator_words_and_the_merge_rule_not_a_signature() -> None:
    for name in ("F1", "F1X", "RATIFY", "D0171"):
        text = _record(f"EDER_SIGNATURE_RECORD_{name}_AFS_W2_03_P18.md")
        assert "DECIDED BY THE OPERATOR IN CHAT" in text
        assert "EFFECTIVE ONLY BY THE OPERATOR'S OWN MERGE OF PR #1997" in text
        assert "PENDING OPERATOR SIGNATURE" not in text and "SIGNATURE: I accept" not in text
        assert "English rendering" in text and "refusal is possible" in text
    q = _record("EDER_SIGNATURE_RECORD_Q_AFS_W2_03_P27.md")
    assert "EDER-D-0364" in q and "NOT QUALIFIED" in q
    assert "NOT declared met at 0" in q and "NOT mechanically proven" in q


def test_f1_records_name_the_residual_map_the_qualification_and_leave_d0740_out() -> None:
    f1 = _record("EDER_SIGNATURE_RECORD_F1_AFS_W2_03_P18.md")
    f1x = _record("EDER_SIGNATURE_RECORD_F1X_AFS_W2_03_P18.md")
    for text in (f1, f1x):
        assert "Missing evidence is not a PASS" in text and "replaces no qualification" in text
    for e in _edits():
        text = f1 if e["group"] == "F1" else f1x if e["group"] == "F1X" else None
        if text:
            assert re.search(rf"\| `{e['reg_id']}` \| [^|]+ \| [^|]*(AFS-W|none stage-specific)", text), e["reg_id"]
    assert "LEFT OUT of this acceptance: `EDER-D-0740`" in f1 and "EDER-D-0742" in f1
    assert "left out by P27" in f1


def test_ratify_table_quotes_only_text_that_is_in_the_signed_record() -> None:
    text = _record("EDER_SIGNATURE_RECORD_RATIFY_AFS_W2_03_P18.md")
    source = (QUAL / "CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md").read_text(encoding="utf-8")
    ids = sorted(e["reg_id"] for e in _edits() if e["group"] == "RATIFY")
    assert len(ids) == 16
    section = text.split("## Ratification by name", 1)[1].split("## Signed texts", 1)[0]
    table = [x for x in section.splitlines() if x.startswith("| <a id=")]
    assert len(table) == 16
    for line in table:
        cells = line.split(" | ")
        assert len(cells) == 4 and re.search(r"MET|NOT CHECKABLE|NOT MET", cells[-1])
        for quote in re.findall(r"&gt; (.*?)(?:<br>|$)", cells[-2]):
            assert quote.strip() in source, quote[:60]
    assert "SIGNED_WITH_CONDITIONS" in text and "neither accepted nor waived" in text
    assert "ratified only WITH that condition" in text


def test_d0171_is_scoped_to_development_and_the_threat_model_is_a_draft() -> None:
    text = _record("EDER_SIGNATURE_RECORD_D0171_AFS_W2_03_P18.md")
    row = _rows()["EDER-D-0171"]
    assert "development only" in row["exception_scope_ref"] and "main stays strict" in row["exception_scope_ref"]
    assert row["frz_arch_freeze_impact"] == "BLOCKS" and row["needs_independent_audit"] == "yes"
    assert "is a DRAFT and is NOT presented as approved" in text and "`main` stays strict" in text
    assert "--published" in text and "NOT run" in text


def test_sha_correction_record_states_the_blobs() -> None:
    text = _record("EDER_SHA_CORRECTION_RECORD_AFS_W2_03_P27.md")
    assert OLD in text and NEW in text and "not an ancestor" in text and "byte-identical" in text
    for blob in re.findall(r"\| ([0-9a-f]{40}) \|", text):
        assert len(blob) == 40
