# © Artur Czarnecki. All rights reserved.
"""AFS-W2-03-P18: the prepared EDER register edits are exact, inert until signed, and valid once signed."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest
from scripts.governance import agent_merge as guard
from scripts.qualification import ec_register_triage as gate
from scripts.qualification import eder_freeze_counters as eder

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
TRIAGE = ROOT / "docs/project/maintainers/qualification/arch_freeze_program/eder_triage"
EDITS = TRIAGE / "EDER_REGISTER_EDITS_AFS_W2_03_P18.jsonl"
REGISTER = ROOT / "docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl"
FAKE_SHA = "a" * 40
ACCEPTED = ("A", "B", "C", "D", "F2A", "F2C", "F3", "X", "D0750")  # the Operator's chat decision of 2026-12-14
PENDING = ("F1", "F1X", "RATIFY", "D0171")
PRE_G2 = ("EDER-D-0005", "EDER-D-0364", "EDER-D-0371", "EDER-F-0067", "EDER-F-0116")
EXPECTED = {
    "A": 16, "B": 5, "C": 17, "D": 11, "F2A": 12, "F2C": 8, "F3": 24, "X": 7,
    "F1": 18, "F1X": 19, "RATIFY": 16, "D0171": 1, "D0750": 1,
}  # fmt: skip
EXCLUDED = ("EDER-D-0659", "EDER-D-0660", "EDER-D-0759", "EDER-D-0769", "EDER-F-0169")
SHA_REF = re.compile(r"[^\s@]+@[0-9a-f]{40}\b")
NEEDED = (
    "closure_evidence", "closed_at_sha", "closed_by", "reviewed_by",
    "acceptance_record", "accepting_authority", "exception_scope_ref", "review_by_or_reopen",
)  # fmt: skip


def _apply_module() -> Any:
    spec = importlib.util.spec_from_file_location("apply_p18", TRIAGE / "apply_eder_signed_records_p18.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _edits() -> list[dict[str, Any]]:
    return [json.loads(x) for x in EDITS.read_text(encoding="utf-8").splitlines() if x.strip()]


def _rows() -> dict[str, dict[str, Any]]:
    lines = [x for x in REGISTER.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {json.loads(x)["reg_id"]: json.loads(x) for x in lines}


def _signed(text: str) -> str:
    return text.replace("Operator: ______________ | Date: ______________", "Operator: Test Signer | Date: 2026-01-01")


def test_edits_cover_the_proposed_sets_exactly() -> None:
    edits = _edits()
    ids = [e["reg_id"] for e in edits]
    assert len(ids) == len(set(ids)) == sum(EXPECTED.values()) == 155
    for group, count in EXPECTED.items():
        assert sum(1 for e in edits if e["group"] == group) == count, group
    assert not set(ids) & set(EXCLUDED)
    assert not any(e["set"].get("severity") or e["set"].get("frz_arch_freeze_impact") for e in edits)
    assert not any("closure_condition" in e["set"] or "needs_independent_audit" in e["set"] for e in edits)


def _text(group: str) -> str:
    return (TRIAGE / f"EDER_SIGNATURE_RECORD_{group}_AFS_W2_03_P18.md").read_text(encoding="utf-8")


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_accepted_rows_carry_exactly_the_edit_and_pending_rows_are_untouched() -> None:
    apply = _apply_module()
    rows = _rows()
    for e in _edits():
        row = rows[e["reg_id"]]
        if e["group"] in ACCEPTED:
            sha = row["closed_at_sha"]
            signer = apply.signed_by(_text(e["group"]))
            assert signer and SHA_REF.search(row["acceptance_record"]) and sha in row["acceptance_record"]
            for key, value in e["set"].items():
                assert row[key] == value.replace("{SIGNER}", signer).replace("{RECORD_SHA}", sha), (e["reg_id"], key)
        else:
            assert row["lifecycle_state"] == "TRIAGED" and apply.row_hash(row) == e["base_sha256"], e["reg_id"]
    assert sum(1 for r in rows.values() if r["lifecycle_state"] == "EXCEPTION_ACCEPTED") == 101
    assert not set(PRE_G2) & {e["reg_id"] for e in _edits()}


def test_records_nine_accepted_with_decision_and_four_pending_unsigned() -> None:
    apply = _apply_module()
    for group in EXPECTED:
        text = _text(group)
        if group in ACCEPTED:
            assert text.startswith("# ") and "Status: ACCEPTED by the recorded chat decision" in text
            assert "I accept the recommended EDER cards" in text and "not a handwritten signature" in text
            assert "PENDING OPERATOR SIGNATURE" not in text and apply.signed_by(text)
        else:
            assert "Status: PENDING OPERATOR SIGNATURE" in text and "NOT accepted" in text
            assert apply.signed_by(text) is None and "Date: ______________" in text
        for e in (x for x in _edits() if x["group"] == group):
            assert f"`{e['reg_id']}`" in text


def test_a_second_application_a_pending_card_and_an_unknown_card_are_refused() -> None:
    apply = _apply_module()
    rows = _rows()
    changed, _, problems = apply.plan(_edits(), rows, FAKE_SHA, _read)
    assert changed == {} and len(problems) == 101 and all("already applied" in p for p in problems)
    for cards, word in ((["F1"], "not signed"), (["F1X", "RATIFY"], "not signed"), (["ZZ"], "unknown")):
        _, _, bad = apply.plan(_edits(), rows, FAKE_SHA, _read, cards)
        assert bad and any(word in b for b in bad)


def test_unlisted_row_is_refused_and_pending_edits_stay_unapplied_by_the_tool() -> None:
    apply = _apply_module()
    rows = _rows()
    edits = _edits() + [dict(_edits()[0], reg_id="EDER-Z-9999", group="F1")]
    signed_f1 = lambda p: _signed(_read(p))  # noqa: E731
    _, _, problems = apply.plan(edits, rows, FAKE_SHA, signed_f1, ["F1"])
    assert any("EDER-Z-9999: not in the register" in p for p in problems)
    _, signers, problems = apply.plan(_edits(), rows, FAKE_SHA, _read, ["F1"])
    assert "F1" not in signers and problems


def test_signing_the_pending_cards_later_gives_valid_rows_and_operator_tier(tmp_path: Path) -> None:
    apply = _apply_module()
    rows = _rows()
    old_text = REGISTER.read_text(encoding="utf-8")
    signed = lambda p: _signed(_read(p))  # noqa: E731
    changed, signers, problems = apply.plan(_edits(), rows, FAKE_SHA, signed, list(PENDING))
    assert problems == [] and len(changed) == 54 and set(PENDING) <= set(signers)
    for rid, row in changed.items():
        assert row["lifecycle_state"] == row["disposition"] == "EXCEPTION_ACCEPTED"
        assert all(row.get(f) for f in NEEDED), rid
        assert SHA_REF.search(row["acceptance_record"]) and FAKE_SHA in row["acceptance_record"]
        dumped = json.dumps(row)
        assert "Test Signer" in row["closed_by"] and "{SIGNER}" not in dumped and "{RECORD_SHA}" not in dumped
        for keep in ("severity", "frz_arch_freeze_impact", "needs_independent_audit", "closure_condition"):
            assert row[keep] == rows[rid][keep], (rid, keep)
    new_lines = [json.dumps(changed.get(k, v), ensure_ascii=False) for k, v in rows.items()]
    out = tmp_path / "register.jsonl"
    out.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    assert gate.main(["--check", str(tmp_path)]) == 0
    counts = eder.counters([json.loads(x) for x in new_lines], None)["freeze_disposition"]
    assert counts[eder.ACCEPTED_RESIDUAL] == 155 and counts[eder.FIXED] == 78 and counts[eder.DEFERRED] == 9
    assert guard._classify_debt(old_text, out.read_text(encoding="utf-8")) is not None


def test_committed_register_now_has_101_accepted_rows_counted() -> None:
    counts = eder.counters(list(_rows().values()), None)["freeze_disposition"]
    assert counts[eder.ACCEPTED_RESIDUAL] == 101 and counts[eder.FIXED] == 78 and counts[eder.DEFERRED] == 9
