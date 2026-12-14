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


def test_each_edit_matches_the_current_row_or_the_row_is_already_accepted() -> None:
    apply = _apply_module()
    rows = _rows()
    for e in _edits():
        row = rows[e["reg_id"]]
        assert row["lifecycle_state"] == "EXCEPTION_ACCEPTED" or apply.row_hash(row) == e["base_sha256"], e["reg_id"]


def test_every_record_exists_unsigned_with_an_empty_line_and_every_row() -> None:
    apply = _apply_module()
    for group in EXPECTED:
        text = (TRIAGE / f"EDER_SIGNATURE_RECORD_{group}_AFS_W2_03_P18.md").read_text(encoding="utf-8")
        assert "PENDING OPERATOR SIGNATURE" in text
        assert apply.signed_by(text) is None
        assert apply.signed_by(_signed(text)) == "Test Signer"
        for e in (x for x in _edits() if x["group"] == group):
            assert f"`{e['reg_id']}`" in text


def test_nothing_is_applied_while_the_records_are_unsigned() -> None:
    apply = _apply_module()
    unsigned = lambda p: (ROOT / p).read_text(encoding="utf-8")  # noqa: E731
    changed, signers, problems = apply.plan(_edits(), _rows(), FAKE_SHA, unsigned)
    assert (changed, signers, problems) == ({}, {}, [])


def test_signed_apply_gives_valid_exception_rows_and_operator_tier_for_the_guard(tmp_path: Path) -> None:
    apply = _apply_module()
    rows = _rows()
    signed = lambda p: _signed((ROOT / p).read_text(encoding="utf-8"))  # noqa: E731
    changed, signers, problems = apply.plan(_edits(), rows, FAKE_SHA, signed)
    assert problems == [] and len(changed) == 155 and set(signers) == set(EXPECTED)
    for rid, row in changed.items():
        assert row["lifecycle_state"] == row["disposition"] == "EXCEPTION_ACCEPTED"
        assert all(row.get(f) for f in NEEDED), rid
        assert SHA_REF.search(row["acceptance_record"]) and FAKE_SHA in row["acceptance_record"]
        dumped = json.dumps(row)
        assert "Test Signer" in row["closed_by"] and "{SIGNER}" not in dumped and "{RECORD_SHA}" not in dumped
        for keep in ("severity", "frz_arch_freeze_impact", "needs_independent_audit", "closure_condition"):
            assert row[keep] == rows[rid][keep], (rid, keep)
        assert row["frz_arch_freeze_impact"] in ("BLOCKS", "CONDITIONS", "NONE")
    new_lines = [json.dumps(changed.get(k, v), ensure_ascii=False) for k, v in rows.items()]
    out = tmp_path / "register.jsonl"
    out.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    assert gate.main(["--check", str(tmp_path)]) == 0
    new_rows = [apply.json.loads(x) for x in new_lines]
    by_class = eder.counters(new_rows, None)["freeze_disposition"]
    assert by_class[eder.ACCEPTED_RESIDUAL] == 155 and by_class[eder.FIXED] == 78
    assert by_class[eder.DEFERRED] == 25 - 16
    old_text = REGISTER.read_text(encoding="utf-8")
    assert guard._classify_debt(old_text, out.read_text(encoding="utf-8")) is not None
