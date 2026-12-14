# © Artur Czarnecki. All rights reserved.
"""AFS-W2-03-P18: the prepared EDER edit list is exact. Apply and state checks moved to the P27 test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
TRIAGE = ROOT / "docs/project/maintainers/qualification/arch_freeze_program/eder_triage"
EDITS = TRIAGE / "EDER_REGISTER_EDITS_AFS_W2_03_P18.jsonl"
EXPECTED = {
    "A": 16, "B": 5, "C": 17, "D": 11, "F2A": 12, "F2C": 8, "F3": 24, "X": 7,
    "F1": 18, "F1X": 19, "RATIFY": 16, "D0171": 1, "D0750": 1,
}  # fmt: skip
EXCLUDED = ("EDER-D-0659", "EDER-D-0660", "EDER-D-0759", "EDER-D-0769", "EDER-F-0169")


def _edits() -> list[dict[str, Any]]:
    return [json.loads(x) for x in EDITS.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_edits_cover_the_proposed_sets_exactly() -> None:
    edits = _edits()
    ids = [e["reg_id"] for e in edits]
    assert len(ids) == len(set(ids)) == sum(EXPECTED.values()) == 155
    for group, count in EXPECTED.items():
        assert sum(1 for e in edits if e["group"] == group) == count, group
    assert not set(ids) & set(EXCLUDED)
    assert not any(e["set"].get("severity") or e["set"].get("frz_arch_freeze_impact") for e in edits)
    assert not any("closure_condition" in e["set"] or "needs_independent_audit" in e["set"] for e in edits)
