"""EC-14: the evidence-debt triage gate and the committed register."""

from __future__ import annotations

import json

import pytest
from scripts.qualification import ec_register_triage as gate

pytestmark = pytest.mark.unit

_HELD_FIELDS_UNCHANGED = ("reg_id", "owner_ref", "owner_status", "severity", "frz_arch_freeze_impact", "disposition")


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "reg_id": "EDER-T-0001",
        "owner_ref": "X",
        "owner_status": "CONFIRMED",
        "severity": "LOW",
        "frz_arch_freeze_impact": "NONE",
        "disposition": "TRIAGE_PENDING",
        "next_track": "CODE_FIX",
        "closure_condition": "the named test passes",
        "closure_condition_basis": "AUTHORED",
        "needs_independent_audit": "no",
        "lifecycle_state": "INGESTED",
    }
    row.update(overrides)
    return row


def test_row_meeting_every_condition_is_triaged() -> None:
    result = gate.apply_gate(_row())
    assert result["lifecycle_state"] == "TRIAGED"
    assert result["triage_blockers"] == []


@pytest.mark.parametrize(
    ("override", "blocker"),
    [
        ({"owner_status": "OPERATOR_ONLY"}, "OWNER_NOT_CONFIRMED"),
        ({"severity": "UNRATED"}, "SEVERITY_UNRATED"),
        ({"frz_arch_freeze_impact": "UNKNOWN"}, "IMPACT_UNKNOWN"),
        ({"next_track": "UNCLASSIFIED"}, "TRACK_UNCLASSIFIED"),
        ({"closure_condition_basis": "TEMPLATE_BY_TRACK"}, "CLOSURE_CONDITION_TEMPLATE"),
        ({"needs_independent_audit": "tbd"}, "AUDIT_NEED_UNDECIDED"),
    ],
)
def test_each_missing_condition_keeps_the_row_ingested_with_reason(override: dict[str, object], blocker: str) -> None:
    result = gate.apply_gate(_row(lifecycle_state="TRIAGED", **override))
    assert result["lifecycle_state"] == "INGESTED"
    assert result["triage_blockers"] == [blocker]


def test_gate_changes_no_held_field_and_leaves_later_states_alone() -> None:
    before = _row(severity="UNRATED")
    after = gate.apply_gate(before)
    assert {key: after[key] for key in _HELD_FIELDS_UNCHANGED} == {key: before[key] for key in _HELD_FIELDS_UNCHANGED}
    closed = _row(lifecycle_state="CLOSED", severity="UNRATED")
    assert gate.apply_gate(closed) == closed


def test_committed_register_is_fully_gated() -> None:
    assert gate.main(["--check"]) == 0
    text = (gate.DEFAULT_DIR / "register.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.split("\n") if line.strip()]
    assert len(rows) == len({row["reg_id"] for row in rows}) == 1073
    # The gate covers INGESTED and TRIAGED rows (register README section 5); a CLOSED row keeps what it had.
    assert all(
        (row["lifecycle_state"] == "TRIAGED") == (not row["triage_blockers"])
        for row in rows
        if row["lifecycle_state"] in ("INGESTED", "TRIAGED")
    )
    assert {row["lifecycle_state"] for row in rows} <= {"INGESTED", "TRIAGED", "CLOSED"}
    for row in rows:
        if row["lifecycle_state"] == "CLOSED":
            assert all(row[field] for field in ("closure_evidence", "closed_at_sha", "closed_by", "reviewed_by"))
            assert row["reviewed_by"] != row["closed_by"], row["reg_id"]


def test_check_mode_fails_on_a_hand_edited_row(tmp_path) -> None:
    (tmp_path / "register.jsonl").write_text(
        json.dumps(_row(severity="UNRATED", lifecycle_state="TRIAGED", triage_blockers=[])) + "\n", encoding="utf-8"
    )
    assert gate.main(["--check", str(tmp_path)]) == 1
