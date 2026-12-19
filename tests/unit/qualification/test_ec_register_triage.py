"""EC-14: the evidence-debt triage gate and the committed register."""

from __future__ import annotations

import json
import re
from pathlib import Path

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


# Lifecycle states a committed row may hold now: the open pair, CLOSED and the side exits of README section 5.
_SIDE_EXITS = ("EXCEPTION_ACCEPTED", "SUPERSEDED", "WITHDRAWN")
_ALLOWED_STATES = frozenset({"INGESTED", "TRIAGED", "PLANNED", "VERIFYING", "CLOSED", *_SIDE_EXITS})
_SHA_REF = re.compile(r"[^\s@]+@[0-9a-f]{40}\b")
# register_schema.json: every side exit needs these four fields; EXCEPTION_ACCEPTED needs four more.
_EXIT_FIELDS = ("closure_evidence", "closed_at_sha", "closed_by", "reviewed_by")
_EXCEPTION_FIELDS = ("acceptance_record", "accepting_authority", "exception_scope_ref", "review_by_or_reopen")


_REPO_ROOT = Path(__file__).resolve().parents[3]
_FULL_SHA = re.compile(r"[0-9a-f]{40}")
_PATH_REF = re.compile(r"([^\s@]+)@[0-9a-f]{7,40}(?::|$)")


def verifying_violations(row: dict[str, object]) -> list[str]:
    """README section 5: VERIFYING means evidence submitted at an exact SHA; cited paths must exist."""
    out: list[str] = []
    if not _FULL_SHA.fullmatch(str(row.get("current_head_sha") or "")):
        out.append("VERIFYING_NOT_AT_EXACT_SHA")
    evidence = row.get("current_head_evidence") or []
    if not evidence:
        out.append("MISSING:current_head_evidence")
    for ref in evidence:
        match = _PATH_REF.match(str(ref))
        if match and not (_REPO_ROOT / match.group(1)).exists():
            out.append(f"EVIDENCE_PATH_MISSING:{match.group(1)}")
    return out


def side_exit_violations(row: dict[str, object], by_id: dict[str, dict[str, object]]) -> list[str]:
    """Violations of the lifecycle contract (README section 5, register_schema.json) for a non-open state."""
    state = row.get("lifecycle_state")
    if state not in _ALLOWED_STATES:
        return [f"UNKNOWN_STATE:{state}"]
    if state == "PLANNED":
        # README section 5: a ticket, decision request or plan reference recorded in canonical_refs.
        return [] if row.get("canonical_refs") else ["MISSING:canonical_refs"]
    if state == "VERIFYING":
        return verifying_violations(row)
    if state not in _SIDE_EXITS:
        return []
    out = [f"MISSING:{f}" for f in _EXIT_FIELDS if not row.get(f)]
    if state == "EXCEPTION_ACCEPTED":
        out += [f"MISSING:{f}" for f in _EXCEPTION_FIELDS if not row.get(f)]
        if row.get("frz_arch_freeze_impact") not in ("BLOCKS", "CONDITIONS", "NONE"):
            out.append("IMPACT_NOT_CLASSIFIED")
        if row.get("acceptance_record") and not _SHA_REF.search(str(row["acceptance_record"])):
            out.append("ACCEPTANCE_RECORD_NOT_AT_SHA")
    elif state == "WITHDRAWN":
        if not _SHA_REF.search(str(row.get("closure_evidence") or "")):
            out.append("EVIDENCE_NOT_AT_EXACT_SHA")
    else:
        target, seen, current = row.get("superseded_by"), {row.get("reg_id")}, row
        if not target:
            out.append("MISSING:superseded_by")
        elif target == row.get("reg_id"):
            out.append("SELF_SUPERSEDED")
        elif target not in by_id:
            out.append("SURVIVOR_NOT_IN_REGISTER")
        else:
            while current.get("lifecycle_state") == "SUPERSEDED" and current.get("superseded_by") in by_id:
                nxt = current["superseded_by"]
                if nxt in seen:
                    out.append("SUPERSEDED_CYCLE")
                    break
                seen.add(nxt)
                current = by_id[nxt]
    return out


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
    assert {row["lifecycle_state"] for row in rows} <= _ALLOWED_STATES
    by_id = {row["reg_id"]: row for row in rows}
    for row in rows:
        assert side_exit_violations(row, by_id) == [], row["reg_id"]
    for row in rows:
        if row["lifecycle_state"] == "CLOSED":
            assert all(row[field] for field in ("closure_evidence", "closed_at_sha", "closed_by", "reviewed_by"))
            assert row["reviewed_by"] != row["closed_by"], row["reg_id"]


def test_check_mode_fails_on_a_hand_edited_row(tmp_path) -> None:
    (tmp_path / "register.jsonl").write_text(
        json.dumps(_row(severity="UNRATED", lifecycle_state="TRIAGED", triage_blockers=[])) + "\n", encoding="utf-8"
    )
    assert gate.main(["--check", str(tmp_path)]) == 1


_TEMPLATE_TEXT = "Owner patch merged under a ticket; the cited line(s) reconcile with the canonical source"


def test_template_text_under_another_basis_is_still_a_template() -> None:
    templates = gate.template_texts(
        [_row(closure_condition=_TEMPLATE_TEXT, closure_condition_basis="TEMPLATE_BY_TRACK")]
    )
    relabelled = _row(
        lifecycle_state="TRIAGED",
        closure_condition=_TEMPLATE_TEXT,
        closure_condition_basis="WP12_MASTER_ROWS:WP-6/rows.jsonl:9 (generic closure text)",
    )
    assert gate.apply_gate(relabelled)["lifecycle_state"] == "TRIAGED"  # without the template list nothing is known
    result = gate.apply_gate(relabelled, templates)
    assert result["lifecycle_state"] == "INGESTED"
    assert result["triage_blockers"] == ["CLOSURE_CONDITION_TEMPLATE"]
    assert result["closure_condition"] == _TEMPLATE_TEXT
    assert result["closure_condition_basis"] == relabelled["closure_condition_basis"]


def test_render_derives_templates_from_the_register_itself() -> None:
    rows = [
        _row(reg_id="A", closure_condition=_TEMPLATE_TEXT, closure_condition_basis="TEMPLATE_BY_TRACK"),
        _row(reg_id="B", closure_condition=_TEMPLATE_TEXT, closure_condition_basis="OTHER", lifecycle_state="TRIAGED"),
        _row(reg_id="C", closure_condition="authored text", closure_condition_basis="WP12 (generic closure text)"),
    ]
    out = {
        json.loads(x)["reg_id"]: json.loads(x)
        for x in gate.render("".join(json.dumps(r) + "\n" for r in rows)).split("\n")
        if x
    }
    assert out["B"]["lifecycle_state"] == "INGESTED"
    assert out["C"]["lifecycle_state"] == "TRIAGED"


_CODE_FIX_TEXT = (
    "Fix merged after the PDC window under a ticket; negative tests + regression pass; "
    "independent audit at the exact SHA preserved; consistency check green."
)


def test_registered_code_fix_template_is_a_template_without_any_register_row() -> None:
    row = _row(lifecycle_state="TRIAGED", closure_condition=_CODE_FIX_TEXT, closure_condition_basis="X (generic)")
    templates = gate.template_texts([])
    assert gate.triage_blockers(row, templates) == ["CLOSURE_CONDITION_TEMPLATE"]


def test_template_match_ignores_whitespace_and_case() -> None:
    templates = gate.template_texts(
        [_row(closure_condition=_TEMPLATE_TEXT, closure_condition_basis="TEMPLATE_BY_TRACK")]
    )
    variant = "  " + _TEMPLATE_TEXT.upper().replace(" ", "   ") + " "
    row = _row(closure_condition=variant, closure_condition_basis="WP12 (generic closure text)")
    assert gate.triage_blockers(row, templates) == ["CLOSURE_CONDITION_TEMPLATE"]


@pytest.mark.parametrize("placeholder", ["TBD", " tbd ", "n/a", "-", "???", "TODO"])
def test_placeholder_is_not_a_closure_condition(placeholder: str) -> None:
    assert gate.triage_blockers(_row(closure_condition=placeholder)) == ["CLOSURE_CONDITION_TEMPLATE"]


@pytest.mark.parametrize("placeholder", ["tbd.", "TBD;", "n/a.", "tba ... "])
def test_placeholder_with_trailing_punctuation_is_not_a_closure_condition(placeholder: str) -> None:
    assert gate.triage_blockers(_row(closure_condition=placeholder)) == ["CLOSURE_CONDITION_TEMPLATE"]


def test_template_without_its_final_period_is_still_a_template() -> None:
    templates = gate.template_texts(
        [_row(closure_condition=_TEMPLATE_TEXT + ".", closure_condition_basis="TEMPLATE_BY_TRACK")]
    )
    row = _row(closure_condition=_TEMPLATE_TEXT, closure_condition_basis="WP12 (generic closure text)")
    assert gate.triage_blockers(row, templates) == ["CLOSURE_CONDITION_TEMPLATE"]
    code_fix = _row(closure_condition=_CODE_FIX_TEXT.rstrip("."), closure_condition_basis="WP12 (generic closure text)")
    assert gate.triage_blockers(code_fix, gate.template_texts([])) == ["CLOSURE_CONDITION_TEMPLATE"]


_SHA = "a" * 40
_EXIT = {"closure_evidence": f"x.md@{_SHA}", "closed_at_sha": _SHA, "closed_by": "A", "reviewed_by": "B"}
_EXC = {
    "acceptance_record": f"x.md@{_SHA}",
    "accepting_authority": "Operator",
    "exception_scope_ref": "S",
    "review_by_or_reopen": "on change",
}


def _exit_row(state: str, **extra: object) -> dict[str, object]:
    return _row(lifecycle_state=state, **{**_EXIT, **extra})


def _reg(*rows: dict[str, object]) -> dict[str, dict[str, object]]:
    return {str(r["reg_id"]): r for r in rows}


def _valid_side_exits() -> list[dict[str, object]]:
    return [
        _exit_row("EXCEPTION_ACCEPTED", reg_id="EDER-T-1", **_EXC),
        _exit_row("SUPERSEDED", reg_id="EDER-T-2", superseded_by="EDER-T-4"),
        _exit_row("WITHDRAWN", reg_id="EDER-T-3"),
        _row(reg_id="EDER-T-4"),
    ]


def test_valid_side_exit_rows_pass_the_contract() -> None:
    rows = _valid_side_exits()
    by_id = _reg(*rows)
    assert [side_exit_violations(r, by_id) for r in rows] == [[], [], [], []]


def test_unknown_state_fails() -> None:
    assert side_exit_violations(_row(lifecycle_state="ARCHIVED"), {}) == ["UNKNOWN_STATE:ARCHIVED"]


@pytest.mark.parametrize("field", _EXIT_FIELDS)
@pytest.mark.parametrize("state", _SIDE_EXITS)
def test_each_missing_common_exit_field_fails(state: str, field: str) -> None:
    row = next(r for r in _valid_side_exits() if r["lifecycle_state"] == state)
    row[field] = ""
    assert f"MISSING:{field}" in side_exit_violations(row, _reg(row, *_valid_side_exits()))


@pytest.mark.parametrize("field", _EXCEPTION_FIELDS)
def test_each_missing_exception_field_fails(field: str) -> None:
    row = _exit_row("EXCEPTION_ACCEPTED", **{**_EXC, field: None})
    assert f"MISSING:{field}" in side_exit_violations(row, _reg(row))


def test_exception_with_unclassified_impact_or_unpinned_record_fails() -> None:
    row = _exit_row("EXCEPTION_ACCEPTED", frz_arch_freeze_impact="UNKNOWN", **{**_EXC, "acceptance_record": "x.md"})
    assert side_exit_violations(row, _reg(row)) == ["IMPACT_NOT_CLASSIFIED", "ACCEPTANCE_RECORD_NOT_AT_SHA"]


def test_withdrawn_needs_evidence_at_an_exact_sha() -> None:
    row = _exit_row("WITHDRAWN", closure_evidence="x.md@abc123 (short)")
    assert side_exit_violations(row, _reg(row)) == ["EVIDENCE_NOT_AT_EXACT_SHA"]


def test_superseded_without_survivor_self_reference_or_missing_survivor_fails() -> None:
    none = _exit_row("SUPERSEDED", reg_id="EDER-T-5")
    own = _exit_row("SUPERSEDED", reg_id="EDER-T-6", superseded_by="EDER-T-6")
    gone = _exit_row("SUPERSEDED", reg_id="EDER-T-7", superseded_by="EDER-T-404")
    by_id = _reg(none, own, gone)
    assert side_exit_violations(none, by_id) == ["MISSING:superseded_by"]
    assert side_exit_violations(own, by_id) == ["SELF_SUPERSEDED"]
    assert side_exit_violations(gone, by_id) == ["SURVIVOR_NOT_IN_REGISTER"]


def test_superseded_cycle_fails() -> None:
    first = _exit_row("SUPERSEDED", reg_id="EDER-T-8", superseded_by="EDER-T-9")
    second = _exit_row("SUPERSEDED", reg_id="EDER-T-9", superseded_by="EDER-T-10")
    third = _exit_row("SUPERSEDED", reg_id="EDER-T-10", superseded_by="EDER-T-8")
    by_id = _reg(first, second, third)
    assert side_exit_violations(first, by_id) == ["SUPERSEDED_CYCLE"]


def test_closed_rows_are_not_a_side_exit_and_keep_their_own_checks() -> None:
    assert side_exit_violations(_row(lifecycle_state="CLOSED"), {}) == []


def test_planned_row_needs_a_plan_reference() -> None:
    assert side_exit_violations(_row(lifecycle_state="PLANNED"), {}) == ["MISSING:canonical_refs"]
    assert side_exit_violations(_row(lifecycle_state="PLANNED", canonical_refs=["AFS-W4-02"]), {}) == []


def test_verifying_row_needs_exact_sha_evidence_on_existing_paths() -> None:
    assert side_exit_violations(_row(lifecycle_state="VERIFYING"), {}) == [
        "VERIFYING_NOT_AT_EXACT_SHA",
        "MISSING:current_head_evidence",
    ]
    good = _row(
        lifecycle_state="VERIFYING",
        current_head_sha="a" * 40,
        current_head_evidence=["docs/project/maintainers/qualification/enterprise_debt_register/README.md@abc1234:5"],
    )
    assert side_exit_violations(good, {}) == []
    missing = dict(good, current_head_evidence=["no/such/file.md@abc1234:5"])
    assert side_exit_violations(missing, {}) == ["EVIDENCE_PATH_MISSING:no/such/file.md"]


def test_advanced_rows_carry_no_stale_triage_blockers() -> None:
    """A PLANNED or VERIFYING row went through triage: its stored blockers equal the gate result, which is empty."""
    text = (gate.DEFAULT_DIR / "register.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.split("\n") if line.strip()]
    templates = gate.template_texts(rows)
    for row in rows:
        if row["lifecycle_state"] in ("PLANNED", "VERIFYING"):
            assert row["triage_blockers"] == gate.triage_blockers(row, templates) == [], row["reg_id"]
