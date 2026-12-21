# © Artur Czarnecki. All rights reserved.

"""AFS-W2-05 classification gate: no known red may be unclassified or unmapped (C-GATE, I-8)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

REPO = Path(__file__).resolve().parents[3]
PROGRAM = REPO / "docs" / "project" / "maintainers" / "qualification" / "arch_freeze_program"

RED_CLASSES = {"FIXED", "PROVEN-ENV", "PENDING-ENV", "NARROWED", "FIX-OPEN", "EXPECTED-RED-UNTIL", "OUT"}
CLOSED_CLASSES = {"FIXED", "PROVEN-ENV", "OUT"}
FIX_TASK_CLASSES = RED_CLASSES - CLOSED_CLASSES  # NARROWED, FIX-OPEN, PENDING-ENV
FORBIDDEN_BASIS = (
    "removed the registered reds",
    "close to fixed",
    "not re-reproduced",
    "no fix found in history",
)
FIX_TASK = "AFS-W3-22"
_TASK = re.compile(r"^AFS-W3-\d+$")
_UNTIL_TASK = re.compile(r"^AFS-(W[4-8]|G[2-9])-\d+$")  # strictly after the W3 exit
_MD_CLASS_ROW = re.compile(r"^\|\s*(KR-\d+)\s*\|\s*([A-Z-]+)\s*\|\s*([^|]*?)\s*\|")


def _load() -> dict:
    return json.loads((PROGRAM / "known_red_register.v1.json").read_text(encoding="utf-8"))


def classification_errors(rows: list[dict]) -> list[str]:
    """Return every violation of the AFS-W2-05 classification rules."""
    errors: list[str] = []
    for row in rows:
        rid = row.get("id", "<no id>")
        red_class = row.get("red_class")
        if red_class not in RED_CLASSES:
            errors.append(f"{rid}: unclassified (red_class={red_class!r})")
            continue
        if not str(row.get("class_basis", "")).strip():
            errors.append(f"{rid}: class_basis missing")
        if red_class == "FIXED" and (row.get("status") != "FIXED" or not row.get("evidence_delta")):
            errors.append(f"{rid}: FIXED needs status FIXED and evidence_delta")
        if red_class == "PROVEN-ENV" and (row.get("env_proof") != "PROVEN_HERE" or not row.get("evidence_delta")):
            errors.append(f"{rid}: PROVEN-ENV needs env_proof PROVEN_HERE and evidence_delta")
        if red_class == "PENDING-ENV":
            if row.get("disposition") != "ENV":
                errors.append(f"{rid}: PENDING-ENV needs disposition ENV")
            if row.get("env_proof") == "PROVEN_HERE":
                errors.append(f"{rid}: PENDING-ENV row claims PROVEN_HERE")
            if not str(row.get("pending_reason", "")).strip():
                errors.append(f"{rid}: PENDING-ENV needs pending_reason")
        if red_class in FIX_TASK_CLASSES:
            task = row.get("afs_task")
            if not isinstance(task, str) or not _TASK.match(task):
                errors.append(f"{rid}: {red_class} red is not mapped to a W3 task (afs_task={task!r})")
            if red_class == "NARROWED" and (row.get("status") != "NARROWED" or not row.get("evidence_delta")):
                errors.append(f"{rid}: NARROWED needs status NARROWED and evidence_delta")
        measured = row.get("measured_red_count")
        registered = row.get("registered_red_count")
        if red_class == "NARROWED":
            if not (isinstance(measured, int) and isinstance(registered, int) and 0 < measured < registered):
                errors.append(f"{rid}: NARROWED needs 0 < measured_red_count < registered_red_count")
        if isinstance(measured, int) and measured > 0 and red_class in {"FIXED", "PROVEN-ENV"}:
            errors.append(f"{rid}: {red_class} contradicts measured_red_count={measured}")
        if isinstance(measured, int) and isinstance(registered, int) and measured >= registered:
            if red_class == "NARROWED":
                errors.append(f"{rid}: narrowed claim contradicts measured_red_count={measured}")
        basis = str(row.get("class_basis", "")).lower()
        if "narrowed" in basis and red_class != "NARROWED":
            errors.append(f"{rid}: class_basis says narrowed but red_class is {red_class}")
        for phrase in FORBIDDEN_BASIS:
            if phrase in basis:
                errors.append(f"{rid}: class_basis contains refuted claim {phrase!r}")
        if red_class == "EXPECTED-RED-UNTIL":
            until = row.get("until_task")
            if not isinstance(until, str) or not _UNTIL_TASK.match(until):
                errors.append(f"{rid}: EXPECTED-RED-UNTIL needs until_task outside W3 (until_task={until!r})")
            if row.get("nodes_enumerated") is not True or not row.get("nodes"):
                errors.append(f"{rid}: EXPECTED-RED-UNTIL needs the exact enumerated nodes")
            if row.get("status") == "FIXED":
                errors.append(f"{rid}: FIXED is class FIXED, not EXPECTED-RED-UNTIL")
        elif row.get("until_task"):
            errors.append(f"{rid}: until_task is only for EXPECTED-RED-UNTIL")
        if red_class == "OUT" and not str(row.get("operator_decision", "")).strip():
            errors.append(f"{rid}: OUT needs a cited operator_decision (a proposal is out_proposal, not OUT)")
    return errors


def test_every_known_red_is_classified_and_mapped() -> None:
    register = _load()
    assert len(register["rows"]) == 55
    assert classification_errors(register["rows"]) == []


def test_every_red_without_closed_class_maps_to_the_fix_task() -> None:
    for row in _load()["rows"]:
        if row["red_class"] not in CLOSED_CLASSES:
            assert row["afs_task"] == FIX_TASK, row["id"]


def test_red_class_agrees_with_disposition() -> None:
    for row in _load()["rows"]:
        if row["red_class"] in {"PROVEN-ENV", "PENDING-ENV"}:
            assert row["disposition"] == "ENV", row["id"]
        if row["red_class"] in {"FIXED", "NARROWED", "FIX-OPEN", "EXPECTED-RED-UNTIL"}:
            assert row["disposition"] == "FIX", row["id"]


def test_no_row_is_out_without_an_operator_decision() -> None:
    out_rows = [row for row in _load()["rows"] if row["red_class"] == "OUT"]
    assert [row["id"] for row in out_rows] == ["KR-12", "KR-47", "KR-48", "KR-49", "KR-50", "KR-51"]
    assert all(str(row.get("operator_decision", "")).strip() for row in out_rows)


def test_gate_fails_on_a_seeded_unclassified_row() -> None:
    rows = copy.deepcopy(_load()["rows"])
    rows.append({"id": "KR-99", "disposition": "FIX", "name": "seeded"})
    assert any("KR-99: unclassified" in error for error in classification_errors(rows))


def test_gate_fails_on_a_seeded_unmapped_fix_row() -> None:
    rows = copy.deepcopy(_load()["rows"])
    rows[0].update({"red_class": "FIX-OPEN", "class_basis": "seeded"})
    rows[0].pop("afs_task", None)
    assert any("not mapped to a W3 task" in error for error in classification_errors(rows))


def test_gate_fails_on_a_seeded_unowned_pending_env_row() -> None:
    rows = copy.deepcopy(_load()["rows"])
    pending = rows[0]
    pending.update(
        {"red_class": "PENDING-ENV", "disposition": "ENV", "env_proof": "PENDING", "pending_reason": "seeded"}
    )
    pending.pop("afs_task", None)
    assert any("not mapped to a W3 task" in error for error in classification_errors(rows))


def test_gate_fails_when_a_basis_contradicts_the_measured_count() -> None:
    rows = copy.deepcopy(_load()["rows"])
    row = next(row for row in rows if row["id"] == "KR-10")
    row["class_basis"] = "5 reds narrowed to 1 node"
    assert any("says narrowed" in error for error in classification_errors(rows))
    row.update({"red_class": "NARROWED", "status": "NARROWED", "registered_red_count": 5, "measured_red_count": 5})
    assert any("NARROWED needs 0 <" in error for error in classification_errors(rows))
    row.update({"red_class": "FIXED", "status": "FIXED"})
    assert any("contradicts measured_red_count" in error for error in classification_errors(rows))


def test_gate_fails_on_a_refuted_basis_phrase() -> None:
    rows = copy.deepcopy(_load()["rows"])
    rows[0]["class_basis"] = "PR removed the registered reds"
    assert any("refuted claim" in error for error in classification_errors(rows))


def test_still_red_rows_carry_their_measured_counts() -> None:
    by_id = {row["id"]: row for row in _load()["rows"]}
    assert by_id["KR-07"]["red_class"] == "FIXED" and by_id["KR-07"]["measured_red_count"] == 0
    assert by_id["KR-10"]["red_class"] == "FIXED" and by_id["KR-10"]["measured_red_count"] == 0
    assert by_id["KR-20"]["red_class"] == "FIXED" and by_id["KR-20"]["measured_red_count"] == 0
    assert by_id["KR-13"]["red_class"] == "FIXED" and by_id["KR-13"]["measured_red_count"] == 0
    assert by_id["KR-15"]["red_class"] == "FIXED" and by_id["KR-15"]["measured_red_count"] == 0


def test_gate_fails_on_seeded_unproven_env_and_unsourced_out() -> None:
    rows = copy.deepcopy(_load()["rows"])
    rows[0].update({"red_class": "PROVEN-ENV", "env_proof": "PENDING"})
    rows[1].update({"red_class": "OUT", "class_basis": "seeded"})
    errors = classification_errors(rows)
    assert any("PROVEN-ENV needs env_proof" in error for error in errors)
    assert any("OUT needs a cited operator_decision" in error for error in errors)


def test_markdown_class_table_matches_json() -> None:
    register = _load()
    text = (PROGRAM / "KNOWN_RED_REGISTER.md").read_text(encoding="utf-8")
    section = text.split("## 2a.", 1)[1].split("\n## ", 1)[0]
    table = {m.group(1): (m.group(2), m.group(3)) for line in section.splitlines() if (m := _MD_CLASS_ROW.match(line))}
    expected = {row["id"]: (row["red_class"], row.get("afs_task", "-")) for row in register["rows"]}
    assert table == expected


def _derived_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in _load()["rows"]:
        counts[row["red_class"]] = counts.get(row["red_class"], 0) + 1
    return counts


def test_json_counts_equal_counts_derived_from_rows() -> None:
    assert _load()["afs_classification"]["counts"] == _derived_counts()


def test_markdown_totals_line_equals_counts_derived_from_rows() -> None:
    text = (PROGRAM / "KNOWN_RED_REGISTER.md").read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("Totals:"))
    match = re.search(r"Red classes \(section 2a\): (.*?)\. \(", line)
    assert match, line
    stated = {name: int(n) for name, n in re.findall(r"([A-Z-]+) (\d+)", match.group(1))}
    assert stated == _derived_counts()


def test_expected_red_until_rows_are_exact_and_owned_after_the_w3_exit() -> None:
    rows = _load()["rows"]
    assert [r["id"] for r in rows if r["red_class"] == "EXPECTED-RED-UNTIL"] == []
    kr08 = next(r for r in rows if r["id"] == "KR-08")
    assert kr08["red_class"] == "FIXED" and kr08["status"] == "FIXED" and kr08["measured_red_count"] == 0
    assert "43858457516" in kr08["evidence_delta"] and "49611142758" in kr08["evidence_delta"]
    template = dict(kr08, red_class="EXPECTED-RED-UNTIL", status="FIX-OPEN", until_task="AFS-W4-02")
    assert classification_errors([template]) == []
    seeded = [dict(template, until_task="AFS-W3-22"), dict(template, nodes_enumerated=False)]
    assert len(classification_errors(seeded)) == 2


def test_markdown_states_that_pending_env_and_fix_open_extend_the_spec_classes() -> None:
    text = (PROGRAM / "KNOWN_RED_REGISTER.md").read_text(encoding="utf-8")
    section = text.split("## 2a.", 1)[1].split("\n## ", 1)[0]
    assert "extend the specification class set" in section
