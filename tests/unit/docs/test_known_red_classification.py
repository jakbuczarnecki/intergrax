# © Artur Czarnecki. All rights reserved.

"""AFS-W2-05 classification gate: no known red may be unclassified or unmapped (C-GATE, I-8)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
PROGRAM = REPO / "docs" / "project" / "maintainers" / "qualification" / "arch_freeze_program"

RED_CLASSES = {"FIXED", "PROVEN-ENV", "PENDING-ENV", "NARROWED", "FIX-OPEN", "OUT"}
FIX_TASK_CLASSES = {"NARROWED", "FIX-OPEN"}
FIX_TASK = "AFS-W3-22"
_TASK = re.compile(r"^AFS-W3-\d+$")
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
        if red_class == "OUT" and not str(row.get("operator_decision", "")).strip():
            errors.append(f"{rid}: OUT needs a cited operator_decision (a proposal is out_proposal, not OUT)")
    return errors


def test_every_known_red_is_classified_and_mapped() -> None:
    register = _load()
    assert len(register["rows"]) == 28
    assert classification_errors(register["rows"]) == []


def test_every_red_without_env_or_out_maps_to_the_fix_task() -> None:
    for row in _load()["rows"]:
        if row["red_class"] in FIX_TASK_CLASSES:
            assert row["afs_task"] == FIX_TASK, row["id"]


def test_red_class_agrees_with_disposition() -> None:
    for row in _load()["rows"]:
        if row["red_class"] in {"PROVEN-ENV", "PENDING-ENV"}:
            assert row["disposition"] == "ENV", row["id"]
        if row["red_class"] in {"FIXED", *FIX_TASK_CLASSES}:
            assert row["disposition"] == "FIX", row["id"]


def test_no_row_is_out_without_an_operator_decision() -> None:
    assert [row["id"] for row in _load()["rows"] if row["red_class"] == "OUT"] == []


def test_gate_fails_on_a_seeded_unclassified_row() -> None:
    rows = copy.deepcopy(_load()["rows"])
    rows.append({"id": "KR-99", "disposition": "FIX", "name": "seeded"})
    assert any("KR-99: unclassified" in error for error in classification_errors(rows))


def test_gate_fails_on_a_seeded_unmapped_fix_row() -> None:
    rows = copy.deepcopy(_load()["rows"])
    rows[0].update({"red_class": "FIX-OPEN", "class_basis": "seeded"})
    rows[0].pop("afs_task", None)
    assert any("not mapped to a W3 task" in error for error in classification_errors(rows))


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
