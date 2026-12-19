# © Artur Czarnecki. All rights reserved.
from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.qualification import eder_freeze_counters as eder


def _row(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {"reg_id": "EDER-F-0001", "lifecycle_state": "INGESTED", "disposition": "TRIAGE_PENDING"}
    base.update(kw)
    return base


def test_classify_each_disposition() -> None:
    assert eder.classify(_row(lifecycle_state="CLOSED")) == eder.FIXED
    assert eder.classify(_row(lifecycle_state="EXCEPTION_ACCEPTED")) == eder.ACCEPTED_RESIDUAL
    assert eder.classify(_row(disposition="DEFERRED_AS_STATED")) == eder.DEFERRED
    assert eder.classify(_row()) == eder.UNDISPOSED


def test_na_needs_decided_state_and_evidence() -> None:
    assert eder.classify(_row(lifecycle_state="WITHDRAWN")) == eder.NA_UNEVIDENCED
    assert eder.classify(_row(lifecycle_state="WITHDRAWN", closure_evidence="x@y")) == eder.NA_EVIDENCED


def test_ingested_na_decision_with_evidence_still_fails_check(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    row = _row(register_class="NA_DECISION", closure_evidence="x@y")
    assert eder.classify(row) == eder.UNDISPOSED
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert eder.main(["--register", str(path), "--check"]) == 1


def test_partial_not_established_fails_check_even_when_all_closed(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps(_row(lifecycle_state="CLOSED")) + "\n", encoding="utf-8")
    assert eder.counters(eder.load_rows(path))["partial"] == "NOT_ESTABLISHED"
    assert eder.main(["--register", str(path)]) == 0
    assert eder.main(["--register", str(path), "--check"]) == 1


def test_freeze_ready_each_condition() -> None:
    clean = {eder.FIXED: 3, eder.ACCEPTED_RESIDUAL: 1, eder.NA_EVIDENCED: 1}
    assert eder.is_freeze_ready(clean, eder.ESTABLISHED_ZERO)
    assert not eder.is_freeze_ready(clean, eder.PARTIAL_STATE)
    for bad in (eder.DEFERRED, eder.UNDISPOSED, eder.NA_UNEVIDENCED):
        assert not eder.is_freeze_ready({**clean, bad: 1}, eder.ESTABLISHED_ZERO)


def test_counters_with_established_partial_and_clean_rows(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps(_row(lifecycle_state="CLOSED")) + "\n", encoding="utf-8")
    assert eder.counters(eder.load_rows(path), {"EDER-F-0001": False})["freeze_ready"] is True


def test_superseded_branch_and_superseded_by_evidence() -> None:
    assert eder.classify(_row(lifecycle_state="SUPERSEDED")) == eder.NA_UNEVIDENCED
    assert eder.classify(_row(lifecycle_state="SUPERSEDED", superseded_by="EDER-D-0001")) == eder.NA_EVIDENCED


def _write(path: Path, entries: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return path


def _inventory(reg_id: str, partial: object, basis: str = "x@y") -> dict[str, object]:
    return {"reg_id": reg_id, "partial": partial, "basis": basis}


def test_partial_stays_not_established_while_a_row_is_unassessed() -> None:
    rows = [_row(lifecycle_state="CLOSED"), _row(reg_id="EDER-F-0002", lifecycle_state="CLOSED")]
    result = eder.counters(rows, {"EDER-F-0001": False})
    assert result["partial"] == eder.PARTIAL_STATE
    assert result["partial_inventory"] == {"assessed": 1, "partial": 0, "unassessed": 1}


def test_partial_counted_when_every_row_is_assessed() -> None:
    rows = [_row(lifecycle_state="CLOSED")]
    assert eder.counters(rows, {"EDER-F-0001": False})["partial"] == eder.ESTABLISHED_ZERO
    result = eder.counters(rows, {"EDER-F-0001": True})
    assert result["partial"] == eder.ESTABLISHED_NONZERO
    assert result["freeze_ready"] is False


def test_check_reads_inventory_next_to_the_register(tmp_path: Path) -> None:
    register = _write(tmp_path / "register.jsonl", [_row(lifecycle_state="CLOSED")])
    assert eder.main(["--register", str(register), "--check"]) == 1
    _write(tmp_path / "partial_inventory.jsonl", [_inventory("EDER-F-0001", False)])
    assert eder.main(["--register", str(register), "--check"]) == 0


@pytest.mark.parametrize(
    "entries",
    [
        [_inventory("EDER-F-0009", False)],
        [_inventory("EDER-F-0001", "no")],
        [_inventory("EDER-F-0001", False, basis="")],
        [_inventory("EDER-F-0001", False), _inventory("EDER-F-0001", True)],
    ],
    ids=["unknown-row", "non-boolean", "no-basis", "duplicate"],
)
def test_invalid_inventory_is_rejected(tmp_path: Path, entries: list[dict[str, object]]) -> None:
    register = _write(tmp_path / "register.jsonl", [_row()])
    _write(tmp_path / "partial_inventory.jsonl", entries)
    with pytest.raises(ValueError):
        eder.main(["--register", str(register)])


def test_repository_inventory_matches_the_repository_register() -> None:
    inventory = eder.load_inventory(
        eder.DEFAULT_REGISTER.parent / "partial_inventory.jsonl", eder.load_rows(eder.DEFAULT_REGISTER)
    )
    assert inventory
