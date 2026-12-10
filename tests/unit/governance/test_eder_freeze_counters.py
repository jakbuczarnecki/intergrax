# © Artur Czarnecki. All rights reserved.
from __future__ import annotations

import json
from pathlib import Path

from scripts.qualification import eder_freeze_counters as eder


def _row(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {"lifecycle_state": "INGESTED", "disposition": "TRIAGE_PENDING"}
    base.update(kw)
    return base


def test_classify_each_disposition() -> None:
    assert eder.classify(_row(lifecycle_state="CLOSED")) == eder.FIXED
    assert eder.classify(_row(lifecycle_state="EXCEPTION_ACCEPTED")) == eder.ACCEPTED_RESIDUAL
    assert eder.classify(_row(disposition="DEFERRED_AS_STATED")) == eder.DEFERRED
    assert eder.classify(_row(disposition="PARTIAL_FIX")) == eder.PARTIAL
    assert eder.classify(_row()) == eder.UNDISPOSED


def test_na_needs_evidence() -> None:
    assert eder.classify(_row(lifecycle_state="WITHDRAWN")) == eder.NA_UNEVIDENCED
    assert eder.classify(_row(lifecycle_state="WITHDRAWN", closure_evidence="x@y")) == eder.NA_EVIDENCED


def test_counters_and_check(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    rows = [_row(lifecycle_state="CLOSED"), _row()]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert eder.main(["--register", str(path)]) == 0
    assert eder.main(["--register", str(path), "--check"]) == 1
    path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    assert eder.main(["--register", str(path), "--check"]) == 0
