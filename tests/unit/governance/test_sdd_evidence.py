# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.governance.igx_gov import sdd_evidence as ev


def test_distinct_failure_codes_for_oracle_and_acceptance() -> None:
    witness = ev.bind_witness(
        requirement_id="R06",
        oracle="oracle-R06",
        locator="tests/fixture",
        command="pytest",
        exit_code=0,
        result="FAIL",
        tree_sha="a" * 40,
        artifact=None,
        acceptance="ACCEPTED",
        governance="PENDING",
    )
    code, reason = ev.reject_oracle_substitution(witness, expected_oracle="oracle-R06")
    assert code == 23
    assert reason == "acceptance without governance"
    witness2 = ev.bind_witness(
        requirement_id="R06",
        oracle="wrong",
        locator="x",
        command=None,
        exit_code=1,
        result="FAIL",
        tree_sha=None,
        artifact=None,
    )
    code2, _ = ev.reject_oracle_substitution(witness2, expected_oracle="oracle-R06")
    assert code2 == 22


def test_staged_write_set_preserves_foreign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    repo = tmp_path
    (repo / "owned.txt").write_text("o", encoding="utf-8")
    (repo / "foreign.txt").write_text("f", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "a@b.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "a"], cwd=repo, check=True)
    subprocess.run(["git", "add", "owned.txt", "foreign.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "i"], cwd=repo, check=True)
    (repo / "foreign.txt").write_text("fx", encoding="utf-8")
    subprocess.run(["git", "add", "owned.txt"], cwd=repo, check=True)
    ok, detail = ev.validate_staged_write_set(repo, ["owned.txt"], allow_missing=False)
    assert "foreign.txt" in detail["foreign_unstaged"] or "foreign.txt" in detail["foreign_staged"]


def test_evc_dmc_unavailable_fields() -> None:
    dmc = ev.build_dmc(
        session_name="S",
        started_at="2026-01-01T00:00:00Z",
        ended_at=None,
        command_intervals=[],
        baseline_sha="b",
        candidate_sha=None,
        publication_status="PENDING",
        simulated=True,
        unavailable=["token_accounting"],
    )
    assert "UNAVAILABLE" not in str(dmc)
    assert dmc["unavailable"] == ["token_accounting"]
