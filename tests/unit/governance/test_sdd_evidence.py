# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import subprocess
from pathlib import Path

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
    assert code == ev.EXIT_GOVERNANCE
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
    assert code2 == ev.EXIT_ORACLE


def test_staged_write_set_rejects_foreign_staged(tmp_path: Path) -> None:
    repo = tmp_path
    (repo / "owned.txt").write_text("o", encoding="utf-8")
    (repo / "foreign.txt").write_text("f", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "a@b.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "a"], cwd=repo, check=True)
    subprocess.run(["git", "add", "owned.txt", "foreign.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "i"], cwd=repo, check=True)
    (repo / "foreign.txt").write_text("foreign-change", encoding="utf-8")
    subprocess.run(["git", "add", "foreign.txt"], cwd=repo, check=True)
    ok, detail = ev.validate_staged_write_set(repo, ["owned.txt"], allow_missing=True)
    assert not ok
    assert "foreign.txt" in detail["foreign_staged"]
    subprocess.run(["git", "restore", "--staged", "foreign.txt"], cwd=repo, check=True)
    (repo / "foreign.txt").write_text("fx", encoding="utf-8")
    (repo / "owned.txt").write_text("o2", encoding="utf-8")
    subprocess.run(["git", "add", "owned.txt"], cwd=repo, check=True)
    ok2, detail2 = ev.validate_staged_write_set(repo, ["owned.txt"], allow_missing=False)
    assert ok2
    assert "foreign.txt" in detail2["foreign_unstaged"]


def test_incremental_commit_write_set_gate(tmp_path: Path) -> None:
    repo = tmp_path
    (repo / "allowed.txt").write_text("a", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "a@b.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "a"], cwd=repo, check=True)
    subprocess.run(["git", "add", "allowed.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    (repo / "allowed.txt").write_text("b", encoding="utf-8")
    (repo / "rogue.txt").write_text("r", encoding="utf-8")
    subprocess.run(["git", "add", "allowed.txt", "rogue.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "delta"], cwd=repo, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    ok, detail = ev.validate_incremental_commit(repo, base, head, ["allowed.txt"])
    assert not ok
    assert detail["unauthorized"]


def test_planned_test_dispositions(tmp_path: Path) -> None:
    repo = tmp_path
    existing = "tests/unit/governance/test_existing.py"
    new = "tests/unit/governance/test_new.py"
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "a@b.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "a"], cwd=repo, check=True)
    (repo / existing).parent.mkdir(parents=True, exist_ok=True)
    (repo / existing).write_text("def test_x(): pass\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "i"], cwd=repo, check=True)
    assert ev.planned_test_disposition(repo, existing) == "EXISTING"
    assert ev.planned_test_disposition(repo, new) == "MISSING"
    (repo / new).write_text("def test_y(): pass\n", encoding="utf-8")
    assert ev.planned_test_disposition(repo, new) == "TO_CREATE"
    ok, detail = ev.validate_planned_tests(repo, [existing, new])
    assert ok
    assert detail[new] == "TO_CREATE"


def test_reject_witness_binding_and_axis_substitution() -> None:
    witness = ev.bind_witness(
        requirement_id="R05",
        oracle="oracle-R05",
        locator="tests/unit/governance/test_sdd_evidence.py",
        command="uv run pytest -q tests/unit/governance/test_sdd_evidence.py",
        exit_code=0,
        result="PASS",
        tree_sha="b" * 40,
        artifact=None,
    )
    code, msg = ev.reject_witness_binding(
        witness,
        requirement_id="R05",
        expected_oracle="oracle-R05",
        expected_tree_sha="b" * 40,
    )
    assert code == ev.EXIT_EVIDENCE and msg == "pass without accessible digest"
    collapsed = ev.bind_witness(
        requirement_id="R06",
        oracle="P2C-ec04-collector",
        locator="qualification/ec04/run",
        command="pytest",
        exit_code=0,
        result="FAIL",
        tree_sha="c" * 40,
        artifact=None,
        acceptance="ACCEPTED",
    )
    code2, reason2 = ev.reject_axis_substitution(collapsed)
    assert code2 == ev.EXIT_ORACLE
    assert reason2 == "historical fail counted as acceptance"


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


def test_trial_disposition_and_persisted_report(tmp_path: Path) -> None:
    from scripts.governance.igx_gov.sdd import LedgerState

    ledger = LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="governance/tickets/T-IGX-099-A.md",
        delta_ref="x",
        enrolled_at="2026-01-01T00:00:00Z",
        simulated=True,
        tasks={
            "K1": {"status": "DONE", "deps": [], "requirements": ["R01"], "blocked_reason": None},
            "K2": {"status": "DONE", "deps": ["K1"], "requirements": ["R02"], "blocked_reason": None},
        },
        events={"e1": {"op": "record", "at": "2026-01-01T01:00:00Z"}},
    )
    report = ev.build_session_report(tmp_path, ledger, plan_digest="d" * 64, ended_at=None)
    assert report["trial_disposition"] == "SUCCESS"
    assert report["dmc"]["ended_at"] is None
    assert "session_end_time" in report["dmc"]["unavailable"]
    assert report["evc"]["trial_disposition"] == "SUCCESS"
    finalized = ev.finalize_session_report(tmp_path, ledger, "sess-key", plan_digest="d" * 64)
    assert finalized["evidence_locator"].endswith("report.json")
    assert finalized["report_digest"]
    loaded = ev.load_persisted_report(tmp_path, "sess-key")
    assert loaded is not None
    assert loaded["report_digest"] == finalized["report_digest"]


def test_budget_exhausted_disposition() -> None:
    from scripts.governance.igx_gov.sdd import LedgerState

    ledger = LedgerState(
        repo_key=".",
        session_name="S",
        ticket="t",
        delta_ref="x",
        recovery_attempts=2,
        residual={"owner": "K3"},
        tasks={"K3": {"status": "BLOCKED", "deps": [], "requirements": ["R05"], "blocked_reason": "x"}},
    )
    assert ev.trial_disposition_from_ledger(ledger) == "BUDGET_EXHAUSTED"
