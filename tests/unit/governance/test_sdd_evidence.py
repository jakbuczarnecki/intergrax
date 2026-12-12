# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import subprocess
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
    assert dmc["harness"] is None
    assert "harness" in dmc["unavailable"]
    assert "token_accounting" in dmc["unavailable"]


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


def test_cp04_owner_history_rejects_add_delete_cycle(tmp_path: Path) -> None:
    import subprocess

    repo = tmp_path
    write_set = ["allowed.txt"]
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "a@b.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "a"], cwd=repo, check=True)
    (repo / "allowed.txt").write_text("ok", encoding="utf-8")
    subprocess.run(["git", "add", "allowed.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    (repo / "rogue.txt").write_text("bad", encoding="utf-8")
    subprocess.run(["git", "add", "rogue.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "add-rogue"], cwd=repo, check=True)
    subprocess.run(["git", "rm", "rogue.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "drop-rogue"], cwd=repo, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    ok_head, _ = ev.validate_incremental_commit(repo, base, head, write_set)
    assert ok_head
    ok_hist, detail = ev.validate_owner_commit_history(repo, base, head, write_set)
    assert not ok_hist
    assert detail["unauthorized"]


def test_cp04_rename_boundary_violation(tmp_path: Path) -> None:
    import subprocess

    repo = tmp_path
    write_set = ["allowed/inside.txt"]
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "a@b.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "a"], cwd=repo, check=True)
    (repo / "allowed").mkdir(parents=True)
    (repo / "allowed/inside.txt").write_text("ok", encoding="utf-8")
    subprocess.run(["git", "add", "allowed"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    (repo / "foreign").mkdir()
    subprocess.run(["git", "mv", "allowed/inside.txt", "foreign/outside.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "rename-out"], cwd=repo, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    ok_hist, _ = ev.validate_owner_commit_history(repo, base, head, write_set)
    assert not ok_hist


def test_cp06_dmc_union_and_unclassified() -> None:
    intervals = [
        {"monotonic_start": 0.0, "monotonic_end": 10.0, "monotonic_seconds": 10.0},
        {"monotonic_start": 5.0, "monotonic_end": 15.0, "monotonic_seconds": 10.0},
    ]
    assert ev.union_monotonic_seconds(intervals) == 15.0
    dmc = ev.build_dmc(
        session_name="S",
        started_at="2026-01-01T00:00:00Z",
        ended_at="2026-01-01T00:00:30Z",
        command_intervals=intervals,
        baseline_sha="a" * 40,
        candidate_sha="b" * 40,
        publication_status="PENDING",
        simulated=True,
        unavailable=[],
    )
    assert dmc["unclassified_seconds"] == 15.0


def test_cp06_command_recorder_positive_duration(tmp_path: Path) -> None:
    rec = ev.CommandIntervalRecorder()
    import sys

    record = rec.run([sys.executable, "-c", "print(1)"], cwd=tmp_path, execution_identity="t1")
    assert record["exit_code"] == 0
    assert record["monotonic_seconds"] is not None and record["monotonic_seconds"] >= 0


def test_cp06_interrupt_leaves_unknown_end() -> None:
    rec = ev.CommandIntervalRecorder()
    record = rec.fail_before_end(["echo", "x"], execution_identity="t2")
    assert record["ended_at"] is None
    assert record["monotonic_seconds"] is None


def test_cp06_checkpoint_digest_roundtrip(tmp_path: Path) -> None:
    import json

    from scripts.governance.igx_gov.sdd import LedgerState

    ledger = LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref="x",
        enrolled_at="2026-01-01T00:00:00Z",
        simulated=True,
        tasks={"K1": {"status": "DONE", "deps": [], "requirements": ["R01"], "blocked_reason": None}},
    )
    finalized = ev.finalize_session_report(tmp_path, ledger, "sess", plan_digest="d" * 64)
    path = tmp_path / finalized["evidence_locator"]
    assert ev.verify_checkpoint_digest(path) == (True, "ok")
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["dmc"]["session_name"] = "TAMPER"
    path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    assert ev.verify_checkpoint_digest(path) == (False, "digest mismatch")


def test_cp06_review_artifact_expired(tmp_path: Path) -> None:
    art = tmp_path / ".tmp" / "sdd-artifact.json"
    art.parent.mkdir(parents=True, exist_ok=True)
    art.write_text("{}", encoding="utf-8")
    import os
    import time

    old = time.time() - 200_000
    os.utime(art, (old, old))
    ok, detail = ev.review_artifact_readiness(tmp_path, art.relative_to(tmp_path).as_posix(), max_age_seconds=86_400)
    assert not ok
    assert detail["error"] == "artifact expired"


@pytest.fixture
def strict_witness_case(tmp_path: Path):
    artifact = tmp_path / "result.json"
    artifact.write_text('{"result":"PASS"}', encoding="utf-8")
    expected = {
        "requirement_id": "R05",
        "expected_oracle": "oracle-R05",
        "expected_tree_sha": "a" * 40,
        "expected_command": "pytest -q test_a.py::test_a",
        "expected_node": "test_a.py::test_a",
        "artifact_repo": tmp_path,
        "fixture_identity": "fixture-a",
        "environment_identity": "env-a",
        "dependency_identity": "dep-a",
    }
    witness = ev.RequirementWitness(
        "R05",
        "oracle-R05",
        "test_a.py::test_a",
        "pytest -q test_a.py::test_a",
        0,
        "PASS",
        "a" * 40,
        "result.json",
        ev.digest_bytes(artifact.read_bytes()),
        {
            "fixture_identity": "fixture-a",
            "environment_identity": "env-a",
            "dependency_identity": "dep-a",
            "acceptance": "PENDING",
            "governance": "PENDING",
            "evidence": "VALID",
        },
    )
    return witness, expected, artifact


def test_strict_witness_positive(strict_witness_case) -> None:
    witness, expected, _ = strict_witness_case
    assert ev.validate_witness_pass(witness, **expected) == (0, "ok")


@pytest.mark.parametrize(
    "case",
    [
        "wrong_req",
        "wrong_node",
        "wrong_command",
        "missing_file",
        "tamper",
        "forged_digest",
        "outside_root",
        "missing_fixture",
        "missing_environment",
        "missing_dependency",
        "wrong_fixture",
        "wrong_environment",
        "wrong_dependency",
        "self_accept",
        "wrong_tree",
        "missing_tree",
        "exit_one",
    ],
)
def test_strict_witness_rejects_invalid_evidence(strict_witness_case, case: str) -> None:
    w, expected, artifact = strict_witness_case
    if case == "wrong_req":
        w.requirement_id = "R06"
    elif case == "wrong_node":
        w.locator = "test_a.py::wrong"
    elif case == "wrong_command":
        w.command = "echo ok"
    elif case == "missing_file":
        artifact.unlink()
    elif case == "tamper":
        artifact.write_text("tampered", encoding="utf-8")
    elif case == "forged_digest":
        w.evidence_digest = "f" * 64
    elif case == "outside_root":
        other = artifact.parent.parent / (artifact.parent.name + "-outside.txt")
        other.write_text("outside", encoding="utf-8")
        try:
            w.artifact = str(other)
            w.evidence_digest = ev.digest_bytes(other.read_bytes())
            assert ev.validate_witness_pass(w, **expected)[0] != 0
        finally:
            other.unlink()
        return
    elif case in {"missing_fixture", "missing_environment", "missing_dependency"}:
        w.axes.pop(case[8:] + "_identity")
    elif case in {"wrong_fixture", "wrong_environment", "wrong_dependency"}:
        w.axes[case[6:] + "_identity"] = "different"
    elif case == "self_accept":
        w.axes.update(acceptance="ACCEPTED", governance="PASSED")
    elif case == "wrong_tree":
        w.tree_sha = "b" * 40
    elif case == "missing_tree":
        w.tree_sha = None
    elif case == "exit_one":
        w.exit_code = 1
    assert ev.validate_witness_pass(w, **expected)[0] != 0


def test_scope_fails_closed_when_git_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args):
        raise FileNotFoundError("git unavailable")

    monkeypatch.setattr(ev, "_git", unavailable)
    assert not ev.validate_staged_write_set(tmp_path, ["owned.txt"], allow_missing=True)[0]
    assert not ev.validate_incremental_commit(tmp_path, "bad", "bad", ["owned.txt"])[0]
    assert not ev.validate_owner_commit_history(tmp_path, "bad", "bad", ["owned.txt"])[0]


def test_scope_rejects_parent_checkout_discovery(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    child = tmp_path / "not-a-checkout"
    child.mkdir()
    assert ev._git(child, "status", "--porcelain").returncode == 0
    assert not ev.validate_staged_write_set(child, ["owned.txt"], allow_missing=True)[0]
    assert not ev.validate_incremental_commit(child, "HEAD", "HEAD", ["owned.txt"])[0]
    assert not ev.validate_owner_commit_history(child, "HEAD", "HEAD", ["owned.txt"])[0]


def test_nul_status_preserves_both_rename_paths() -> None:
    out = ev._parse_status_paths_z("R  allowed.txt\0outside file.txt\0?? a\tb.txt\0")
    assert out["staged"] == {"allowed.txt", "outside file.txt"}
    assert out["untracked"] == {"a\tb.txt"}


def test_checkpoint_loader_rejects_tampering_and_wrong_identity(tmp_path: Path) -> None:
    import json

    payload = {"evc": {"plan_digest": "p"}, "dmc": {"candidate_sha": "c"}}
    path = ev.persist_report(tmp_path, "test-session", payload)
    assert ev.load_persisted_report(tmp_path, "test-session", plan_digest="p", candidate_sha="c")
    assert ev.load_persisted_report(tmp_path, "test-session", candidate_sha="other") is None
    data = json.loads(path.read_text(encoding="utf-8"))
    data["dmc"]["candidate_sha"] = "other"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert ev.load_persisted_report(tmp_path, "test-session") is None
    path.write_text("{", encoding="utf-8")
    assert ev.load_persisted_report(tmp_path, "test-session") is None
    assert ev.verify_checkpoint_digest(path)[0] is False


def test_report_rejects_path_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ev.persist_report(tmp_path, "../escape", {})


def test_dmc_does_not_invent_intervals() -> None:
    intervals = ev.intervals_from_ledger_events({"e": {"op": "record", "at": "2026-01-01T00:00:00Z"}})
    assert intervals[0]["started_at"] is None
    assert intervals[0]["ended_at"] is None
    assert ev.union_monotonic_seconds([{"monotonic_seconds": 50}]) == 0
    assert (
        ev.classified_monotonic_seconds(
            [
                {"monotonic_start": 0, "monotonic_end": 10, "monotonic_seconds": 10},
                {"monotonic_start": 5, "monotonic_end": 15, "monotonic_seconds": 10},
            ]
        )
        == 15
    )


def test_execute_task_witness_uses_actual_pytest_and_junit(tmp_path: Path) -> None:
    from types import SimpleNamespace

    # Reproduce nested pytest infrastructure: ancestor options and conftest must
    # not contaminate the independent candidate or mask its own config.
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --invalid-ancestor-option\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text("raise RuntimeError('ancestor conftest leaked')\n", encoding="utf-8")
    repo = tmp_path / "candidate"
    (repo / "tests").mkdir(parents=True)
    (repo / "pytest.ini").write_text("[pytest]\naddopts = --strict-markers\n", encoding="utf-8")
    (repo / "conftest.py").write_text(
        "import pytest\n@pytest.fixture\ndef own_fixture():\n    return 4\n", encoding="utf-8"
    )
    (repo / "tests/test_bound.py").write_text(
        "def test_bound(own_fixture):\n    assert 2 + 2 == own_fixture\n", encoding="utf-8"
    )
    (repo / "uv.lock").write_text("fixture lock", encoding="utf-8")
    (repo / ".gitignore").write_text(".tmp/\n__pycache__/\n.pytest_cache/\n", encoding="utf-8")
    for args in (
        ["init"],
        ["config", "user.email", "test@example.com"],
        ["config", "user.name", "test"],
        ["add", "."],
        ["commit", "-m", "fixture"],
    ):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    contract = SimpleNamespace(
        task_requirements={"K1": ("R01",)},
        witness_nodes={"R01": ("tests/test_bound.py::test_bound",)},
        requirement_oracles={"R01": "oracle-bound"},
    )
    witnesses, intervals = ev.execute_task_witnesses(repo, contract, "K1", repo / ".tmp/session/sdd/fixture")
    assert len(witnesses) == 1 and witnesses[0]["result"] == "PASS"
    assert witnesses[0]["axes"]["acceptance"] == "PENDING"
    assert witnesses[0]["locator"] == "tests/test_bound.py::test_bound"
    assert intervals[0]["exit_code"] == 0 and intervals[0]["monotonic_seconds"] > 0
    assert Path(intervals[0]["stdout_path"]).is_file()
    assert Path(intervals[0]["stderr_path"]).is_file()
    evidence_root = repo / ".tmp/session/sdd/fixture"
    ev.validate_stored_task_witnesses(repo, contract, "K1", witnesses, evidence_root)
    reused, no_intervals = ev.execute_task_witnesses(repo, contract, "K1", evidence_root)
    assert reused == witnesses and no_intervals == []
    fresh, fresh_intervals = ev.execute_task_witnesses(repo, contract, "K1", evidence_root, force_rerun=True)
    assert fresh[0]["artifact"] != witnesses[0]["artifact"] and fresh_intervals
    artifact = repo / witnesses[0]["artifact"]
    artifact.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        ev.validate_stored_task_witnesses(repo, contract, "K1", witnesses, evidence_root)
    contract.witness_nodes["R01"] = ("tests/test_bound.py::missing",)
    with pytest.raises(ValueError, match="required witness failed") as failed:
        ev.execute_task_witnesses(repo, contract, "K1", repo / ".tmp/session/sdd/fixture")
    assert "exit=" in str(failed.value) and "stderr=" in str(failed.value)
    import json

    failed_records = [
        json.loads(p.read_text(encoding="utf-8"))["record"] for p in evidence_root.glob("*.execution.json")
    ]
    failed_record = next(r for r in failed_records if r.get("exit_code") not in (0, None))
    assert ev.digest_bytes(Path(failed_record["stderr_path"]).read_bytes()) == failed_record["stderr_digest"]


def test_ec_r6_trace_order_and_negative_controls() -> None:
    events = [
        {"event": event, "lease_id": "lease", "writer_id": writer}
        for event, writer in [
            ("lifespan_enter", "first"),
            ("first_writer_acquired", "first"),
            ("second_writer_denied", "second"),
            ("lifespan_exit", "first"),
            ("release_observed", "first"),
        ]
    ]
    assert ev.assess_ec_r6_trace(events)["result"] == "PENDING_REVIEW"
    for idx in (0, 2, 3):
        assert ev.assess_ec_r6_trace(events[:idx] + events[idx + 1 :])["result"] == "FAIL"
    cleanup = {"event": "manual_cleanup", "lease_id": "lease", "writer_id": "first"}
    assert ev.assess_ec_r6_trace(events[:4] + [cleanup] + events[4:])["result"] == "FAIL"


def test_ahe_named_population_and_failure_cause() -> None:
    ids = [f"R{i:02}" for i in range(1, 19)]
    assert ev.assess_named_population(ids, {"ADAS": "PASS"})["result"] == "FAIL"
    assert ev.assess_named_population(ids, {req: "PASS" for req in ids})["denominator"] == 18
    base = dict(
        node="tests/x.py::test_a",
        failure_type="AssertionError",
        failure_message="reason-a",
        failure_frame="x.py:5",
        fixture_identity="fixture",
        environment_identity="env",
        oracle="oracle",
        exit_code=1,
    )
    assert ev.equivalent_failure_cause(base, dict(base))
    assert not ev.equivalent_failure_cause(base, {**base, "failure_message": "reason-b"})
    assert not ev.equivalent_failure_cause(base, {**base, "environment_identity": "changed"})


def test_af_atomic_inputs_never_claim_landing(tmp_path: Path) -> None:
    kinds = ("owner_record", "reviewed_bindings", "generator_output", "validation", "remote")
    evidence = {}
    for kind in kinds:
        p = tmp_path / (kind + ".json")
        p.write_text(kind, encoding="utf-8")
        evidence[kind] = {"tree_sha": "a" * 40, "locator": p.name, "digest": ev.digest_bytes(p.read_bytes())}
    result = ev.assess_af_landing_inputs(tmp_path, "a" * 40, ["A", "B"], {"A": "PASS", "B": "PASS"}, evidence)
    assert result["result"] == "PENDING_REVIEW" and not result["landed"]
    for missing in kinds:
        partial = {k: v for k, v in evidence.items() if k != missing}
        assert (
            ev.assess_af_landing_inputs(tmp_path, "a" * 40, ["A", "B"], {"A": "PASS", "B": "PASS"}, partial)["result"]
            == "FAIL"
        )


def test_failed_command_preserves_actual_execution_checkpoint(tmp_path: Path) -> None:
    import json
    import sys

    p = tmp_path / "attempt.json"
    rec = ev.CommandIntervalRecorder().run(
        [sys.executable, "-c", "raise SystemExit(7)"],
        cwd=tmp_path,
        execution_identity="failure-fixture",
        checkpoint_path=p,
    )
    assert rec["status"] == "FAILED" and rec["exit_code"] == 7 and rec["monotonic_seconds"] > 0
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["record"] == rec
    assert data["digest"] == ev.digest_bytes((json.dumps(rec, sort_keys=True) + "\n").encode("utf-8"))


def test_junit_exact_node_requires_file_and_handles_parameter_ids(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    report = tmp_path / "junit.xml"
    root = ET.Element("testsuite")
    case = ET.SubElement(
        root, "testcase", classname="tests.test_example.TestCase", name="test_node[a::b]", file="tests\\test_example.py"
    )
    ET.ElementTree(root).write(report)
    ev._check_exact_junit(report, "tests/test_example.py::TestCase::test_node[a::b]")
    case.set("file", "tests/wrong.py")
    ET.ElementTree(root).write(report)
    with pytest.raises(ValueError, match="exact passing collected node"):
        ev._check_exact_junit(report, "tests/test_example.py::TestCase::test_node[a::b]")


def test_dmc_preserves_measured_validation_kind_without_double_counting() -> None:
    events = {
        "w1": {"op": "command", "kind": "validation", "monotonic_start": 1, "monotonic_end": 6, "monotonic_seconds": 5},
        "w2": {"op": "command", "kind": "validation", "monotonic_start": 4, "monotonic_end": 8, "monotonic_seconds": 4},
        "q": {"op": "qualify", "witness_dispositions": {"A": "REUSED"}},
    }
    intervals = ev.intervals_from_ledger_events(events)
    assert all(interval["kind"] == "validation" for interval in intervals)
    assert ev.union_monotonic_seconds(intervals) == 7
    assert next(i for i in intervals if i["event_key"] == "q")["monotonic_seconds"] is None


def test_report_recovers_failed_attempt_without_double_counting_or_inventing_end(tmp_path: Path) -> None:
    import json

    from scripts.governance.igx_gov.sdd import LedgerState

    root = tmp_path / ".tmp/session/sdd/sess"
    root.mkdir(parents=True)

    def write(name, record, *, valid=True):
        body = json.dumps(record, sort_keys=True) + "\n"
        (root / f"{name}.execution.json").write_text(
            json.dumps(
                {
                    "record": record,
                    "digest": ev.digest_bytes(body.encode()) if valid else "tampered",
                }
            ),
            encoding="utf-8",
        )

    def attempt(identity, start, end, status, exit_code):
        return {
            "op": "command",
            "execution_identity": identity,
            "command": "pytest fixture",
            "started_at": f"2026-01-01T00:00:0{start}Z",
            "ended_at": f"2026-01-01T00:00:0{end}Z" if end is not None else None,
            "monotonic_start": start,
            "monotonic_end": end,
            "monotonic_seconds": end - start if end is not None else None,
            "status": status,
            "exit_code": exit_code,
        }

    completed = attempt("first", 1, 3, "SUCCESS", 0)
    write("completed", completed)
    write("failed", attempt("second", 3, 5, "FAILED", 7))
    write("interrupted", attempt("third", 6, None, "RUNNING", None))
    write("tampered", attempt("fourth", 6, 8, "SUCCESS", 0), valid=False)
    ledger = LedgerState(
        repo_key="repo",
        session_name="S",
        ticket="T",
        delta_ref="D",
        enrolled_at="2026-01-01T00:00:00Z",
        tasks={"A": {"status": "IN_PROGRESS", "requirements": ["R01"]}},
        events={"recorded": {**completed, "kind": "validation"}},
    )
    report = ev.finalize_session_report(tmp_path, ledger, "sess", plan_digest="digest")
    intervals = report["dmc"]["command_intervals"]
    assert len(intervals) == 3
    assert report["dmc"]["union_command_seconds"] == 4
    failed = next(i for i in intervals if i["status"] == "FAILED")
    assert failed["exit_code"] == 7 and failed["source"] == "execution_checkpoint"
    interrupted = next(i for i in intervals if i["status"] == "RUNNING")
    assert interrupted["ended_at"] is None and interrupted["monotonic_seconds"] is None
    assert len(report["rejected_execution_checkpoints"]) == 1
    assert "rejected_execution_checkpoints" in report["dmc"]["unavailable"]
    assert report["trial_disposition"] == "IN_PROGRESS"


@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("not_published", "NOT_PUBLISHED"),
        ("exact", "EXACT_REMOTE"),
        ("unrelated", "ANCESTOR_OWNER_VERIFIED"),
        ("owner_drift", "ANCESTOR_OWNER_DRIFT"),
        ("no_scope", "ANCESTOR_OWNER_SCOPE_REQUIRED"),
        ("diverged", "DIVERGED"),
        ("fetch_failed", "UNVERIFIED"),
    ],
)
def test_direct_publication_reconciles_real_remote_and_owner_paths(
    tmp_path: Path,
    scenario: str,
    expected: str,
) -> None:
    remote, local, other = (tmp_path / name for name in ("remote.git", "local", "other"))

    def git(cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    git(tmp_path, "init", "--bare", str(remote))
    git(tmp_path, "clone", str(remote), str(local))
    git(local, "checkout", "-b", "development")
    git(local, "config", "user.email", "test@example.com")
    git(local, "config", "user.name", "test")
    (local / "owner.txt").write_text("base", encoding="utf-8")
    (local / "neighbor.txt").write_text("base", encoding="utf-8")
    git(local, "add", ".")
    git(local, "commit", "-m", "base")
    git(local, "push", "-u", "origin", "development")
    (local / "owner.txt").write_text("candidate", encoding="utf-8")
    git(local, "add", ".")
    git(local, "commit", "-m", "candidate")
    if scenario in {"exact", "unrelated", "owner_drift", "no_scope"}:
        git(local, "push", "origin", "development")
    if scenario in {"unrelated", "owner_drift", "no_scope", "diverged"}:
        git(tmp_path, "clone", "-b", "development", str(remote), str(other))
        git(other, "config", "user.email", "test@example.com")
        git(other, "config", "user.name", "test")
        path = "owner.txt" if scenario == "owner_drift" else "neighbor.txt"
        (other / path).write_text("new delivery", encoding="utf-8")
        git(other, "add", ".")
        git(other, "commit", "-m", "new delivery")
        git(other, "push", "origin", "development")
    if scenario == "fetch_failed":
        git(local, "remote", "set-url", "origin", str(tmp_path / "missing.git"))
    proof = ev.verify_publication_remote(local, owner_paths=None if scenario == "no_scope" else ["owner.txt"])
    assert proof["status"] == expected
    assert proof["owner_paths_verified"] == (scenario in {"exact", "unrelated"})
    if scenario == "owner_drift":
        assert proof["owner_path_mismatches"] == ["owner.txt"]
    if scenario == "fetch_failed":
        assert proof["remote_sha"] is None and proof["fetch_exit"] != 0


@pytest.mark.parametrize(
    "defect", [None, "identity", "digest", "missing_module", "failed_node", "count", "checkpoint", "duplicate_node"]
)
def test_correction_ci_archive_fails_closed(defect) -> None:
    import io
    import json
    import zipfile

    identity = {
        "candidate_sha": "a" * 40,
        "candidate_tree": "b" * 40,
        "base_sha": "c" * 40,
        "plan_digest": "d" * 64,
        "workflow_blob": "e" * 40,
    }
    modules = ["tests/unit/governance/test_first.py", "tests/unit/governance/test_second.py"]
    cases = [f'<testcase file="{path}" name="test_node"/>' for path in modules]
    if defect == "missing_module":
        cases.pop()
    if defect == "duplicate_node":
        cases.append(cases[0])
    if defect == "failed_node":
        cases[0] = f'<testcase file="{modules[0]}" name="test_node"><failure/></testcase>'
    files = {"junit.xml": ("<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>").encode()}
    for name in ev.SDD_CI_COMMANDS:
        record = {
            "execution_identity": f"{identity['candidate_sha']}:{name}",
            "status": "SUCCESS",
            "exit_code": 0,
            "stdout_digest": ev.digest_bytes(b"out"),
            "stderr_digest": ev.digest_bytes(b""),
        }
        files[f"{name}.stdout.log"] = b"out"
        files[f"{name}.stderr.log"] = b""
        digest = ev.digest_bytes((json.dumps(record, sort_keys=True) + "\n").encode())
        if defect == "checkpoint" and name == "pytest":
            digest = "wrong"
        files[f"{name}.json"] = json.dumps({"record": record, "digest": digest}).encode()
    manifest = {
        "schema": ev.SDD_CI_SCHEMA,
        **identity,
        "repository": "owner/repo",
        "run_id": 1,
        "run_attempt": 2,
        "modules": modules,
        "status": "PASS",
        "independent_acceptance": "PENDING",
        "commands": [{"name": name, "status": "SUCCESS", "exit_code": 0} for name in ev.SDD_CI_COMMANDS],
        "files": {name: ev.digest_bytes(data) for name, data in files.items()},
        "passing_nodes": 2,
    }
    if defect == "identity":
        manifest["candidate_sha"] = "f" * 40
    if defect == "digest":
        manifest["files"]["junit.xml"] = "wrong"
    if defect == "count":
        manifest["passing_nodes"] = 3
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest))
    kwargs = dict(identity=identity, modules=modules, repository="owner/repo", run_id=1, attempt=2, expected_nodes=2)
    if defect:
        with pytest.raises(ValueError):
            ev.validate_correction_ci_archive(buffer.getvalue(), **kwargs)
    else:
        assert ev.validate_correction_ci_archive(buffer.getvalue(), **kwargs)["passing_nodes"] == 2
