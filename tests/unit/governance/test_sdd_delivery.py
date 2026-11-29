# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from scripts.governance.igx_gov import sdd as mod

ROOT = Path(__file__).resolve().parents[3]


def _handoff_block() -> str:
    return (
        "DELIVERY_METHOD: IGX-SDD v0.2\n"
        "SESSION_NAME: FIXTURE-SDD\n"
        "TICKET: governance/tickets/T-IGX-099-A.md\n"
        "DELTA_REF: governance/tickets/plans/PLAN_T-IGX-099-A.md@"
        "fb83f0d84fc9c446e3a8686f86f1ed5382ed1af0#K1-K5\n"
    )


def test_handoff_prose_pl_en_equivalence() -> None:
    fields = mod.parse_field_block(_handoff_block())
    pl = (
        "Opis po polsku — te same cztery pola:\n"
        "DELIVERY_METHOD: IGX-SDD v0.2\n"
        "SESSION_NAME: FIXTURE-SDD\n"
        "TICKET: governance/tickets/T-IGX-099-A.md\n"
        "DELTA_REF: governance/tickets/plans/PLAN_T-IGX-099-A.md@"
        "fb83f0d84fc9c446e3a8686f86f1ed5382ed1af0#K1-K5\n"
    )
    en = _handoff_block()
    merged = mod.contract_from_sources(fields=fields, prose_pl=pl, prose_en=en)
    assert merged.ticket.endswith("T-IGX-099-A.md")


def test_missing_field_exit_code() -> None:
    with pytest.raises(ValueError, match="missing handoff"):
        mod.parse_field_block("DELIVERY_METHOD: IGX-SDD v0.2\nSESSION_NAME: x\n")


def test_preflight_stale_approval_without_canonical_line(tmp_path: Path) -> None:
    repo = tmp_path
    (repo / "governance" / "tickets" / "plans").mkdir(parents=True, exist_ok=True)
    plan_src = ROOT / "governance" / "tickets" / "plans" / "PLAN_T-IGX-099-A.md"
    plan_rel = "governance/tickets/plans/PLAN_T-IGX-099-A.md"
    plan_dst = repo / plan_rel
    plan_dst.write_text(plan_src.read_text(encoding="utf-8"), encoding="utf-8")
    digest = mod.plan_digest_text(plan_dst.read_text(encoding="utf-8"))
    ticket_rel = "governance/tickets/T-IGX-099-A.md"
    ticket_dst = repo / ticket_rel
    ticket_dst.write_text(
        f"# ticket\n\n## Plan digest\n\nPlan digest: {digest}\n\nPlan: {plan_rel}\n\n## Approved\n\nPending only.\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    handoff = (
        "DELIVERY_METHOD: IGX-SDD v0.2\n"
        "SESSION_NAME: FIXTURE-STALE\n"
        f"TICKET: {ticket_rel}\n"
        f"DELTA_REF: {plan_rel}@{sha}#K1-K5\n"
    )
    code, out = mod.run_preflight(repo, handoff)
    assert code == mod.EXIT_STALE_APPROVAL
    assert "approval" in out["error"].lower()


def test_preflight_ready_on_approved_development() -> None:
    code, out = mod.run_preflight(ROOT, _handoff_block(), require_approval=False, simulated=True)
    assert code == mod.EXIT_OK
    assert out["status"] == "PREFLIGHT_OK"


def test_preflight_simulated_skips_approval() -> None:
    code, out = mod.run_preflight(ROOT, _handoff_block(), require_approval=False, simulated=True)
    assert code == mod.EXIT_OK
    assert out["status"] == "PREFLIGHT_OK"


def test_ledger_finish_continue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path
    (repo / ".git").mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    plan = repo / "plan.md"
    plan.write_text("# plan\n", encoding="utf-8")
    subprocess.run(["git", "add", "plan.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True)
    sha = head.stdout.strip()
    handoff = mod.HandoffFields(
        delivery_method="IGX-SDD v0.2",
        session_name="L",
        ticket="t.md",
        delta_ref=f"plan.md@{sha}#K1-K5",
    )
    state = mod.LedgerState(
        repo_key=str(repo),
        session_name="L",
        ticket="t.md",
        delta_ref=handoff.delta_ref,
        tasks={
            "K1": {"status": "DONE", "deps": [], "requirements": ["R01"], "blocked_reason": None},
            "K2": {"status": "NOT_STARTED", "deps": ["K1"], "requirements": ["R03"], "blocked_reason": None},
        },
    )
    path = mod.ledger_path(repo, handoff)
    mod._atomic_write(path, state.to_json())
    code, out = mod.cmd_finish(repo, handoff)
    assert code == mod.EXIT_FINISH_CONTINUE
    assert out["next_task"] == "K2"


def test_record_revision_conflict(tmp_path: Path) -> None:
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    state = mod.LedgerState(
        repo_key=".", session_name="S", ticket="t", delta_ref=handoff.delta_ref, revision=3, tasks={}
    )
    mod._atomic_write(mod.ledger_path(tmp_path, handoff), state.to_json())
    code, _ = mod.cmd_record(tmp_path, handoff, task_id="K1", result="DONE", expected_revision=2)
    assert code == mod.EXIT_LEDGER_REVISION


def test_blocked_dependency_does_not_block_independent_task() -> None:
    state = mod.LedgerState(
        repo_key=".",
        session_name="S",
        ticket="t",
        delta_ref="x",
        tasks={
            "A": {"status": "BLOCKED", "deps": [], "requirements": [], "blocked_reason": "x"},
            "B": {"status": "NOT_STARTED", "deps": ["A"], "requirements": [], "blocked_reason": None},
            "C": {"status": "NOT_STARTED", "deps": [], "requirements": [], "blocked_reason": None},
        },
    )
    ready = mod._recompute_ready(state)
    assert ready == ["C"]


def test_next_skips_repeated_diagnosis_on_unchanged_residual(tmp_path: Path) -> None:
    repo = tmp_path
    (repo / ".git").mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "f.txt").write_text("a", encoding="utf-8")
    subprocess.run(["git", "add", "f.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "a"], cwd=repo, check=True)
    head_a = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", f"p@{head_a}#K1-K5")
    residual = {"owner": "K1", "resume": "unblock K1", "ticket_ref": "governance/tickets/T-IGX-099-A.md"}
    state = mod.LedgerState(
        repo_key=str(repo),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        last_head=head_a,
        residual=residual,
        residual_fingerprint=mod.fingerprint_residual(
            mod.LedgerState(
                repo_key=str(repo),
                session_name="S",
                ticket="t",
                delta_ref=handoff.delta_ref,
                tasks={
                    "K1": {"status": "BLOCKED", "deps": [], "requirements": [], "blocked_reason": "x"},
                    "K2": {"status": "NOT_STARTED", "deps": ["K1"], "requirements": [], "blocked_reason": None},
                },
                residual=residual,
            )
        ),
        recovery_attempts=2,
        tasks={
            "K1": {"status": "BLOCKED", "deps": [], "requirements": [], "blocked_reason": "x"},
            "K2": {"status": "NOT_STARTED", "deps": ["K1"], "requirements": [], "blocked_reason": None},
        },
    )
    mod._atomic_write(mod.ledger_path(repo, handoff), state.to_json())
    (repo / "f.txt").write_text("b", encoding="utf-8")
    subprocess.run(["git", "add", "f.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "b"], cwd=repo, check=True)
    code, out = mod.cmd_next(repo, handoff)
    assert code == mod.EXIT_BLOCKED
    assert out.get("diagnosis") == "skipped_unchanged_residual"
    assert out.get("recovery_attempts") == 2


def test_next_increments_recovery_attempts_while_blocked(tmp_path: Path) -> None:
    repo = tmp_path
    (repo / ".git").mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "f.txt").write_text("a", encoding="utf-8")
    subprocess.run(["git", "add", "f.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", f"p@{head}#K1-K5")
    state = mod.LedgerState(
        repo_key=str(repo),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        residual={"owner": "K1", "resume": "unblock K1"},
        tasks={
            "K1": {"status": "BLOCKED", "deps": [], "requirements": [], "blocked_reason": "x"},
            "K2": {"status": "NOT_STARTED", "deps": ["K1"], "requirements": [], "blocked_reason": None},
        },
    )
    mod._atomic_write(mod.ledger_path(repo, handoff), state.to_json())
    code, out = mod.cmd_next(repo, handoff)
    assert code == mod.EXIT_BLOCKED
    assert out.get("recovery_attempts") == 1
    code2, out2 = mod.cmd_next(repo, handoff, event_key="retry-1")
    assert code2 == mod.EXIT_BLOCKED
    assert out2.get("recovery_attempts") == 1
    assert out2.get("diagnosis") == "skipped_unchanged_residual"


def test_cli_registered() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.governance.igx_gov", "sdd", "preflight", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0


def test_verify_publication_alignment_mismatch(tmp_path: Path) -> None:
    handoff = mod.HandoffFields(
        "IGX-SDD v0.2",
        "S",
        "governance/tickets/T-IGX-099-A.md",
        "governance/tickets/plans/PLAN_T-IGX-099-A.md@fb83f0d84fc9c446e3a8686f86f1ed5382ed1af0#K1-K5",
    )
    ledger = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="governance/tickets/T-IGX-099-A.md",
        delta_ref=handoff.delta_ref,
        tasks={"K1": {"status": "NOT_STARTED", "deps": [], "requirements": [], "blocked_reason": None}},
    )
    path = mod.ledger_path(tmp_path, handoff)
    mod._atomic_write(path, ledger.to_json())
    mod._atomic_write(
        path.parent / "enrollment.json",
        {
            "client_id": "simulated:S",
            "session_name": "S",
            "ledger": str(path.relative_to(tmp_path)).replace("\\", "/"),
            "continuation_budget": 5,
        },
    )
    ok, detail = mod.verify_publication_alignment(
        tmp_path, ticket="governance/tickets/T-IGX-001-A.md", read_remote=False
    )
    assert not ok
    assert detail["error"] == "enrolled ticket mismatch"
