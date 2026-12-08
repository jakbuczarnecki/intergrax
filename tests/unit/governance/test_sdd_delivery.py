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
        simulated=True,
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        last_head=head_a,
        residual=residual,
        residual_fingerprint=mod.fingerprint_residual(
            mod.LedgerState(
                repo_key=str(repo),
                simulated=True,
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


def test_next_persists_blocker_without_consuming_recovery_attempt(tmp_path: Path) -> None:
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
        simulated=True,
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
    assert out.get("recovery_attempts") == 0
    code2, out2 = mod.cmd_next(repo, handoff, event_key="retry-1")
    assert code2 == mod.EXIT_BLOCKED
    assert out2.get("recovery_attempts") == 0
    assert out2.get("diagnosis") == "skipped_unchanged_residual"
    loaded = mod._load_ledger(mod.ledger_path(repo, handoff))
    assert loaded is not None and loaded.residual_fingerprint is not None
    assert loaded.recovery_attempts == 0 and loaded.revision == 1


def test_cli_registered() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.governance.igx_gov", "sdd", "preflight", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0


def test_verify_publication_alignment_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setattr(mod, "_candidate_ref_tickets", lambda *args: {handoff.ticket})
    ok, detail = mod.verify_publication_alignment(
        tmp_path, ticket="governance/tickets/T-IGX-001-A.md", read_remote=False
    )
    assert not ok
    assert detail["error"] == "enrolled ticket mismatch"


def _make_blocked_ledger_state(repo: Path, handoff: mod.HandoffFields, *, revision: int = 1) -> None:
    state = mod.LedgerState(
        repo_key=str(repo),
        session_name=handoff.session_name,
        ticket=handoff.ticket,
        delta_ref=handoff.delta_ref,
        revision=revision,
        simulated=True,
        tasks={
            "K1": {
                "status": "NOT_STARTED",
                "deps": [],
                "requirements": ["R01"],
                "blocked_reason": None,
                "witnesses": [],
            },
            "K2": {
                "status": "NOT_STARTED",
                "deps": ["K1"],
                "requirements": ["R03"],
                "blocked_reason": None,
                "witnesses": [],
            },
        },
        events={},
    )
    mod._atomic_write(mod.ledger_path(repo, handoff), state.to_json())


def _enroll_worker(repo: str, handoff_dict: dict, contract_dict: dict, q) -> None:
    import pathlib

    from scripts.governance.igx_gov import sdd as worker_mod

    repo_path = pathlib.Path(repo)
    handoff = mod.HandoffFields(**handoff_dict)
    contract = mod.ExecutableContract(**contract_dict)
    worker_mod.enroll_session(repo_path, handoff, contract, simulated=True, client_id="c1")
    loaded = worker_mod._load_ledger(worker_mod.ledger_path(repo_path, handoff))
    q.put(loaded.revision if loaded else -1)


def _record_worker(repo: str, handoff_dict: dict, result_q) -> None:
    import pathlib

    from scripts.governance.igx_gov import sdd as worker_mod

    repo_path = pathlib.Path(repo)
    handoff = mod.HandoffFields(**handoff_dict)
    code, out = worker_mod.cmd_record(repo_path, handoff, task_id="K1", result="BLOCKED", expected_revision=1)
    result_q.put((code, out))


def test_cp02_t01_concurrent_revision_conflict(tmp_path: Path) -> None:
    import multiprocessing as mp

    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    _make_blocked_ledger_state(tmp_path, handoff, revision=1)
    handoff_dict = {
        "delivery_method": handoff.delivery_method,
        "session_name": handoff.session_name,
        "ticket": handoff.ticket,
        "delta_ref": handoff.delta_ref,
    }
    ctx = mp.get_context("spawn")
    q1: mp.Queue = ctx.Queue()
    q2: mp.Queue = ctx.Queue()
    p1 = ctx.Process(target=_record_worker, args=(str(tmp_path), handoff_dict, q1))
    p2 = ctx.Process(target=_record_worker, args=(str(tmp_path), handoff_dict, q2))
    p1.start()
    p2.start()
    p1.join(timeout=30)
    p2.join(timeout=30)
    results = [q1.get(timeout=5), q2.get(timeout=5)]
    codes = {r[0] for r in results}
    assert codes == {mod.EXIT_LEDGER_REVISION, mod.EXIT_OK}


def test_cp02_t02_concurrent_enrollment_preserves_state(tmp_path: Path) -> None:
    import threading

    (tmp_path / "governance" / "tickets").mkdir(parents=True, exist_ok=True)
    plan = tmp_path / "plan.md"
    plan.write_text(
        "# plan\n\nBaseline: ffffffffffffffffffffffffffffffffffffffff\n\n"
        "## Exact write set\n\nfoo.txt\n\n## Frozen requirements\n\n"
        "R01 / K1. x\nR03 / K2. y\n\nUse DIRECT_DEVELOPMENT for this ticket\n\n"
        "## Test contract\n\n- uv run echo ok\n",
        encoding="utf-8",
    )
    digest = mod.plan_digest_text(plan.read_text(encoding="utf-8"))
    (tmp_path / "governance" / "tickets" / "T-IGX-099-A.md").write_text(
        f"# ticket\n\n## Plan digest\n\nPlan digest: {digest}\n\nPlan: plan.md\n\n## Approved\n\nApproved: test\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "plan.md", "governance/tickets/T-IGX-099-A.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.strip()
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "governance/tickets/T-IGX-099-A.md", f"plan.md@{sha}#K2")
    contract = mod.resolve_contract(tmp_path, handoff, require_approval=False, simulated=True)

    errors: list[Exception] = []

    def _run() -> None:
        try:
            mod.enroll_session(tmp_path, handoff, contract, simulated=True, client_id="c1")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_run)
    t2 = threading.Thread(target=_run)
    t1.start()
    t2.start()
    t1.join(timeout=30)
    t2.join(timeout=30)
    assert not errors
    loaded = mod._load_ledger(mod.ledger_path(tmp_path, handoff))
    assert loaded is not None and len(loaded.tasks) == 2


def test_cp02_t03_idempotent_event_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stamps = iter(("2026-01-01T00:00:00Z", "2026-01-01T00:00:05Z"))
    monkeypatch.setattr(mod, "_utc_now", lambda: next(stamps))
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    _make_blocked_ledger_state(tmp_path, handoff, revision=1)
    code1, out1 = mod.cmd_record(
        tmp_path, handoff, task_id="K1", result="BLOCKED", expected_revision=1, event_key="evt-1"
    )
    assert code1 == mod.EXIT_OK
    code2, out2 = mod.cmd_record(
        tmp_path, handoff, task_id="K1", result="BLOCKED", expected_revision=1, event_key="evt-1"
    )
    assert code2 == mod.EXIT_OK and out2.get("status") == "idempotent"
    state = mod._load_ledger(mod.ledger_path(tmp_path, handoff))
    assert state is not None and state.revision == 2


def test_cp02_t04_event_key_payload_mismatch(tmp_path: Path) -> None:
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    _make_blocked_ledger_state(tmp_path, handoff, revision=1)
    mod.cmd_record(tmp_path, handoff, task_id="K1", result="BLOCKED", expected_revision=1, event_key="evt-x")
    code, out = mod.cmd_record(
        tmp_path, handoff, task_id="K2", result="BLOCKED", expected_revision=2, event_key="evt-x"
    )
    assert code == mod.EXIT_LEDGER_REVISION
    assert "different payload" in out.get("error", "")


def test_cp02_t05_done_without_witness_rejected(tmp_path: Path) -> None:
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    state = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        revision=1,
        simulated=False,
        tasks={"K1": {"status": "IN_PROGRESS", "deps": [], "requirements": ["R01"], "witnesses": []}},
    )
    mod._atomic_write(mod.ledger_path(tmp_path, handoff), state.to_json())
    code, _ = mod.cmd_record(tmp_path, handoff, task_id="K1", result="DONE", expected_revision=1)
    assert code == mod.EXIT_EVIDENCE


def test_cp02_t06_done_before_predecessor(tmp_path: Path) -> None:
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    state = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        revision=1,
        simulated=True,
        tasks={
            "K1": {"status": "NOT_STARTED", "deps": [], "requirements": [], "witnesses": []},
            "K2": {"status": "IN_PROGRESS", "deps": ["K1"], "requirements": [], "witnesses": [{"x": 1}]},
        },
    )
    mod._atomic_write(mod.ledger_path(tmp_path, handoff), state.to_json())
    code, _ = mod.cmd_record(tmp_path, handoff, task_id="K2", result="DONE", expected_revision=1)
    assert code == mod.EXIT_EVIDENCE


def test_cp02_t07_all_blocked_not_complete(tmp_path: Path) -> None:
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    state = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        tasks={
            "K1": {"status": "BLOCKED", "deps": [], "requirements": [], "blocked_reason": "x"},
            "K2": {"status": "BLOCKED", "deps": ["K1"], "requirements": [], "blocked_reason": "x"},
        },
    )
    mod._atomic_write(mod.ledger_path(tmp_path, handoff), state.to_json())
    code, out = mod.cmd_finish(tmp_path, handoff)
    assert code == mod.EXIT_BLOCKED
    assert out.get("action") == "PARTIAL"


def test_cp03_contract_includes_machine_fields() -> None:
    handoff = mod.HandoffFields(
        "IGX-SDD v0.2",
        "INTEGRAX",
        "governance/tickets/T-IGX-099-A.md",
        "governance/tickets/plans/PLAN_T-IGX-099-A.md@fb83f0d84fc9c446e3a8686f86f1ed5382ed1af0#K1-K5",
    )
    contract = mod.resolve_contract(ROOT, handoff, require_approval=False, simulated=True)
    assert contract.requirement_oracles["R01"].startswith("oracle-")
    assert contract.publication_mode == "DIRECT_DEVELOPMENT"
    assert contract.baseline_identity
    assert contract.authority


def test_cp03_zero_progress_owner_evidence_unlock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@" + "f" * 40 + "#batch")
    owner = {
        "owner_ticket": "governance/tickets/T-IGX-001-A.md",
        "requirement_id": "R01",
        "oracle": "oracle-a",
        "resume": "owner acceptance",
    }
    other = {**owner, "oracle": "oracle-b"}
    contract = SimpleNamespace(
        plan_digest="digest",
        task_requirements={"A": ("R01",), "B": ("R02",)},
        task_dependencies={"A": (), "B": ()},
        external_dependencies={"A": [owner], "B": [other]},
    )
    state = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        contract_digest="digest",
        tasks={
            tid: {"status": "NOT_STARTED", "deps": [], "requirements": list(reqs)}
            for tid, reqs in contract.task_requirements.items()
        },
    )
    monkeypatch.setattr(mod, "resolve_contract", lambda *args: contract)
    proof = {}
    monkeypatch.setattr(mod, "resolve_owner_evidence", lambda repo, dep: proof.get(dep["oracle"]))
    path = mod.ledger_path(tmp_path, handoff)
    mod._atomic_write(path, state.to_json())
    code, out = mod.cmd_next(tmp_path, handoff, expected_revision=0, event_key="poll-1")
    assert code == mod.EXIT_BLOCKED and out["recovery_attempts"] == 0
    revision = mod._load_ledger(path).revision
    code, out = mod.cmd_next(tmp_path, handoff, expected_revision=revision, event_key="poll-2")
    assert code == mod.EXIT_BLOCKED and out["diagnosis"] == "skipped_unchanged_residual"
    assert mod._load_ledger(path).revision == revision
    proof["oracle-a"] = "record@trusted"
    code, out = mod.cmd_next(tmp_path, handoff, expected_revision=revision, event_key="unlock-1")
    assert code == mod.EXIT_OK and out["task"] == "A" and out["action"] == "DISPATCH"
    loaded = mod._load_ledger(path)
    assert loaded.recovery_attempts == 0 and loaded.tasks["B"]["status"] == "BLOCKED"


def test_recovery_budget_consumed_only_by_explicit_eligible_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@" + "f" * 40 + "#batch")
    contract = SimpleNamespace(
        plan_digest="digest",
        task_requirements={"A": ("R01",)},
        task_dependencies={"A": ()},
        external_dependencies={},
        recovery_budget=2,
    )
    blocker = {"owner": "DevOS", "reason": "blocked", "resume": "qualified changed condition"}
    state = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        contract_digest="digest",
        tasks={
            "A": {
                "status": "BLOCKED",
                "deps": [],
                "requirements": ["R01"],
                "blocked_reason": "explicit block",
                "residual": blocker,
            }
        },
    )
    monkeypatch.setattr(mod, "resolve_contract", lambda *args: contract)
    conditions = ["initial"]
    monkeypatch.setattr(mod, "recovery_condition_fingerprint", lambda *args: conditions[0])
    path = mod.ledger_path(tmp_path, handoff)
    mod._atomic_write(path, state.to_json())
    assert (
        mod.cmd_recover(tmp_path, handoff, task_id="A", expected_revision=0, event_key="recover-1")[1]["attempt"] == 1
    )
    assert (
        mod.cmd_record(
            tmp_path, handoff, task_id="A", result="BLOCKED", expected_revision=1, event_key="block-1", blocker=blocker
        )[0]
        == mod.EXIT_OK
    )
    code, out = mod.cmd_recover(tmp_path, handoff, task_id="A", expected_revision=2, event_key="unchanged")
    assert code == mod.EXIT_BLOCKED and out["action"] == "BLOCKED_NO_ELIGIBLE_DELTA"
    conditions[0] = "changed"
    assert (
        mod.cmd_recover(tmp_path, handoff, task_id="A", expected_revision=2, event_key="recover-2")[1]["attempt"] == 2
    )
    assert (
        mod.cmd_record(
            tmp_path, handoff, task_id="A", result="BLOCKED", expected_revision=3, event_key="block-2", blocker=blocker
        )[0]
        == mod.EXIT_OK
    )
    conditions[0] = "changed again"
    code, out = mod.cmd_recover(tmp_path, handoff, task_id="A", expected_revision=4, event_key="over-budget")
    assert code == mod.EXIT_BLOCKED and out["action"] == "BUDGET_EXHAUSTED"
    assert mod._load_ledger(path).recovery_attempts == 2


def _strict_graph_fixture():
    from types import SimpleNamespace

    return SimpleNamespace(
        task_requirements={"A": ("R01",), "B": ("R02",), "C": ("R03",)},
        task_dependencies={"A": (), "B": ("A",), "C": ()},
        task_owners={"A": "DevOS", "B": "DevOS", "C": "DevOS"},
        contract_schema="igx.sdd.executable.v1",
        task_order=("A", "B", "C"),
        requirements=["R01", "R02", "R03"],
        requirement_oracles={"R01": "a", "R02": "b", "R03": "c"},
        test_commands=["pytest"],
        contract_schema="igx.sdd.executable.v1",
    )


def test_strict_graph_positive_independent_branch() -> None:
    mod.validate_executable_contract(_strict_graph_fixture())


@pytest.mark.parametrize(
    "case",
    [
        "cycle",
        "self_cycle",
        "missing_node",
        "missing_deps",
        "duplicate_dep",
        "duplicate_order",
        "missing_order",
        "duplicate_req",
        "orphan_req",
        "missing_oracle",
        "missing_owner",
        "no_tests",
    ],
)
def test_strict_graph_rejects_invalid_contract(case: str) -> None:
    c = _strict_graph_fixture()
    if case == "cycle":
        c.task_dependencies["A"] = ("B",)
    elif case == "self_cycle":
        c.task_dependencies["A"] = ("A",)
    elif case == "missing_node":
        c.task_dependencies["A"] = ("X",)
    elif case == "missing_deps":
        c.task_dependencies.pop("A")
    elif case == "duplicate_dep":
        c.task_dependencies["B"] = ("A", "A")
    elif case == "duplicate_order":
        c.task_order = ("A", "A", "B", "C")
    elif case == "missing_order":
        c.task_order = ("A", "B")
    elif case == "duplicate_req":
        c.task_requirements["C"] = ("R02",)
    elif case == "orphan_req":
        c.task_requirements["C"] = ("R04",)
    elif case == "missing_oracle":
        c.requirement_oracles.pop("R01")
    elif case == "missing_owner":
        c.task_owners.pop("A")
    elif case == "no_tests":
        c.test_commands = []
    with pytest.raises(ValueError):
        mod.validate_executable_contract(c)


def test_frozen_plan_rejects_duplicate_requirement_in_same_task() -> None:
    with pytest.raises(ValueError, match="duplicate requirement"):
        mod.parse_frozen_requirements("R01 / K1. First.\nR01 / K1. Second.\n")


def test_next_replay_uses_original_event_after_clock_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    _make_blocked_ledger_state(tmp_path, handoff, revision=1)
    stamps = iter(("2026-01-01T00:00:00Z", "2026-01-01T00:00:05Z"))
    monkeypatch.setattr(mod, "_utc_now", lambda: next(stamps))
    code, first = mod.cmd_next(tmp_path, handoff, event_key="next-1")
    assert code == mod.EXIT_OK and first["task"] == "K1"
    code, replay = mod.cmd_next(tmp_path, handoff, event_key="next-1")
    assert code == mod.EXIT_OK and replay["status"] == "idempotent"
    assert replay["event"]["task"] == "K1"
    state = mod._load_ledger(mod.ledger_path(tmp_path, handoff))
    assert state is not None and state.revision == 2


def test_record_replay_rejects_changed_request_at_original_revision(tmp_path: Path) -> None:
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    _make_blocked_ledger_state(tmp_path, handoff, revision=1)
    code, _ = mod.cmd_record(
        tmp_path, handoff, task_id="K1", result="BLOCKED", expected_revision=1, event_key="record-1"
    )
    assert code == mod.EXIT_OK
    code, out = mod.cmd_record(
        tmp_path, handoff, task_id="K1", result="IN_PROGRESS", expected_revision=1, event_key="record-1"
    )
    assert code == mod.EXIT_LEDGER_REVISION and "different payload" in out["error"]
    state = mod._load_ledger(mod.ledger_path(tmp_path, handoff))
    assert state is not None and state.revision == 2


def test_ledger_rejected_mutation_is_not_persisted(tmp_path: Path) -> None:
    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")
    _make_blocked_ledger_state(tmp_path, handoff, revision=1)

    def rejected(state):
        state.revision = 999
        return mod.EXIT_EVIDENCE, {}, state

    code, _ = mod._ledger_mutate(tmp_path, handoff, rejected)
    assert code == mod.EXIT_EVIDENCE
    state = mod._load_ledger(mod.ledger_path(tmp_path, handoff))
    assert state is not None and state.revision == 1


def test_machine_contract_explicit_dependencies_and_witnesses() -> None:
    import json

    machine = {
        "schema": "igx.sdd.executable.v1",
        "tasks": [
            {"id": "K1", "requires": ["R01"], "depends_on": [], "owner": "DevOS"},
            {"id": "K2", "requires": ["R02"], "depends_on": ["K1"], "owner": "DevOS"},
            {"id": "K3", "requires": ["R03"], "depends_on": [], "owner": "DevOS"},
        ],
        "deltas": {"batch": ["K1", "K2", "K3"]},
        "witness_nodes": {f"R0{i}": [f"tests/test_sdd.py::test_r{i}"] for i in range(1, 4)},
    }

    def render():
        return "## SDD executable contract\n```json\n" + json.dumps(machine) + "\n```"

    reqs = {"K1": ("R01",), "K2": ("R02",), "K3": ("R03",)}
    graph, scoped, nodes, owners = mod._machine_contract(render(), reqs, "batch", ["uv run pytest tests/test_sdd.py"])
    assert graph["K2"] == ("K1",) and graph["K3"] == ()
    assert scoped == reqs and nodes["R02"] == ("tests/test_sdd.py::test_r2",)
    assert owners["K3"] == "DevOS"
    machine["tasks"][0]["depends_on"] = ["K2"]
    with pytest.raises(ValueError, match="cycle"):
        mod._machine_contract(render(), reqs, "batch", ["uv run pytest tests/test_sdd.py"])


def test_machine_contract_rejects_unapproved_witness() -> None:
    import json

    machine = {
        "schema": "igx.sdd.executable.v1",
        "tasks": [{"id": "K1", "requires": ["R01"], "depends_on": [], "owner": "DevOS"}],
        "deltas": {"batch": ["K1"]},
        "witness_nodes": {"R01": ["tests/unapproved.py::test_other"]},
    }
    plan = "## SDD executable contract\n```json\n" + json.dumps(machine) + "\n```"
    with pytest.raises(ValueError, match="unapproved"):
        mod._machine_contract(plan, {"K1": ("R01",)}, "batch", ["uv run pytest tests/test_sdd.py"])


def test_oracle_identity_binds_requirement_text() -> None:
    assert mod._requirement_oracles("R01 / K1. A") != mod._requirement_oracles("R01 / K1. B")


def test_non_sdd_ticket_not_blocked_by_unrelated_enrollment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "_candidate_ref_tickets", lambda *args: {"governance/tickets/T-IGX-001-A.md"})
    monkeypatch.setattr(mod, "_required_sdd_ticket", lambda *args: False)
    state = mod.LedgerState(
        repo_key=str(tmp_path), session_name="S", ticket="governance/tickets/T-IGX-099-A.md", delta_ref="x"
    )
    monkeypatch.setattr(mod, "_iter_enrollments", lambda *args: [(tmp_path, {}, state)])
    assert mod.verify_publication_alignment(tmp_path, read_remote=False) == (True, {"enrolled": False})


def test_required_sdd_ticket_without_enrollment_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "_candidate_ref_tickets", lambda *args: {"governance/tickets/T-IGX-099-A.md"})
    monkeypatch.setattr(mod, "_required_sdd_ticket", lambda *args: True)
    ok, detail = mod.verify_publication_alignment(tmp_path, read_remote=False)
    assert not ok and detail["enrolled"]


def test_scheduler_prefers_critical_path_and_serial_resume() -> None:
    state = mod.LedgerState(
        repo_key=".",
        session_name="S",
        ticket="t",
        delta_ref="x",
        task_order=["C", "A", "B"],
        tasks={
            "A": {"status": "NOT_STARTED", "deps": []},
            "B": {"status": "NOT_STARTED", "deps": ["A"]},
            "C": {"status": "NOT_STARTED", "deps": []},
        },
    )
    assert mod._recompute_ready(state) == ["A", "C"]
    state.tasks["C"]["status"] = "IN_PROGRESS"
    assert mod._recompute_ready(state) == ["C"]
    state.tasks["C"]["status"] = "NOT_STARTED"
    state.tasks["A"]["status"] = "BLOCKED"
    assert mod._recompute_ready(state) == ["C"]


def test_shared_owner_resolved_once_and_only_matching_consumers_unlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    owner = {
        "owner_ticket": "governance/tickets/T-IGX-001-A.md",
        "requirement_id": "R01",
        "oracle": "oracle-a",
        "resume": "owner acceptance",
    }
    other = {**owner, "oracle": "oracle-b"}
    contract = SimpleNamespace(external_dependencies={"A": [owner], "B": [owner], "C": [other]})
    state = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref="x",
        tasks={tid: {"status": "NOT_STARTED", "deps": []} for tid in "ABC"},
    )
    calls = []
    proof = {}

    def resolve(repo, dep):
        calls.append(dep["oracle"])
        return proof.get(dep["oracle"])

    monkeypatch.setattr(mod, "resolve_owner_evidence", resolve)
    assert mod.refresh_external_dependencies(tmp_path, state, contract)
    assert calls == ["oracle-a", "oracle-b"]
    assert all(task["status"] == "BLOCKED" for task in state.tasks.values())
    calls.clear()
    proof["oracle-a"] = "record@trusted"
    assert mod.refresh_external_dependencies(tmp_path, state, contract)
    assert calls == ["oracle-a", "oracle-b"]
    assert state.tasks["A"]["status"] == state.tasks["B"]["status"] == "NOT_STARTED"
    assert state.tasks["C"]["status"] == "BLOCKED"
    state.tasks["A"]["status"] = "DONE"
    state.tasks["A"]["witnesses"] = [{"old": True}]
    proof["oracle-a"] = "new-record@trusted"
    assert mod.refresh_external_dependencies(tmp_path, state, contract)
    assert state.tasks["A"]["status"] == "NOT_STARTED"
    assert state.tasks["A"]["witnesses"] == []


@pytest.mark.parametrize(
    "req,task,prefix",
    [
        ("D1-R015", "T-AF2-RW-GATES", "INTEGRAX | ARCH-FREEZE"),
        ("EC04-R6", "EC04-DELTA-02", "INTEGRAX | ENTERPRISE CAMPAIGN"),
        ("AHI-ADAS-20", "AHE-W1-02", "INTEGRAX | ADAPTIVE HARNESS EVOLUTION"),
        ("II-W0-05", "W0-B", "INTEGRAX INTELLIGENCE"),
    ],
)
def test_named_contract_profiles_preserve_ids_and_oracles(req, task, prefix) -> None:
    import json

    doc = {
        "schema": "igx.sdd.executable.v2",
        "identity": {
            "feature_id": prefix,
            "feature_revision": "fixture",
            "session_prefix": prefix,
            "branch": "development",
        },
        "requirements": {req: {"source": "plan#scope", "oracle": "observable positive and negative behavior"}},
        "tasks": [{"id": task, "requires": [req], "depends_on": [], "owner": "fixture-owner"}],
        "deltas": {"batch": {"tasks": [task], "write_set": ["tests/test_domain.py"]}},
        "write_set": ["tests/test_domain.py", "docs/other.md"],
        "test_commands": ["uv run pytest tests/test_domain.py"],
        "baseline_sha": "a" * 40,
        "publication_mode": "DIRECT_DEVELOPMENT",
        "authority": "fixture ticket authority",
        "witness_nodes": {req: ["tests/test_domain.py::test_behavior"]},
    }
    plan = "## SDD executable contract\n```json\n" + json.dumps(doc) + "\n```\n"
    block = mod._read_machine_block(plan)
    reqs, order, paths, commands, oracles, sources = mod._v2_contract_inputs(block)
    graph, scoped, nodes, owners = mod._machine_contract(plan, reqs, "batch", commands)
    assert order == (task,) and scoped == {task: (req,)} and graph[task] == ()
    assert paths == ["tests/test_domain.py", "docs/other.md"] and sources[req] == "plan#scope"
    assert nodes[req] == ("tests/test_domain.py::test_behavior",)
    assert owners[task] == "fixture-owner"
    handoff = mod.HandoffFields("IGX-SDD v0.2", prefix + " | BATCH", "t", "p")
    assert mod._machine_metadata(plan, reqs, scoped, handoff, "development", simulated=False)[0] == prefix
    with pytest.raises(ValueError, match="wrong domain"):
        mod._machine_metadata(
            plan, reqs, scoped, mod.HandoffFields("IGX-SDD v0.2", "foreign", "t", "p"), "development", simulated=False
        )
    doc["requirements"][req]["oracle"] = "changed"
    assert mod._v2_contract_inputs(doc)[4][req] != oracles[req]
    doc["deltas"]["batch"]["write_set"].append("tests/unauthorized.py")
    invalid = "## SDD executable contract\n```json\n" + json.dumps(doc) + "\n```\n"
    with pytest.raises(ValueError, match="invalid scoped write set"):
        mod._machine_contract(invalid, reqs, "batch", commands)


def test_named_contract_rejects_duplicate_and_unbound_population() -> None:
    doc = {
        "schema": "igx.sdd.executable.v2",
        "requirements": {"R-A": {"source": "plan#scope", "oracle": "o"}},
        "tasks": [{"id": "A", "requires": ["R-A"]}, {"id": "B", "requires": ["R-A"]}],
        "write_set": ["tests/test_a.py"],
        "test_commands": ["uv run pytest tests/test_a.py"],
        "baseline_sha": "a" * 40,
        "publication_mode": "DIRECT_DEVELOPMENT",
        "authority": "fixture",
    }
    with pytest.raises(ValueError, match="duplicate requirement"):
        mod._v2_contract_inputs(doc)
    doc["tasks"] = [{"id": "A", "requires": ["R-B"]}]
    with pytest.raises(ValueError, match="unbound task"):
        mod._v2_contract_inputs(doc)
    doc["tasks"] = [{"id": "A", "requires": ["R-A"]}]
    doc["write_set"] = ["tests/../outside.py"]
    with pytest.raises(ValueError, match="invalid exact write set"):
        mod._v2_contract_inputs(doc)


def test_publication_ref_inspection_failure_is_not_non_sdd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "_git", lambda *args: subprocess.CompletedProcess(args, 128, "", "bad revision"))
    ok, detail = mod.verify_publication_alignment(tmp_path, read_remote=False)
    assert not ok and detail["enrolled"]
    assert "cannot inspect publication Ref history" in detail["error"]


def test_advance_drives_existing_scheduler_without_manual_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@" + "f" * 40 + "#batch")
    contract = SimpleNamespace(
        plan_digest="digest",
        task_requirements={"A": ("R01",), "B": ("R02",)},
        task_dependencies={"A": (), "B": ()},
        external_dependencies={},
    )
    state = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        client_id="client",
        generation_id="gen",
        contract_digest="digest",
        tasks={
            tid: {"status": "NOT_STARTED", "deps": [], "requirements": list(reqs)}
            for tid, reqs in contract.task_requirements.items()
        },
        task_order=["A", "B"],
    )
    monkeypatch.setattr(mod, "resolve_contract", lambda *args: contract)
    monkeypatch.setattr(mod, "read_cursor_binding", lambda *args: {"client_id": "client", "generation_id": "gen"})
    path = mod.ledger_path(tmp_path, handoff)
    mod._atomic_write(path, state.to_json())
    code, out = mod.cmd_advance(tmp_path, handoff)
    assert code == mod.EXIT_OK and out["task"] == "A"
    code, out = mod.cmd_advance(
        tmp_path, handoff, blocked_task="A", blocker={"owner": "fixture", "reason": "blocked", "resume": "owner proof"}
    )
    assert code == mod.EXIT_OK and out["task"] == "B"
    assert mod._load_ledger(path).tasks["A"]["status"] == "BLOCKED"
    monkeypatch.setattr(mod, "read_cursor_binding", lambda *args: None)
    assert mod.cmd_advance(tmp_path, handoff)[0] == mod.EXIT_PREFLIGHT


def _hold_ledger_until_terminated(path: str, ready) -> None:
    import time

    from scripts.governance.igx_gov import sdd as worker_mod

    assert worker_mod._acquire_ledger_lock(Path(path))
    ready.set()
    while True:
        time.sleep(0.1)


def test_os_ledger_lock_released_after_writer_termination(tmp_path: Path) -> None:
    import multiprocessing as mp

    ledger = tmp_path / "ledger.json"
    mod._atomic_write(ledger, {"revision": 7})
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    proc = ctx.Process(target=_hold_ledger_until_terminated, args=(str(ledger), ready))
    proc.start()
    try:
        assert ready.wait(15)
        assert not mod._acquire_ledger_lock(ledger, timeout_s=0.15)
    finally:
        if proc.is_alive():
            proc.terminate()
        proc.join(10)
    assert not proc.is_alive()
    assert mod._acquire_ledger_lock(ledger, timeout_s=2.0)
    try:
        import json

        assert json.loads(ledger.read_text(encoding="utf-8"))["revision"] == 7
    finally:
        mod._release_ledger_lock(ledger)
    assert mod._lock_path(ledger).read_bytes() == mod._LOCK_PROTOCOL


def test_unknown_legacy_lock_is_not_removed(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    lock = mod._lock_path(ledger)
    lock.write_bytes(b"")
    assert not mod._acquire_ledger_lock(ledger, timeout_s=0.1)
    assert lock.is_file() and lock.read_bytes() == b""


def test_exact_write_set_accepts_root_file() -> None:
    assert mod._read_plan_section_write_set("## Exact write set\n\nfoo.txt\n\n## Test contract\n") == ["foo.txt"]


@pytest.mark.parametrize(
    "stale,external,force,expected",
    [
        (False, False, False, "REUSED"),
        (True, False, False, "REEXECUTED"),
        (False, True, False, "REEXECUTED"),
        (False, False, True, "REEXECUTED"),
    ],
)
def test_final_qualification_reuses_only_verified_local_witnesses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stale: bool,
    external: bool,
    force: bool,
    expected: str,
) -> None:
    from types import SimpleNamespace

    from scripts.governance.igx_gov import sdd_evidence as ev

    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@" + "f" * 40 + "#batch")
    contract = SimpleNamespace(
        plan_digest="digest",
        task_requirements={"A": ("R01",)},
        task_dependencies={"A": ()},
        external_dependencies={"A": [{}]} if external else {},
    )
    state = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        contract_digest="digest",
        revision=1,
        tasks={"A": {"status": "DONE", "deps": [], "requirements": ["R01"], "witnesses": [{"fixture": "old"}]}},
        task_order=["A"],
    )
    path = mod.ledger_path(tmp_path, handoff)
    mod._atomic_write(path, state.to_json())
    monkeypatch.setattr(mod, "resolve_contract", lambda *args: contract)
    monkeypatch.setattr(mod, "refresh_external_dependencies", lambda *args: False)
    calls = []

    def validate(repo, contract, task, witnesses, root):
        if stale and witnesses == [{"fixture": "old"}]:
            raise ValueError("candidate tree mismatch")

    def execute(repo, contract, task, root, *, force_rerun):
        assert force_rerun
        calls.append(task)
        return [{"fixture": "fresh"}], [{"kind": "validation", "op": "command"}]

    monkeypatch.setattr(ev, "validate_stored_task_witnesses", validate)
    monkeypatch.setattr(ev, "execute_task_witnesses", execute)
    code, out = mod.cmd_qualify(tmp_path, handoff, expected_revision=1, event_key="q", force_rerun=force)
    assert code == mod.EXIT_OK
    assert out["witness_dispositions"] == {"A": expected}
    assert calls == ([] if expected == "REUSED" else ["A"])
    assert mod._load_ledger(path).events["q"]["witness_dispositions"] == {"A": expected}


@pytest.mark.parametrize("mode,fail", [("poll", False), ("explicit", False), ("explicit", True), ("completed", False)])
def test_advance_final_qualification_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, fail: bool
) -> None:
    from types import SimpleNamespace

    handoff = mod.HandoffFields("IGX-SDD v0.2", "S", "t", "p@" + "f" * 40 + "#batch")
    contract = SimpleNamespace(
        plan_digest="digest",
        task_requirements={"A": ("R01",)},
        task_dependencies={"A": ()},
        external_dependencies={},
        publication_mode="DIRECT_DEVELOPMENT",
        test_commands=["mandatory"],
    )
    state = mod.LedgerState(
        repo_key=str(tmp_path),
        session_name="S",
        ticket="t",
        delta_ref=handoff.delta_ref,
        client_id="client",
        generation_id="gen",
        contract_digest="digest",
        tasks={"A": {"status": "IN_PROGRESS" if mode == "completed" else "DONE", "deps": [], "requirements": ["R01"]}},
        task_order=["A"],
        revision=3,
    )
    path = mod.ledger_path(tmp_path, handoff)
    mod._atomic_write(path, state.to_json())
    monkeypatch.setattr(mod, "resolve_contract", lambda *args: contract)
    monkeypatch.setattr(mod, "read_cursor_binding", lambda *args: {"client_id": "client", "generation_id": "gen"})
    monkeypatch.setattr(mod, "refresh_external_dependencies", lambda *args: False)
    calls = []

    def record(*args, **kwargs):
        state.tasks["A"]["status"] = "DONE"
        state.revision += 1
        mod._atomic_write(path, state.to_json())
        return mod.EXIT_OK, {"status": "DONE"}

    def finish(*args):
        return (
            (mod.EXIT_OK, {"action": "COMPLETE"})
            if calls and not fail
            else (mod.EXIT_EVIDENCE, {"action": "VALIDATION_REQUIRED", "error": "stale tree"})
        )

    def qualify(*args, **kwargs):
        calls.append(kwargs)
        return (
            (mod.EXIT_EVIDENCE, {"error": "witness failed"})
            if fail
            else (mod.EXIT_OK, {"status": "FINAL_TREE_WITNESSES_VERIFIED"})
        )

    monkeypatch.setattr(mod, "cmd_record", record)
    monkeypatch.setattr(mod, "cmd_finish", finish)
    monkeypatch.setattr(mod, "cmd_qualify", qualify)
    code, out = mod.cmd_advance(
        tmp_path, handoff, qualify=mode == "explicit", completed_task="A" if mode == "completed" else None
    )
    if mode == "poll":
        assert code == mod.EXIT_EVIDENCE and out["resume"] == "advance --qualify" and not calls
    elif fail:
        assert code == mod.EXIT_EVIDENCE and out["action"] == "VALIDATION_FAILED" and len(calls) == 1
    else:
        assert code == mod.EXIT_OK and out["action"] == "MANDATORY_GATES_REQUIRED"
        assert out["test_commands"] == ["mandatory"] and out["independent_acceptance"] == "PENDING"
        assert len(calls) == 1 and calls[0]["expected_revision"] == state.revision


def test_parse_execution_repository_field() -> None:
    text = (
        "DELIVERY_METHOD: IGX-SDD v0.2\n"
        "SESSION_NAME: HOST-SPLIT\n"
        "TICKET: governance/tickets/T-IGX-099-A.md\n"
        "DELTA_REF: governance/tickets/plans/PLAN_T-IGX-099-A.md@"
        "fb83f0d84fc9c446e3a8686f86f1ed5382ed1af0#K1-K5\n"
        "EXECUTION_REPOSITORY: .tmp/session/canary/trials/iso\n"
    )
    parsed = mod.parse_field_block(text)
    assert parsed.execution_repository == ".tmp/session/canary/trials/iso"


def test_resolve_execution_repository_defaults_to_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".git").mkdir()
    handoff = _handoff_block()
    parsed = mod.parse_field_block(handoff)
    monkeypatch.setattr(mod, "_execution_repository_authorized", lambda *_a, **_k: True)
    resolved = mod.resolve_execution_repository(tmp_path, parsed)
    assert resolved == tmp_path.resolve()


def test_resolve_execution_repository_rejects_outside_host_tree(tmp_path: Path) -> None:
    host = tmp_path / "host"
    outsider = tmp_path / "outsider"
    host.mkdir()
    outsider.mkdir()
    (host / ".git").mkdir()
    (outsider / ".git").mkdir()
    handoff = mod.HandoffFields(
        "IGX-SDD v0.2",
        "S",
        "governance/tickets/T-IGX-099-A.md",
        "governance/tickets/plans/PLAN_T-IGX-099-A.md@ffffffffffffffffffffffffffffffffffffffff#K1",
        execution_repository=str(outsider),
    )
    assert mod.resolve_execution_repository(host, handoff) is None


def test_handoff_requests_enrollment_recovery_flag() -> None:
    assert mod.handoff_requests_enrollment_recovery(_handoff_block() + "\nENROLLMENT_RECOVERY: confirm\n")
    assert not mod.handoff_requests_enrollment_recovery(_handoff_block())


def test_handoff_requests_ownership_transfer_flag() -> None:
    assert mod.handoff_requests_ownership_transfer(_handoff_block() + "\nOWNERSHIP_TRANSFER: authorized\n")
    assert not mod.handoff_requests_ownership_transfer(_handoff_block())
