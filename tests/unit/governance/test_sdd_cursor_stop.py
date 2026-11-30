# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.governance.igx_gov import sdd as sdd_mod
from scripts.hooks import igx_sdd_cursor_stop as hook_mod

ROOT = Path(__file__).resolve().parents[3]
HOOK = ROOT / "scripts" / "hooks" / "igx_sdd_cursor_stop.py"


def _handoff(session="S", ticket="t.md"):
    return sdd_mod.HandoffFields("IGX-SDD v0.2", session, ticket, "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5")


def _enroll_fixture(repo, handoff, client, generation, *, simulated=False):
    """Synthetic host payload and ledger; not a real-client qualification."""
    assert sdd_mod.observe_cursor_handoff(repo, handoff, client_id=client, generation_id=generation)
    path = sdd_mod.ledger_path(repo, handoff)
    state = sdd_mod.LedgerState(
        repo_key=str(repo.resolve()),
        session_name=handoff.session_name,
        ticket=handoff.ticket,
        delta_ref=handoff.delta_ref,
        client_id=client,
        generation_id=generation,
        simulated=simulated,
        contract_digest="d" * 64,
        continuation_budget=5,
        tasks={
            "K1": {"status": "DONE", "deps": [], "requirements": ["R01"]},
            "K2": {"status": "NOT_STARTED", "deps": ["K1"], "requirements": ["R02"]},
        },
    )
    sdd_mod._atomic_write(path, state.to_json())
    sdd_mod._atomic_write(
        sdd_mod.enrollment_path(repo, handoff),
        {
            "client_id": client,
            "session_name": handoff.session_name,
            "ledger": path.relative_to(repo).as_posix(),
        },
    )
    return path


def _payload(repo, client="client-a", generation="gen-a", status="completed", loop=0):
    return {
        "hook_event_name": "stop",
        "workspace_roots": [str(repo)],
        "conversation_id": client,
        "generation_id": generation,
        "status": status,
        "loop_count": loop,
    }


def _stop(repo, **kw):
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(_payload(repo, **kw)),
        capture_output=True,
        text=True,
        cwd=repo,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_non_enrolled_stop_allows(tmp_path):
    (tmp_path / ".git").mkdir()
    assert _stop(tmp_path) == {}


def test_enrolled_stop_emits_continue(tmp_path):
    (tmp_path / ".git").mkdir()
    _enroll_fixture(tmp_path, _handoff(), "client-a", "gen-a")
    assert "K2" in _stop(tmp_path)["followup_message"]
    assert _stop(tmp_path) == {}


@pytest.mark.parametrize("status", ["error", "aborted", "cancelled", "interrupted", "unknown"])
def test_enrolled_stop_ignores_error_status(tmp_path, status):
    (tmp_path / ".git").mkdir()
    _enroll_fixture(tmp_path, _handoff(), "client-a", "gen-a")
    assert _stop(tmp_path, status=status) == {}
    assert _stop(tmp_path) == {}


def test_enrolled_stop_ignores_session_mismatch(tmp_path):
    (tmp_path / ".git").mkdir()
    _enroll_fixture(tmp_path, _handoff(), "client-a", "gen-a")
    assert _stop(tmp_path, client="foreign") == {}
    assert _stop(tmp_path, generation="other") == {}
    assert _stop(tmp_path, client="") == {}


def test_cp05_dual_client_isolation(tmp_path):
    (tmp_path / ".git").mkdir()
    _enroll_fixture(tmp_path, _handoff("A", "a.md"), "client-a", "gen-a")
    _enroll_fixture(tmp_path, _handoff("B", "b.md"), "client-b", "gen-b")
    assert "K2" in _stop(tmp_path)["followup_message"]
    assert "K2" in _stop(tmp_path, client="client-b", generation="gen-b")["followup_message"]
    assert _stop(tmp_path, client="foreign") == {}


def test_cp05_repeat_stop_without_progress_empty(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    (tmp_path / ".git").mkdir()
    path = _enroll_fixture(tmp_path, _handoff(), "client-a", "gen-a")
    with ThreadPoolExecutor(max_workers=2) as pool:
        out = list(pool.map(lambda _: _stop(tmp_path), range(2)))
    assert sum("followup_message" in result for result in out) == 1
    state = sdd_mod._load_ledger(path)
    assert state.continuation_budget == 4


def test_prompt_capture_never_enrolls_and_non_sdd_prompt_invalidates(tmp_path):
    (tmp_path / ".git").mkdir()
    h = _handoff()
    prompt = "\n".join(
        f"{key.upper()}: {val}"
        for key, val in {
            "delivery_method": h.delivery_method,
            "session_name": h.session_name,
            "ticket": h.ticket,
            "delta_ref": h.delta_ref,
        }.items()
    )
    payload = {**_payload(tmp_path), "hook_event_name": "beforeSubmitPrompt", "prompt": prompt}
    assert hook_mod.handle_prompt(payload) == {"continue": True}
    assert sdd_mod.read_cursor_binding(tmp_path, h)
    assert not sdd_mod.ledger_path(tmp_path, h).exists()
    _enroll_fixture(tmp_path, h, "client-a", "gen-a")
    hook_mod.handle_prompt({**payload, "prompt": "Stop this work.", "generation_id": "new"})
    assert _stop(tmp_path) == {}


def test_simulated_enrollment_does_not_continue(tmp_path):
    (tmp_path / ".git").mkdir()
    _enroll_fixture(tmp_path, _handoff(), "client-a", "gen-a", simulated=True)
    assert _stop(tmp_path) == {}


def test_ambiguous_prompt_binding_and_loop_limit(tmp_path):
    (tmp_path / ".git").mkdir()
    h = _handoff()
    _enroll_fixture(tmp_path, h, "client-a", "gen-a")
    assert _stop(tmp_path, loop=5) == {}
    assert not sdd_mod.observe_cursor_handoff(tmp_path, h, client_id="foreign", generation_id="other")
    assert _stop(tmp_path) == {}
