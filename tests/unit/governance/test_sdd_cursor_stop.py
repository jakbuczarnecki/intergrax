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


def _enroll_fixture(repo, handoff, client, generation, *, simulated=False, host_workspace_root=None):
    """Synthetic host payload and ledger; not a real-client qualification."""
    assert sdd_mod.observe_cursor_handoff(
        repo,
        handoff,
        client_id=client,
        generation_id=generation,
        host_workspace_root=host_workspace_root,
    )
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


def _host_workspace_layout(tmp_path: Path) -> tuple[Path, Path]:
    host = tmp_path / "host"
    execution = host / ".tmp" / "session" / "canary" / "trials" / "iso"
    host.mkdir(parents=True)
    execution.mkdir(parents=True)
    (host / ".git").mkdir()
    (execution / ".git").mkdir()
    return host, execution


def _prompt_payload(host: Path, text: str, client="client-a", generation="gen-a"):
    return {
        "hook_event_name": "beforeSubmitPrompt",
        "workspace_roots": [str(host)],
        "conversation_id": client,
        "generation_id": generation,
        "prompt": text,
    }


def test_main_workspace_equals_execution_repository_unchanged(tmp_path):
    (tmp_path / ".git").mkdir()
    _enroll_fixture(tmp_path, _handoff(), "client-a", "gen-a")
    assert "K2" in _stop(tmp_path)["followup_message"]


def test_split_host_binds_ledger_to_execution_repository(tmp_path, monkeypatch):
    host, execution = _host_workspace_layout(tmp_path)
    handoff = sdd_mod.HandoffFields(
        "IGX-SDD v0.2",
        "ISO",
        "governance/tickets/t.md",
        "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5",
        execution_repository=str(execution),
    )
    monkeypatch.setattr(sdd_mod, "_execution_repository_authorized", lambda *_a, **_k: True)
    text = "\n".join(
        [
            "DELIVERY_METHOD: IGX-SDD v0.2",
            f"SESSION_NAME: {handoff.session_name}",
            f"TICKET: {handoff.ticket}",
            f"DELTA_REF: {handoff.delta_ref}",
            f"EXECUTION_REPOSITORY: {execution}",
        ]
    )
    assert hook_mod.handle_prompt(_prompt_payload(host, text)) == {"continue": True}
    binding = sdd_mod.read_cursor_binding(execution, handoff)
    assert binding is not None
    assert binding["host_workspace_root"] == str(host.resolve())
    assert not sdd_mod.ledger_path(host, handoff).parent.joinpath("cursor-binding.json").exists()


def test_split_host_stop_routes_continuation(tmp_path, monkeypatch):
    host, execution = _host_workspace_layout(tmp_path)
    handoff = sdd_mod.HandoffFields(
        "IGX-SDD v0.2",
        "ISO",
        "governance/tickets/t.md",
        "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5",
        execution_repository=str(execution),
    )
    monkeypatch.setattr(sdd_mod, "_execution_repository_authorized", lambda *_a, **_k: True)
    _enroll_fixture(execution, handoff, "client-a", "gen-a", host_workspace_root=host)
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(_payload(host, status="completed")),
        capture_output=True,
        text=True,
        cwd=host,
        check=False,
    )
    assert proc.returncode == 0
    assert "K2" in json.loads(proc.stdout).get("followup_message", "")


def test_unauthorized_execution_repository_rejected(tmp_path, monkeypatch):
    host = tmp_path / "host"
    outsider = tmp_path / "outsider"
    host.mkdir()
    outsider.mkdir()
    (host / ".git").mkdir()
    (outsider / ".git").mkdir()
    monkeypatch.setattr(
        sdd_mod,
        "resolve_execution_repository",
        lambda _host, _handoff: None,
    )
    handoff = _handoff()
    text = "\n".join(
        [
            "DELIVERY_METHOD: IGX-SDD v0.2",
            f"SESSION_NAME: {handoff.session_name}",
            f"TICKET: {handoff.ticket}",
            f"DELTA_REF: {handoff.delta_ref}",
            f"EXECUTION_REPOSITORY: {outsider}",
        ]
    )
    hook_mod.handle_prompt(_prompt_payload(host, text))
    assert sdd_mod.read_cursor_binding(outsider, handoff) is None


def test_ambiguous_nested_execution_repository_rejected(tmp_path, monkeypatch):
    host = tmp_path / "host"
    host.mkdir()
    (host / ".git").mkdir()
    for slug in ("a", "b"):
        repo = host / ".tmp" / "session" / "canary" / "trials" / slug
        repo.mkdir(parents=True)
        (repo / ".git").mkdir()
    monkeypatch.setattr(sdd_mod, "_execution_repository_authorized", lambda *_a, **_k: True)
    handoff = _handoff("ISO", "governance/tickets/t.md")
    assert sdd_mod.resolve_execution_repository(host, handoff) is None


def test_split_host_cancellation_invalidates_execution_binding(tmp_path, monkeypatch):
    host, execution = _host_workspace_layout(tmp_path)
    handoff = sdd_mod.HandoffFields(
        "IGX-SDD v0.2",
        "ISO",
        "governance/tickets/t.md",
        "p@ffffffffffffffffffffffffffffffffffffffff#K1-K5",
        execution_repository=str(execution),
    )
    monkeypatch.setattr(sdd_mod, "_execution_repository_authorized", lambda *_a, **_k: True)
    assert sdd_mod.observe_cursor_handoff(
        execution,
        handoff,
        client_id="client-a",
        generation_id="gen-a",
        host_workspace_root=host,
    )
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(_payload(host, status="cancelled")),
        capture_output=True,
        text=True,
        cwd=host,
        check=False,
    )
    assert proc.returncode == 0
    assert sdd_mod.read_cursor_binding(execution, handoff) is None


@pytest.mark.parametrize(
    "style",
    ("native", "posix", "leading_slash_posix", "file_uri"),
)
def test_host_workspace_root_discovery(tmp_path, style):
    (tmp_path / ".git").mkdir()
    resolved = tmp_path.resolve()
    if style == "native":
        root = str(resolved)
    elif style == "posix":
        root = resolved.as_posix()
    elif style == "leading_slash_posix":
        if sys.platform != "win32":
            pytest.skip("Cursor /d:/ workspace roots are Windows-specific")
        root = f"/{resolved.drive[0].lower()}:{resolved.as_posix()[2:]}"
    else:
        root = resolved.as_uri()
    assert hook_mod._find_host_workspace({"workspace_roots": [root]}) == resolved


def test_main_accepts_utf8_bom_stdin(tmp_path):
    (tmp_path / ".git").mkdir()
    payload = _payload(tmp_path)
    body = bytes((0xEF, 0xBB, 0xBF)) + json.dumps(payload).encode("utf-8")
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=body,
        capture_output=True,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert json.loads(proc.stdout) == {}


def test_windows_cmd_launcher_invokes_hook(tmp_path):
    if sys.platform != "win32":
        pytest.skip("Windows launcher qualification")
    cmd = ROOT / "scripts" / "hooks" / "igx_sdd_cursor_stop.cmd"
    assert cmd.is_file()
    (tmp_path / ".git").mkdir()
    proc = subprocess.run(
        ["cmd.exe", "/c", str(cmd)],
        input=json.dumps(_payload(tmp_path)).encode("utf-8"),
        capture_output=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert json.loads(proc.stdout.decode("utf-8")) == {}


def test_ambiguous_conflict_preserves_historical_evidence(tmp_path):
    from dataclasses import asdict

    (tmp_path / ".git").mkdir()
    h = _handoff()
    _enroll_fixture(tmp_path, h, "client-a", "gen-a")
    sdd_mod._atomic_write(
        sdd_mod.cursor_binding_path(tmp_path, h),
        {"handoff": asdict(h), "client_id": "client-a", "generation_id": "gen-a", "cancelled": False},
    )
    assert not sdd_mod.observe_cursor_handoff(tmp_path, h, client_id="foreign", generation_id="other")
    raw = sdd_mod.read_raw_cursor_binding(tmp_path, h)
    assert raw is not None and raw.get("ambiguous") is True
    assert raw.get("conflict_client_id") == "foreign"


def test_enrollment_binding_recovery_restores_original_client(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    h = _handoff()
    path = _enroll_fixture(tmp_path, h, "client-a", "gen-a")
    binding_path = sdd_mod.cursor_binding_path(tmp_path, h)
    sdd_mod._atomic_write(binding_path, {"ambiguous": True, "client_id": "client-a", "generation_id": "gen-a"})
    state = sdd_mod._load_ledger(path)
    assert state is not None
    state.tasks = {k: {**v, "status": "DONE"} for k, v in state.tasks.items()}
    sdd_mod._atomic_write(path, state.to_json())
    monkeypatch.setattr(
        sdd_mod,
        "resolve_contract",
        lambda *a, **k: type("C", (), {"authority": "operator-delegate", "plan_digest": "d" * 64})(),
    )
    monkeypatch.setattr(sdd_mod, "_assert_ledger_contract", lambda *a, **k: None)
    ok, detail = sdd_mod.recover_enrollment_binding(tmp_path, h, client_id="client-a", generation_id="gen-fresh")
    assert ok and detail.get("status") == "recovered"
    assert detail.get("publication_only") is True
    binding = sdd_mod.read_cursor_binding(tmp_path, h)
    assert binding is not None and binding["generation_id"] == "gen-fresh"
    assert binding.get("ambiguous_evidence", {}).get("ambiguous") is True
    reloaded = sdd_mod._load_ledger(path)
    assert reloaded is not None and reloaded.generation_id == "gen-fresh"
    assert any(k.startswith("enrollment_binding_recovery:") for k in reloaded.events)


def test_enrollment_binding_recovery_rejects_foreign_conversation(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    h = _handoff()
    _enroll_fixture(tmp_path, h, "client-a", "gen-a")
    sdd_mod._atomic_write(sdd_mod.cursor_binding_path(tmp_path, h), {"ambiguous": True})
    monkeypatch.setattr(
        sdd_mod,
        "resolve_contract",
        lambda *a, **k: type("C", (), {"authority": "operator-delegate"})(),
    )
    monkeypatch.setattr(sdd_mod, "_assert_ledger_contract", lambda *a, **k: None)
    ok, detail = sdd_mod.recover_enrollment_binding(tmp_path, h, client_id="foreign", generation_id="gen-fresh")
    assert not ok and detail.get("error") == "foreign conversation"
    assert detail.get("ownership_transfer") == "explicit operator ownership transfer required"


def test_enrollment_recovery_requires_explicit_marker(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    h = _handoff()
    _enroll_fixture(tmp_path, h, "client-a", "gen-a")
    sdd_mod._atomic_write(sdd_mod.cursor_binding_path(tmp_path, h), {"ambiguous": True})
    monkeypatch.setattr(
        sdd_mod,
        "resolve_contract",
        lambda *a, **k: type("C", (), {"authority": "operator-delegate", "plan_digest": "d" * 64})(),
    )
    monkeypatch.setattr(sdd_mod, "_assert_ledger_contract", lambda *a, **k: None)
    assert not sdd_mod.observe_cursor_handoff(
        tmp_path, h, client_id="client-a", generation_id="gen-fresh", enrollment_recovery=False
    )
    assert sdd_mod.observe_cursor_handoff(
        tmp_path,
        h,
        client_id="client-a",
        generation_id="gen-fresh",
        enrollment_recovery=True,
    )


def test_enrollment_ownership_transfer_binds_foreign_conversation(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    h = _handoff()
    path = _enroll_fixture(tmp_path, h, "client-a", "gen-a")
    state = sdd_mod._load_ledger(path)
    assert state is not None
    state.tasks = {k: {**v, "status": "DONE"} for k, v in state.tasks.items()}
    sdd_mod._atomic_write(path, state.to_json())
    sdd_mod._atomic_write(sdd_mod.cursor_binding_path(tmp_path, h), {"ambiguous": True, "client_id": "client-a"})
    monkeypatch.setattr(
        sdd_mod,
        "resolve_contract",
        lambda *a, **k: type("C", (), {"authority": "operator-delegate", "plan_digest": "d" * 64})(),
    )
    monkeypatch.setattr(sdd_mod, "_assert_ledger_contract", lambda *a, **k: None)
    ok, detail = sdd_mod.transfer_enrollment_ownership(
        tmp_path,
        h,
        client_id="client-b",
        generation_id="gen-b",
        authorized=True,
    )
    assert ok and detail.get("status") == "transferred"
    assert detail.get("prior_client_id") == "client-a"
    binding = sdd_mod.read_cursor_binding(tmp_path, h)
    assert binding is not None and binding["client_id"] == "client-b"
    reloaded = sdd_mod._load_ledger(path)
    assert reloaded is not None and reloaded.client_id == "client-b"
    assert any(k.startswith("enrollment_ownership_transfer:") for k in reloaded.events)


def test_enrollment_ownership_transfer_rejects_unauthorized(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    h = _handoff()
    path = _enroll_fixture(tmp_path, h, "client-a", "gen-a")
    state = sdd_mod._load_ledger(path)
    assert state is not None
    state.tasks = {k: {**v, "status": "DONE"} for k, v in state.tasks.items()}
    sdd_mod._atomic_write(path, state.to_json())
    monkeypatch.setattr(
        sdd_mod,
        "resolve_contract",
        lambda *a, **k: type("C", (), {"authority": "operator-delegate", "plan_digest": "d" * 64})(),
    )
    monkeypatch.setattr(sdd_mod, "_assert_ledger_contract", lambda *a, **k: None)
    ok, detail = sdd_mod.transfer_enrollment_ownership(
        tmp_path,
        h,
        client_id="client-b",
        generation_id="gen-b",
        authorized=False,
    )
    assert not ok and detail.get("error") == "ownership transfer not authorized in handoff"


def test_enrollment_ownership_transfer_rejects_additional_implementation(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    h = _handoff()
    path = _enroll_fixture(tmp_path, h, "client-b", "gen-b")
    state = sdd_mod._load_ledger(path)
    assert state is not None
    state.tasks = {k: {**v, "status": "DONE"} for k, v in state.tasks.items()}
    state.events["enrollment_ownership_transfer:gen-b"] = {
        "op": "enrollment_ownership_transfer",
        "publication_only": True,
    }
    sdd_mod._atomic_write(path, state.to_json())
    sdd_mod._atomic_write(
        sdd_mod.cursor_binding_path(tmp_path, h),
        {
            "handoff": {
                "delivery_method": h.delivery_method,
                "session_name": h.session_name,
                "ticket": h.ticket,
                "delta_ref": h.delta_ref,
            },
            "client_id": "client-b",
            "generation_id": "gen-b",
            "cancelled": False,
        },
    )
    monkeypatch.setattr(
        sdd_mod,
        "resolve_contract",
        lambda *a, **k: type(
            "C",
            (),
            {
                "authority": "operator-delegate",
                "plan_digest": state.contract_digest or ("d" * 64),
                "task_requirements": state.tasks,
                "task_dependencies": state.tasks,
                "task_owners": state.tasks,
                "recovery_budget": 2,
                "write_set": [],
                "publication_mode": "DIRECT_DEVELOPMENT",
            },
        )(),
    )
    monkeypatch.setattr(sdd_mod, "_assert_ledger_contract", lambda *a, **k: None)
    task_id = next(iter(state.tasks))
    state.tasks[task_id]["status"] = "IN_PROGRESS"
    sdd_mod._atomic_write(path, state.to_json())
    code, out = sdd_mod.cmd_advance(tmp_path, h, completed_task=task_id)
    assert code == sdd_mod.EXIT_SCOPE
    assert "publication-only" in out.get("error", "")
