# © Artur Czarnecki. All rights reserved.
"""T-IGX-012-A task-bounded autonomy: writing never starts a plan, no stop-event owner binding, escalation lifecycle,
Operator stop, delegation scope. Synthetic temp checkouts; hooks run as subprocesses like Claude Code does."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[3] / "scripts" / "hooks"
GUARD = HOOKS / "igx_stop_guard.py"
HANDOFF = HOOKS / "igx_orch_handoff_guard.py"
AUTONOMY = Path(".tmp/session/autonomy")
ACTIVE = AUTONOMY / "active-plan"
STATE = AUTONOMY / "stop-state.json"
PENDING = AUTONOMY / "pending-plan.json"
STOPPED = AUTONOMY / "stopped-plans.json"
_REQ = "docs/req.md"
_BUDGET = "docs/budget.md"
PLAN = "# Plan\n- [ ] first\n- [ ] second\n- [ ] third\n"
MANDATE_PLAN = "# Plan\n\nMandate: governance/mandates/M-001.yaml\n\n- [ ] first\n- [ ] second\n- [ ] third\n"


def _env(**extra: str) -> dict[str, str]:
    drop = ("IGX_HOOKS", "CLAUDE_PROJECT_DIR", "CLAUDE_CODE_SESSION_ID")
    return {**{k: v for k, v in os.environ.items() if k not in drop}, **extra}


def _run(script: Path, root: Path, *args: str, payload: dict | None = None, **env: str):
    return subprocess.run(
        [sys.executable, str(script), *args],
        input=json.dumps(payload) if payload is not None else "",
        capture_output=True,
        text=True,
        cwd=root,
        env=_env(**env),
        check=False,
    )


def _cli(root: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return _run(GUARD, root, *args, payload=None, **env)


def _out(done: subprocess.CompletedProcess[str]) -> dict:
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout.strip() else {}


def _stop(root: Path, message: str, session: str = "owner-1") -> dict:
    payload = {"hook_event_name": "Stop", "cwd": str(root), "session_id": session, "last_assistant_message": message}
    return _out(_run(GUARD, root, payload=payload))


def _autostart(root: Path, tool: str, session: str = "s-1", **tool_input: str) -> dict:
    payload = {"cwd": str(root), "session_id": session, "tool_name": tool, "tool_input": tool_input}
    return _out(_run(GUARD, root, "autostart", payload=payload))


def _blocked(out: dict) -> bool:
    return out.get("decision") == "block"


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
         "-c", "core.hooksPath=.no-hooks", "-C", str(root), *args],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


def _mandate_yaml(mid: str, req_sha: str) -> str:
    return (
        f'schema: intergrax.mandate.v1\nid: {mid}\nrequirements:\n  - path: {_REQ}\n    version: "{req_sha}"\n'
        "product_scope: test scope\nallowed_paths:\n  - tests/\nexcluded_paths: []\n"
        f"operations: [implement, test]\nbudget:\n  policy: {_BUDGET}\n  limits: null\n"
        'valid_from: "2020-01-01"\nvalid_until: "2099-12-31"\nauthorization:\n  by: Operator\n'
        '  decided_at: "2026-01-01T10:00:00+01:00"\n  statement: test authorization\n'
    )


def _mandate_repo(root: Path) -> Path:
    """Git checkout whose ``origin/development`` holds the valid mandate M-001."""
    _git(root, "init", "-q")
    (root / "docs").mkdir()
    (root / _REQ).write_text("# Requirement\n", encoding="utf-8")
    (root / _BUDGET).write_text("# Budget\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "sources")
    sha = _git(root, "rev-parse", "HEAD")
    (root / "governance" / "mandates").mkdir(parents=True)
    (root / "governance" / "mandates" / "M-001.yaml").write_text(_mandate_yaml("M-001", sha), encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "mandates")
    _git(root, "update-ref", "refs/remotes/origin/development", "HEAD")
    (root / "agent-env" / "plans").mkdir(parents=True)
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / ".git").mkdir()
    (tmp_path / "agent-env" / "plans").mkdir(parents=True)
    return tmp_path


def _plan(root: Path, body: str = PLAN, name: str = "plan.md") -> Path:
    path = root / name
    path.write_text(body, encoding="utf-8")
    return path


def test_1_writing_a_valid_mandate_plan_does_not_activate_it(tmp_path: Path) -> None:
    root = _mandate_repo(tmp_path)
    plan = _plan(root, MANDATE_PLAN, "agent-env/plans/work.md")
    out = _autostart(root, "Write", "w-1", file_path=str(plan))
    context = out["hookSpecificOutput"]["additionalContext"]
    assert "prepared, NOT started" in context and "Mandate: M-001" in context and "decision" not in out
    assert not (root / ACTIVE).exists() and not (root / PENDING).exists()
    assert _stop(root, "Shall I start?", "w-1") == {}


def test_2_writing_a_plan_without_a_mandate_line_blocks_nothing(repo: Path) -> None:
    plan = _plan(repo, PLAN, "agent-env/plans/nomandate.md")
    out = _autostart(repo, "Write", "w-1", file_path=str(plan))
    assert "prepared, NOT started" in out["hookSpecificOutput"]["additionalContext"] and "decision" not in out
    assert not (repo / ACTIVE).exists() and not (repo / PENDING).exists()
    assert _stop(repo, "Continue?", "w-1") == {}


def test_3_editing_an_existing_plan_does_not_start_it(repo: Path) -> None:
    plan = _plan(repo, PLAN, "agent-env/plans/audit.md")
    for tool in ("Edit", "MultiEdit"):
        out = _autostart(repo, tool, "a-1", file_path=str(plan))
        assert "NOT started" in out["hookSpecificOutput"]["additionalContext"]
    assert not (repo / ACTIVE).exists()
    assert _stop(repo, "Done auditing?", "a-1") == {}


def test_4_unbound_plan_blocks_no_session_and_gets_no_owner(repo: Path) -> None:
    start = _cli(repo, "start", str(_plan(repo)), "--unbound")
    assert start.returncode == 0 and "unbound" in start.stdout
    assert _stop(repo, "Continue?", "X") == {}
    state = json.loads((repo / STATE).read_text(encoding="utf-8")) if (repo / STATE).exists() else {}
    assert not state.get("owner")


def test_5_start_binds_the_session_from_the_environment(repo: Path) -> None:
    start = _cli(repo, "start", str(_plan(repo)), CLAUDE_CODE_SESSION_ID="env-1")
    assert start.returncode == 0 and "unbound" not in start.stdout
    assert json.loads((repo / STATE).read_text(encoding="utf-8"))["owner"] == "env-1"
    assert _stop(repo, "Continue?", "foreign-2") == {}
    assert _blocked(_stop(repo, "Continue?", "env-1"))


def test_6_escalation_loop_ends_and_resumes_after_progress(repo: Path) -> None:
    plan = _plan(repo)
    assert _cli(repo, "start", str(plan), "--session", "owner-1").returncode == 0
    assert _blocked(_stop(repo, "May I continue?"))
    first = _stop(repo, "ESCALATION: scope-cost - cannot run X")
    assert _blocked(first) and "- [!]" in first["reason"]
    assert "PLAN STALLED" in _stop(repo, "ESCALATION: scope-cost - cannot run X")["reason"]  # two counted stops
    assert _stop(repo, "ESCALATION: scope-cost - still blocked") == {}  # released after the stall request
    assert _blocked(_stop(repo, "Waiting for the Operator."))  # plain stops are still continued (F08)
    plan.write_text("# Plan\n- [x] first\n- [ ] second\n- [ ] third\n", encoding="utf-8")
    assert _blocked(_stop(repo, "Next?"))


def test_7_operator_stop_is_not_completion(repo: Path) -> None:
    plan = _plan(repo)
    assert _cli(repo, "start", str(plan), "--session", "owner-1").returncode == 0
    assert _blocked(_stop(repo, "q"))
    stopped = _cli(repo, "stop", CLAUDE_CODE_SESSION_ID="owner-1")
    assert stopped.returncode == 0 and "STOPPED, not complete" in stopped.stdout
    assert "PLAN COMPLETE" not in stopped.stdout and (repo / STOPPED).is_file()
    assert _stop(repo, "anything") == {}
    refused = _cli(repo, "start", str(plan))
    assert refused.returncode == 4 and "--resume" in refused.stderr
    out = _autostart(repo, "ExitPlanMode", "owner-1", planFilePath=str(plan))
    assert "STOPPED" in out["hookSpecificOutput"]["additionalContext"] and not (repo / ACTIVE).exists()
    assert _cli(repo, "start", str(plan), "--resume", "--session", "owner-1").returncode == 0
    assert (repo / ACTIVE).is_file() and not json.loads((repo / STOPPED).read_text(encoding="utf-8"))
    assert _blocked(_stop(repo, "q"))


def test_8_a_foreign_session_never_touches_the_live_plan(repo: Path) -> None:
    assert _cli(repo, "start", str(_plan(repo)), "--session", "owner-1").returncode == 0
    before = {rel: (repo / rel).read_text(encoding="utf-8") for rel in (ACTIVE, STATE)}
    assert _stop(repo, "Continue?", "other-2") == {}
    assert _stop(repo, "ESCALATION: scope - x", "other-2") == {}
    assert {rel: (repo / rel).read_text(encoding="utf-8") for rel in (ACTIVE, STATE)} == before


def test_9_roadmap_order_start_keeps_autonomy_until_plan_complete(tmp_path: Path) -> None:
    root = _mandate_repo(tmp_path)
    plan = _plan(root, MANDATE_PLAN, "agent-env/plans/road.md")
    start = _cli(root, "start", str(plan), "--session", "owner-1")
    assert start.returncode == 0 and "mandate: M-001" in start.stdout
    assert _blocked(_stop(root, "Shall I proceed with step 1?"))
    plan.write_text(MANDATE_PLAN.replace("- [ ]", "- [x]"), encoding="utf-8")
    assert _stop(root, "PLAN COMPLETE - all steps done") == {}
    assert not (root / ACTIVE).exists()


def test_10_start_with_an_invalid_mandate_line_is_refused(tmp_path: Path) -> None:
    root = _mandate_repo(tmp_path)
    plan = _plan(root, MANDATE_PLAN.replace("M-001", "M-077"), "agent-env/plans/bad.md")
    refused = _cli(root, "start", str(plan), "--session", "owner-1")
    assert refused.returncode == 1 and "M-077" in refused.stderr and not (root / ACTIVE).exists()


def test_11_plan_mode_acceptance_still_activates_bound_to_the_session(repo: Path) -> None:
    plan = _plan(repo, PLAN, "agent-env/plans/accepted.md")
    out = _autostart(repo, "ExitPlanMode", "pm-1", planFilePath=str(plan))
    assert "now the active plan" in out["hookSpecificOutput"]["additionalContext"]
    assert json.loads((repo / STATE).read_text(encoding="utf-8"))["owner"] == "pm-1"
    assert _stop(repo, "Continue?", "pm-2") == {}
    assert _blocked(_stop(repo, "Continue?", "pm-1"))


def _delegate(root: Path, session: str, tool_input: dict, tool: str = "mcp__ccd_session__start_session") -> dict:
    payload = {"cwd": str(root), "session_id": session, "tool_name": tool, "tool_input": tool_input}
    return _out(_run(HANDOFF, root, payload=payload))


def _denied(out: dict) -> bool:
    return out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"


def _live_plan(root: Path, owner: str, body: str, name: str = "agent-env/plans/exec.md") -> None:
    plan = _plan(root, body, name)
    (root / AUTONOMY).mkdir(parents=True, exist_ok=True)
    (root / ACTIVE).write_text(str(plan) + "\n", encoding="utf-8")
    (root / STATE).write_text(json.dumps({"owner": owner}), encoding="utf-8")


def test_12_delegation_scope(repo: Path) -> None:
    brief = {"title": "Execute M-003", "prompt": "Run the mandate M-003 roadmap."}
    out = _delegate(repo, "s-1", brief)
    assert _denied(out) and "M-003" in out["hookSpecificOutput"]["permissionDecisionReason"]
    assert _delegate(repo, "s-1", {**brief, "initiation": "offer"}) == {}
    assert _delegate(repo, "s-1", {"title": "Fix a bug", "prompt": "no references"}) == {}
    assert _delegate(repo, "s-1", {"proposal_id": "p-1"}) == {}
    _live_plan(repo, "owner-1", "# Plan\n\nMandate: governance/mandates/M-003.yaml\n\n- [ ] a\n- [ ] b\n")
    assert _delegate(repo, "owner-1", brief) == {}
    assert _denied(_delegate(repo, "owner-1", {"title": "Execute M-002", "prompt": "M-002"}))
    assert _denied(_delegate(repo, "other-2", brief))
    other = {"title": "Run plan", "prompt": "Execute agent-env/plans/OTHER.md now."}
    assert _denied(_delegate(repo, "owner-1", other))
    own = {"title": "Run plan", "prompt": "Execute agent-env/plans/exec.md now."}
    assert _delegate(repo, "owner-1", own) == {}


def test_13_standing_mandate_chat_task_delegates_without_a_plan(repo: Path) -> None:
    """M-000 names no work (the Operator's order does), so delegating an M-000 package needs no plan."""
    brief = {"title": "Fix loader error", "prompt": "Ticket under Mandate: governance/mandates/M-000.yaml; fix it."}
    assert _delegate(repo, "s-1", brief) == {}
    mixed = {"title": "Fix", "prompt": "Under M-000 and M-003."}
    assert _denied(_delegate(repo, "s-1", mixed))


# F10: an owned plan whose remaining steps are all ``- [!]`` (waiting) keeps its owner and its slot.
WAITING_PLAN = "# Plan\n- [x] build\n- [!] merge - waiting: operator merge PR #1\n"
_WAITING_STEP = "- [!] merge - waiting: operator merge PR #1"


def _owner(root: Path) -> str:
    return str(json.loads((root / STATE).read_text(encoding="utf-8")).get("owner") or "")


def _active(root: Path) -> Path:
    return Path((root / ACTIVE).read_text(encoding="utf-8").strip())


def _waiting(root: Path, owner: str = "owner-1", body: str = WAITING_PLAN) -> Path:
    """Start the plan with open steps as ``owner`` (the real CLI path), then mark its last step waiting."""
    plan = _plan(root, body.replace(_WAITING_STEP, "- [ ] merge"), "agent-env/plans/exec.md")
    assert _cli(root, "start", str(plan), "--session", owner).returncode == 0
    plan.write_text(body, encoding="utf-8")
    assert _owner(root) == owner
    return plan


def _other(root: Path) -> Path:
    return _plan(root, "# Other\n- [ ] one\n- [ ] two\n", "agent-env/plans/other.md")


def test_f10_foreign_start_of_another_plan_is_refused(repo: Path) -> None:
    plan = _waiting(repo)
    done = _cli(repo, "start", str(_other(repo)), "--session", "other-2")
    assert done.returncode == 3, done.stdout
    assert _active(repo) == plan and _owner(repo) == "owner-1"


def test_f10_foreign_restart_of_the_same_plan_keeps_the_owner(repo: Path) -> None:
    plan = _waiting(repo)
    assert _cli(repo, "start", str(plan), "--session", "other-2").returncode == 3 and _owner(repo) == "owner-1"


def test_f10_foreign_stop_is_refused(repo: Path) -> None:
    _waiting(repo)
    assert _cli(repo, "stop", "--session", "other-2").returncode == 3
    assert (repo / ACTIVE).is_file() and not (repo / STOPPED).exists() and _owner(repo) == "owner-1"


def test_f10_foreign_plan_mode_acceptance_does_not_take_the_slot(repo: Path) -> None:
    plan = _waiting(repo)
    assert _autostart(repo, "ExitPlanMode", "other-2", planFilePath=str(_other(repo))) == {}
    assert _active(repo) == plan and _owner(repo) == "owner-1"


def test_f10_owner_stop_of_waiting_plan_records_stopped(repo: Path) -> None:
    _waiting(repo)
    done = _cli(repo, "stop", "--session", "owner-1")
    assert done.returncode == 0 and "STOPPED, not complete" in done.stdout and (repo / STOPPED).is_file()


def test_f10_owner_from_env_can_stop(repo: Path) -> None:
    _waiting(repo)
    assert _cli(repo, "stop", CLAUDE_CODE_SESSION_ID="owner-1").returncode == 0


def test_f10_operator_takeover_replaces_waiting_plan(repo: Path) -> None:
    _waiting(repo)
    done = _cli(repo, "start", str(_other(repo)), "--session", "op-9", "--takeover")
    assert done.returncode == 0 and _owner(repo) == "op-9"


def test_f10_operator_takeover_stop(repo: Path) -> None:
    _waiting(repo)
    assert _cli(repo, "stop", "--session", "op-9", "--takeover").returncode == 0 and not (repo / ACTIVE).exists()


def test_f10_owner_waiting_stop_passes_and_plan_stays(repo: Path) -> None:
    plan = _waiting(repo)
    assert _stop(repo, "WAITING: operator merge PR #1") == {}
    assert _stop(repo, "plain stop") == {}  # no unblocked step: nothing to continue, no loop
    assert _active(repo) == plan and _owner(repo) == "owner-1"


def test_f10_owner_resumes_after_blocker_resolved(repo: Path) -> None:
    plan = _waiting(repo)
    plan.write_text(WAITING_PLAN.replace(_WAITING_STEP, "- [ ] merge"), encoding="utf-8")
    assert _blocked(_stop(repo, "plain stop"))
    assert _stop(repo, "plain stop", "other-2") == {}


def test_f10_restart_same_plan_without_session_keeps_owner(repo: Path) -> None:
    plan = _waiting(repo)
    assert _cli(repo, "start", str(plan)).returncode == 0 and _owner(repo) == "owner-1"


def test_f10_completed_plan_does_not_block_a_new_start(repo: Path) -> None:
    plan = _waiting(repo)
    plan.write_text("# Plan\n- [x] build\n- [x] merge\n", encoding="utf-8")
    assert _cli(repo, "start", str(_other(repo)), "--session", "other-2").returncode == 0


def test_f10_unbound_waiting_plan_is_nobodys(repo: Path) -> None:
    plan = _plan(repo, WAITING_PLAN.replace(_WAITING_STEP, "- [ ] merge"), "agent-env/plans/exec.md")
    assert _cli(repo, "start", str(plan)).returncode == 5  # no session to bind: refused (C06)
    assert _cli(repo, "start", str(plan), "--unbound").returncode == 0  # explicit unbound start
    plan.write_text(WAITING_PLAN, encoding="utf-8")
    assert _cli(repo, "start", str(_other(repo)), "--session", "other-2").returncode == 0


def test_f10_separate_worktrees_are_isolated(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        (root / ".git").mkdir(parents=True)
        (root / "agent-env" / "plans").mkdir(parents=True)
    _waiting(a)
    assert _cli(b, "start", str(_other(b)), "--session", "other-2").returncode == 0
    assert _owner(a) == "owner-1" and _owner(b) == "other-2"


def test_f10_handoff_guard_unchanged_for_a_waiting_owner(repo: Path) -> None:
    """Characterisation, not changed by F10: the handoff guard needs an unblocked open step, so the owner of a waiting
    plan cannot delegate a brief naming its own plan file."""
    _waiting(repo)
    assert _denied(_delegate(repo, "owner-1", {"title": "Review", "prompt": "Review agent-env/plans/exec.md merge."}))
