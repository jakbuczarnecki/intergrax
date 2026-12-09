# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[3] / "scripts" / "hooks" / "igx_stop_guard.py"
ACTIVE = Path(".tmp/session/autonomy/active-plan")


def _env(**extra: str) -> dict[str, str]:
    base = {
        k: v for k, v in os.environ.items() if k not in ("IGX_HOOKS", "CLAUDE_PROJECT_DIR", "CLAUDE_CODE_SESSION_ID")
    }
    return {**base, **extra}


def _stop(root: Path, message: str, *, cwd: Path | None = None, **env: str) -> dict:
    payload = {"hook_event_name": "Stop", "cwd": str(cwd or root), "last_assistant_message": message}
    done = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=_env(**env),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout.strip() else {}


def _stop_raw(root: Path, payload: dict) -> dict:
    done = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd=root,
        env=_env(),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout.strip() else {}


def _cli(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK), *args], capture_output=True, text=True, cwd=root, env=_env(), check=False
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / ".git").mkdir()
    plan = tmp_path / "plan.md"
    plan.write_text("# Plan\n- [x] step one\n- [ ] step two\n- [ ] step three\n", encoding="utf-8")
    assert _cli(tmp_path, "start", str(plan), "--unbound").returncode == 0
    return tmp_path


def _blocked(out: dict) -> bool:
    return out.get("decision") == "block"


def test_no_active_plan_allows(tmp_path: Path) -> None:
    assert _stop(tmp_path, "Shall I continue?") == {}


def test_question_with_open_steps_is_blocked_and_names_next_step(root: Path) -> None:
    out = _stop(root, "Do you want me to continue?")
    assert _blocked(out)
    assert "step two" in out["reason"] and "ESCALATION:" in out["reason"]


def test_escalation_with_independent_open_step_is_blocked_and_counted(root: Path) -> None:
    # EXEC-CONTRACT-SIMPLIFY (D6): an escalation while another open step remains counts into the one budget.
    text = "ESCALATION: missing access\n- need a token"
    out = _stop(root, text)
    assert _blocked(out) and "- [!]" in out["reason"] and "next independent step" in out["reason"]
    assert _blocked(_stop(root, text))
    assert "PLAN STALLED" in _stop(root, text)["reason"]
    assert _stop(root, text) == {}  # anti-loop release
    assert (root / ACTIVE).is_file()


def test_escalation_without_unblocked_open_step_is_allowed(root: Path) -> None:
    (root / "plan.md").write_text("- [x] a\n- [!] b - needs a token\n", encoding="utf-8")
    assert _stop(root, "ESCALATION: missing access\n- need a token") == {}
    assert (root / ACTIVE).is_file()


def test_waiting_is_allowed_and_keeps_active_plan(root: Path) -> None:
    (root / "plan.md").write_text("- [x] a\n- [!] b - waiting: CI on PR 42\n", encoding="utf-8")
    assert _stop(root, "WAITING: CI on PR 42\n- resume when green") == {}
    assert (root / ACTIVE).is_file()


def test_waiting_with_open_step_is_blocked_and_counted(root: Path) -> None:
    out = _stop(root, "WAITING: CI on PR 42")
    assert _blocked(out) and "step two" in out["reason"] and "WAITING refused" in out["reason"]
    assert _blocked(_stop(root, "WAITING: CI on PR 42"))
    assert "PLAN STALLED" in _stop(root, "WAITING: CI on PR 42")["reason"]
    assert _stop(root, "WAITING: CI on PR 42") == {}
    assert (root / ACTIVE).is_file()


def test_plan_complete_with_open_steps_is_blocked(root: Path) -> None:
    # T-IGX-177-A (intentional): PLAN COMPLETE is refused while an unblocked open step remains.
    out = _stop(root, "PLAN COMPLETE\nall done")
    assert _blocked(out) and "step two" in out["reason"]
    assert (root / ACTIVE).is_file()


def test_plan_complete_without_open_steps_clears_active_plan(root: Path) -> None:
    (root / "plan.md").write_text("- [x] a\n- [x] b\n", encoding="utf-8")
    assert _stop(root, "PLAN COMPLETE\nall done") == {}
    assert not (root / ACTIVE).exists()


def test_plan_complete_with_blocked_step_is_refused_and_plan_kept(root: Path) -> None:
    # T-IGX-177-A review (intentional): a `- [!]` step is unfinished work, never PLAN COMPLETE.
    (root / "plan.md").write_text("- [x] a\n- [!] b - blocked on access\n", encoding="utf-8")
    out = _stop(root, "PLAN COMPLETE\nall done")
    assert _blocked(out) and "ESCALATION" in out["reason"] and "blocked on access" in out["reason"]
    assert (root / ACTIVE).is_file()
    assert _stop(root, "ESCALATION: missing access\n- need a token") == {}
    assert (root / ACTIVE).is_file()


def test_blocked_steps_are_skipped_and_kept(root: Path) -> None:
    (root / "plan.md").write_text("- [x] a\n- [!] b - no access\n- [ ] c\n", encoding="utf-8")
    out = _stop(root, "Shall I go on?")
    assert _blocked(out) and "step: c." in out["reason"] and "no access" not in out["reason"]
    (root / "plan.md").write_text("- [x] a\n- [!] b - no access\n", encoding="utf-8")
    assert _stop(root, "finished") == {}
    assert (root / ACTIVE).is_file()  # a blocked step is not done: the plan stays


def test_other_session_stop_is_allowed_silently(root: Path) -> None:
    _bind(root)  # T-IGX-012-A (intentional): the owner is bound by start, not by the first stop event
    base = {"hook_event_name": "Stop", "cwd": str(root), "last_assistant_message": "Continue?"}
    assert _blocked(_stop_raw(root, {**base, "session_id": "owner-1"}))
    assert _stop_raw(root, {**base, "session_id": "other-2"}) == {}
    assert _blocked(_stop_raw(root, {**base, "session_id": "owner-1"}))
    # T-IGX-178-A (intentional): restarting the same plan keeps the owner, so session B is still not bound to it.
    assert _cli(root, "start", str(root / "plan.md"), "--unbound").returncode == 0
    assert _stop_raw(root, {**base, "session_id": "other-2"}) == {}
    assert _blocked(_stop_raw(root, {**base, "session_id": "owner-1"}))


def _bind(root: Path, session: str = "owner-1") -> None:
    # T-IGX-012-A (intentional): a Stop event never binds the owner; only `start --session` does.
    assert _cli(root, "start", str(root / "plan.md"), "--session", session).returncode == 0


def _owned(root: Path) -> Path:
    _bind(root)
    base = {"hook_event_name": "Stop", "cwd": str(root), "last_assistant_message": "Continue?"}
    assert _blocked(_stop_raw(root, {**base, "session_id": "owner-1"}))
    other = root / "other.md"
    other.write_text("- [ ] x\n- [ ] y\n", encoding="utf-8")
    return other


def test_other_session_cannot_replace_or_clear_a_live_plan(root: Path) -> None:
    other = _owned(root)
    start = _cli(root, "start", str(other))
    assert start.returncode == 3 and "owner-1" in start.stderr
    assert _cli(root, "start", str(other), "--session", "other-2").returncode == 3
    stop = _cli(root, "stop", "--session", "other-2")
    assert stop.returncode == 3 and (root / ACTIVE).is_file()
    assert "plan.md" in (root / ACTIVE).read_text(encoding="utf-8")


def test_owner_or_takeover_may_replace_or_clear(root: Path) -> None:
    other = _owned(root)
    assert _cli(root, "start", str(other), "--session", "owner-1").returncode == 0
    assert "other.md" in (root / ACTIVE).read_text(encoding="utf-8")
    state = json.loads((root / ".tmp/session/autonomy/stop-state.json").read_text(encoding="utf-8"))
    assert state.get("owner") == "owner-1"
    assert _cli(root, "stop", "--takeover").returncode == 0 and not (root / ACTIVE).exists()


def test_start_session_binds_owner(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    plan = tmp_path / "p.md"
    plan.write_text("- [ ] a\n- [ ] b\n", encoding="utf-8")
    assert _cli(tmp_path, "start", str(plan), "--session", "me-1").returncode == 0
    base = {"hook_event_name": "Stop", "cwd": str(tmp_path), "last_assistant_message": "q"}
    assert _stop_raw(tmp_path, {**base, "session_id": "other-2"}) == {}
    assert _blocked(_stop_raw(tmp_path, {**base, "session_id": "me-1"}))


def test_nested_worktree_does_not_see_the_outer_plan(root: Path) -> None:
    nested = root / "_wt" / "repo" / "slug"
    nested.mkdir(parents=True)
    (nested / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    assert _stop(root, "q", cwd=nested) == {}
    assert _blocked(_stop(root, "q", cwd=root / "_wt"))  # still inside the outer checkout


def _autostart(root: Path, payload: dict) -> dict:
    done = subprocess.run(
        [sys.executable, str(HOOK), "autostart"],
        input=json.dumps({"cwd": str(root), "tool_name": "ExitPlanMode", **payload}),
        capture_output=True,
        text=True,
        cwd=root,
        env=_env(),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout.strip() else {}


def test_autostart_from_path_and_from_plan_text(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    plan = tmp_path / "p.md"
    plan.write_text("- [ ] a\n- [ ] b\n", encoding="utf-8")
    out = _autostart(tmp_path, {"session_id": "s-1", "tool_input": {"planFilePath": str(plan)}})
    assert "active plan" in out["hookSpecificOutput"]["additionalContext"]
    assert "p.md" in (tmp_path / ACTIVE).read_text(encoding="utf-8")
    base = {"hook_event_name": "Stop", "cwd": str(tmp_path), "last_assistant_message": "q"}
    assert _stop_raw(tmp_path, {**base, "session_id": "s-2"}) == {}  # bound to s-1
    (tmp_path / ACTIVE).unlink()
    plans = tmp_path / "agent-env" / "plans"
    plans.mkdir(parents=True)
    body = "# Plan X\n- [ ] first\n- [ ] second\n"
    (plans / "x.md").write_text(body, encoding="utf-8")
    out = _autostart(tmp_path, {"session_id": "s-3", "tool_input": {"plan": body}})
    assert out and "x.md" in (tmp_path / ACTIVE).read_text(encoding="utf-8")


def test_autostart_never_takes_over_or_starts_single_step_plans(root: Path) -> None:
    other = root / "o.md"
    other.write_text("- [ ] a\n- [ ] b\n", encoding="utf-8")
    assert _autostart(root, {"session_id": "s-9", "tool_input": {"planFilePath": str(other)}}) == {}
    assert "plan.md" in (root / ACTIVE).read_text(encoding="utf-8")
    (root / ACTIVE).unlink()
    single = root / "s.md"
    single.write_text("- [ ] only\n", encoding="utf-8")
    assert _autostart(root, {"session_id": "s-9", "tool_input": {"planFilePath": str(single)}}) == {}
    assert _autostart(root, {"session_id": "s-9", "tool_name": "Bash", "tool_input": {"path": str(other)}}) == {}
    assert not (root / ACTIVE).exists()


MAX_BLOCKS = 3  # igx_stop_guard.MAX_BLOCKS
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "stop_guard"
PENDING = Path(".tmp/session/autonomy/pending-plan.json")
_REQ = "docs/req.md"
_BUDGET = "docs/budget.md"


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
         "-c", "core.hooksPath=.no-hooks", "-C", str(root), *args],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


def _mandate_yaml(mid: str, req_sha: str, *, until: str = "2099-12-31", ops: str = "[implement, test]") -> str:
    return (
        f'schema: intergrax.mandate.v1\nid: {mid}\nrequirements:\n  - path: {_REQ}\n    version: "{req_sha}"\n'
        "product_scope: test scope\nallowed_paths:\n  - tests/\nexcluded_paths: []\n"
        f"operations: {ops}\nbudget:\n  policy: {_BUDGET}\n  limits: null\n"
        f'valid_from: "2020-01-01"\nvalid_until: "{until}"\nauthorization:\n  by: Operator\n'
        '  decided_at: "2026-01-01T10:00:00+01:00"\n  statement: test authorization\n'
    )


def _mandate_repo(tmp_path: Path) -> Path:
    """Real git checkout whose ``origin/development`` ref holds valid mandate M-001 (with its requirement and budget
    sources), expired M-003 and M-004 without ``implement``; ``agent-env/plans`` is empty in the working tree."""
    root = tmp_path
    _git(root, "init", "-q")
    (root / "docs").mkdir()
    (root / _REQ).write_text("# Requirement\n", encoding="utf-8")
    (root / _BUDGET).write_text("# Budget\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "sources")
    sha = _git(root, "rev-parse", "HEAD")
    mandates = root / "governance" / "mandates"
    mandates.mkdir(parents=True)
    (mandates / "M-001.yaml").write_text(_mandate_yaml("M-001", sha), encoding="utf-8")
    (mandates / "M-003.yaml").write_text(_mandate_yaml("M-003", sha, until="2021-01-31"), encoding="utf-8")
    (mandates / "M-004.yaml").write_text(_mandate_yaml("M-004", sha, ops="[test]"), encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "mandates")
    _git(root, "update-ref", "refs/remotes/origin/development", "HEAD")
    (root / "agent-env" / "plans").mkdir(parents=True)
    return root


MANDATE_PLAN = "# Plan\n\nMandate: governance/mandates/M-001.yaml\n\n- [ ] first\n- [ ] second\n"


def _write_event(root: Path, plan: Path, session: str, tool: str = "Write") -> dict:
    return _autostart(root, {"session_id": session, "tool_name": tool, "tool_input": {"file_path": str(plan)}})


def _not_active(out: dict) -> str:
    assert out.get("decision") == "block"
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    assert context.startswith("igx stop guard NOT ACTIVE:")
    return context


def test_write_of_a_mandate_plan_does_not_start_it(tmp_path: Path) -> None:
    # T-IGX-012-A (intentional): writing a plan never starts it (it used to start the guard under a valid mandate).
    root = _mandate_repo(tmp_path)
    plan = root / "agent-env" / "plans" / "work.md"
    plan.write_text(MANDATE_PLAN, encoding="utf-8")
    out = _write_event(root, plan, "w-1")
    context = out["hookSpecificOutput"]["additionalContext"]
    assert "prepared, NOT started" in context and "Mandate: M-001" in context and "decision" not in out
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    assert not (root / ACTIVE).exists() and not (root / PENDING).exists()
    base = {"hook_event_name": "Stop", "cwd": str(root), "last_assistant_message": "Shall I start?"}
    assert _stop_raw(root, {**base, "session_id": "w-1"}) == {}


def test_edit_of_a_mandate_plan_does_not_start_it(tmp_path: Path) -> None:
    # T-IGX-012-A (intentional): Edit/MultiEdit never start a plan either.
    root = _mandate_repo(tmp_path)
    plan = root / "agent-env" / "plans" / "edit.md"
    plan.write_text(MANDATE_PLAN, encoding="utf-8")
    for tool in ("Edit", "MultiEdit"):
        out = _write_event(root, plan, "e-1", tool)
        assert "NOT started" in out["hookSpecificOutput"]["additionalContext"]
        assert not (root / ACTIVE).exists()


@pytest.mark.parametrize(
    ("rel", "body"),
    [
        ("docs/outside.md", MANDATE_PLAN),
        ("agent-env/plans/sub/nested.md", MANDATE_PLAN),
        ("agent-env/plans/single.md", "Mandate: governance/mandates/M-001.yaml\n- [ ] only\n"),
        ("agent-env/plans/notes.txt", MANDATE_PLAN),
    ],
)
def test_autostart_on_write_ignores_non_plans(tmp_path: Path, rel: str, body: str) -> None:
    root = _mandate_repo(tmp_path)
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    assert _write_event(root, path, "n-1") == {}
    assert not (root / ACTIVE).exists() and not (root / PENDING).exists()


def test_autostart_on_write_never_replaces_another_live_plan(tmp_path: Path) -> None:
    root = _mandate_repo(tmp_path)
    live = root / "live.md"
    live.write_text("- [ ] a\n- [ ] b\n", encoding="utf-8")
    assert _cli(root, "start", str(live), "--session", "owner-1").returncode == 0
    plan = root / "agent-env" / "plans" / "new.md"
    plan.write_text(MANDATE_PLAN, encoding="utf-8")
    # T-IGX-012-A (intentional): the foreign plan is only reported as prepared; the live plan is untouched.
    assert "NOT started" in _write_event(root, plan, "s-2")["hookSpecificOutput"]["additionalContext"]
    assert "live.md" in (root / ACTIVE).read_text(encoding="utf-8")


def test_repro_bad_mandate_line_is_reported_and_start_is_refused(tmp_path: Path) -> None:
    # Real failure on development f708701c6: `Mandate: governance/mandates (product-first; ...)` was ignored silently.
    # T-IGX-012-A (intentional): writing only reports the contract error; no pending state, no blocked stop.
    root = _mandate_repo(tmp_path)
    plan = root / "agent-env" / "plans" / "ARCH_FREEZE_CLOSE_PLAN.md"
    plan.write_bytes((FIXTURES / "arch_freeze_close_plan_bad_mandate.md").read_bytes())
    context = _write_event(root, plan, "r-1")["hookSpecificOutput"]["additionalContext"]
    assert "NOT started" in context and "Mandate: error:" in context
    assert "'Mandate:' must be 'Mandate: governance/mandates/M-NNN.yaml'" in context
    assert not (root / ACTIVE).exists() and not (root / PENDING).exists()
    ask = {"hook_event_name": "Stop", "cwd": str(root), "session_id": "r-1", "last_assistant_message": "Start?"}
    assert _stop_raw(root, ask) == {}
    refused = _cli(root, "start", str(plan), "--session", "r-1")
    assert refused.returncode == 1 and "Mandate" in refused.stderr and not (root / ACTIVE).exists()


def test_repro_with_a_valid_mandate_line_start_activates(tmp_path: Path) -> None:
    root = _mandate_repo(tmp_path)
    plan = root / "agent-env" / "plans" / "ARCH_FREEZE_CLOSE_PLAN.md"
    body = (FIXTURES / "arch_freeze_close_plan_bad_mandate.md").read_text(encoding="utf-8")
    fixed = body.replace(
        "Mandate: governance/mandates (product-first; see PRODUCT_FIRST_MANDATE_PLAN.md)",
        "Mandate: governance/mandates/M-001.yaml",
    )
    assert fixed != body
    plan.write_text(fixed, encoding="utf-8")
    out = _write_event(root, plan, "v-1", "Edit")
    assert "Mandate: M-001" in out["hookSpecificOutput"]["additionalContext"] and not (root / ACTIVE).exists()
    started = _cli(root, "start", str(plan), "--session", "v-1")
    assert started.returncode == 0 and "mandate: M-001" in started.stdout
    ask = {"hook_event_name": "Stop", "cwd": str(root), "session_id": "v-1", "last_assistant_message": "May I go on?"}
    out = _stop_raw(root, ask)
    assert _blocked(out) and "Open plan step" in out["reason"]


@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("Mandate: governance/mandates/M-009.yaml", "is not on the trusted ref"),
        ("Mandate: governance/mandates/M-003.yaml", "expired on 2021-01-31"),
        ("Mandate: governance/mandates/M-004.yaml", "does not permit 'implement'"),
        (
            "Mandate: governance/mandates/M-001.yaml\nMandate: governance/mandates/M-003.yaml",
            "more than one 'Mandate:' line",
        ),
    ],
)
def test_invalid_mandate_is_not_active(tmp_path: Path, line: str, error: str) -> None:
    root = _mandate_repo(tmp_path)
    # A mandate that exists only in the working tree (not at origin/development) never counts.
    (root / "governance" / "mandates" / "M-009.yaml").write_text("id: M-009\n", encoding="utf-8")
    plan = root / "agent-env" / "plans" / "bad.md"
    plan.write_text(f"# Plan\n\n{line}\n\n- [ ] first\n- [ ] second\n", encoding="utf-8")
    context = _write_event(root, plan, "i-1")["hookSpecificOutput"]["additionalContext"]
    assert "NOT started" in context and error in context  # T-IGX-012-A (intentional): reported, never pending
    assert not (root / ACTIVE).exists() and not (root / PENDING).exists()
    refused = _cli(root, "start", str(plan), "--session", "i-1")
    assert refused.returncode == 1 and error in refused.stderr


def test_plan_without_mandate_line_is_prepared_not_started(tmp_path: Path) -> None:
    root = _mandate_repo(tmp_path)
    plan = root / "agent-env" / "plans" / "nomandate.md"
    plan.write_text("# Plan\n- [ ] first\n- [ ] second\n", encoding="utf-8")
    context = _write_event(root, plan, "n-1")["hookSpecificOutput"]["additionalContext"]
    assert "prepared, NOT started" in context and "igx_stop_guard.py start <plan>" in context
    assert not (root / ACTIVE).exists() and not (root / PENDING).exists()
    assert _cli(root, "start", str(plan), "--session", "n-1").returncode == 0


def test_legacy_pending_file_is_removed_by_start(tmp_path: Path) -> None:
    # T-IGX-012-A (intentional): the pending mechanism is gone; start only cleans up a legacy entry.
    root = _mandate_repo(tmp_path)
    plan = root / "agent-env" / "plans" / "nomandate.md"
    plan.write_text("# Plan\n- [ ] first\n- [ ] second\n", encoding="utf-8")
    (root / PENDING).parent.mkdir(parents=True, exist_ok=True)
    (root / PENDING).write_text('{"plan": "x", "session": "", "reason": "r"}', encoding="utf-8")
    ask = {"hook_event_name": "Stop", "cwd": str(root), "session_id": "any", "last_assistant_message": "Continue?"}
    assert _stop_raw(root, ask) == {}  # a legacy pending entry blocks nothing
    assert _cli(root, "start", str(plan), "--session", "any").returncode == 0
    assert not (root / PENDING).exists()


def test_mandate_plan_escalation_and_blocked_operator_steps(tmp_path: Path) -> None:
    root = _mandate_repo(tmp_path)
    plan = root / "agent-env" / "plans" / "esc.md"
    plan.write_text(
        "# Plan\n\nMandate: governance/mandates/M-001.yaml\n\n- [x] done\n- [!] FCS - Operator decision OD-AF-12\n"
        "- [!] ruleset activation - Operator GitHub settings\n- [ ] independent step\n- [ ] another step\n",
        encoding="utf-8",
    )
    assert _cli(root, "start", str(plan), "--session", "x-1").returncode == 0
    base = {"hook_event_name": "Stop", "cwd": str(root), "session_id": "x-1"}
    ask = {**base, "last_assistant_message": "Operator: do you approve the FCS decision before I continue?"}
    out = _stop_raw(root, ask)
    assert _blocked(out) and "independent step" in out["reason"]
    esc = {**base, "last_assistant_message": "ESCALATION: scope - FCS needs the Operator"}
    out = _stop_raw(root, esc)
    assert _blocked(out) and "- [!]" in out["reason"] and "next independent step" in out["reason"]
    out = _stop_raw(root, {**base, "last_assistant_message": "PLAN COMPLETE"})  # third counted stop: stall request
    assert _blocked(out) and "independent step" in out["reason"] and "PLAN STALLED" in out["reason"]
    assert (root / ACTIVE).exists()


def test_no_open_steps_allows_and_clears(root: Path) -> None:
    (root / "plan.md").write_text("- [x] a\n- [x] b\n", encoding="utf-8")
    assert _stop(root, "finished") == {}
    assert not (root / ACTIVE).exists()


def test_third_block_without_progress_asks_for_plan_stalled_then_releases(root: Path) -> None:
    assert _blocked(_stop(root, "question?"))
    assert _blocked(_stop(root, "question?"))
    third = _stop(root, "question?")
    assert _blocked(third) and "igx stop guard" in third["reason"] and "PLAN STALLED: <open steps>" in third["reason"]
    assert _stop(root, "PLAN STALLED: step two; step three") == {}
    assert _blocked(_stop(root, "question?"))  # counter reset after the release


def test_checkbox_change_resets_the_counter(root: Path) -> None:
    assert _blocked(_stop(root, "q"))
    assert _blocked(_stop(root, "q"))
    (root / "plan.md").write_text("- [x] one\n- [x] two\n- [ ] three\n", encoding="utf-8")
    assert _blocked(_stop(root, "q"))
    assert _blocked(_stop(root, "q"))


def test_stop_hook_active_is_still_bounded_by_the_loop_limit(root: Path) -> None:
    payload = {"cwd": str(root), "stop_hook_active": True, "last_assistant_message": "q"}
    outs = []
    for _ in range(4):
        done = subprocess.run(
            [sys.executable, str(HOOK)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=_env(),
            check=False,
        )
        outs.append(json.loads(done.stdout) if done.stdout.strip() else {})
    assert all(_blocked(o) for o in outs[:3]) and "PLAN STALLED" in outs[2]["reason"] and not _blocked(outs[3])


def test_works_from_a_subdirectory(root: Path) -> None:
    sub = root / "docs"
    sub.mkdir()
    assert _blocked(_stop(root, "q", cwd=sub))


def test_kill_switch_and_fail_open(root: Path) -> None:
    assert _stop(root, "q", IGX_HOOKS="off") == {}
    (root / "plan.md").unlink()  # unreadable plan -> allow
    assert _stop(root, "q") == {}
    (root / ACTIVE).write_text("", encoding="utf-8")  # empty active-plan -> allow
    assert _stop(root, "q") == {}
    done = subprocess.run(
        [sys.executable, str(HOOK)], input="not json", capture_output=True, text=True, env=_env(), check=False
    )
    assert done.returncode == 0 and done.stdout == ""


def test_cli_start_validates_and_stop_clears(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    empty = tmp_path / "empty.md"
    empty.write_text("no steps here\n", encoding="utf-8")
    assert _cli(tmp_path, "start", str(empty)).returncode == 1
    assert _cli(tmp_path, "start", str(tmp_path / "missing.md")).returncode == 1
    plan = tmp_path / "p.md"
    plan.write_text("- [ ] only\n", encoding="utf-8")
    assert _cli(tmp_path, "start", str(plan), "--unbound").returncode == 0
    assert "only" in _cli(tmp_path, "status").stdout
    assert _cli(tmp_path, "stop").returncode == 0
    assert "no active plan" in _cli(tmp_path, "status").stdout


def test_hook_is_fast(root: Path) -> None:
    import time

    start = time.perf_counter()
    _stop(root, "q")
    assert time.perf_counter() - start < 1.0  # generous: process start on a loaded Windows host


def test_block_output_has_only_decision_and_reason_no_followup_message(root: Path) -> None:
    out = _stop(root, "Do you want me to continue?")
    assert _blocked(out)
    assert set(out) == {"decision", "reason"}
    assert "followup_message" not in out


def test_native_cursor_payload_without_message_is_allowed(root: Path) -> None:
    assert _stop_raw(root, {"status": "completed", "loop_count": 0}) == {}
    assert _stop_raw(root, {"status": "completed", "loop_count": 0, "last_assistant_message": "  "}) == {}


@pytest.mark.parametrize("status", ["error", "aborted", "ERROR", "Aborted"])
def test_error_and_aborted_status_never_continue(root: Path, status: str) -> None:
    assert _stop_raw(root, {"status": status, "loop_count": 0}) == {}
    assert _stop_raw(root, {"status": status, "last_assistant_message": "Do you want me to continue?"}) == {}
    assert (root / ACTIVE).is_file()


def test_completed_status_with_visible_message_still_blocks(root: Path) -> None:
    assert _blocked(_stop_raw(root, {"status": "completed", "last_assistant_message": "q"}))


def test_visible_escalation_is_allowed_with_native_status(root: Path) -> None:
    (root / "plan.md").write_text("- [x] a\n- [!] b - forbidden action\n", encoding="utf-8")
    assert _stop_raw(root, {"status": "completed", "last_assistant_message": "ESCALATION: missing access"}) == {}


def test_native_transcript_escalation_is_allowed(root: Path) -> None:
    transcript = root / "esc.jsonl"
    lines = [
        {"role": "user", "message": {"content": [{"type": "text", "text": "go"}]}},
        {
            "role": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "name": "Shell",
                        "input": {"command": "python scripts/hooks/igx_stop_guard.py start plan.md"},
                    }
                ]
            },
        },
        {"role": "assistant", "message": {"content": [{"type": "text", "text": "ESCALATION: missing access"}]}},
    ]
    transcript.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    payload = {
        "status": "completed",
        "conversation_id": "c1",
        "loop_count": 0,
        "cwd": str(root),
        "transcript_path": str(transcript),
    }
    assert _stop_raw(root, payload) == {}
    assert (root / ACTIVE).is_file()


def test_high_loop_count_does_not_replace_the_stall_limit(root: Path) -> None:
    out = _stop_raw(root, {"status": "completed", "loop_count": 50, "last_assistant_message": "still working"})
    assert _blocked(out)
    assert "followup_message" not in out


def test_worktree_root_wins_over_the_project_dir_variable(root: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    worktree = tmp_path_factory.mktemp("wt")
    (worktree / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    assert _stop(root, "q", cwd=worktree, CLAUDE_PROJECT_DIR=str(root)) == {}
    assert _blocked(_stop(root, "q", cwd=root, CLAUDE_PROJECT_DIR=str(worktree)))


@pytest.mark.parametrize(
    "line",
    [
        "ESCALATION: scope-cost - x",
        "ESCALATION: contradiction - x",
        "ESCALATION: missing-access - x",
        "ESCALATION: <missing_access> x",
    ],
)
def test_escalation_with_a_canonical_type_is_not_type_blocked(root: Path, line: str) -> None:
    (root / "plan.md").write_text("- [x] a\n- [!] b - needs a token\n", encoding="utf-8")
    assert _stop(root, line) == {}


@pytest.mark.parametrize("line", ["ESCALATION: architecture - x", "ESCALATION: forbidden-action - x"])
def test_removed_escalation_types_are_not_operator_types(root: Path, line: str) -> None:
    (root / "plan.md").write_text("- [x] a\n- [!] b - needs a token\n", encoding="utf-8")
    out = _stop(root, line)
    assert _blocked(out) and "scope-cost, missing-access, contradiction" in out["reason"]


def test_escalation_without_a_type_is_blocked_then_released_by_the_budget(root: Path) -> None:
    (root / "plan.md").write_text("- [x] a\n- [!] b - needs a token\n", encoding="utf-8")
    text = "ESCALATION: which review route (a) or (b)?"
    out = _stop(root, text)
    assert _blocked(out) and "Not an Operator escalation type" in out["reason"]
    assert "WAITING: operator merge PR #<n>" in out["reason"]
    assert _blocked(_stop(root, text))
    assert "PLAN STALLED" in _stop(root, text)["reason"]
    assert _stop(root, text) == {}  # budget exhausted: no loop


def test_plan_complete_refusal_names_waiting(root: Path) -> None:
    (root / "plan.md").write_text("- [x] a\n- [!] b - blocked on access\n", encoding="utf-8")
    assert "WAITING: <operator action>" in _stop(root, "PLAN COMPLETE")["reason"]


def test_autostart_validates_the_mandate_like_the_cli(tmp_path: Path) -> None:
    # EXEC-CONTRACT-SIMPLIFY (D6, C07): ExitPlanMode acceptance never starts a plan with an invalid Mandate: line.
    root = _mandate_repo(tmp_path)
    bad = root / "agent-env" / "plans" / "bad.md"
    bad.write_text(MANDATE_PLAN.replace("M-001", "M-003"), encoding="utf-8")  # M-003 is expired
    out = _autostart(root, {"session_id": "m-1", "tool_input": {"planFilePath": str(bad)}})
    assert "NOT started (Mandate First)" in out["hookSpecificOutput"]["additionalContext"]
    assert not (root / ACTIVE).exists()
    good = root / "agent-env" / "plans" / "good.md"
    good.write_text(MANDATE_PLAN, encoding="utf-8")
    out = _autostart(root, {"session_id": "m-1", "tool_input": {"planFilePath": str(good)}})
    assert "is now the active plan" in out["hookSpecificOutput"]["additionalContext"] and (root / ACTIVE).is_file()


def test_early_plan_stalled_is_an_ordinary_counted_stop(root: Path) -> None:
    # Review fix: PLAN STALLED passes only after the guard issued the anti-loop release request.
    out = _stop(root, "PLAN STALLED: x")
    assert _blocked(out) and "PLAN STALLED" not in out["reason"].split("'")[0]
    assert (root / ACTIVE).is_file()
