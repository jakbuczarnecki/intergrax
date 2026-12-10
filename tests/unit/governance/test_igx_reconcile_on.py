# © Artur Czarnecki. All rights reserved.
"""Mode ``on`` (package C): the Stop decision comes from the goal record; SessionStart digest; default mode."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc
from scripts.hooks import igx_stop_guard as guard

AUTO = Path(".tmp/session/autonomy")


def _project(tmp_path: Path, plan_text: str = "- [ ] one\n- [ ] two\n") -> Path:
    (tmp_path / ".git").mkdir(parents=True)
    (tmp_path / AUTO).mkdir(parents=True)
    plan = tmp_path / "plan.md"
    plan.write_text(plan_text, encoding="utf-8")
    (tmp_path / AUTO / "active-plan").write_text(str(plan) + "\n", encoding="utf-8")
    (tmp_path / AUTO / "stop-state.json").write_text(json.dumps({"owner": "s1"}), encoding="utf-8")
    return tmp_path


def _on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IGX_GOAL_MODE", raising=False)  # the default is on
    monkeypatch.delenv("IGX_GOAL_DIR", raising=False)


def test_default_mode_is_on_and_unknown_values_fall_back_to_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IGX_GOAL_MODE", raising=False)
    assert goal.mode() == "on"
    for value, expected in (("off", "off"), ("SHADOW", "shadow"), ("on", "on"), ("weird", "on"), ("", "on")):
        monkeypatch.setenv("IGX_GOAL_MODE", value)
        assert goal.mode() == expected


def test_live_stop_refuses_once_per_digest_and_imports_the_plan_on_first_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path)
    event = {"cwd": str(root), "session_id": "s1"}
    first = rc.live_stop(event)
    assert first and first["decision"] == "block" and "Ready plan step" in first["reason"]
    assert len(list((root / ".git" / "igx-goals").glob("plan-*.json"))) == 1
    assert not (root / ".git" / "igx-goals-shadow").exists()
    assert rc.live_stop(event) is None  # unchanged digest: the stall is logged, the stop is allowed
    assert (root / AUTO / "reconcile.jsonl").is_file()
    (root / "plan.md").write_text("- [x] one\n- [ ] two\n", encoding="utf-8")  # progress: refused again
    again = rc.live_stop(event)
    assert again and again["decision"] == "block"


def test_live_stop_honours_stop_hook_active_non_owner_and_failed_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path)
    assert rc.live_stop({"cwd": str(root), "session_id": "s1", "stop_hook_active": True}) is None
    assert rc.live_stop({"cwd": str(root), "session_id": "other"}) is None
    for status in ("error", "aborted"):
        assert rc.live_stop({"cwd": str(root), "session_id": "s1", "status": status}) is None
    assert (rc.live_stop({"cwd": str(root), "session_id": "s1"}) or {}).get("decision") == "block"


def test_live_stop_allows_when_every_step_is_done_and_clears_the_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "- [x] one\n- [x] two\n")
    assert rc.live_stop({"cwd": str(root), "session_id": "s1"}) is None
    assert not (root / AUTO / "active-plan").exists()


def test_live_stop_allows_blocked_only_plans_and_honours_the_sticky_operator_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path / "a", "- [x] one\n- [!] two - waiting: operator\n")
    assert rc.live_stop({"cwd": str(root), "session_id": "s1"}) is None
    root2 = _project(tmp_path / "b", "- [ ] one\n")
    stopped = {str((root2 / "plan.md").resolve()): {}}
    (root2 / AUTO / "stopped-plans.json").write_text(json.dumps(stopped), encoding="utf-8")
    assert rc.live_stop({"cwd": str(root2), "session_id": "s1"}) is None


def test_live_stop_grants_nothing_it_only_blocks_or_stays_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path)
    event = {"cwd": str(root), "session_id": "s1"}
    for _ in range(3):
        result = rc.live_stop(event)
        assert result is None or set(result) == {"decision", "reason"} and result["decision"] == "block"


def test_stop_hook_uses_reconcile_in_mode_on_and_the_old_guard_in_mode_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    root = _project(tmp_path)
    monkeypatch.chdir(root)

    def run() -> dict:
        (root / AUTO / "stop-state.json").write_text(json.dumps({"owner": "s1"}), encoding="utf-8")
        payload = {"cwd": str(root), "session_id": "s1", "last_assistant_message": "done for now"}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        assert guard.hook() == 0
        return json.loads(capsys.readouterr().out)

    _on(monkeypatch)
    out = run()
    assert out["decision"] == "block" and "Ready plan step" in out["reason"]
    monkeypatch.setenv("IGX_GOAL_MODE", "off")
    out = run()
    assert out["decision"] == "block" and "Open plan step" in out["reason"]


def test_session_start_digest_is_short_and_names_the_plan_and_background_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "Specification: docs/spec.md\n- [ ] one\n")
    out = rc.session_start({"cwd": str(root), "session_id": "s1", "source": "startup"})
    assert out
    text = out["hookSpecificOutput"]["additionalContext"]
    assert len(text.splitlines()) <= 15 and "specification: docs/spec.md" in text and "plan:" in text
    compact = rc.session_start({"cwd": str(root), "session_id": "s1", "source": "compact"})
    assert compact and "Context was compacted" in compact["hookSpecificOutput"]["additionalContext"]


def _waiting_goal(root: Path, kind: str, arg: str, producer: dict | None = None) -> tuple[Path, dict]:
    """A goal record whose only item waits on ``kind arg``; the plan pointer is set up like ``_project``."""
    rc.live_stop({"cwd": str(root), "session_id": "s1"})  # imports the plan as a goal record
    gdir = goal.goals_dir(cwd=root)
    rec_id = next((root / ".git" / "igx-goals").glob("plan-*.json")).stem
    rec = goal.load(gdir, rec_id)
    for it in rec["items"]:
        it["state"] = "done"
    rec["items"][0]["state"] = "waiting"
    goal.set_wait(rec, kind, arg, item=rec["items"][0]["id"], producer=producer)
    rec["items"][0]["wait"] = f"{kind} {arg}"
    goal.save(gdir, rec)
    return gdir, rec


def _wake_project(tmp_path: Path, kind: str, arg: str, producer: dict | None = None) -> tuple[Path, str]:
    root = _project(tmp_path, "- [ ] one\n")
    gdir, rec = _waiting_goal(root, kind, arg, producer)
    return root, rec["id"]


def test_operator_wait_without_wakeup_is_refused_once_and_the_hook_never_records_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root, gid = _wake_project(tmp_path, "operator", "merge")
    event = {"cwd": str(root), "session_id": "s1"}
    out = rc.live_stop(event)
    assert out and out["decision"] == "block" and "igx_goal wake" in out["reason"] and "WAITING" in out["reason"]
    assert goal.load(goal.goals_dir(cwd=root), gid)["lease"]["wakeup"] is None  # the hook records nothing
    assert rc.live_stop(event) is None  # anti-loop: once per digest
    assert goal.load(goal.goals_dir(cwd=root), gid)["lease"]["wakeup"] is None


def test_stop_hook_active_never_gets_the_wakeup_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch)
    root, _ = _wake_project(tmp_path, "checks", "abc123")
    assert rc.live_stop({"cwd": str(root), "session_id": "s1", "stop_hook_active": True}) is None


@pytest.mark.parametrize("job", ["job-42", "none"])
def test_wait_is_allowed_after_the_wake_verb_or_job_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: str
) -> None:
    _on(monkeypatch)
    root, gid = _wake_project(tmp_path, "pr-merged", "17")
    gdir = goal.goals_dir(cwd=root)
    epoch = goal.load(gdir, gid)["lease"]["epoch"]
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    code = goal.main(["wake", gid, "--job", job, "--session", "s1", "--epoch", str(epoch)])
    assert code == 0
    assert goal.load(gdir, gid)["lease"]["wakeup"]["id"] == job
    assert rc.live_stop({"cwd": str(root), "session_id": "s1"}) is None


def test_a_live_bounded_task_wait_needs_no_wakeup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch)
    root, gid = _wake_project(tmp_path, "task", "pytest-run")
    monkeypatch.setattr(rc, "local_probes", lambda gdir, now: rc.Probes(now=now, wait=lambda kind, arg: "live"))
    assert rc.live_stop({"cwd": str(root), "session_id": "s1"}) is None
    assert goal.load(goal.goals_dir(cwd=root), gid)["lease"]["wakeup"] is None
