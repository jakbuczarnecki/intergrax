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
CI_SHA = "abc123" + "0" * 34  # a CI wait names the commit its probe reads (K12)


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
    assert first and first["decision"] == "block" and "Dispatch now" in first["reason"]
    assert len(list((root / ".git" / "igx-goals").glob("plan-*.json"))) == 1
    assert not (root / ".git" / "igx-goals-shadow").exists()
    assert (rc.live_stop(event) or {}).get("decision") == "block"  # the same key, under REFUSAL_LIMIT
    assert rc.live_stop(event) is None  # limit reached: the stall is logged, the stop is allowed
    assert (root / AUTO / "reconcile.jsonl").is_file()
    (root / "plan.md").write_text("- [x] one\n- [ ] two\n", encoding="utf-8")  # progress: refused again
    again = rc.live_stop(event)
    assert again and again["decision"] == "block"


def test_live_stop_honours_stop_hook_active_non_owner_and_failed_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path)
    assert rc.live_stop({"cwd": str(root), "session_id": "other"}) is None
    for status in ("error", "aborted"):
        assert rc.live_stop({"cwd": str(root), "session_id": "s1", "status": status}) is None
    active = {"cwd": str(root), "session_id": "s1", "stop_hook_active": True}
    assert (rc.live_stop(active) or {}).get("decision") == "block"  # ready work: the native flag is no exemption
    assert (rc.live_stop(active) or {}).get("decision") == "block"
    assert rc.live_stop(active) is None  # bounded: REFUSAL_LIMIT refusals of one unchanged key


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
    first = rc.live_stop({"cwd": str(root), "session_id": "s1"})  # an Operator wait asks once for a wake-up
    assert first and "igx_goal wake" in first["reason"]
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
    assert out["decision"] == "block" and "Dispatch now" in out["reason"]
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


def _gid(root: Path) -> str:
    return next((root / ".git" / "igx-goals").glob("plan-*.json")).stem


def _progress(root: Path) -> None:
    """Change the progress digest: one more finished step in the plan file."""
    plan = root / "plan.md"
    plan.write_text(plan.read_text(encoding="utf-8") + "- [x] extra\n", encoding="utf-8")


def test_operator_wait_without_wakeup_is_refused_once_and_the_hook_never_records_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "- [!] one - waiting: operator\n")
    event = {"cwd": str(root), "session_id": "s1"}
    out = rc.live_stop(event)
    assert out and out["decision"] == "block" and "igx_goal wake" in out["reason"] and "WAITING" in out["reason"]
    gdir = goal.goals_dir(cwd=root)
    assert goal.load(gdir, _gid(root))["lease"]["wakeup"] is None  # the hook records nothing
    assert rc.live_stop(event) is None  # anti-loop: once per digest
    _progress(root)
    assert rc.live_stop(event)  # a changed digest without a wake-up is refused again
    assert goal.load(gdir, _gid(root))["lease"]["wakeup"] is None


def test_stop_hook_active_never_gets_the_wakeup_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "- [!] one - waiting: operator\n")
    assert rc.live_stop({"cwd": str(root), "session_id": "s1", "stop_hook_active": True}) is None


@pytest.mark.parametrize("job", ["job-42", "none"])
def test_wait_is_allowed_after_the_wake_verb_or_job_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: str
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "- [!] one - waiting: operator\n")
    event = {"cwd": str(root), "session_id": "s1"}
    assert rc.live_stop(event)  # refused once: no wake-up yet
    gdir = goal.goals_dir(cwd=root)
    epoch = goal.load(gdir, _gid(root))["lease"]["epoch"]
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    assert goal.main(["wake", _gid(root), "--job", job, "--session", "s1", "--epoch", str(epoch)]) == 0
    assert goal.load(gdir, _gid(root))["lease"]["wakeup"]["id"] == job
    _progress(root)  # a new digest: without the record this would be refused again
    assert rc.live_stop(event) is None


def test_a_live_bounded_task_wait_needs_no_wakeup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "- [!] one - waiting: task PR 5\n")  # a task wait names what a probe reads (K12)
    monkeypatch.setattr(rc, "local_probes", lambda gdir, now: rc.Probes(now=now, wait=lambda kind, arg: "live"))
    assert rc.live_stop({"cwd": str(root), "session_id": "s1"}) is None
    assert goal.load(goal.goals_dir(cwd=root), _gid(root))["lease"]["wakeup"] is None


# --- fix round 1: the goal record is the truth, the plan file is merged in ------------------------------------------


def _bare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with no plan pointer; the CLI and the hook share one goals directory."""
    (tmp_path / ".git").mkdir(parents=True)
    _on(monkeypatch)
    monkeypatch.setenv("IGX_GOAL_DIR", str(tmp_path / ".git" / "igx-goals"))
    return tmp_path


def _cli(*args: str) -> None:
    assert goal.main(list(args)) == 0


def _open_goal(gid: str, session: str = "s1") -> None:
    _cli("open", gid, "--order", "order", "--session", session)


def _rec(root: Path, gid: str) -> dict:
    return goal.load(root / ".git" / "igx-goals", gid)


def test_goal_opened_by_the_cli_is_reconciled_without_a_plan_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _bare(tmp_path, monkeypatch)
    event = {"cwd": str(root), "session_id": "s1"}
    assert rc.live_stop(event) is None  # no pointer and no owned record
    _open_goal("g1")
    _cli("item", "g1", "--id", "a", "--title", "do a", "--state", "ready", "--session", "s1", "--epoch", "1")
    out = rc.live_stop(event)
    assert out and out["decision"] == "block" and "[goal g1]" in out["reason"] and "do a" in out["reason"]
    assert rc.live_stop({"cwd": str(root), "session_id": "s2"}) is None  # not the owner
    assert (rc.live_stop({**event, "stop_hook_active": True}) or {}).get("decision") == "block"  # under the limit
    assert rc.live_stop(event) is None  # REFUSAL_LIMIT refusals of one unchanged key
    assert rc.live_stop({**event, "status": "aborted"}) is None


def test_every_owned_goal_is_reconciled_and_the_message_names_the_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _bare(tmp_path, monkeypatch)
    for gid in ("g1", "g2"):
        _open_goal(gid)
    _cli("item", "g2", "--id", "b", "--title", "do b", "--state", "ready", "--session", "s1", "--epoch", "1")
    out = rc.live_stop({"cwd": str(root), "session_id": "s1"})
    assert out and "[goal g2]" in out["reason"] and "[goal g1]" not in out["reason"]


def test_plan_merge_keeps_what_the_cli_wrote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "- [ ] one\n")
    event = {"cwd": str(root), "session_id": "s1"}
    assert rc.live_stop(event)  # first use: the plan is imported
    gid = _gid(root)
    monkeypatch.setenv("IGX_GOAL_DIR", str(root / ".git" / "igx-goals"))
    epoch = str(_rec(root, gid)["lease"]["epoch"])
    fence = ("--session", "s1", "--epoch", epoch)
    _cli("item", gid, "--id", "extra", "--title", "ci", "--state", "waiting", "--wait", f"checks {CI_SHA}", *fence)
    _cli("wait", gid, "--kind", "checks", "--arg", f"{CI_SHA}", "--item", "extra", *fence)
    _cli("wake", gid, "--job", "job-1", *fence)
    (root / "plan.md").write_text("- [x] one\n- [ ] two\n", encoding="utf-8")
    assert rc.live_stop(event)  # step two is ready
    rec = _rec(root, gid)
    states = {i.get("plan_key", i["id"]): i["state"] for i in rec["items"]}  # steps are keyed by text
    assert states == {"one": "done", "extra": "waiting", "two": "ready"}
    assert [w["key"] for w in rec["waits"]] == [f"checks {CI_SHA}"]
    assert rec["lease"]["wakeup"]["id"] == "job-1" and rec["refusal"]


def test_the_operator_stop_is_sticky_through_the_hook_and_a_stale_owner_cannot_clear_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "- [ ] one\n")
    event = {"cwd": str(root), "session_id": "s1"}
    assert rc.live_stop(event)
    gid = _gid(root)
    monkeypatch.setenv("IGX_GOAL_DIR", str(root / ".git" / "igx-goals"))
    _cli("stop", gid, "--session", "s1")
    (root / "plan.md").write_text("- [ ] one\n- [ ] two\n", encoding="utf-8")  # progress would normally refuse again
    assert rc.live_stop(event) is None
    assert rc.live_stop(event) is None
    assert _rec(root, gid)["stopped"] is True
    (root / AUTO / "stop-state.json").write_text(json.dumps({"owner": "s2"}), encoding="utf-8")
    assert rc.live_stop({"cwd": str(root), "session_id": "s2"}) is None  # a different session does not clear it
    assert rc.live_stop(event) is None
    assert _rec(root, gid)["stopped"] is True
    _cli("resume", gid)  # only the Operator-side resume clears it
    assert _rec(root, gid)["stopped"] is False


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("operator", "operator"),
        ("operator PR 1603", "operator"),
        ("Operator: OD-AF-17", "operator"),
        ("a decision by the Operator", "task"),  # R7: never Operator-tier from free-text words
        ("decision table refresh", "task"),
        ("approval of the reviewer", "task"),
        ("merge by Operator", "pr-merged"),
        ("pr-merged 1603", "pr-merged"),
        ("task reviewer", "task"),
        ("CI", "checks"),
        ("checks on the head", "checks"),
        ("PR merged", "pr-merged"),
        ("the reviewer", "task"),
    ],
)
def test_plan_waiting_text_maps_to_a_wait_kind(text: str, kind: str) -> None:
    assert goal.wait_kind(text) == kind


@pytest.mark.parametrize("text", ["CI of PR 12", "PR 12 merged"])
def test_ci_and_pr_merge_waits_from_the_plan_are_refused_once_for_a_wakeup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, f"- [!] one - waiting: {text}\n")
    event = {"cwd": str(root), "session_id": "s1"}
    out = rc.live_stop(event)
    assert out and "igx_goal wake" in out["reason"]
    assert rc.live_stop(event) is None
    assert _rec(root, _gid(root))["lease"]["wakeup"] is None


@pytest.mark.parametrize(("kind", "arg"), [("checks", f"{CI_SHA}"), ("pr-merged", "12")])
def test_ci_and_pr_merge_waits_from_the_cli_are_refused_once_for_a_wakeup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, arg: str
) -> None:
    root = _bare(tmp_path, monkeypatch)
    _open_goal("g1")
    fence = ("--session", "s1", "--epoch", "1")
    _cli("item", "g1", "--id", "a", "--title", "wait", "--state", "waiting", "--wait", f"{kind} {arg}", *fence)
    _cli("wait", "g1", "--kind", kind, "--arg", arg, "--item", "a", *fence)
    event = {"cwd": str(root), "session_id": "s1"}
    out = rc.live_stop(event)
    assert out and "igx_goal wake" in out["reason"]
    assert rc.live_stop(event) is None
    _cli("wake", "g1", "--job", "none", *fence)
    _cli("item", "g1", "--id", "b", "--title", "more", "--state", "done", *fence)  # a new digest
    assert rc.live_stop(event) is None  # the wake-up is recorded: no refusal


def test_open_criteria_refuse_once_and_all_criteria_met_closes_the_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "- [ ] one\n")
    event = {"cwd": str(root), "session_id": "s1"}
    assert rc.live_stop(event)
    gid = _gid(root)
    monkeypatch.setenv("IGX_GOAL_DIR", str(root / ".git" / "igx-goals"))
    _cli("criterion", gid, "--add", "--id", "c1", "--source", "spec", "--session", "s1", "--epoch", "1")
    (root / "plan.md").write_text("- [x] one\n", encoding="utf-8")
    out = rc.live_stop(event)
    assert out and "criteria" in out["reason"] and "c1" in out["reason"]
    assert rc.live_stop(event) is None  # the anti-loop bound
    assert _rec(root, gid)["status"] == "active" and (root / AUTO / "active-plan").exists()
    rec = _rec(root, gid)
    rec["acceptance"][0].update(state="met", result={"sha": "abc", "at": 1.0})
    goal.save(root / ".git" / "igx-goals", rec)
    monkeypatch.setattr(rc, "local_probes", lambda gdir, now: rc.Probes(now=now, evidence_valid=lambda crit: True))
    assert rc.live_stop(event) is None
    assert _rec(root, gid)["status"] == "done" and not (root / AUTO / "active-plan").exists()


def test_a_plan_goal_without_criteria_closes_when_every_step_is_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on(monkeypatch)
    root = _project(tmp_path, "- [ ] one\n")
    event = {"cwd": str(root), "session_id": "s1"}
    assert rc.live_stop(event)
    (root / "plan.md").write_text("- [x] one\n", encoding="utf-8")
    assert rc.live_stop(event) is None
    assert _rec(root, _gid(root))["status"] == "done"


def test_mode_off_still_resets_the_read_epoch_and_runs_the_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.path.insert(0, str(Path(rc.__file__).resolve().parent))
    import igx_read_guard as read_guard  # noqa: PLC0415

    monkeypatch.setenv("IGX_GOAL_MODE", "off")
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    resets: list[str] = []
    monkeypatch.setattr(read_guard, "reset_epoch", resets.append)
    out = rc.session_start({"cwd": str(_project(tmp_path)), "session_id": "s9", "source": "compact"})
    assert resets == ["s9"]
    assert out and "plan:" not in out["hookSpecificOutput"]["additionalContext"]  # no goal digest in mode off
    swept: list[dict] = []
    monkeypatch.setattr(rc, "sweep", swept.append)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"session_id": "s9"})))
    assert rc.main(["igx_reconcile.py", "subagent-stop"]) == 0
    assert swept == [{"session_id": "s9"}]


# --- review fixes: the real Stop entry point, legacy stop, step identity, per-goal plan merge -----------------------


def _hook(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    session: str = "s1",
    cwd: Path | None = None,
    **extra: object,
) -> dict:
    """One Stop event through ``guard.hook()``, the process entry point; ``{}`` when the stop is allowed."""
    capsys.readouterr()  # drop what the CLI calls of the test printed
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.chdir(cwd or root)
    payload = {"cwd": str(cwd or root), "session_id": session, **extra}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert guard.hook() == 0
    out = capsys.readouterr().out.strip()
    return json.loads(out) if out else {}


def _plan_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan_text: str) -> Path:
    root = _project(tmp_path, plan_text)
    _on(monkeypatch)
    monkeypatch.setenv("IGX_GOAL_DIR", str(root / ".git" / "igx-goals"))
    return root


def _items(root: Path, gid: str) -> dict[str, dict]:
    return {i.get("plan_key", i["id"]): i for i in _rec(root, gid)["items"]}


def test_stop_hook_reconciles_a_goal_with_and_without_a_plan_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path / "bare", monkeypatch)
    assert _hook(root, monkeypatch, capsys) == {}  # nothing owned: allowed
    _open_goal("g1")
    _cli("item", "g1", "--id", "a", "--title", "do a", "--state", "ready", "--session", "s1", "--epoch", "1")
    assert not (root / AUTO / "active-plan").exists()
    out = _hook(root, monkeypatch, capsys)  # no pointer: the entry point still reconciles the goal
    assert out["decision"] == "block" and "[goal g1]" in out["reason"]
    pointer_root = _plan_project(tmp_path / "with", monkeypatch, "- [ ] one\n")
    assert _hook(pointer_root, monkeypatch, capsys)["decision"] == "block"  # with a pointer: the same entry point


def test_import_plan_goal_is_reconciled_through_the_hook_without_a_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    plan = root / "p.md"
    plan.write_text("- [ ] one\n", encoding="utf-8")
    monkeypatch.chdir(root)
    _cli("import-plan", "gp", "--session", "s1", "--plan", str(plan))
    assert "Dispatch now" in _hook(root, monkeypatch, capsys)["reason"]
    plan.write_text("- [x] one\n", encoding="utf-8")
    assert _hook(root, monkeypatch, capsys) == {} and _rec(root, "gp")["status"] == "done"


def test_legacy_operator_stop_stops_the_record_and_survives_a_second_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] alpha\n")
    assert _hook(root, monkeypatch, capsys)["decision"] == "block"
    gid_a = _gid(root)
    assert guard.cli(["igx_stop_guard.py", "stop", "--session", "s1"]) == 0
    capsys.readouterr()
    assert _rec(root, gid_a)["stopped"] is True  # the legacy stop reached the record
    plan_b = root / "plan-b.md"
    plan_b.write_text("- [ ] beta\n", encoding="utf-8")
    assert guard.cli(["igx_stop_guard.py", "start", str(plan_b), "--session", "s1"]) == 0
    capsys.readouterr()
    out = _hook(root, monkeypatch, capsys)
    assert out["decision"] == "block" and "beta" in out["reason"] and gid_a not in out["reason"]
    assert _rec(root, gid_a)["stopped"] is True


def test_stopped_plans_file_is_applied_to_an_existing_record_at_every_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] one\n")
    assert _hook(root, monkeypatch, capsys)["decision"] == "block"
    stopped = {str((root / "plan.md").resolve()): {"session": "s1", "open": 1}}
    (root / AUTO / "stopped-plans.json").write_text(json.dumps(stopped), encoding="utf-8")  # as the old guard writes
    (root / "plan.md").write_text("- [ ] one\n- [ ] two\n", encoding="utf-8")  # progress would refuse again
    assert _hook(root, monkeypatch, capsys) == {}
    assert _rec(root, _gid(root))["stopped"] is True


def test_steps_are_keyed_by_text_so_remove_insert_and_reorder_keep_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] a\n- [!] b - waiting: operator\n- [ ] c\n- [ ] c\n")
    _hook(root, monkeypatch, capsys)
    gid = _gid(root)
    first = _items(root, gid)
    assert set(first) == {"a", "b", "c", "c #2"}  # duplicates get an occurrence suffix
    fence = ("--session", "s1", "--epoch", str(_rec(root, gid)["lease"]["epoch"]))
    _cli("wait", gid, "--kind", "checks", "--arg", CI_SHA, "--item", first["b"]["id"], *fence)
    _cli("item", gid, "--id", "cli-item", "--title", "by cli", "--state", "ready", *fence)
    plan = root / "plan.md"
    plan.write_text("- [x] a\n- [ ] c\n- [ ] c\n- [ ] new\n- [!] b - waiting: operator\n", encoding="utf-8")
    _hook(root, monkeypatch, capsys)  # a done; insert new; reorder
    now = _items(root, gid)
    assert {k: v["state"] for k, v in now.items()} == {
        "a": "done", "b": "waiting", "c": "ready", "c #2": "ready", "new": "ready", "cli-item": "ready"}  # fmt: skip
    assert now["b"]["id"] == first["b"]["id"] and now["a"]["id"] == first["a"]["id"]
    assert {f"checks {CI_SHA}", f"operator {first['b']['id']}"} <= {w["key"] for w in _rec(root, gid)["waits"]}
    plan.write_text("- [x] a\n- [x] b\n- [x] c\n", encoding="utf-8")  # the second c, and new, are removed
    _hook(root, monkeypatch, capsys)
    assert set(_items(root, gid)) == {"a", "b", "c", "cli-item"}  # a CLI item is never dropped by the merge
    ids = {i["id"] for i in _rec(root, gid)["items"]}
    assert all(w.get("item") in ids for w in _rec(root, gid)["waits"])


def test_a_step_removed_from_the_plan_no_longer_refuses_and_the_goal_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [x] a\n- [ ] b\n- [ ] c\n")
    assert _hook(root, monkeypatch, capsys)["decision"] == "block"
    gid = _gid(root)
    (root / "plan.md").write_text("- [x] a\n- [x] b\n", encoding="utf-8")  # c dropped, b checked
    assert _hook(root, monkeypatch, capsys) == {}
    assert _rec(root, gid)["status"] == "done" and not (root / AUTO / "active-plan").exists()


def test_a_changed_waiting_text_replaces_the_wait_and_gets_the_wakeup_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] a\n- [!] b - waiting: reviewer of PR 9\n")
    _hook(root, monkeypatch, capsys)
    gid = _gid(root)
    assert [w["kind"] for w in _rec(root, gid)["waits"]] == ["task"]
    (root / "plan.md").write_text("- [x] a\n- [!] b - waiting: operator\n", encoding="utf-8")
    out = _hook(root, monkeypatch, capsys)
    assert [w["kind"] for w in _rec(root, gid)["waits"]] == ["operator"]
    assert out["decision"] == "block" and "wake-up" in out["reason"]


def test_every_plan_backed_goal_is_merged_from_its_own_plan_and_a_missing_plan_does_not_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    monkeypatch.chdir(root)
    plans = {"ga": root / "a.md", "gb": root / "b.md"}
    for gid, plan in plans.items():
        plan.write_text("- [ ] one\n- [ ] two\n", encoding="utf-8")
        _cli("import-plan", gid, "--session", "s1", "--plan", str(plan))
    out = _hook(root, monkeypatch, capsys)
    assert "[goal ga]" in out["reason"] and "[goal gb]" in out["reason"]
    plans["ga"].write_text("- [x] one\n- [x] two\n", encoding="utf-8")  # ga is finished, gb is not
    plans["gb"].write_text("- [x] one\n- [ ] two\n- [ ] three\n", encoding="utf-8")
    out = _hook(root, monkeypatch, capsys)
    assert "[goal gb]" in out["reason"] and "[goal ga]" not in out["reason"]
    assert _rec(root, "ga")["status"] == "done"
    assert {k: v["state"] for k, v in _items(root, "gb").items()} == {"one": "done", "two": "ready", "three": "ready"}
    plans["gb"].unlink()  # the plan file is gone: logged, no refusal for its steps, the steps stay in the record
    assert _hook(root, monkeypatch, capsys) == {}
    assert len(_rec(root, "gb")["items"]) == 3 and _rec(root, "gb")["status"] != "done"
    assert "plan file missing" in (root / AUTO / "reconcile.jsonl").read_text(encoding="utf-8")


# --- review round 2: resume, relative plan paths, legacy records, wait text, transition table -----------------------


def _stop_via(verb: str) -> None:
    assert guard.cli(["igx_stop_guard.py", verb, "--session", "s1"]) == 0


@pytest.mark.parametrize(("verb", "route"), [("stop", "start"), ("cancel", "start"), ("stop", "goal")])
def test_resume_after_a_legacy_stop_restores_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], verb: str, route: str
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] one\n- [ ] two\n")
    assert _hook(root, monkeypatch, capsys)["decision"] == "block"
    gid = _gid(root)
    _stop_via(verb)
    assert _hook(root, monkeypatch, capsys) == {}  # stopped: allowed
    if route == "start":
        assert guard.cli(["igx_stop_guard.py", "start", str(root / "plan.md"), "--resume", "--session", "s1"]) == 0
    else:
        _cli("resume", gid)  # the record's own resume also removes the legacy stop entry
    assert _rec(root, gid)["stopped"] is False
    assert _hook(root, monkeypatch, capsys)["decision"] == "block"  # the open step is refused again


def test_a_relative_plan_path_is_stored_absolute_and_never_read_from_the_hook_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    sub = root / "sub"
    sub.mkdir()
    (root / "p.md").write_text("- [ ] one\n", encoding="utf-8")
    monkeypatch.chdir(sub)
    _cli("import-plan", "gp", "--session", "s1", "--plan", "p.md")  # relative: against the checkout root
    assert _rec(root, "gp")["source_plan"] == str((root / "p.md").resolve())
    (sub / "p.md").write_text("- [x] other\n", encoding="utf-8")  # a same-named file in the hook's directory
    assert "Dispatch now" in _hook(root, monkeypatch, capsys, cwd=sub)["reason"]  # Stop from a sub-directory
    assert [i["plan_key"] for i in _rec(root, "gp")["items"]] == ["one"]
    legacy = _rec(root, "gp")
    legacy["source_plan"] = "p.md"  # an older record with a relative path
    goal.save(root / ".git" / "igx-goals", legacy)
    (root / "p.md").write_text("- [ ] one\n- [ ] two\n", encoding="utf-8")  # a new digest: refused through the old path
    assert "two" in _hook(root, monkeypatch, capsys, cwd=sub)["reason"]
    assert _rec(root, "gp")["source_plan"] == str((root / "p.md").resolve())
    (root / "p.md").unlink()  # missing at the checkout root: never the file in the sub-directory
    assert _hook(root, monkeypatch, capsys, cwd=sub) == {}
    assert "plan file missing" in (root / AUTO / "reconcile.jsonl").read_text(encoding="utf-8")


def test_a_record_imported_by_the_earlier_code_is_replaced_by_text_keyed_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    plan = root / "p.md"
    plan.write_text("- [x] one\n- [x] two\n- [x] three - waiting: operator\n", encoding="utf-8")
    rec = goal.new_record("gl", "o", "s1", [], 1.0)
    rec["source_plan"] = str(plan)
    rec["items"] = [
        {"id": "s1", "title": "one", "state": "ready", "after": [], "scope": [], "attempts": 0},
        {"id": "s2", "title": "two", "state": "ready", "after": [], "scope": [], "attempts": 0},
        {"id": "s3", "title": "three", "state": "waiting", "after": [], "scope": [], "attempts": 0,
         "wait": "operator s3"},
    ]  # fmt: skip
    goal.set_wait(rec, "operator", "s3", item="s3")
    assert goal.create(root / ".git" / "igx-goals", rec)
    assert _hook(root, monkeypatch, capsys) == {}  # the legacy steps no longer refuse
    got = _rec(root, "gl")
    assert got["status"] == "done" and {i["plan_key"] for i in got["items"]} == {"one", "two", "three"}
    assert [w for w in got["waits"] if w["key"] == "operator s3"] == []


@pytest.mark.parametrize(
    ("before", "after"),
    [("CI of PR 1", "CI of PR 2"), ("Operator decision on x", "Operator decision on y")],
)
def test_a_changed_waiting_text_of_the_same_kind_is_refused_once_for_a_wakeup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], before: str, after: str
) -> None:
    root = _plan_project(tmp_path, monkeypatch, f"- [x] a\n- [!] b - waiting: {before}\n")
    assert "wake-up" in _hook(root, monkeypatch, capsys)["reason"]
    assert _hook(root, monkeypatch, capsys) == {}  # once per digest
    (root / "plan.md").write_text(f"- [x] a\n- [!] b - waiting: {after}\n", encoding="utf-8")
    out = _hook(root, monkeypatch, capsys)
    assert "wake-up" in out["reason"]
    assert [w["text"] for w in _rec(root, _gid(root))["waits"]] == [after]


# Transition table (plan-backed goal P, CLI-opened goal C), each cell through guard.hook() unless noted.


def test_table_cli_goal_stop_resume_wake_and_other_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    _open_goal("g1")
    _cli("item", "g1", "--id", "a", "--title", "do a", "--state", "ready", "--session", "s1", "--epoch", "1")
    assert _hook(root, monkeypatch, capsys, session="s2") == {}  # another session
    assert _hook(root, monkeypatch, capsys, stop_hook_active=True)["decision"] == "block"  # ready work
    _cli("stop", "g1", "--session", "s1")
    assert _hook(root, monkeypatch, capsys) == {}  # stop
    _cli("resume", "g1")
    assert _hook(root, monkeypatch, capsys)["decision"] == "block"  # resume
    fence = ("--session", "s1", "--epoch", "1")
    _cli("item", "g1", "--id", "a", "--title", "do a", "--state", "waiting", "--wait", "operator x", *fence)
    _cli("wait", "g1", "--kind", "operator", "--arg", "x", "--item", "a", *fence)
    assert "igx_goal wake" in _hook(root, monkeypatch, capsys)["reason"]
    _cli("wake", "g1", "--job", "none", *fence)
    _cli("item", "g1", "--id", "b", "--title", "more", "--state", "done", *fence)
    assert _hook(root, monkeypatch, capsys) == {}  # wake recorded


def test_table_plan_goal_other_session_sub_directory_and_stop_hook_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] one\n")
    sub = root / "a" / "b"
    sub.mkdir(parents=True)
    assert _hook(root, monkeypatch, capsys, session="s2") == {}
    assert _hook(root, monkeypatch, capsys, cwd=sub)["decision"] == "block"  # with a pointer, from a sub-directory
    assert _hook(root, monkeypatch, capsys, stop_hook_active=True)["decision"] == "block"  # under the limit
    assert _hook(root, monkeypatch, capsys, stop_hook_active=True) == {}  # bounded
    assert _rec(root, _gid(root))["stopped"] is False


def test_table_plan_edits_rename_and_pointer_plan_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] a\n- [ ] b\n")
    assert _hook(root, monkeypatch, capsys)["decision"] == "block"
    gid = _gid(root)
    plan = root / "plan.md"
    plan.write_text("- [x] a\n- [ ] b renamed\n", encoding="utf-8")  # text changed: the old step is a removed step
    assert "b renamed" in _hook(root, monkeypatch, capsys)["reason"]
    assert set(_items(root, gid)) == {"a", "b renamed"}
    plan.unlink()  # the pointer plan is deleted: logged, no refusal, the steps stay
    assert _hook(root, monkeypatch, capsys) == {}
    assert len(_rec(root, gid)["items"]) == 2 and _rec(root, gid)["status"] != "done"


def test_table_autostart_after_a_stop_and_for_a_new_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] one\n- [ ] two\n")
    assert _hook(root, monkeypatch, capsys)["decision"] == "block"
    _stop_via("stop")

    def accept(plan: Path) -> str:
        event = {
            "tool_name": "ExitPlanMode",
            "session_id": "s1",
            "cwd": str(root),
            "tool_input": {"planFilePath": str(plan)},
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event)))
        capsys.readouterr()
        assert guard.autostart() == 0
        return capsys.readouterr().out

    assert "STOPPED" in accept(root / "plan.md")  # a stopped plan is not restarted by plan acceptance
    assert _hook(root, monkeypatch, capsys) == {}
    fresh = root / "fresh.md"
    fresh.write_text("- [ ] x\n- [ ] y\n", encoding="utf-8")
    assert "now the active plan" in accept(fresh)
    assert "x" in _hook(root, monkeypatch, capsys)["reason"]


@pytest.mark.parametrize("mode", ["off", "shadow"])
def test_table_modes_off_and_shadow_use_the_old_guard_and_ignore_goal_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    root = _bare(tmp_path / "c", monkeypatch)
    _open_goal("g1")
    _cli("item", "g1", "--id", "a", "--title", "do a", "--state", "ready", "--session", "s1", "--epoch", "1")
    monkeypatch.setenv("IGX_GOAL_MODE", mode)
    assert _hook(root, monkeypatch, capsys) == {}  # a CLI goal alone is not the old guard's business
    monkeypatch.delenv("IGX_GOAL_MODE")
    plan_root = _plan_project(tmp_path / "p", monkeypatch, "- [ ] one\n")
    monkeypatch.setenv("IGX_GOAL_MODE", mode)
    (plan_root / AUTO / "stop-state.json").write_text(json.dumps({"owner": "s1"}), encoding="utf-8")
    assert "Open plan step" in _hook(plan_root, monkeypatch, capsys, last_assistant_message="done")["reason"]
    monkeypatch.delenv("IGX_GOAL_MODE")
    assert "Dispatch now" in _hook(plan_root, monkeypatch, capsys)["reason"]


# --- review round 3: dependencies on plan steps, per-goal failures, resume details -----------------------------------


def _fence(root: Path, gid: str) -> tuple[str, ...]:
    return ("--session", "s1", "--epoch", str(_rec(root, gid)["lease"]["epoch"]))


def _ids(root: Path, gid: str) -> set[str]:
    return {i["id"] for i in _rec(root, gid)["items"]}


def test_a_dependency_on_a_plan_step_follows_a_reason_suffix_and_is_dropped_when_the_step_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [x] a\n- [ ] b\n")
    _hook(root, monkeypatch, capsys)
    gid = _gid(root)
    b_id = _items(root, gid)["b"]["id"]
    _cli("item", gid, "--id", "cli1", "--title", "by cli", "--state", "ready", "--after", b_id, *_fence(root, gid))
    plan = root / "plan.md"
    plan.write_text("- [x] a\n- [!] b - some reason\n", encoding="utf-8")  # same key as "- [ ] b": the id stays
    _hook(root, monkeypatch, capsys)
    assert _items(root, gid)["b"]["id"] == b_id and _items(root, gid)["cli1"]["after"] == [b_id]
    plan.write_text("- [x] a\n- [x] b2\n", encoding="utf-8")  # a text edit is a new step: b is really gone
    out = _hook(root, monkeypatch, capsys)
    assert "by cli" in out["reason"]  # the dependent step became ready: refused, not switched off
    assert _items(root, gid)["cli1"]["after"] == [] and b_id not in _ids(root, gid)
    assert "dependency on a removed plan step" in (root / AUTO / "reconcile.jsonl").read_text(encoding="utf-8")
    _cli("item", gid, "--id", "cli2", "--title", "later", "--state", "ready", *_fence(root, gid))  # still accepted


def test_a_dependency_on_a_legacy_step_is_remapped_by_the_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    plan = root / "p.md"
    plan.write_text("- [ ] one\n- [x] two\n", encoding="utf-8")
    rec = goal.new_record("gl", "o", "s1", [], 1.0)
    rec["source_plan"] = str(plan)
    base = {"after": [], "scope": [], "attempts": 0}
    rec["items"] = [
        {"id": "s1", "title": "one", "state": "ready", **base},
        {"id": "s2", "title": "two", "state": "done", **base},
        {"id": "cli1", "title": "by cli", "state": "ready", **{**base, "after": ["s1"]}},
    ]
    assert goal.create(root / ".git" / "igx-goals", rec)
    assert "one" in _hook(root, monkeypatch, capsys)["reason"]  # not switched off by an unknown dependency
    got = _items(root, "gl")
    assert got["cli1"]["after"] == [got["one"]["id"]] and "s1" not in _ids(root, "gl")
    _cli("item", "gl", "--id", "cli2", "--title", "later", "--state", "ready", *_fence(root, "gl"))


def test_a_dependency_on_a_set_aside_step_is_unsatisfied_for_that_item_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    plan = root / "p.md"
    plan.write_text("- [ ] one\n", encoding="utf-8")
    monkeypatch.chdir(root)
    _cli("import-plan", "gp", "--session", "s1", "--plan", str(plan))
    one_id = _items(root, "gp")["one"]["id"]
    fence = _fence(root, "gp")
    _cli("item", "gp", "--id", "dep", "--title", "dependent", "--state", "ready", "--after", one_id, *fence)
    _cli("item", "gp", "--id", "free", "--title", "independent", "--state", "ready", *fence)
    plan.unlink()
    out = _hook(root, monkeypatch, capsys)
    assert "independent" in out["reason"] and "dependent:" not in out["reason"]  # independent items still enforced
    assert one_id in _ids(root, "gp")  # the set-aside step is kept
    _cli("item", "gp", "--id", "later", "--title", "later", "--state", "done", *fence)  # writes still accepted
    _cli("item", "gp", "--id", "free", "--title", "independent", "--state", "done", *fence)
    assert "wake-up" not in _hook(root, monkeypatch, capsys).get("reason", "")


def test_one_undecodable_plan_file_affects_only_its_own_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    monkeypatch.chdir(root)
    for gid in ("ga", "gb"):
        (root / f"{gid}.md").write_text("- [ ] one\n", encoding="utf-8")
        _cli("import-plan", gid, "--session", "s1", "--plan", str(root / f"{gid}.md"))
    (root / "gb.md").write_bytes(b"\xff\xfe broken\n- [ ] one\n")
    out = _hook(root, monkeypatch, capsys)
    assert "[goal ga]" in out["reason"] and "[goal gb]" not in out["reason"]
    assert "plan file unreadable" in (root / AUTO / "reconcile.jsonl").read_text(encoding="utf-8")
    assert len(_rec(root, "gb")["items"]) == 1


def test_the_pointer_record_gets_an_absolute_plan_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] one\n")
    _hook(root, monkeypatch, capsys)
    gid = _gid(root)
    rec = _rec(root, gid)
    rec["source_plan"] = "plan.md"  # an older record
    goal.save(root / ".git" / "igx-goals", rec)
    _hook(root, monkeypatch, capsys)
    assert _rec(root, gid)["source_plan"] == str((root / "plan.md").resolve())


def test_resume_from_a_sub_directory_clears_the_stop_entry_of_a_relative_record_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    sub = root / "sub"
    sub.mkdir()
    (root / "p.md").write_text("- [ ] one\n", encoding="utf-8")
    monkeypatch.chdir(root)
    _cli("import-plan", "gp", "--session", "s1", "--plan", "p.md")
    rec = _rec(root, "gp")
    rec["source_plan"] = "p.md"
    goal.save(root / ".git" / "igx-goals", rec)
    (root / AUTO).mkdir(parents=True)
    entry = root / AUTO / "stopped-plans.json"
    entry.write_text(json.dumps({str((root / "p.md").resolve()): {"open": 1}}), encoding="utf-8")
    monkeypatch.chdir(sub)
    _cli("resume", "gp")
    assert json.loads(entry.read_text(encoding="utf-8")) == {}


def test_shadow_resume_never_touches_the_real_stopped_plans_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    plan = root / "p.md"
    plan.write_text("- [ ] one\n", encoding="utf-8")
    monkeypatch.chdir(root)
    _cli("import-plan", "gp", "--session", "s1", "--plan", str(plan))
    (root / AUTO).mkdir(parents=True)
    entry = root / AUTO / "stopped-plans.json"
    entry.write_text(json.dumps({str(plan.resolve()): {"open": 1}}), encoding="utf-8")
    _cli("--shadow", "resume", "gp")
    assert str(plan.resolve()) in json.loads(entry.read_text(encoding="utf-8"))
    _cli("resume", "gp")
    assert json.loads(entry.read_text(encoding="utf-8")) == {}


def test_start_resume_that_cannot_clear_the_record_stop_fails_truthfully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] one\n- [ ] two\n")
    _hook(root, monkeypatch, capsys)
    gid = _gid(root)
    _stop_via("stop")
    sys.path.insert(0, str(Path(rc.__file__).resolve().parent))
    import igx_goal as bare_goal  # noqa: PLC0415

    def boom(*_args: object, **_kw: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(bare_goal, "resume", boom)
    capsys.readouterr()
    assert guard.cli(["igx_stop_guard.py", "start", str(root / "plan.md"), "--resume", "--session", "s1"]) == 6
    err = capsys.readouterr().err
    assert "NOT resumed" in err and "disk full" in err
    assert _rec(root, gid)["stopped"] is True
    assert str((root / "plan.md").resolve()) in json.loads((root / AUTO / "stopped-plans.json").read_text("utf-8"))


# --- review round 4: one step key rule for import and merge, dashes in step titles ------------------------------------


@pytest.mark.parametrize(
    ("mark", "title", "known", "key", "wait"),
    [
        (" ", "Fix X - part 1", (), "fix x - part 1", ""),
        ("!", "Fix X - part 1 - waiting: CI", (), "fix x - part 1", "CI"),
        ("!", "Fix X - part 1 - waiting: CI", ("fix x - part 1",), "fix x - part 1", "CI"),
        ("!", "Fix X - part 1 - blocked by vendor", ("fix x - part 1",), "fix x - part 1", ""),
        ("!", "Fix X - part 1 - blocked by vendor", (), "fix x - part 1 - blocked by vendor", ""),
        ("!", "Fix X - part 1 - blocked - waiting: CI", ("fix x", "fix x - part 1"), "fix x - part 1", "CI"),
        ("!", "Phase - a", ("phase - a", "phase - b"), "phase - a", ""),
        ("!", "Phase - b", ("phase - a", "phase - b"), "phase - b", ""),
        ("!", "Phase - b", ("phase - a",), "phase - b", ""),
        (" ", "Phase - b - because", ("phase - b",), "phase - b - because", ""),  # only a blocked line is matched
        ("!", "Deploy: step 2 - waiting: operator", (), "deploy: step 2", "operator"),
        ("!", "Check waiting: states - waiting: CI", (), "check waiting: states", "CI"),
        ("!", "Check waiting: states - why", ("check waiting: states",), "check waiting: states", ""),
        ("x", "  Spaced   out  title   ", (), "spaced out title", ""),
        ("!", "Fix X   -   part 1  - waiting:   the Operator  ", ("fix x - part 1",), "fix x - part 1", "the Operator"),
        ("!", "a - b - c", ("a",), "a", ""),
        ("!", "a - b - c", ("a", "a - b"), "a - b", ""),
        ("!", "a - b", ("a - b",), "a - b", ""),  # already a key: never cut
    ],
)
def test_step_key_rule(mark: str, title: str, known: tuple[str, ...], key: str, wait: str) -> None:
    assert goal.step_key(title, mark, known) == (key, wait)


def test_duplicate_dashed_titles_get_an_occurrence_suffix(tmp_path: Path) -> None:
    plan = tmp_path / "p.md"
    plan.write_text("- [ ] A - b\n- [ ] A - b\n- [!] A - b - waiting: CI\n", encoding="utf-8")
    rec = goal.import_plan("g", plan, "s1", tmp_path, 1.0)
    assert [i["plan_key"] for i in rec["items"]] == ["a - b", "a - b #2", "a - b #3"]


def test_a_dashed_step_keeps_its_identity_state_and_dependency_across_blocking_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [ ] Fix X - part 1\n- [ ] other\n")
    _hook(root, monkeypatch, capsys)
    gid = _gid(root)
    step_id = _items(root, gid)["fix x - part 1"]["id"]
    _cli("item", gid, "--id", "cli1", "--title", "by cli", "--state", "ready", "--after", step_id, *_fence(root, gid))
    rec = _rec(root, gid)
    next(i for i in rec["items"] if i["id"] == step_id)["attempts"] = 2
    goal.set_wait(rec, "operator", "cli-wait", item=step_id)
    goal.save(root / ".git" / "igx-goals", rec)
    plan = root / "plan.md"
    for text in (
        "- [!] Fix X - part 1 - waiting: CI\n- [ ] other\n",
        "- [!] Fix X - part 1 - blocked by vendor\n- [ ] other\n",
        "- [ ] Fix X - part 1\n- [ ] other\n",
    ):
        plan.write_text(text, encoding="utf-8")
        _hook(root, monkeypatch, capsys)
        got = _items(root, gid)
        assert got["fix x - part 1"]["id"] == step_id and "fix x" not in got
        assert got["fix x - part 1"]["attempts"] == 2 and got["cli1"]["after"] == [step_id]
        assert any(w["key"] == "operator cli-wait" for w in _rec(root, gid)["waits"])
    log = root / AUTO / "reconcile.jsonl"
    assert not log.exists() or "removed plan step" not in log.read_text(encoding="utf-8")


def test_blocked_steps_that_share_a_prefix_stay_distinct_in_either_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _plan_project(tmp_path, monkeypatch, "- [!] Phase - a\n- [!] Phase - b\n")
    _hook(root, monkeypatch, capsys)
    gid = _gid(root)
    ids = {k: v["id"] for k, v in _items(root, gid).items()}
    assert set(ids) == {"phase - a", "phase - b"}
    plan = root / "plan.md"
    for text in (
        "- [!] Phase - b\n- [!] Phase - a\n",
        "- [!] Phase - b - waiting: CI\n- [!] Phase - a - some reason\n",
        "- [!] Phase - a - waiting: CI\n- [!] Phase - b\n",
    ):
        plan.write_text(text, encoding="utf-8")
        _hook(root, monkeypatch, capsys)
        assert {k: v["id"] for k, v in _items(root, gid).items()} == ids


def test_a_set_aside_step_with_an_input_is_not_requeued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    plan = root / "p.md"
    plan.write_text("- [ ] one\n", encoding="utf-8")
    monkeypatch.chdir(root)
    _cli("import-plan", "gp", "--session", "s1", "--plan", str(plan))
    fence = _fence(root, "gp")
    _cli("item", "gp", "--id", "free", "--title", "independent", "--state", "done", *fence)
    rec = _rec(root, "gp")
    step = next(i for i in rec["items"] if i.get("plan_key") == "one")
    step["input"], step["last_digest"] = "changed", "old"
    goal.save(root / ".git" / "igx-goals", rec)
    plan.unlink()
    out = _hook(root, monkeypatch, capsys)
    assert "one" not in out.get("reason", "")  # the set-aside step is not judged ready
    kept = next(i for i in _rec(root, "gp")["items"] if i.get("plan_key") == "one")
    assert kept["state"] == "ready" and "held" not in kept


# --- Cursor-native payloads (conversation_id, loop_count, workspace_roots): goal mode parity ---


def _cursor_stop(root: Path, conv: str = "c1", **extra: object) -> dict:
    return {"hook_event_name": "stop", "conversation_id": conv, "generation_id": "g", "status": "completed",
            "loop_count": 0, "workspace_roots": [str(root)], **extra}  # fmt: skip


def _cursor_goal(root: Path, conv: str = "c1") -> None:
    _open_goal("cg", conv)
    _cli("item", "cg", "--id", "a", "--title", "do a", "--state", "ready", "--session", conv, "--epoch", "1")


def test_cursor_stop_continues_the_owning_conversation_and_waits_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _bare(tmp_path, monkeypatch)
    _cursor_goal(root)
    out = rc.live_stop(_cursor_stop(root))
    assert out and out["decision"] == "block" and "a" in out["reason"]  # continue: ready item
    fence = ("--session", "c1", "--epoch", "1")
    _cli("item", "cg", "--id", "a", "--state", "waiting", "--wait", f"checks {CI_SHA}", *fence)
    _cli("wait", "cg", "--kind", "checks", "--arg", CI_SHA, "--item", "a", *fence)
    waiting = rc.live_stop(_cursor_stop(root, loop_count=1))
    assert waiting is None or "igx_goal wake" in waiting["reason"]  # wait: no spin on a live wait
    _cli("item", "cg", "--id", "a", "--state", "done", "--session", "c1", "--epoch", "1")
    assert rc.live_stop(_cursor_stop(root, loop_count=2)) is None  # close: nothing left


def test_cursor_stop_never_continues_a_foreign_conversation_or_a_non_completed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _bare(tmp_path, monkeypatch)
    _cursor_goal(root)
    assert rc.live_stop(_cursor_stop(root, conv="other")) is None  # foreign conversation
    for status in ("aborted", "error"):
        assert rc.live_stop(_cursor_stop(root, status=status)) is None
    assert rc.live_stop(_cursor_stop(root, status="")) is None  # anything but completed allows
    assert (rc.live_stop(_cursor_stop(root)) or {}).get("decision") == "block"  # the owner is still continued


def test_cursor_stop_goal_with_operator_wait_only_is_not_a_silent_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _bare(tmp_path, monkeypatch)
    _cursor_goal(root)
    _cli("item", "cg", "--id", "a", "--state", "waiting", "--wait", "operator x", "--session", "c1", "--epoch", "1")
    _cli("wait", "cg", "--kind", "operator", "--arg", "x", "--item", "a", "--session", "c1", "--epoch", "1")
    out = rc.live_stop(_cursor_stop(root))
    assert out and "igx_goal wake" in out["reason"]  # an Operator wait asks once for a wake-up, as in Claude Code
    assert rc.live_stop(_cursor_stop(root, loop_count=1)) is None  # then the turn may end


def test_cursor_event_maps_session_cwd_loop_and_subagent_fields(tmp_path: Path) -> None:
    ev = rc.cursor_event({"conversation_id": "c1", "workspace_roots": [str(tmp_path)], "hook_event_name": "stop",
                          "loop_count": 2})  # fmt: skip
    assert ev["session_id"] == "c1" and ev["cwd"] == str(tmp_path) and ev["stop_hook_active"] is True
    child = {"conversation_id": "child", "parent_conversation_id": "c1", "subagent_id": "s9",
             "subagent_type": "igx-implementer", "summary": "DONE: x", "hook_event_name": "subagentStop"}  # fmt: skip
    sub = rc.cursor_event(child)
    assert sub["session_id"] == "c1" and sub["agent_id"] == "s9" and sub["last_assistant_message"] == "DONE: x"
    claude = {"session_id": "s1", "cwd": "x"}
    assert rc.cursor_event(claude) is claude


def test_cursor_session_start_output_and_conversation_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    _cursor_goal(root)
    payload = {"hook_event_name": "sessionStart", "conversation_id": "c1", "workspace_roots": [str(root)]}
    capsys.readouterr()
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert rc.main(["igx_reconcile.py", "session-start"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "cg" in out["additional_context"] and "hookSpecificOutput" not in out
    note = json.loads(rc.cursor_conversation_file(root).read_text(encoding="utf-8"))
    assert note["conversation_id"] == "c1"
    assert out["env"] == {"UV_LOCKED": "1"}


def test_cursor_session_start_sets_uv_locked_without_a_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bare(tmp_path, monkeypatch)
    payload = {"hook_event_name": "sessionStart", "conversation_id": "c2", "workspace_roots": [str(root)]}
    capsys.readouterr()
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert rc.main(["igx_reconcile.py", "session-start"]) == 0
    assert json.loads(capsys.readouterr().out)["env"] == {"UV_LOCKED": "1"}
