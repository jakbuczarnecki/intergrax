# © Artur Czarnecki. All rights reserved.
"""Reconcile state table, stop bound, digest and shadow path (shadow package)."""

from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc
from scripts.hooks import igx_stop_guard as guard

NOW = 100000.0


def _rec(*items: dict, waits: list | None = None, crit: list | None = None, **over) -> dict:
    rec = goal.new_record("g", "the order\nsecond line", "s", [], NOW)
    for item in items:
        goal.set_item(rec, **item)
    rec["waits"] = waits or []
    rec["acceptance"] = crit or []
    rec.update(over)
    return rec


def _probes(**kw) -> rc.Probes:
    return rc.Probes(now=NOW, **kw)


def _crit(cid: str = "c1", state: str = "open", **check) -> dict:
    return {
        "id": cid,
        "state": state,
        "result": {"sha": "S"} if state == "met" else None,
        "check": {"inputs": ["a"], "revision": "", **check},
    }


def test_ready_item_continues_and_names_items() -> None:
    d = rc.reconcile(_rec({"item_id": "a"}, {"item_id": "b", "after": ["a"]}), _probes())
    assert (d.outcome, d.items, d.refuse, d.wake) == ("continue", ["a"], True, False)


def test_ready_items_with_overlapping_scope_are_serialised() -> None:
    d = rc.reconcile(
        _rec(
            {"item_id": "a", "scope": ["src"]}, {"item_id": "b", "scope": ["src/x"]}, {"item_id": "c", "scope": ["doc"]}
        ),
        _probes(),
    )
    assert d.items == ["a", "c"]


def test_ready_without_reservation_waits_on_resources_with_a_wakeup() -> None:
    d = rc.reconcile(_rec({"item_id": "a"}), _probes(reservable=lambda item: False))
    assert (d.outcome, d.waits, d.wake, d.refuse) == ("wait", ["resources"], True, False)


def test_running_with_live_producer_waits() -> None:
    rec = _rec({"item_id": "a", "state": "running", "producer": {"pid": 5, "deadline": NOW + 9}})
    d = rc.reconcile(rec, _probes(pid_alive=lambda p: True))
    assert (d.outcome, d.waits) == ("wait", ["a"])


@pytest.mark.parametrize(
    "producer",
    [{"pid": 5, "deadline": NOW - 1}, {"pid": 5, "deadline": NOW + 9}, None],
    ids=["wall-clock-passed", "no-process", "no-producer"],
)
def test_dead_producer_returns_to_ready_with_attempt_plus_one(producer: dict | None) -> None:
    rec = _rec({"item_id": "a", "state": "running", "producer": producer, "attempts": 1})
    d = rc.reconcile(rec, _probes(pid_alive=lambda p: producer is not None and producer["deadline"] > NOW and False))
    assert d.actions == [{"item": "a", "state": "ready", "attempts": 2, "why": "dead-producer", "release": True}]
    rc.apply_actions(rec, d.actions)
    assert rec["items"][0]["state"] == "ready" and rec["items"][0]["attempts"] == 2
    assert rc.reconcile(rec, _probes()).items == ["a"]


def test_ineffective_dead_producer_retries_lead_to_blocked() -> None:
    rec = _rec({"item_id": "a", "state": "running", "attempts": rc.MAX_ATTEMPTS - 1})
    d = rc.reconcile(rec, _probes())
    assert d.actions[0]["state"] == "blocked" and d.outcome == "escalate"


def test_a_wait_on_a_handed_back_result_keeps_it_delivered_and_never_requeues_it() -> None:
    """An Operator merge, a merge by the orchestrator or a dead helper task: the result stays for acceptance."""
    w = [{"key": "pr-merged 1623", "kind": "pr-merged", "arg": "1623", "state": "live"}]
    rec = _rec({"item_id": "a", "state": "waiting", "wait": "pr-merged 1623"}, waits=w)
    rec["items"][0].update(attempts=7, settled_by={"agent": "x1", "at": NOW}, handed_back={"agent": "x1", "at": NOW})
    for state in ("satisfied", "dead"):
        d = rc.reconcile(rec, _probes(wait=lambda k, a, s=state: s))
        act = d.actions[0]
        assert (act["state"], act["attempts"], act["why"]) == ("delivered", 7, f"result-kept: wait {state}")
    rc.apply_actions(rec, d.actions)
    assert (rec["items"][0]["state"], rec["items"][0]["reason"]) == ("delivered", "result-kept: wait dead")
    other = _rec({"item_id": "a", "state": "waiting", "wait": "pr-merged 1623"}, waits=w)
    other["items"][0].update(settled_by={"agent": "x2", "at": NOW}, handed_back={"agent": "x1", "at": NOW})
    dead = rc.reconcile(other, _probes(wait=lambda k, a: "dead"))
    assert dead.actions[0]["why"] == "dead-wait"  # a later executor ended without a result: a real attempt


def test_waiting_satisfied_reopens_item_live_waits_and_dead_wait_requeues() -> None:
    w = [{"key": "pr-merged 7", "kind": "pr-merged", "arg": "7", "state": "live"}]
    rec = _rec({"item_id": "a", "state": "waiting", "wait": "pr-merged 7"}, waits=w)
    assert rc.reconcile(rec, _probes(wait=lambda k, a: "satisfied")).items == ["a"]
    live = rc.reconcile(rec, _probes(wait=lambda k, a: "live"))
    assert (live.outcome, live.waits, live.wake) == ("wait", ["pr-merged 7"], True)
    dead = rc.reconcile(rec, _probes(wait=lambda k, a: "dead"))
    assert dead.actions[0]["why"] == "dead-wait" and dead.actions[0]["attempts"] == 1 and dead.outcome == "continue"
    w[0]["producer"] = {"pid": 5, "deadline": NOW + 5}  # producer no longer lives: dead wait
    assert rc.reconcile(rec, _probes(pid_alive=lambda p: False)).actions[0]["why"] == "dead-wait"
    assert rc.reconcile(rec, _probes(pid_alive=lambda p: True)).outcome == "wait"


def test_wait_with_registered_wakeup_does_not_register_another() -> None:
    w = [{"key": "task t", "kind": "task", "arg": "t", "state": "live"}]
    rec = _rec({"item_id": "a", "state": "waiting", "wait": "task t"}, waits=w)
    rec["lease"]["wakeup"] = {"id": "w1", "at": NOW, "interval": 900}
    assert rc.reconcile(rec, _probes()).wake is False


def test_only_operator_waits_escalate_with_the_decision_list() -> None:
    w = [{"key": "operator merge", "kind": "operator", "arg": "merge", "state": "live"}]
    d = rc.reconcile(_rec({"item_id": "a", "state": "waiting", "wait": "operator merge"}, waits=w), _probes())
    assert (d.outcome, d.escalation, d.waits) == ("escalate", "scope-cost", ["operator merge"])
    w[0]["state"] = "satisfied"
    assert rc.reconcile(
        _rec({"item_id": "a", "state": "waiting", "wait": "operator merge"}, waits=w), _probes()
    ).items == ["a"]


def test_failed_item_is_retried_only_when_its_input_changed() -> None:
    same = _rec({"item_id": "a", "state": "failed", "input": "h1", "last_digest": "h1", "failure": "ci"})
    d = rc.reconcile(same, _probes())
    assert d.actions[0]["why"] == "unchanged-retry" and d.items == ["a"]  # unchanged input: ONE more attempt
    rc.apply_actions(same, d.actions)
    same["items"][0]["state"] = "failed"  # fails again with the same input
    d = rc.reconcile(same, _probes())
    assert d.actions[0]["state"] == "blocked" and d.outcome == "escalate"  # two attempts, unchanged: blocked
    changed = _rec({"item_id": "a", "state": "failed", "input": "h2", "last_digest": "h1"})
    d = rc.reconcile(changed, _probes())
    assert d.actions[0]["why"] == "input-changed" and d.items == ["a"]


def test_blocked_item_leaves_only_on_changed_input_and_dependents_are_blocked_by() -> None:
    rec = _rec(
        {"item_id": "a", "state": "blocked", "input": "x", "last_digest": "x"},
        {"item_id": "b", "after": ["a"]},
        {"item_id": "c"},
    )
    d = rc.reconcile(rec, _probes())
    assert d.items == ["c"] and d.actions == []
    rec["items"][2]["state"] = "done"
    d = rc.reconcile(rec, _probes())
    assert d.outcome == "escalate" and "b:blocked-by" in d.reason and "a:blocked" in d.reason
    rec["items"][0]["input"] = "y"  # changed input
    assert rc.reconcile(rec, _probes()).items == ["a"]


def test_invalid_dependencies_found_on_read_escalate_contradiction() -> None:
    rec = _rec({"item_id": "a"})
    rec["items"].append({"id": "b", "after": ["zz"], "scope": [], "state": "ready"})
    d = rc.reconcile(rec, _probes())
    assert (d.outcome, d.escalation) == ("escalate", "contradiction")
    rec["items"][1]["after"] = ["a"]
    rec["items"][0]["after"] = ["b"]
    assert rc.reconcile(rec, _probes()).escalation == "contradiction"


def test_no_ready_no_live_open_criteria_derives_items_else_escalates() -> None:
    rec = _rec({"item_id": "a", "state": "blocked"}, crit=[_crit("c1"), _crit("c2")])
    d = rc.reconcile(rec, _probes())
    assert (d.outcome, d.derive) == ("continue", ["c1", "c2"])
    rec["items"][0]["criteria"] = ["c1", "c2"]
    d = rc.reconcile(rec, _probes())
    assert d.outcome == "escalate" and "a:blocked" in d.reason


def test_all_items_done_verifies_the_goal_and_only_valid_evidence_closes_it() -> None:
    items = ({"item_id": "a", "state": "done"},)
    assert rc.reconcile(_rec(*items, crit=[_crit("c1")]), _probes()).outcome == "verify-goal"
    assert rc.reconcile(_rec(*items), _probes()).reason == "no criteria"
    met = _rec(*items, crit=[_crit("c1", "met")])
    assert rc.reconcile(met, _probes(evidence_valid=lambda c: True)).outcome == "close"
    stale = rc.reconcile(met, _probes(evidence_valid=lambda c: False))
    assert (stale.outcome, stale.derive) == ("verify-goal", ["c1"])
    superseded = _rec(*items, crit=[_crit("c1", "superseded")])
    assert rc.reconcile(superseded, _probes()).outcome == "close"  # superseded is a recorded exit, not narrowing


def test_stopped_goal_allows_every_stop() -> None:
    d = rc.reconcile(_rec({"item_id": "a"}, stopped=True), _probes())
    assert (d.outcome, d.refuse, d.reason) == ("wait", False, "operator-stop")


def test_stop_bound_refuses_one_unchanged_key_at_most_refusal_limit_times() -> None:
    rec = _rec({"item_id": "a"})
    first = rc.reconcile(rec, _probes())
    assert first.refuse and first.key
    rec["refusal"] = {"digest": first.digest, "key": first.key, "count": 1, "at": NOW}
    assert rc.reconcile(rec, _probes()).refuse  # the same key is refused again while under the limit
    assert rc.reconcile(rec, _probes(), stop_hook_active=True).refuse  # the native flag is no exemption
    rec["refusal"]["count"] = rc.REFUSAL_LIMIT
    second = rc.reconcile(rec, _probes())
    assert (second.refuse, second.stalled, second.wake, second.outcome) == (False, True, True, "continue")
    rec["refusal"]["at"] = NOW - rc.REFUSAL_RESET  # a key refused long ago counts afresh
    assert rc.reconcile(rec, _probes()).refuse
    rec["refusal"]["at"] = NOW
    rec["items"][0]["attempts"] = 1  # progress changes the key
    assert rc.reconcile(rec, _probes()).refuse
    rec["items"][0]["attempts"] = 0
    rec["lease"]["wakeup"] = {"id": "w", "at": NOW, "interval": 1}
    assert rc.reconcile(rec, _probes()).wake is False  # one wake-up id per goal, reused


def test_reconcile_is_pure() -> None:
    rec = _rec({"item_id": "a", "state": "running"}, {"item_id": "b"})
    before = json.dumps(rec, sort_keys=True)
    rc.reconcile(rec, _probes())
    assert json.dumps(rec, sort_keys=True) == before


def test_digest_is_at_most_15_lines() -> None:
    rec = _rec(*({"item_id": f"i{n}"} for n in range(40)), crit=[_crit(f"c{n}") for n in range(40)])
    lines = rc.digest(rec)
    assert 0 < len(lines) <= 15 and lines[0].startswith("goal g: the order")


# --- shadow ---------------------------------------------------------------------------------------------------


def _project(tmp_path: Path, plan_text: str = "- [ ] one\n- [ ] two\n") -> Path:
    (tmp_path / ".git").mkdir()
    auto = tmp_path / ".tmp" / "session" / "autonomy"
    auto.mkdir(parents=True)
    plan = tmp_path / "plan.md"
    plan.write_text(plan_text, encoding="utf-8")
    (auto / "active-plan").write_text(str(plan) + "\n", encoding="utf-8")
    (auto / "stop-state.json").write_text(json.dumps({"owner": "s1"}), encoding="utf-8")
    return tmp_path


def _log(root: Path) -> list[dict]:
    path = root / rc.LOG
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def test_shadow_stop_logs_a_comparison_and_writes_only_the_shadow_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IGX_GOAL_MODE", "shadow")
    root = _project(tmp_path)
    event = {"cwd": str(root), "session_id": "s1"}
    rc.shadow_stop(event, "block")
    rc.shadow_stop(event, "block")
    first, second = _log(root)
    assert first["agree"] is True and first["new"] == "block" and first["old"] == "block" and first["session"] == "s1"
    assert second["new"] == "block"  # the same key is refused up to REFUSAL_LIMIT times
    assert {"time", "reason", "goal"} <= set(first)
    assert (root / ".git" / "igx-goals-shadow").is_dir() and not (root / ".git" / "igx-goals").exists()


def test_shadow_stop_allows_a_session_that_does_not_own_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IGX_GOAL_MODE", "shadow")
    root = _project(tmp_path)
    rc.shadow_stop({"cwd": str(root), "session_id": "other"}, "allow")
    (line,) = _log(root)
    assert line["new"] == "allow" and line["agree"] is True and "does not own" in line["reason"]
    assert not (root / ".git" / "igx-goals-shadow").exists()
    (root / ".tmp/session/autonomy/stop-state.json").unlink()  # unbound plan: nobody's, like the old guard
    rc.shadow_stop({"cwd": str(root), "session_id": "s1"}, "allow")
    assert _log(root)[-1]["new"] == "allow"


@pytest.mark.parametrize("status", ["error", "aborted", "ABORTED"])
def test_shadow_stop_allows_a_failed_or_aborted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    monkeypatch.setenv("IGX_GOAL_MODE", "shadow")
    root = _project(tmp_path)
    rc.shadow_stop({"cwd": str(root), "session_id": "s1", "status": status}, "allow")
    (line,) = _log(root)
    assert line["new"] == "allow" and line["agree"] is True and "error or aborted" in line["reason"]
    rc.shadow_stop({"cwd": str(root), "session_id": "s1", "status": "completed"}, "block")
    assert _log(root)[-1]["new"] == "block"


def test_shadow_stop_logs_a_stop_that_cleared_the_plan_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_GOAL_MODE", "shadow")
    root = _project(tmp_path)
    event = {"cwd": str(root), "session_id": "s1"}
    captured = rc.capture_plan(event)
    assert captured
    (root / ".tmp/session/autonomy/active-plan").unlink()  # PLAN COMPLETE cleared the pointer
    rc.shadow_stop(event, "allow")
    assert _log(root) == []  # without the early capture nothing is logged
    rc.shadow_stop(event, "allow", captured)
    (line,) = _log(root)
    assert line["old"] == "allow" and "new" in line


@pytest.mark.parametrize("mode", ["off", "on"])
def test_shadow_stop_is_inactive_outside_shadow_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("IGX_GOAL_MODE", mode)
    root = _project(tmp_path)
    rc.shadow_stop({"cwd": str(root)}, "block")
    assert _log(root) == [] and not (root / ".git" / "igx-goals-shadow").exists()


def test_shadow_stop_without_a_plan_does_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_GOAL_MODE", "shadow")
    (tmp_path / ".git").mkdir()
    rc.shadow_stop({"cwd": str(tmp_path)}, "allow")
    assert _log(tmp_path) == []


def _hook_output(root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    (root / ".tmp/session/autonomy/stop-state.json").unlink(missing_ok=True)  # same old-guard state every run
    payload = {"hook_event_name": "Stop", "cwd": str(root), "last_assistant_message": "done for now"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    code = guard.hook()
    return code, capsys.readouterr().out


def test_shadow_path_never_changes_the_old_decision_even_when_the_new_code_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("IGX_GOAL_MODE", "shadow")
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    root = _project(tmp_path)
    monkeypatch.chdir(root)
    baseline = _hook_output(root, monkeypatch, capsys)
    assert json.loads(baseline[1])["decision"] == "block"
    for exc in (RuntimeError("boom"), KeyboardInterrupt(), SystemExit(3)):
        fake = types.ModuleType("igx_reconcile")

        def raising(event: dict, old: str, exc: BaseException = exc) -> None:
            raise exc

        fake.shadow_stop = raising  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "igx_reconcile", fake)
        assert _hook_output(root, monkeypatch, capsys)[0] == 0
        assert _hook_output(root, monkeypatch, capsys)[1] == baseline[1]
    monkeypatch.setitem(sys.modules, "igx_reconcile", None)  # import itself fails
    assert _hook_output(root, monkeypatch, capsys) == (0, baseline[1])
    monkeypatch.delitem(sys.modules, "igx_reconcile")


def test_old_guard_output_is_identical_with_shadow_off_and_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    root = _project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setenv("IGX_GOAL_MODE", "off")
    off = _hook_output(root, monkeypatch, capsys)
    monkeypatch.setenv("IGX_GOAL_MODE", "shadow")
    assert _hook_output(root, monkeypatch, capsys) == off
    assert len(_log(root)) == 1  # only the run with shadow active logged
