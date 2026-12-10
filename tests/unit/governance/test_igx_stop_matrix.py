# © Artur Czarnecki. All rights reserved.
"""Stop verification matrix through the real entry ``igx_stop_guard.hook()``.

Cases: no scheduler, waiting on CI, sub-agent finished (SubagentStop then Stop), producer process crashed, reservation
expired. For each: an active goal with a ready step is never ended silently, refusals for an unchanged state stay
bounded, the state after the bound is explicit and recoverable, no second watcher, no retry without progress.
"""

from __future__ import annotations

import io
import json
import sys
import time
import types
from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc
from scripts.hooks import igx_stop_guard as guard

DEAD_PID = 2**31 - 2  # no platform has such a process


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / ".git").mkdir()
    monkeypatch.delenv("IGX_GOAL_MODE", raising=False)
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.setenv("IGX_GOAL_DIR", str(tmp_path / ".git" / "igx-goals"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _gdir(root: Path) -> Path:
    return root / ".git" / "igx-goals"


def _goal(root: Path, gid: str, session: str, *items: dict, waits: list[dict] | None = None) -> None:
    rec = goal.new_record(gid, f"order of {gid}", session, [], time.time())
    for item in items:
        goal.set_item(rec, **item)
    rec["waits"] = waits or []
    goal.save(_gdir(root), rec)


def _rec(root: Path, gid: str = "g") -> dict:
    return goal.load(_gdir(root), gid)


def _stop(root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], **extra: object) -> dict:
    capsys.readouterr()
    payload = {"cwd": str(root), "session_id": "s1", **extra}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert guard.hook() == 0
    out = capsys.readouterr().out.strip()
    return json.loads(out) if out else {}


def _log(root: Path) -> list[dict]:
    path = root / ".tmp/session/autonomy/reconcile.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _table(root: Path) -> dict[str, dict]:
    return {r["id"]: r for r in goal._alloc(_gdir(root))["reservations"]}  # noqa: SLF001


def _reserve(root: Path, gid: str, item: str, scope: list[str], session: str = "s1", **kw: object) -> None:
    epoch = _rec(root, gid)["lease"]["epoch"]
    got = goal.reserve(
        _gdir(root),
        gid,
        item,
        session,
        epoch,
        ram_mb=1,
        disk_mb=1,
        scope=scope,
        free=(10**6, 10**6),
        **kw,  # type: ignore[arg-type]
    )
    assert got["admitted"]


# --- no scheduler available ---


def test_no_scheduler_ready_step_refuses_once_then_leaves_an_explicit_recoverable_goal(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(root, "g", "s1", {"item_id": "a", "title": "do a"})
    outs = [_stop(root, monkeypatch, capsys) for _ in range(4)]
    assert [bool(o) for o in outs] == [True, False, False, False]  # bounded: one refusal for an unchanged state
    assert "do a" in outs[0]["reason"]
    rec = _rec(root)
    assert rec["status"] == "active" and rec["stopped"] is False  # not closed, not done
    assert rec["recovery"]["reason"].startswith("ready work left after the refusal bound: a")
    assert rec["items"][0]["state"] == "ready" and rec["items"][0].get("attempts", 0) == 0  # no retry, no change
    assert any("ready work left" in line.get("recovery", "") for line in _log(root))  # the reason is logged
    assert goal.main(["status", "g"]) == 0
    assert "NEEDS RECOVERY: ready work left" in capsys.readouterr().out  # visible in igx_goal status
    # the next session (another id) is told at SessionStart and can pick the goal up
    start = rc.session_start({"cwd": str(root), "session_id": "s2", "source": "startup"})
    assert start is not None
    text = start["hookSpecificOutput"]["additionalContext"]
    assert "NEEDS RECOVERY" in text and "goal g" in text
    goal.set_item(rec, "a", state="done")  # progress clears the explicit state
    goal.save(_gdir(root), rec)
    assert _stop(root, monkeypatch, capsys) == {} and _rec(root)["recovery"] is None


def test_stop_hook_active_never_loops_and_still_records_the_recovery_state(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(root, "g", "s1", {"item_id": "a"})
    assert _stop(root, monkeypatch, capsys, stop_hook_active=True) == {}
    assert _rec(root)["recovery"]["reason"].startswith("ready work left")
    assert _stop(root, monkeypatch, capsys)["decision"] == "block"  # the first real refusal is still given
    assert _rec(root)["recovery"] is None  # refusing replaces the stranded state


def test_a_stopped_goal_is_never_marked_for_recovery(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(root, "g", "s1", {"item_id": "a"})
    goal.stop(_gdir(root), "g", "s1")
    assert _stop(root, monkeypatch, capsys) == {}
    assert _rec(root).get("recovery") is None


# --- waiting on CI ---


def _ci_goal(root: Path) -> None:
    wait = {"key": "checks 12", "kind": "checks", "arg": "12", "state": "live"}
    _goal(root, "g", "s1", {"item_id": "a", "state": "waiting", "wait": "checks 12"}, waits=[wait])


def test_waiting_on_ci_without_a_scheduler_asks_once_then_is_explicit_and_adds_no_second_watcher(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ci_goal(root)
    first = _stop(root, monkeypatch, capsys)
    assert "igx_goal wake" in first["reason"]  # the session is asked, once, to register ONE wake-up
    assert _stop(root, monkeypatch, capsys) == {}  # headless: it could not, so the second stop is allowed
    rec = _rec(root)
    assert rec["recovery"]["reason"] == "waiting on checks 12 and no scheduler wake-up is recorded"
    assert rec["status"] == "active" and rec["items"][0]["state"] == "waiting"
    capsys.readouterr()
    args = ["--session", "s1", "--epoch", "1"]
    assert goal.main(["wake", "g", "--job", "none", *args]) == 0  # "no scheduler tool": recorded explicitly
    assert _stop(root, monkeypatch, capsys) == {}
    assert _rec(root)["recovery"]["reason"].startswith("waiting on checks 12")  # none is still not a watcher
    assert goal.main(["wake", "g", "--job", "job-7", *args]) != 0  # one wake-up per goal: no duplicate registered
    assert goal.main(["wait", "g", "--kind", "checks", "--arg", "12", *args]) == 0  # same key: no second watcher
    assert len(_rec(root)["waits"]) == 1


def test_waiting_on_ci_with_a_registered_wakeup_is_neither_refused_nor_stranded(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ci_goal(root)
    assert goal.main(["wake", "g", "--job", "job-1", "--session", "s1", "--epoch", "1"]) == 0
    assert [_stop(root, monkeypatch, capsys) for _ in range(3)] == [{}, {}, {}]
    assert _rec(root)["recovery"] is None  # a real scheduler job will resume it


# --- sub-agent finished (SubagentStop, then Stop) ---


def _subagent_stop(root: Path, monkeypatch: pytest.MonkeyPatch, message: str, agent: str = "ag-1") -> None:
    monkeypatch.setattr(rc, "sweep", lambda payload: None)
    payload = {"session_id": "s1", "agent_id": agent, "cwd": str(root), "last_assistant_message": message}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert rc.main(["igx_reconcile.py", "subagent-stop"]) == 0


def _delegated(root: Path) -> None:
    producer = {"agent": "ag-1", "session": "s1", "deadline": time.time() + 3600}
    _goal(
        root, "g", "s1",
        {"item_id": "a", "title": "delegated", "state": "running", "producer": producer, "scope": ["x"]},
        {"item_id": "b", "title": "next step", "after": ["a"], "scope": ["y"]},
    )  # fmt: skip
    _reserve(root, "g", "a", ["x"])


def test_step_delegated_to_a_running_subagent_is_not_requeued_nor_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _delegated(root)
    first = _stop(root, monkeypatch, capsys)  # its completion notice may be lost: the wait needs a wake path, once
    assert first["decision"] == "block" and "wake-up" in first["reason"] and "sub-agent ag-1" in first["reason"]
    assert [_stop(root, monkeypatch, capsys) for _ in range(3)] == [{}, {}, {}]  # it is running: nothing to start
    item = _rec(root)["items"][0]
    assert (item["state"], item.get("attempts", 0), "producer" in item) == ("running", 0, True)  # not ``ready``
    assert "g/a" in _table(root)
    assert _rec(root)["recovery"]["reason"] == "waiting on a and no scheduler wake-up is recorded"  # stated, not hidden


def test_subagent_done_settles_the_item_then_stop_continues_with_the_next_step(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _delegated(root)
    assert "wake-up" in _stop(root, monkeypatch, capsys)["reason"]
    assert _stop(root, monkeypatch, capsys) == {}
    _subagent_stop(root, monkeypatch, "work finished\nDONE: PR #1 @ abc")
    rec = _rec(root)
    assert rec["items"][0]["state"] == "done" and "producer" not in rec["items"][0]
    assert "g/a" not in _table(root)  # released by the hand-back
    out = _stop(root, monkeypatch, capsys)
    assert out["decision"] == "block" and "next step" in out["reason"]  # the dependent step is the ready work
    assert [bool(_stop(root, monkeypatch, capsys)) for _ in range(2)] == [False, False]  # bounded
    assert _rec(root)["recovery"]["reason"].startswith("ready work left")


def test_subagent_that_handed_nothing_back_is_requeued_only_once_nothing_shows_it_works(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _delegated(root)
    _subagent_stop(root, monkeypatch, "")  # a turn ended without a hand-back: it may still wait for its own command
    item = _rec(root)["items"][0]
    assert (item["state"], item.get("attempts", 0)) == ("running", 0) and "g/a" in _table(root)
    assert item["producer"]["unreported"]
    late = time.time() + goal.STALL_WINDOW + 5  # nothing was heard of it since: the step is taken back
    monkeypatch.setattr(sys.modules["igx_reconcile"], "time", types.SimpleNamespace(time=lambda: late))
    out = _stop(root, monkeypatch, capsys)
    assert out["decision"] == "block" and "delegated" in out["reason"] and "no-report" in out["reason"]
    item = _rec(root)["items"][0]
    assert (item["state"], item["attempts"]) == ("ready", 1) and "g/a" not in _table(root)


# --- producer process crashed ---


def test_crashed_producer_is_requeued_once_its_reservation_freed_and_no_retry_without_progress(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    producer = {"pid": DEAD_PID, "deadline": time.time() + 3600}
    _goal(root, "g", "s1", {"item_id": "a", "title": "build", "state": "running", "producer": producer, "scope": ["x"]})
    _reserve(root, "g", "a", ["x"], pid=DEAD_PID, started=True)
    first = _stop(root, monkeypatch, capsys)
    assert first["decision"] == "block" and "build" in first["reason"]
    assert "g/a" not in _table(root)  # reclaimed
    item = _rec(root)["items"][0]
    assert (item["state"], item["attempts"]) == ("ready", 1)
    assert [bool(_stop(root, monkeypatch, capsys)) for _ in range(3)] == [False, False, False]
    item = _rec(root)["items"][0]
    assert (item["state"], item["attempts"]) == ("ready", 1)  # no retry and no attempt without progress
    assert _rec(root)["recovery"]["reason"].startswith("ready work left") and _rec(root)["status"] == "active"
    reclaimed = [line for line in _log(root) if "reclaimed" in line]
    assert reclaimed and reclaimed[0]["reclaimed"][0]["id"] == "g/a"


# --- reservation expired ---


def test_expired_reservation_of_another_goal_no_longer_starves_this_goal(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(root, "holder", "other", {"item_id": "x", "scope": ["src"]})
    _reserve(root, "holder", "x", ["src"], "other", now=time.time())  # reserved, the start never happened
    _goal(root, "g", "s1", {"item_id": "y", "title": "needs src", "scope": ["src/a"]})
    out = _stop(root, monkeypatch, capsys)  # starved by the reservation: the wait needs a wake path, asked for once
    assert out["decision"] == "block" and "wake-up" in out["reason"] and "resources" in out["reason"]
    assert _stop(root, monkeypatch, capsys) == {}
    assert _rec(root)["recovery"]["reason"] == "ready work waits for resources and no wake-up runs it"
    assert "holder/x" in _table(root)
    late = time.time() + goal.RESERVE_TTL + 5
    monkeypatch.setattr(
        sys.modules["igx_reconcile"], "time", types.SimpleNamespace(time=lambda: late)
    )  # the hook's own module copy
    out = _stop(root, monkeypatch, capsys)  # the deadline passed: reclaimed, the work can start
    assert out["decision"] == "block" and "needs src" in out["reason"]
    assert "holder/x" not in _table(root)
    assert _rec(root)["recovery"] is None
    assert [bool(_stop(root, monkeypatch, capsys)) for _ in range(2)] == [False, False]
