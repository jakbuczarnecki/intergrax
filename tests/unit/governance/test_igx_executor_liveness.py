"""Executor liveness, starvation and automatic recovery: existence of a process, life of a session and progress of
the work are three different facts.

Every scenario runs through the real hook entries (Stop, SubagentStop, SessionStart) on the host layout the
work-conserving scheduler observes; none needs an Operator message to regain capacity. An executor's ``DONE``, a
recovered result and a replayed lost ``SubagentStop`` all end in ``delivered``: only the orchestrator's acceptance
makes an item ``done``.
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from scripts.hooks import igx_bounded as bounded
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc
from scripts.hooks import igx_stop_guard as guard

CLI = "11111111-2222-3333-4444-555555555555"
HOST = "local_aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
OTHER = "99999999-8888-7777-6666-555555555555"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    conf = tmp_path / "profile" / "code"
    for session in (CLI, OTHER):  # both sessions are observable
        (conf / "projects" / "proj").mkdir(parents=True, exist_ok=True)
        (conf / "projects" / "proj" / f"{session}.jsonl").write_text("{}\n", encoding="utf-8")
    for name in ("IGX_GOAL_MODE", "IGX_HOOKS", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_HOST_SESSION_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("IGX_GOAL_DIR", str(root / ".git" / "igx-goals"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(conf))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for mod in (goal, sys.modules.get("igx_goal")):
        if mod is not None:
            monkeypatch.setattr(mod, "_ALIASES", {})
    monkeypatch.setattr(rc, "sweep", lambda payload: None)
    real = rc.local_probes  # CI and merges answer nothing during a test: those waits stay live
    monkeypatch.setattr(
        rc, "local_probes", lambda g, n=None, free=None: dataclasses.replace(real(g, n, free), wait=lambda k, a: "live")
    )
    monkeypatch.chdir(root)
    return root


def _gdir(root: Path) -> Path:
    return root / ".git" / "igx-goals"


def _goal(root: Path, gid: str, *items: dict, owner: str = CLI, wake: bool = True) -> None:
    rec = goal.new_record(gid, f"order of {gid}", owner, [], time.time())
    for item in items:
        goal.set_item(rec, **item)
    if wake:  # the goal's one scheduled wake-up: the turn that notices an executor which notifies nobody
        goal.set_wakeup(rec, "job-1", time.time(), 900)
    goal.save(_gdir(root), rec)


def _items(n: int, start: int = 1, **kw: object) -> list[dict]:
    ks = range(start, start + n)
    return [{"item_id": f"T-{k:02d}", "title": f"task {k}", "scope": [f"area/{k}"], **kw} for k in ks]


def _rec(root: Path, gid: str = "g") -> dict:
    return goal.load(_gdir(root), gid)


def _item(root: Path, item: str, gid: str = "g") -> dict:
    return next(i for i in _rec(root, gid)["items"] if i["id"] == item)


def _state(root: Path, gid: str = "g") -> dict[str, str]:
    return {i["id"]: i["state"] for i in _rec(root, gid)["items"]}


def _table(root: Path) -> set[str]:
    return {r["id"] for r in goal._alloc(_gdir(root))["reservations"]}  # noqa: SLF001


def _reserve(root: Path, gid: str, item: str, scope: list[str], at: float | None = None) -> None:
    rec = _rec(root, gid)
    lease = rec["lease"]
    out = goal.reserve(
        _gdir(root), gid, item, lease["owner"], lease["epoch"],
        ram_mb=1, disk_mb=1, scope=scope, free=(10**6, 10**6), now=time.time() if at is None else at,
    )  # fmt: skip
    assert out["admitted"]


def _sub(session: str = CLI) -> Path:
    path = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / session / "subagents"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _line(role: str, text: str) -> str:
    hand_back = {"type": "tool_use", "name": rc.HAND_BACK_TOOL, "input": {"message": text}}
    content = [{"type": "text", "text": "Reporting."}, hand_back] if role == "assistant" else text
    return json.dumps({"type": role, "message": {"role": role, "content": content}}) + "\n"


def _agent(aid: str, item: str, tree: Path | str = "", session: str = CLI) -> None:
    meta = {"agentType": "igx-implementer", "description": f"implement {item}", "worktreePath": str(tree)}
    (_sub(session) / f"agent-{aid}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (_sub(session) / f"agent-{aid}.jsonl").write_text(_line("user", f"Item: {item}\nDo the work."), encoding="utf-8")


def _silent(aid: str, seconds: float, session: str = CLI) -> None:
    """The executor's host record and transcript last moved ``seconds`` ago."""
    old = time.time() - seconds
    for name in (f"agent-{aid}.meta.json", f"agent-{aid}.jsonl"):
        os.utime(_sub(session) / name, (old, old))


def _finish(aid: str, tail: str | None = "DONE: PR #1", resumed: bool = False) -> None:
    """The host marks the executor finished; ``tail`` is its hand-back (``None``: it ended without one)."""
    meta = _sub() / f"agent-{aid}.meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text(encoding="utf-8")), "finished": True}), encoding="utf-8")
    text = [{"type": "text", "text": "out of turns"}]
    plain = {"type": "assistant", "message": {"role": "assistant", "content": text}}
    with meta.with_name(f"agent-{aid}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_line("user", "Continue from your worktree.") if resumed else "")
        handle.write(_line("assistant", tail) if tail else json.dumps(plain) + "\n")


def _command(tree: Path, beat: float = 0.0, state: str = "running") -> Path:
    """A bounded command recorded in the executor's worktree; its wrapper last wrote the record ``beat`` s ago."""
    tasks = tree / bounded.TASK_DIR
    tasks.mkdir(parents=True, exist_ok=True)
    record = tasks / "suite.task.json"
    record.write_text(json.dumps({"name": "suite", "state": state}), encoding="utf-8")
    os.utime(record, (time.time() - beat, time.time() - beat))
    return record


def _stop(root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], session: str = CLI) -> str:
    capsys.readouterr()
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"cwd": str(root), "session_id": session})))
    assert guard.hook() == 0
    out = capsys.readouterr().out.strip()
    return json.loads(out).get("reason", "") if out else ""


def _subagent_stop(root: Path, aid: str, message: str = "report\nDONE: PR #1") -> list[str]:
    return rc.settle_agent({"session_id": CLI, "agent_id": aid, "cwd": str(root), "last_assistant_message": message})


def _accept(root: Path, item: str, gid: str = "g") -> None:
    """The orchestrator verified and published the delivery: the only way an item becomes ``done``."""
    rec = _rec(root, gid)
    goal.set_item(rec, item, state="done")
    goal.save(_gdir(root), rec)


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _Process:
    """A command that never exits by itself; every wait advances the clock by the time waited."""

    def __init__(self, clock: _Clock, ends_at: float | None = None) -> None:
        self.clock, self.ends_at = clock, ends_at

    def wait(self, timeout: float) -> int:
        if self.ends_at is not None and self.clock.t + timeout >= self.ends_at:
            self.clock.t = self.ends_at
            return 0
        self.clock.t += timeout
        raise subprocess.TimeoutExpired("cmd", timeout)


def _wait(process: _Process, clock: _Clock, limit: float, stall: float, sample: object) -> tuple[int | None, str]:
    return bounded._wait(process, limit, stall, sample, lambda: None, clock=clock, interval=30.0)  # noqa: SLF001


# --- 1. six executors, one deadlocked: detected, slot recovered, result recovered as DELIVERED -------------------


def test_1_a_deadlocked_executor_is_detected_its_slot_refilled_and_its_recovered_result_is_delivered_not_done(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _goal(env, "g", *_items(7), {"item_id": "T-08", "title": "after three", "after": ["T-03"], "scope": ["area/8"]})
    for k in range(1, 7):
        _agent(f"a{k}", f"T-{k:02d}", tmp_path / f"wt{k}")
    assert _stop(env, monkeypatch, capsys) == ""  # six live executors, no free slot
    _reserve(env, "g", "T-03", ["area/3"])
    _silent("a3", rc.AGENT_IDLE + 60)  # exists, its session lives, but it makes no progress and notifies nobody
    reason = _stop(env, monkeypatch, capsys)  # the goal's wake-up turn ends: no Operator message
    item = _item(env, "T-03")
    assert (item["state"], item["attempts"], "producer" in item) == ("ready", 1, False)
    assert item["recover"]["agent"] == "a3" and item["recover"]["worktree"] == str(tmp_path / "wt3")
    assert "g/T-03" not in _table(env)  # its scope is free again
    assert [_state(env)[f"T-{k:02d}"] for k in (1, 2, 4, 5, 6)] == ["running"] * 5  # the working five are untouched
    assert "Dispatch now (1 ready, 1 free executor slot(s))" in reason and "T-03" in reason  # the slot is refilled
    assert str(tmp_path / "wt3") in reason and "do not start the step over" in reason  # its work is continued
    assert _rec(env)["schedule"]["queued"] == ["T-07"]
    _finish("a3", resumed=True)  # the orchestrator resumed it from its worktree; it hands back
    assert _subagent_stop(env, "a3") == ["g/T-03"]
    item = _item(env, "T-03")
    assert item["state"] == "delivered" and "recover" not in item  # never done by the executor's own word
    reason = _stop(env, monkeypatch, capsys)
    assert "verify and accept" in reason and "T-03" in reason
    sched = _rec(env)["schedule"]
    assert "T-08" not in sched["ready"] + sched["dispatch"] + sched["queued"]  # a delivery unblocks no dependent
    _accept(env, "T-03")
    _stop(env, monkeypatch, capsys)
    sched = _rec(env)["schedule"]
    assert "T-08" in json.dumps([sched["dispatch"], sched["queued"]])  # acceptance, not delivery, unblocks it


# --- 2. the process exists but makes no progress ------------------------------------------------------------------


def test_2_a_command_that_exists_without_progress_is_ended_before_its_limit() -> None:
    clock = _Clock()
    code, why = _wait(_Process(clock), clock, limit=7200, stall=1200, sample=lambda: (3.0, 512))
    assert (code, why) == (None, "stalled")
    assert 1200 <= clock.t < 1300  # at the stall window, not two hours later


def test_2_a_real_idle_process_tree_is_ended_with_a_stalled_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bounded, "SAMPLE_S", 0.5, raising=False)
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    began = time.monotonic()
    code = bounded.main(
        ["run", "--name", "idle", "--limit", "40", "--stall", "3", "--dir", str(tmp_path), "--", *sleeper]
    )
    record = json.loads((tmp_path / "idle.task.json").read_text(encoding="utf-8"))
    assert (code, record["state"]) == (124, "timeout") and "stalled" in record.get("note", "")
    assert time.monotonic() - began < 30


# --- 3. a sub-agent ends its turn without a report ----------------------------------------------------------------


def test_3_a_turn_that_ends_while_its_own_command_works_settles_nothing(env: Path, tmp_path: Path) -> None:
    _goal(env, "g", *_items(1))
    _agent("a1", "T-01", tmp_path / "wt1")
    rc.settle_agent({"session_id": CLI, "agent_id": "zz", "cwd": str(env)})  # any event: the executor is bound
    assert _state(env)["T-01"] == "running"
    _reserve(env, "g", "T-01", ["area/1"])
    _command(tmp_path / "wt1")
    for _ in range(4):  # the host fires SubagentStop at every turn end, while the executor waits for its command
        assert _subagent_stop(env, "a1", "started the tests, waiting for them") == []
    item = _item(env, "T-01")
    assert (item["state"], item.get("attempts", 0), item["producer"]["agent"]) == ("running", 0, "a1")
    assert _table(env) == {"g/T-01"}  # its scope is held
    _finish("a1")
    assert _subagent_stop(env, "a1") == ["g/T-01"] and _state(env)["T-01"] == "delivered"
    assert _table(env) == set()


def test_3_an_executor_that_ended_without_a_report_is_requeued_with_its_work_named(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _goal(env, "g", *_items(1))
    _agent("a1", "T-01", tmp_path / "wt1")
    assert _stop(env, monkeypatch, capsys) == ""
    _command(tmp_path / "wt1", state="timeout")  # its command ended too: nothing of it works any more
    _finish("a1", tail=None)
    reason = _stop(env, monkeypatch, capsys)
    item = _item(env, "T-01")
    assert (item["state"], item["attempts"], item["recover"]["agent"]) == ("ready", 1, "a1")
    assert "T-01" in reason and str(tmp_path / "wt1") in reason and "a1" in reason


# --- 4. the SubagentStop event is lost ----------------------------------------------------------------------------


def test_4_a_replayed_lost_subagent_stop_ends_in_delivered_and_never_starts_the_dependent(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(1), {"item_id": "T-02", "title": "next", "after": ["T-01"], "scope": ["area/2"]})
    _agent("a1", "T-01")
    assert _stop(env, monkeypatch, capsys) == ""
    _reserve(env, "g", "T-01", ["area/1"])
    _finish("a1")  # no SubagentStop ever arrives; the wake-up turn (or any Stop) replays it from the host record
    reason = _stop(env, monkeypatch, capsys)
    assert _state(env) == {"T-01": "delivered", "T-02": "ready"} and "g/T-01" not in _table(env)
    assert "verify and accept" in reason and "T-01" in reason and "Dispatch now" not in reason
    assert _subagent_stop(env, "a1") == []  # the late notice settles nothing a second time
    assert _state(env)["T-01"] == "delivered"


def test_4_a_lost_blocked_report_is_recovered_too(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(1))
    _agent("a1", "T-01")
    _stop(env, monkeypatch, capsys)
    _finish("a1", "BLOCKED: needs a decision")
    _stop(env, monkeypatch, capsys)
    assert _state(env)["T-01"] == "blocked"


def test_4_a_specification_task_is_not_closed_before_its_acceptance(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", {"item_id": "T-01", "title": "task 1", "spec_task": "T-01", "criteria": ["T-01:acc"]})
    rec = _rec(env)
    rec["acceptance"] = [{"id": "T-01:acc", "text": "the suite passes", "state": "open"}]
    goal.save(_gdir(env), rec)
    _agent("a1", "T-01")
    _stop(env, monkeypatch, capsys)
    _finish("a1")
    assert _subagent_stop(env, "a1") == ["g/T-01"]  # the executor says DONE
    for _ in range(4):  # however often the session stops: delivered work is asked for, then left visible
        _stop(env, monkeypatch, capsys)
    rec = _rec(env)
    assert rec["items"][0]["state"] == "delivered" and rec["status"] == "active"
    assert rec["acceptance"][0]["state"] == "open" and rec["schedule"]["accept"] == ["T-01"]


# --- 5./6. waits on CI, a merge and the Operator next to ready work -----------------------------------------------


CI_SHA = "abc1230000000000000000000000000000000000"  # a CI wait names the commit its probe reads (K12)


def _waiting(root: Path, gid: str = "g") -> None:
    """Three items wait on CI, on a merge and on the Operator (an Operator-class PR)."""
    rec = _rec(root, gid)
    for item, kind, arg in (("ci", "checks", CI_SHA), ("merge", "pr-merged", "12"), ("hooks", "operator", "pr 13")):
        goal.set_wait(rec, kind, arg)
        goal.set_item(rec, item, title=f"waits on {kind}", state="waiting", wait=f"{kind} {arg}", scope=[f"w/{item}"])
    goal.save(_gdir(root), rec)


def test_5_a_ready_item_starts_when_a_slot_frees_while_others_wait_on_ci_a_merge_and_the_operator(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(7))
    _waiting(env)
    for k in range(1, 7):
        _agent(f"a{k}", f"T-{k:02d}")
    assert _stop(env, monkeypatch, capsys) == ""  # every slot works; T-07 is queued, three items wait
    assert _rec(env)["schedule"]["queued"] == ["T-07"]
    _finish("a2")
    assert _subagent_stop(env, "a2") == ["g/T-02"]  # the event that frees a slot
    reason = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (1 ready, 1 free executor slot(s))" in reason and "T-07" in reason
    state = _state(env)
    assert (state["ci"], state["merge"], state["hooks"], state["T-02"]) == ("waiting",) * 3 + ("delivered",)


def test_5_every_wait_has_a_cause_a_producer_and_a_wake_path(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(1), wake=False)
    _waiting(env)
    _agent("a1", "T-01")
    reason = _stop(env, monkeypatch, capsys)  # nothing is certain to signal any of this: one wake-up is asked for
    assert "has no wake-up" in reason and "T-01 on executor (sub-agent a1)" in reason
    assert _stop(env, monkeypatch, capsys) == ""  # once, not at every stop
    rec = _rec(env)
    goal.set_wakeup(rec, "job-7", time.time(), 900)
    goal.save(_gdir(env), rec)
    assert _stop(env, monkeypatch, capsys) == ""
    sched = _rec(env)["schedule"]
    assert sched["wake"] == "job-7"
    assert [(w["item"], w["on"], w["signalled"]) for w in sched["waiting"]] == [
        ("T-01", "executor", False),
        ("ci", f"checks {CI_SHA}", False),
        ("merge", "pr-merged 12", False),
        ("hooks", "operator pr 13", False),
    ]
    assert all(w["producer"] for w in sched["waiting"])


# --- 7. two campaigns sharing slots and resources -----------------------------------------------------------------


def test_7_a_slot_freed_by_a_deadlocked_executor_of_one_campaign_is_taken_once_across_both(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "one", *_items(6))
    _goal(env, "two", *[{**i, "scope": [f"other/{n}"]} for n, i in enumerate(_items(1, start=7))])
    for k in range(1, 7):
        _agent(f"a{k}", f"T-{k:02d}")
    assert _stop(env, monkeypatch, capsys) == ""  # one pool: campaign two's ready item waits for a slot
    assert _rec(env, "two")["schedule"]["queued"] == ["T-07"]
    _silent("a4", rc.AGENT_IDLE + 60)
    reason = _stop(env, monkeypatch, capsys)
    assert _state(env, "one")["T-04"] == "ready"
    one, two = _rec(env, "one")["schedule"], _rec(env, "two")["schedule"]
    assert len(one["dispatch"]) + len(two["dispatch"]) == 1  # one slot freed, one start: never seven executors
    assert len(one["queued"]) + len(two["queued"]) == 1 and "1 free executor slot(s))" in reason


def test_7_one_campaign_never_takes_the_scope_another_live_campaign_still_works_in(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    past = time.time() - goal.RESERVE_TTL - 600  # on its deadline alone the other campaign's start "expired"
    _goal(env, "one", {"item_id": "y", "title": "mine", "scope": ["src/a"]})
    _goal(env, "two", {"item_id": "x", "title": "theirs", "scope": ["src"]}, owner=OTHER)
    _reserve(env, "two", "x", ["src"], at=past)  # handed to an executor that works without a pid
    _stop(env, monkeypatch, capsys)  # a Stop of campaign one is no verdict on campaign two's executors
    assert _table(env) == {"two/x"}
    assert _rec(env, "one")["schedule"]["resource_refusals"] == ["y"]
    _stop(env, monkeypatch, capsys, session=OTHER)  # its own campaign settles it ...
    sched = _rec(env, "two")["schedule"]  # ... as stale: no executor of its own holds it
    assert (_table(env), sched["stale_reservations"], sched["dispatch"]) == (set(), ["two/x"], ["x"])


def test_7_hard_facts_about_another_campaign_are_still_acted_on(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    past = time.time() - goal.LEASE_LIMIT - goal.RESERVE_TTL - 600
    _goal(env, "one", {"item_id": "y", "title": "mine", "scope": ["src/a"]})
    _goal(env, "gone", {"item_id": "x", "title": "theirs", "scope": ["src"]}, owner="session-that-left", wake=False)
    rec = _rec(env, "gone")
    rec["lease"]["heartbeat"] = past  # its session left no sign of life
    goal.save(_gdir(env), rec)
    _reserve(env, "gone", "x", ["src"], at=past)
    assert "Dispatch now (1 ready" in _stop(env, monkeypatch, capsys) and _table(env) == set()


# --- 8. a valid long-running test must not be ended early --------------------------------------------------------


def test_8_a_long_test_that_works_silently_runs_to_its_own_end() -> None:
    clock = _Clock()
    work = lambda: (clock.t * 0.9, 512)  # noqa: E731 - processor time grows, no output for three hours
    assert _wait(_Process(clock, ends_at=10800), clock, limit=14400, stall=1200, sample=work) == (0, "")


def test_8_a_long_test_that_only_prints_runs_to_its_own_end_and_the_limit_still_holds() -> None:
    clock = _Clock()
    prints = lambda: (1.0, int(clock.t))  # noqa: E731
    assert _wait(_Process(clock, ends_at=10800), clock, limit=14400, stall=1200, sample=prints) == (0, "")
    clock = _Clock()
    assert _wait(_Process(clock), clock, limit=3600, stall=1200, sample=prints) == (None, "limit")
    clock = _Clock()  # a host without a processor figure: nothing is ever judged stalled
    assert _wait(_Process(clock), clock, limit=3600, stall=1200, sample=lambda: None) == (None, "limit")


def test_8_an_executor_waiting_for_its_long_test_is_live_until_the_test_itself_stops_working(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _goal(env, "g", *_items(2))
    _agent("a1", "T-01", tmp_path / "wt1")
    _agent("a2", "T-02", tmp_path / "wt2")
    assert _stop(env, monkeypatch, capsys) == ""
    for aid in ("a1", "a2"):
        _silent(aid, 3 * rc.AGENT_IDLE)  # both transcripts are silent for three idle windows
    record = _command(tmp_path / "wt1", beat=40)  # a1 waits for a test whose wrapper still reports progress
    reason = _stop(env, monkeypatch, capsys)
    state = _state(env)
    assert (state["T-01"], _item(env, "T-01").get("attempts", 0)) == ("running", 0)  # a long test is no deadlock
    assert state["T-02"] == "ready" and "T-02" in reason and "T-01" not in reason  # silence without work is one
    old = time.time() - rc.TASK_BEAT - 60
    os.utime(record, (old, old))  # the wrapper died with its command: the record no longer moves
    assert "T-01" in _stop(env, monkeypatch, capsys) and _state(env)["T-01"] == "ready"


# --- 9. compaction and session restart keep ownership and never duplicate executors ------------------------------


def test_9_resume_after_compaction_and_restart_keeps_the_owner_and_starts_no_second_executor(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reg = Path(os.environ["CLAUDE_CONFIG_DIR"]).parent / "desktop" / "claude-code-sessions" / "a" / "b"
    reg.mkdir(parents=True)
    (reg / f"{HOST}.json").write_text(json.dumps({"sessionId": HOST, "cliSessionId": CLI}), encoding="utf-8")
    _goal(env, "g", *_items(3), owner=HOST)  # opened under the desktop id; the hooks send the CLI id
    _agent("a1", "T-01")
    _agent("a2", "T-02")
    assert "Dispatch now (1 ready, 4 free executor slot(s))" in _stop(env, monkeypatch, capsys)
    before = _rec(env)
    for source in ("compact", "resume"):  # the context is gone, then the session is restarted
        start = rc.session_start({"cwd": str(env), "session_id": CLI, "source": source})
        assert "schedule: active 2" in start["hookSpecificOutput"]["additionalContext"]
        reason = _stop(env, monkeypatch, capsys)
        assert "T-01" not in reason and "T-02" not in reason  # what runs is never dispatched a second time
        after = _rec(env)
        assert (after["lease"]["owner"], after["lease"]["epoch"]) == (HOST, before["lease"]["epoch"])
        assert [i["producer"]["agent"] for i in after["items"][:2]] == ["a1", "a2"]
        assert (len(after["schedule"]["active"]), after["schedule"]["free_slots"]) == (2, 4)


def test_9_a_restart_under_a_new_session_id_keeps_the_owner_and_requeues_the_lost_executors_once(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    new = "22222222-3333-4444-5555-666666666666"
    reg = Path(os.environ["CLAUDE_CONFIG_DIR"]).parent / "desktop" / "claude-code-sessions" / "a" / "b"
    reg.mkdir(parents=True)
    (reg / f"{HOST}.json").write_text(json.dumps({"sessionId": HOST, "cliSessionId": CLI}), encoding="utf-8")
    _goal(env, "g", *_items(2), owner=HOST)
    _agent("a1", "T-01")
    _agent("a2", "T-02")
    assert _stop(env, monkeypatch, capsys) == ""
    before = _rec(env)
    # the process is restarted: the desktop session now runs under another CLI id, its executors died with the old one
    (reg / f"{HOST}.json").write_text(json.dumps({"sessionId": HOST, "cliSessionId": new}), encoding="utf-8")
    (Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / f"{new}.jsonl").write_text("{}\n", encoding="utf-8")
    for mod in (goal, sys.modules.get("igx_goal")):
        if mod is not None:
            monkeypatch.setattr(mod, "_ALIASES", {})
    start = rc.session_start({"cwd": str(env), "session_id": new, "source": "resume"})
    assert "goal g" in start["hookSpecificOutput"]["additionalContext"]
    assert _stop(env, monkeypatch, capsys, session=new) == ""  # inside the launch grace: nothing is started twice
    after = _rec(env)
    assert (after["lease"]["owner"], after["lease"]["epoch"]) == (HOST, before["lease"]["epoch"])  # no takeover
    assert _state(env) == {"T-01": "running", "T-02": "running"}
    rec = _rec(env)
    for item in rec["items"]:
        item["producer"]["since"] -= rc.LAUNCH_GRACE + 60  # the grace passed and the new session shows no executor
    goal.save(_gdir(env), rec)
    reason = _stop(env, monkeypatch, capsys, session=new)
    assert "Dispatch now (2 ready" in reason
    assert [(i["state"], i["attempts"]) for i in _rec(env)["items"]] == [("ready", 1), ("ready", 1)]
    _stop(env, monkeypatch, capsys, session=new)
    assert [i["attempts"] for i in _rec(env)["items"]] == [1, 1]  # requeued once, not on every turn


# --- acceptance is a gate: an executor-run item becomes done only from delivered ----------------------------------


def _item_cli(root: Path, item: str, state: str) -> int:
    lease = _rec(root)["lease"]
    fence = ["--session", lease["owner"], "--epoch", str(lease["epoch"])]
    return goal.main(["item", "g", "--id", item, "--state", state, *fence])


def test_acceptance_done_is_refused_for_an_executor_run_item_that_is_not_delivered(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(3))
    _agent("a1", "T-01")
    _agent("a2", "T-02")
    assert _stop(env, monkeypatch, capsys)  # T-03 is left for the orchestrator
    assert _state(env)["T-01"] == "running"
    assert _item_cli(env, "T-01", "done") == goal.REFUSED  # an executor never accepts its own running item ...
    assert _item_cli(env, "T-01", "delivered") == goal.REFUSED  # ... nor delivers it without a hand-back
    assert _state(env)["T-01"] == "running" and "producer" in _item(env, "T-01")
    _finish("a2", tail=None)
    _stop(env, monkeypatch, capsys)  # it ended without a result: requeued
    assert (_state(env)["T-02"], _item(env, "T-02")["recover"]["agent"]) == ("ready", "a2")
    assert _item_cli(env, "T-02", "done") == goal.REFUSED  # ready -> done: refused
    assert _item_cli(env, "T-02", "delivered") == goal.REFUSED  # ready -> delivered: no hand-back, refused
    assert _state(env)["T-02"] == "ready"
    _finish("a1")
    assert _subagent_stop(env, "a1") == ["g/T-01"]
    assert _state(env)["T-01"] == "delivered"
    assert _item_cli(env, "T-01", "done") == goal.OK  # delivered -> done: accepted
    assert _state(env)["T-01"] == "done"
    assert _item_cli(env, "T-03", "done") == goal.OK  # a step no executor ran is the orchestrator's own
    capsys.readouterr()


def test_an_executor_requeued_on_its_deadline_alone_is_continued_not_redone(env: Path) -> None:
    _goal(env, "g", *_items(1))
    rec = _rec(env)
    goal.set_item(rec, "T-01", state="running", producer={"agent": "a1", "session": CLI, "deadline": 1.0})
    decision = rc.reconcile(rec, rc.Probes(now=time.time()))  # no host view: only its deadline speaks
    rc.apply_actions(rec, decision.actions)
    item = rec["items"][0]
    assert (item["state"], item["recover"]["agent"]) == ("ready", "a1")


# --- 10. evidence-driven recovery (R9): a wait, a lost hand-back and a real ineffective attempt are told apart ------


def _bg(aid: str, task: str) -> None:
    """The host moved a command of the executor to the background: its task notification resumes the executor."""
    started = f"Command running in background with ID: {task}. Output is being written to: out/{task}.output"
    line = {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": started}]}}
    with (_sub() / f"agent-{aid}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")


def _bg_done(aid: str, task: str) -> None:
    note = f"<task-notification>\n<task-id>{task}</task-id>\n<status>completed</status>\n</task-notification>"
    with (_sub() / f"agent-{aid}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_line("user", note))


def _bound(env: Path, tmp_path: Path, attempts: int = 0) -> None:
    _goal(env, "g", *_items(1))
    if attempts:
        rec = _rec(env)
        rec["items"][0]["attempts"] = attempts
        goal.save(_gdir(env), rec)
    _agent("a1", "T-01", tmp_path / "wt1")
    rc.settle_agent({"session_id": CLI, "agent_id": "zz", "cwd": str(env)})  # any event: the executor is bound
    assert _state(env)["T-01"] == "running"


def test_10_a_turn_that_ends_on_waiting_settles_nothing_and_its_later_done_is_delivered(
    env: Path, tmp_path: Path
) -> None:
    _bound(env, tmp_path)
    assert _subagent_stop(env, "a1", "the suite runs in the background\nWAITING: b0hi9haih") == []
    item = _item(env, "T-01")
    assert (item["state"], item.get("attempts", 0), item["producer"]["agent"]) == ("running", 0, "a1")
    _finish("a1", "DONE: all acceptance rows met", resumed=True)
    assert _subagent_stop(env, "a1") == ["g/T-01"]
    item = _item(env, "T-01")
    assert (item["state"], item.get("attempts", 0), item["handed_back"]["agent"]) == ("delivered", 0, "a1")


def test_10_a_host_background_command_keeps_the_executor_waiting_until_its_notification(
    env: Path, tmp_path: Path
) -> None:
    _bound(env, tmp_path)
    _bg("a1", "bx1")
    assert _subagent_stop(env, "a1", "started the suite, it reports when done") == []  # no verdict word at all
    assert _state(env)["T-01"] == "running"
    _bg_done("a1", "bx1")  # the notification resumed it; this turn ends without a hand-back: a real ineffective try
    assert _subagent_stop(env, "a1", "looked at the output") == ["g/T-01"]
    item = _item(env, "T-01")
    assert (item["state"], item["attempts"]) == ("ready", 1)  # one ended run is one attempt, retried once


def test_10_a_lost_hand_back_past_the_attempt_limit_is_delivered_without_resetting_its_history(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _bound(env, tmp_path, attempts=rc.MAX_ATTEMPTS + 5)  # ECS-S2-01: eight attempts, blocked as ineffective
    _finish("a1", tail=None)  # its wait loop was refused, its turn ended on a plain status line
    assert _subagent_stop(env, "a1", "the suite still runs") == ["g/T-01"]
    _stop(env, monkeypatch, capsys)
    before = _item(env, "T-01")
    assert before["state"] == "ready" and before["attempts"] == rc.MAX_ATTEMPTS + 6  # retried, not redone
    _finish("a1", "DONE: all acceptance rows met at abc123", resumed=True)  # it resumed and handed back
    assert _subagent_stop(env, "a1") == ["g/T-01"]
    item = _item(env, "T-01")
    assert (item["state"], item["attempts"]) == ("delivered", rc.MAX_ATTEMPTS + 6)  # attempts are never reset
    assert item.get("unchanged_retries") == before.get("unchanged_retries")
    assert item["reason"].startswith("late hand-back of executor a1 recovered; was: ")
    assert before["reason"] in item["reason"]  # the earlier cause stays on the item
    reason = _stop(env, monkeypatch, capsys)
    assert "verify and accept" in reason and "T-01" in reason and _state(env)["T-01"] == "delivered"
    assert "Dispatch now" not in reason  # no further implementation of a result that exists
    _accept(env, "T-01")  # only the orchestrator's acceptance makes it done
    assert _state(env)["T-01"] == "done"


def test_10_a_late_hand_back_whose_notification_is_lost_is_recovered_after_a_restart(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _bound(env, tmp_path, attempts=rc.MAX_ATTEMPTS - 1)
    _finish("a1", tail=None)
    assert _subagent_stop(env, "a1", "status: tests running") == ["g/T-01"]
    _stop(env, monkeypatch, capsys)
    assert _item(env, "T-01")["state"] == "ready"
    _finish("a1", "DONE: PR #7", resumed=True)  # no SubagentStop arrives: the orchestrator restarted
    later = time.time() + 1
    os.utime(_sub() / "agent-a1.jsonl", (later, later))
    _stop(env, monkeypatch, capsys)  # the next Stop of the owner observes the host record
    item = _item(env, "T-01")
    assert (item["state"], item["attempts"]) == ("delivered", rc.MAX_ATTEMPTS)
    assert _subagent_stop(env, "a1") == [] and _state(env)["T-01"] == "delivered"  # recovered once


def test_10_a_blocked_hand_back_or_a_run_by_another_executor_is_never_taken_over_by_a_late_done(
    env: Path, tmp_path: Path
) -> None:
    _bound(env, tmp_path)
    assert _subagent_stop(env, "a1", "BLOCKED: needs the Operator's decision") == ["g/T-01"]
    _finish("a1", "DONE: did it anyway", resumed=True)
    assert _subagent_stop(env, "a1") == [] and _state(env)["T-01"] == "blocked"
    rec = _rec(env)
    rec["items"][0].update(state="failed", reason="executor a1 ended without a hand-back")
    rec["items"][0]["producer"] = {"agent": "a2", "session": CLI}  # requeued and run by a second executor
    goal.save(_gdir(env), rec)
    assert _subagent_stop(env, "a1") == [] and "producer" in _item(env, "T-01")
