"""Executor liveness, starvation and automatic recovery: existence of a process, life of a session and progress of
the work are three different facts. Eight scenarios; no test needs an Operator message to regain capacity."""

from __future__ import annotations

import dataclasses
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

NOW = 100000.0
WINDOW = 1800.0  # the stall window the mechanism documents; a test fails if the code needs an Operator instead


@pytest.fixture
def gdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "repo" / ".git" / "igx-goals"
    path.mkdir(parents=True)
    monkeypatch.setenv("IGX_GOAL_DIR", str(path))
    monkeypatch.delenv("IGX_GOAL_MODE", raising=False)
    monkeypatch.chdir(path.parent.parent)
    real = rc.local_probes
    monkeypatch.setattr(
        rc, "local_probes", lambda g, n, free=None: dataclasses.replace(real(g, n, free), pid_alive=lambda p: p == 77)
    )
    return path


def _session(tmp_path: Path, session: str, at: float) -> Path:
    """The host's transcript of ``session``, last written at ``at``."""
    path = tmp_path / "host" / "projects" / "p" / f"{session}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}\n", encoding="utf-8")
    os.utime(path, (at, at))
    return path


def _subagent(
    transcript: Path, agent: str, at: float, *, finished: bool = False, last: str = "working", tree: str = ""
) -> None:
    """What the host writes for a sub-agent: its transcript (last line at ``at``) and its meta file."""
    folder = transcript.with_suffix("") / "subagents"
    folder.mkdir(parents=True, exist_ok=True)
    line = {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": last}]}}
    path = folder / f"agent-{agent}.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    os.utime(path, (at, at))
    meta = {"agentType": "x", "finished": finished, "worktreePath": tree}
    (folder / f"agent-{agent}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _goal(gdir: Path, gid: str, session: str, transcript: Path | None, *items: dict) -> None:
    rec = goal.new_record(gid, "order", session, [], NOW)
    if transcript is not None:
        rec["lease"]["transcript"] = str(transcript)
    for item in items:
        goal.set_item(rec, **item)
    goal.save(gdir, rec)


def _run(agent: str, session: str = "s1", **over: object) -> dict:
    return {
        "state": "running",
        "producer": {"agent": agent, "session": session, "at": NOW, "deadline": NOW + 9000},
    } | over


def _reserve(gdir: Path, gid: str, item: str, scope: list[str], session: str = "s1") -> None:
    epoch = goal.load(gdir, gid)["lease"]["epoch"]
    out = goal.reserve(gdir, gid, item, session, epoch, ram_mb=1, disk_mb=1, scope=scope, free=(10**6, 10**6), now=NOW)
    assert out["admitted"]


def _table(gdir: Path) -> set[str]:
    return {r["id"] for r in goal._alloc(gdir)["reservations"]}  # noqa: SLF001


def _judge(gdir: Path, gid: str, now: float) -> tuple[dict, str | None]:
    with goal.locked(gdir):
        rec = goal.load(gdir, gid)
        text, _ = rc._judge(rec, gdir, now, False)  # noqa: SLF001
        goal.save(gdir, rec)
    return goal.load(gdir, gid), text


def _items(rec: dict) -> dict[str, dict]:
    return {i["id"]: i for i in rec["items"]}


def _stop(agent: str, message: str, session: str = "s1") -> dict:
    return {"agent_id": agent, "session_id": session, "last_assistant_message": message, "cwd": str(Path.cwd())}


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
    wait = getattr(bounded, "_wait", None)
    assert wait is not None, "the wrapper has no progress check: only the wall-clock limit ends a command"
    return wait(process, limit, stall, sample, lambda: None, clock=clock, interval=30.0)


# --- 1. six executors, one deadlocked ---


def test_1_six_executors_one_deadlocked_is_detected_and_its_slot_recovered(gdir: Path, tmp_path: Path) -> None:
    late = NOW + 2400
    host = _session(tmp_path, "s1", late)
    names = [f"w{n}" for n in range(1, 7)]
    _goal(gdir, "g", "s1", host, *[_run(f"x{n}", item_id=n, scope=[n]) for n in names])
    for name in names:
        _reserve(gdir, "g", name, [name])
        _subagent(host, f"x{name}", NOW + 60 if name == "w3" else late - 20, tree="D:/wt/w3" if name == "w3" else "")
    rec, text = _judge(gdir, "g", late)
    items = _items(rec)
    assert [items[n]["state"] for n in names] == ["running", "running", "ready", "running", "running", "running"]
    assert items["w3"]["attempts"] == 1 and "producer" not in items["w3"]
    assert items["w3"]["recover"] == {"agent": "xw3", "worktree": "D:/wt/w3", "why": "stalled"}
    assert _table(gdir) == {f"g/{n}" for n in names if n != "w3"}  # the slot and the scope are free again
    assert text and "w3" in text and "D:/wt/w3" in text  # the turn may not end: the remaining scope is rescheduled


# --- 2. the process exists but makes no progress ---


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


# --- 3. a sub-agent ends its turn without a report ---


def test_3_a_turn_that_ends_without_a_verdict_is_not_a_failed_attempt(gdir: Path, tmp_path: Path) -> None:
    host = _session(tmp_path, "s1", time.time())
    _goal(
        gdir,
        "g",
        "s1",
        host,
        _run("a-1", item_id="a", scope=["x"])
        | {"producer": _run("a-1")["producer"] | {"deadline": time.time() + 9000}},
    )  # noqa: E501
    _reserve(gdir, "g", "a", ["x"])
    for _ in range(4):  # the host fires SubagentStop at every turn end, while the agent still waits for its command
        rc.settle_agent(_stop("a-1", "started the tests, waiting for them"))
    item = _items(goal.load(gdir, "g"))["a"]
    assert (item["state"], item.get("attempts", 0)) == ("running", 0)
    assert _table(gdir) == {"g/a"}  # its work is still protected
    assert rc.settle_agent(_stop("a-1", "report\nDONE: merged")) == ["g/a"]
    assert _items(goal.load(gdir, "g"))["a"]["state"] == "done" and _table(gdir) == set()


def test_3_an_executor_that_stopped_without_a_report_is_requeued_with_its_work_named(
    gdir: Path, tmp_path: Path
) -> None:
    host = _session(tmp_path, "s1", NOW + 900)
    _goal(gdir, "g", "s1", host, _run("a-1", item_id="a", scope=["x"]))
    _reserve(gdir, "g", "a", ["x"])
    _subagent(host, "a-1", NOW + 100, finished=True, last="I ran out of turns", tree="D:/wt/a")
    rec, text = _judge(gdir, "g", NOW + 900)
    item = _items(rec)["a"]
    assert (item["state"], item["attempts"], item["recover"]["why"]) == ("ready", 1, "no-report")
    assert _table(gdir) == set() and text and "D:/wt/a" in text and "a-1" in text


# --- 4. the SubagentStop event is lost ---


def test_4_a_lost_subagent_stop_is_recovered_from_the_agents_own_transcript(gdir: Path, tmp_path: Path) -> None:
    host = _session(tmp_path, "s1", NOW + 300)
    _goal(
        gdir, "g", "s1", host, _run("a-1", item_id="a", scope=["x"]), {"item_id": "b", "after": ["a"], "scope": ["x"]}
    )
    _reserve(gdir, "g", "a", ["x"])
    _subagent(host, "a-1", NOW + 200, finished=True, last="summary\nDONE: PR merged")
    rec, text = _judge(gdir, "g", NOW + 300)  # no SubagentStop ever arrived; any Stop or wake-up settles it
    assert _items(rec)["a"]["state"] == "done" and "g/a" not in _table(gdir)
    assert text and "b" in text  # the dependent step is started at once


def test_4_a_lost_blocked_report_is_recovered_too(gdir: Path, tmp_path: Path) -> None:
    host = _session(tmp_path, "s1", NOW + 300)
    _goal(gdir, "g", "s1", host, _run("a-1", item_id="a"))
    _subagent(host, "a-1", NOW + 200, finished=True, last="BLOCKED: needs a decision")
    assert _items(_judge(gdir, "g", NOW + 300)[0])["a"]["state"] == "blocked"


# --- 5. CI queue and GitHub writes temporarily unavailable ---


def test_5_waiting_on_ci_and_on_a_write_outage_has_a_cause_a_producer_and_a_wake_path(
    gdir: Path, tmp_path: Path
) -> None:
    host = _session(tmp_path, "s1", NOW + 50)
    _goal(gdir, "g", "s1", host, {"item_id": "ci"}, {"item_id": "push"}, {"item_id": "free"})
    with goal.locked(gdir):
        rec = goal.load(gdir, "g")
        goal.set_wait(rec, "checks", "abc123")
        goal.set_wait(rec, "resources", "github-writes")
        goal.set_item(rec, "ci", state="waiting", wait="checks abc123")
        goal.set_item(rec, "push", state="waiting", wait="resources github-writes")
        goal.save(gdir, rec)
    rec, text = _judge(gdir, "g", NOW + 50)
    assert text and "free" in text  # neither wait stops the independent step
    with goal.locked(gdir):
        rec = goal.load(gdir, "g")
        goal.set_item(rec, "free", state="done")
        goal.set_item(rec, "ci", state="done")  # CI answered; only the write outage is left
        goal.save(gdir, rec)
    rec, text = _judge(gdir, "g", NOW + 60)
    assert text and "wake-up" in text and "resources github-writes" in text  # nothing signals the end of an outage
    with goal.locked(gdir):
        rec = goal.load(gdir, "g")
        goal.set_wakeup(rec, "job-1", NOW + 61, 900)
        goal.save(gdir, rec)
    rec, text = _judge(gdir, "g", NOW + 62)
    assert text is None  # the turn may end: the wait is recorded with its cause, its producer and its wake path
    waiting = rec["waiting"]
    assert waiting["wake"] == "job-1"
    assert waiting["on"] == [
        {"item": "push", "on": "resources github-writes", "producer": "resources", "signalled": False}
    ]
    with goal.locked(gdir):  # the wake-up fires after the outage: the retry is ready work, started without an Operator
        rec = goal.load(gdir, "g")
        goal.set_item(rec, "push", state="ready", wait=None)
        goal.save(gdir, rec)
    rec, text = _judge(gdir, "g", NOW + 962)
    assert text and "push" in text and rec["waiting"] is None


# --- 6. a blocked Operator-class PR next to independent work ---


def test_6_an_operator_class_pr_does_not_stop_independent_work(gdir: Path, tmp_path: Path) -> None:
    host = _session(tmp_path, "s1", NOW + 400)
    _goal(
        gdir, "g", "s1", host,
        {"item_id": "hooks-pr"}, {"item_id": "after-pr", "after": ["hooks-pr"]},
        _run("a-1", item_id="one"), {"item_id": "two"}, {"item_id": "three", "after": ["one"]},
    )  # fmt: skip
    with goal.locked(gdir):
        rec = goal.load(gdir, "g")
        goal.set_wait(rec, "operator", "merge of the hooks PR")
        goal.set_item(rec, "hooks-pr", state="waiting", wait="operator merge of the hooks PR")
        goal.set_wakeup(rec, "job-1", NOW, 900)
        goal.save(gdir, rec)
    _subagent(host, "a-1", NOW + 300, finished=True, last="DONE: merged")  # and its SubagentStop never arrived
    rec, text = _judge(gdir, "g", NOW + 400)
    items = _items(rec)
    assert (items["hooks-pr"]["state"], items["after-pr"]["state"], items["one"]["state"]) == (
        "waiting",
        "ready",
        "done",
    )
    assert text and "two" in text and "three" in text and "after-pr" not in text  # all independent work is named


# --- 7. two campaigns sharing resources ---


def test_7_one_campaign_never_takes_the_scope_another_live_campaign_still_works_in(gdir: Path, tmp_path: Path) -> None:
    late = NOW + 1000  # past the reservation deadline: on existence alone the other campaign's start "expired"
    mine, theirs = _session(tmp_path, "s1", late), _session(tmp_path, "s2", late - 5)
    _goal(gdir, "one", "s1", mine, {"item_id": "y", "scope": ["src/a"]})
    _goal(gdir, "two", "s2", theirs, {"item_id": "x", "scope": ["src"]}, _run("b-1", "s2", item_id="z", scope=["lib"]))
    _reserve(gdir, "two", "x", ["src"], "s2")  # handed to an executor that works without a pid
    _reserve(gdir, "two", "z", ["lib"], "s2")
    _subagent(theirs, "b-1", late - 5)
    rec, _ = _judge(gdir, "one", late)
    assert _table(gdir) == {"two/x", "two/z"}  # a Stop of one campaign is not a verdict on the other's executors
    assert rec["waiting"]["on"] == [] and "resources" in rec["waiting"]["why"]


def test_7_capacity_freed_by_one_campaign_is_taken_by_the_other_without_an_operator(gdir: Path, tmp_path: Path) -> None:
    late = NOW + 2400
    mine, theirs = _session(tmp_path, "s1", late), _session(tmp_path, "s2", late)
    _goal(gdir, "one", "s1", mine, {"item_id": "y", "scope": ["src/a"]})
    _goal(gdir, "two", "s2", theirs, _run("b-1", "s2", item_id="x", scope=["src"]))
    _reserve(gdir, "two", "x", ["src"], "s2")
    _subagent(theirs, "b-1", NOW + 30)  # the other campaign's executor stopped making progress long ago
    assert _judge(gdir, "one", late - 1)[1] is not None  # waiting on resources: a wake-up is demanded, not silence
    rec, text = _judge(gdir, "two", late)  # its own campaign settles it ...
    assert _items(rec)["x"]["state"] == "ready" and _table(gdir) == set()
    rec, text = _judge(gdir, "one", late + 1)  # ... and the first campaign starts its step at its next stop or wake
    assert text and "y" in text


def test_7_hard_facts_about_another_campaign_are_still_acted_on(gdir: Path, tmp_path: Path) -> None:
    mine = _session(tmp_path, "s1", NOW + 2400)
    _goal(gdir, "one", "s1", mine, {"item_id": "y", "scope": ["src/a"]})
    _goal(gdir, "gone", "s9", None, {"item_id": "x", "scope": ["src"]})  # its session left no sign of life
    _reserve(gdir, "gone", "x", ["src"], "s9")
    _, text = _judge(gdir, "one", NOW + 2400)
    assert _table(gdir) == set() and text and "y" in text


# --- 8. a valid long-running test must not be ended early ---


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


def test_8_an_executor_waiting_for_its_long_test_is_neither_stalled_nor_failed(gdir: Path, tmp_path: Path) -> None:
    late = NOW + 3 * WINDOW
    host = _session(tmp_path, "s1", late)
    tree = tmp_path / "wt"
    tasks = tree / ".tmp" / "session" / "tasks"
    tasks.mkdir(parents=True)
    (tasks / "suite.task.json").write_text(json.dumps({"name": "suite", "state": "running"}), encoding="utf-8")
    os.utime(tasks / "suite.task.json", (late - 40, late - 40))  # the wrapper's heartbeat: the test still works
    _goal(
        gdir,
        "g",
        "s1",
        host,
        _run("a-1", item_id="a", scope=["x"])
        | {"producer": _run("a-1")["producer"] | {"deadline": time.time() + 9000}},
    )  # noqa: E501
    _reserve(gdir, "g", "a", ["x"])
    _subagent(host, "a-1", NOW + 10, finished=True, last="tests started, waiting", tree=str(tree))
    rc.settle_agent(_stop("a-1", "tests started, waiting"))  # its turn ended while the test runs
    with goal.locked(
        gdir
    ):  # judged at the record's clock: the producer deadline is far, the agent silent for 3 windows
        rec = goal.load(gdir, "g")
        rec["items"][0]["producer"]["deadline"] = late + 9000
        goal.save(gdir, rec)
    rec, _ = _judge(gdir, "g", late)
    item = _items(rec)["a"]
    assert (item["state"], item.get("attempts", 0)) == ("running", 0) and _table(gdir) == {"g/a"}
