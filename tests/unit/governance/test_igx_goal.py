# © Artur Czarnecki. All rights reserved.
"""Goal record: lease, fencing, stop, criteria, evidence, allocation, test evidence (shadow package)."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal

NOW = 100000.0


def _make(gdir: Path, gid: str = "g1", session: str = "s1", **over) -> dict:
    rec = goal.new_record(gid, "order text", session, [], NOW)
    rec.update(over)
    goal.save(gdir, rec)
    return rec


def _stale(gdir: Path, gid: str) -> None:
    rec = goal.load(gdir, gid)
    rec["lease"]["heartbeat"] = 0
    goal.save(gdir, rec)


DEAD = {"probe_pid": lambda pid: False, "transcript_mtime": lambda s: None}


@pytest.fixture
def gdir(tmp_path: Path) -> Path:
    return tmp_path / "igx-goals"


def test_lease_takeover_has_exactly_one_winner_in_50_races(gdir: Path) -> None:
    for n in range(50):
        gid = f"race{n}"
        _make(gdir, gid, "old")
        _stale(gdir, gid)
        wins: list[str] = []
        start = threading.Barrier(8)

        def attempt(name: str, gid: str = gid) -> None:
            start.wait()
            try:
                goal.acquire(gdir, gid, name, now=NOW, expect=1, **DEAD)
                wins.append(name)
            except goal.GoalError:
                pass

        threads = [threading.Thread(target=attempt, args=(f"t{i}",)) for i in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(wins) == 1, (n, wins)
        rec = goal.load(gdir, gid)
        assert rec["lease"]["epoch"] == 2 and rec["lease"]["owner"] == wins[0]


def test_lease_takeover_through_the_cli_has_exactly_one_winner_per_round(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    gdir = tmp_path / "igx-goals"
    env = {**os.environ, "IGX_GOAL_DIR": str(gdir), "IGX_GOAL_MODE": "shadow"}
    for n in range(5):
        gid = f"proc{n}"
        _make(gdir, gid, "old")
        _stale(gdir, gid)
        cmd = lambda name, gid=gid: [  # noqa: E731
            sys.executable, "-m", "scripts.hooks.igx_goal", "open", gid, "--session", name,
        ]  # fmt: skip
        procs = [
            subprocess.Popen(cmd(f"p{i}"), cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603
            for i in range(4)
        ]
        codes = [p.wait(timeout=120) for p in procs]
        for p in procs:
            p.stdout.close()
            p.stderr.close()
        assert sorted(codes) == [0, goal.REFUSED, goal.REFUSED, goal.REFUSED], (n, codes)
        rec = goal.load(gdir, gid)
        assert rec["lease"]["epoch"] == 2 and rec["lease"]["owner"] in {f"p{i}" for i in range(4)}


def test_lock_is_mutually_exclusive_across_threads_in_20_rounds(gdir: Path) -> None:
    gdir.mkdir(parents=True)
    (gdir / ".lock").write_text("999999999 1.0", encoding="utf-8")  # leftover of the old file contract: irrelevant
    holders, worst, errors = [0], [0], []
    guard = threading.Lock()
    for _ in range(20):
        start = threading.Barrier(8)

        def work(start: threading.Barrier = start) -> None:
            start.wait()
            try:
                with goal.locked(gdir):
                    with guard:
                        holders[0] += 1
                        worst[0] = max(worst[0], holders[0])
                    threading.Event().wait(0.005)
                    with guard:
                        holders[0] -= 1
            except goal.GoalError as exc:
                errors.append(exc)

        threads = [threading.Thread(target=work) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert worst[0] == 1 and not errors
    assert [p.name for p in gdir.glob(".lock*")] == [".lock"]  # one persistent lock file, no steal residue


_HOLD = """
import sys, time
from pathlib import Path
from scripts.hooks import igx_goal as goal
with goal.locked(Path(sys.argv[1])):
    print("held", flush=True)
    time.sleep(120)
"""
_COUNT = """
import sys
from pathlib import Path
from scripts.hooks import igx_goal as goal
gdir, counter, rounds = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
for _ in range(rounds):
    with goal.locked(gdir):
        n = int(counter.read_text()) if counter.is_file() else 0
        counter.write_text(str(n + 1))
"""


def _py(code: str, *args: object, **kw) -> subprocess.Popen:
    repo = Path(__file__).resolve().parents[3]
    return subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", code, *map(str, args)], cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, **kw,
    )  # fmt: skip


def test_lock_is_mutually_exclusive_across_processes(gdir: Path, tmp_path: Path) -> None:
    gdir.mkdir(parents=True)
    counter = tmp_path / "counter"
    procs = [_py(_COUNT, gdir, counter, 25) for _ in range(4)]
    results = [(p.wait(timeout=180), p.stderr.read()) for p in procs]
    for p in procs:
        p.stdout.close()
        p.stderr.close()
    assert all(code == 0 for code, _ in results), results
    assert int(counter.read_text()) == 100  # a lost update would be a second holder


def test_live_holder_in_another_process_is_not_stolen_and_dies_with_its_process(gdir: Path) -> None:
    gdir.mkdir(parents=True)
    holder = _py(_HOLD, gdir)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(goal.Refused, match="lock timeout"), goal.locked(gdir, timeout=0.3):
            pass
        holder.kill()  # the OS drops the lock of a dead holder: no stale-lock wait, no steal
        holder.wait(timeout=30)
        start = time.monotonic()
        with goal.locked(gdir, timeout=10):
            pass
        assert time.monotonic() - start < 5
    finally:
        holder.kill()
        holder.wait(timeout=30)
        holder.stdout.close()
        holder.stderr.close()


def test_lock_is_released_when_the_body_raises(gdir: Path) -> None:
    with pytest.raises(RuntimeError), goal.locked(gdir):
        raise RuntimeError
    with goal.locked(gdir, timeout=0.5):
        pass


def test_alive_owner_cannot_be_taken_over_and_old_owner_is_fenced(gdir: Path) -> None:
    _make(gdir)
    with pytest.raises(goal.Refused):
        goal.acquire(gdir, "g1", "s2", now=NOW + 5, **DEAD)
    _stale(gdir, "g1")
    assert goal.acquire(gdir, "g1", "s2", now=NOW, **DEAD)["epoch"] == 2
    with pytest.raises(goal.Stale), goal.txn(gdir, "g1", "s1", 1):
        pass
    with goal.txn(gdir, "g1", "s2", 2) as rec:
        goal.set_item(rec, "a")
    assert goal.load(gdir, "g1")["items"][0]["id"] == "a"


def test_stale_epoch_has_distinct_cli_exit_code(gdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    assert goal.main(["open", "g1", "--session", "s1", "--order", "o"]) == goal.OK
    assert goal.main(["item", "g1", "--id", "a", "--session", "s1", "--epoch", "1"]) == goal.OK
    assert goal.main(["item", "g1", "--id", "b", "--session", "s1", "--epoch", "7"]) == goal.STALE
    assert goal.main(["item", "g1", "--id", "b", "--session", "s9", "--epoch", "1"]) == goal.STALE
    assert goal.main(["item", "g1", "--id", "c", "--after", "zz", "--session", "s1", "--epoch", "1"]) == goal.INVALID
    assert goal.main(["status", "g1"]) == goal.OK


def test_operator_stop_is_sticky_until_resume(gdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    _make(gdir)
    goal.stop(gdir, "g1", "operator")
    _stale(gdir, "g1")
    with pytest.raises(goal.Stopped):
        goal.acquire(gdir, "g1", "s2", now=NOW, **DEAD)
    with pytest.raises(goal.Stopped), goal.txn(gdir, "g1", "s1", 1):
        pass
    assert goal.main(["open", "g1", "--session", "s2"]) == goal.STOPPED
    assert goal.load(gdir, "g1")["stopped"] is True
    source = Path(goal.__file__).read_text(encoding="utf-8")
    assert source.count('rec["stopped"], rec["stop"] = False') == 1  # only resume clears it
    goal.resume(gdir, "g1")
    assert goal.load(gdir, "g1")["stopped"] is False


def test_liveness_of_a_session_waiting_on_a_background_task(gdir: Path) -> None:
    rec = _make(gdir)
    rec["lease"]["heartbeat"] = 0
    assert not goal.lease_alive(rec, NOW, **DEAD)
    goal.set_item(rec, "a", state="running", producer={"pid": 4242, "deadline": NOW + 100})
    assert goal.lease_alive(rec, NOW, probe_pid=lambda p: True, transcript_mtime=lambda s: None)
    assert not goal.lease_alive(
        rec, NOW + 200, probe_pid=lambda p: True, transcript_mtime=lambda s: None
    )  # limit passed
    assert not goal.lease_alive(rec, NOW, **DEAD)  # no such process
    rec["items"] = []
    assert goal.lease_alive(
        rec, NOW, probe_pid=lambda p: False, transcript_mtime=lambda s: NOW - 10
    )  # transcript grows
    goal.set_wakeup(rec, "w1", NOW - 100, 900)
    assert goal.lease_alive(rec, NOW, **DEAD)  # pending wake-up
    with pytest.raises(goal.Refused):
        goal.set_wakeup(rec, "w2", NOW, 900)


def test_criteria_are_append_only_and_supersede_needs_a_reason_of_record() -> None:
    rec = goal.new_record("g", "o", "s", [{"path": "spec.md", "commit": "c", "blob": "b1"}], NOW)
    goal.add_criterion(rec, "c1", "spec.md:3", "evidence", "x", ["src"])
    with pytest.raises(goal.GoalError):
        goal.add_criterion(rec, "c1", "spec.md:3", "evidence", "changed", [])
    public = {n for n, _ in inspect.getmembers(goal, inspect.isfunction)}
    assert not {n for n in public if "criterion" in n and n.split("_")[0] in ("remove", "delete", "edit", "update")}
    for bad in ("", "narrowed", "spec:spec.md@b1", "spec:other.md@b9"):
        with pytest.raises(goal.GoalError):
            goal.mark_criterion(rec, "c1", ref=bad)
    goal.mark_criterion(rec, "c1", ref="spec:spec.md@b2", reason="changed", now=NOW)
    assert rec["acceptance"][0]["state"] == "superseded"
    goal.add_criterion(rec, "c2", "s", "operator", "v", [])
    goal.mark_criterion(rec, "c2", ref="operator")
    goal.add_criterion(rec, "c3", "s", "command", "v", [])
    goal.mark_criterion(rec, "c3", met_sha="abc", now=NOW)
    assert [c["state"] for c in rec["acceptance"]] == ["superseded", "superseded", "met"]


def _crit(**check: object) -> dict:
    return {"state": "met", "result": {"sha": "S1"}, "check": {"inputs": [], "revision": "", **check}}


def test_evidence_validity_cases() -> None:
    calls: list[tuple] = []

    def git(ok: dict[str, int]):
        def run(*args: str) -> int:
            calls.append(args)
            return ok[args[0]]

        return run

    both = git({"merge-base": 0, "diff": 0})
    assert goal.evidence_valid(_crit(inputs=["a", "b"]), both)
    assert ("diff", "--quiet", "S1", "origin/development", "--", "a", "b") in calls
    assert ("merge-base", "--is-ancestor", "S1", "origin/development") in calls
    assert not goal.evidence_valid(_crit(inputs=["a"]), git({"merge-base": 0, "diff": 1}))  # input changed
    assert not goal.evidence_valid(_crit(inputs=["a"]), git({"merge-base": 1, "diff": 0}))  # not an ancestor
    assert not goal.evidence_valid(_crit(), both)  # no declared scope: re-check, ancestry alone never suffices
    assert goal.evidence_valid(_crit(revision="S1"), git({}))  # exact revision, no git needed
    assert not goal.evidence_valid(_crit(revision="S2"), both)
    assert not goal.evidence_valid({**_crit(inputs=["a"]), "state": "open"}, both)
    assert not goal.evidence_valid({**_crit(inputs=["a"]), "result": None}, both)


def test_dependencies_validated_at_write(gdir: Path) -> None:
    rec = _make(gdir)
    goal.set_item(rec, "a")
    goal.set_item(rec, "b", after=["a"])
    with pytest.raises(goal.GoalError, match="unknown"):
        goal.set_item(rec, "c", after=["nope"])
    with pytest.raises(goal.GoalError, match="cycle"):
        goal.set_item(rec, "a", after=["b"])
    with pytest.raises(goal.GoalError, match="cycle"):
        goal.set_item(rec, "a", after=["a"])
    with pytest.raises(goal.GoalError):
        goal.set_item(rec, "a", state="bogus")
    assert [i["id"] for i in rec["items"]] == ["a", "b"]  # rejected writes left the record unchanged
    assert rec["items"][0]["after"] == []


def test_allocation_two_goals_one_headroom_exactly_one_admitted(gdir: Path) -> None:
    for n in range(20):
        a, b = f"ga{n}", f"gb{n}"
        _make(gdir, a, "sa")
        _make(gdir, b, "sb")
        (gdir / "alloc.json").unlink(missing_ok=True)
        out: dict[str, dict] = {}
        start = threading.Barrier(2)

        def go(gid: str, sess: str, scope: str) -> None:
            start.wait()
            out[gid] = goal.reserve(gdir, gid, "i", sess, 1, ram_mb=800, disk_mb=10, scope=[scope], free=(1000, 5000))

        ts = [threading.Thread(target=go, args=(a, "sa", "x")), threading.Thread(target=go, args=(b, "sb", "y"))]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert sorted(r["admitted"] for r in out.values()) == [False, True]
        assert [r["wait"] for r in out.values() if not r["admitted"]] == ["resources"]


def test_scope_conflict_older_reservation_wins_and_later_item_waits(gdir: Path) -> None:
    _make(gdir, "g1", "s1")
    _make(gdir, "g2", "s2")
    first = goal.reserve(gdir, "g1", "x", "s1", 1, ram_mb=1, disk_mb=1, scope=["src/a"], free=(100, 100))
    again = goal.reserve(gdir, "g1", "x", "s1", 1, ram_mb=1, disk_mb=1, scope=["src/a"], free=(100, 100))
    second = goal.reserve(gdir, "g2", "y", "s2", 1, ram_mb=1, disk_mb=1, scope=["src"], free=(100, 100))
    assert first["admitted"] and again["reservation"]["seq"] == 1
    assert second == {"admitted": False, "wait": "item g1/x"}
    expected = {"key": "item g1/x", "kind": "item", "arg": "g1/x", "state": "live", "item": "y", "release": True}
    assert goal.load(gdir, "g2")["waits"][0] == expected  # satisfied by the release, whatever the holder's outcome
    assert goal.release(gdir, "g1/x") == ["g1/x"]
    assert goal.reserve(gdir, "g2", "y", "s2", 1, ram_mb=1, disk_mb=1, scope=["src"], free=(100, 100))["admitted"]
    with pytest.raises(goal.Stale):
        goal.reserve(gdir, "g2", "z", "s2", 5, ram_mb=1, disk_mb=1, scope=["q"], free=(100, 100))


def test_materialized_reservation_no_longer_counts_and_dead_holders_are_released(gdir: Path) -> None:
    _make(gdir, "g1", "s1")
    got = goal.reserve(gdir, "g1", "x", "s1", 1, ram_mb=900, disk_mb=1, scope=["a"], free=(1000, 100), pid=99999999)
    assert got["admitted"]
    assert not goal.reserve(gdir, "g1", "y", "s1", 1, ram_mb=900, disk_mb=1, scope=["b"], free=(1000, 100))["admitted"]
    goal.materialize(gdir, "g1/x")  # measured free now reflects it
    assert goal.reserve(gdir, "g1", "y", "s1", 1, ram_mb=900, disk_mb=1, scope=["b"], free=(1000, 100))["admitted"]
    assert goal.release(gdir, dead=lambda pid: pid != 99999999) == ["g1/x"]
    assert goal.scopes_overlap(["."], ["x"]) and not goal.scopes_overlap(["src/a"], ["src/ab"])


FP = {
    "commit": "c1", "tree": "t1", "clean": True, "interpreter": "3.12.1", "platform": "win32", "lock": "L",
    "env": {"CI": ""}, "options": "-q",
}  # fmt: skip


def _recorded(**cases: str) -> dict:
    rec = goal.new_record("g", "o", "s", [], NOW)
    goal.test_record(rec, dict(FP), {f"tests.a.test_m::{k}": v for k, v in cases.items()})
    return rec


@pytest.mark.parametrize(
    ("fp", "targets", "mandatory", "answer", "unproven"),
    [
        ({}, ["tests/a/test_m.py::t1", "tests/a/test_m.py::t2"], False, "reuse", []),
        ({}, ["tests/a/test_m.py::t1"], False, "reuse", []),
        ({}, ["tests/a/test_m.py::t1", "tests/a/test_m.py::t9"], False, "partial", ["tests/a/test_m.py::t9"]),
        ({}, ["tests/a/test_m.py::t3"], False, "run", ["tests/a/test_m.py::t3"]),  # skipped is no evidence
        ({}, ["tests/a/test_m.py::t4"], False, "run", ["tests/a/test_m.py::t4"]),  # failed is no evidence
        ({}, ["tests/a/test_m.py::t1"], True, "run", ["tests/a/test_m.py::t1"]),  # mandatory gate
        ({"clean": False}, ["tests/a/test_m.py::t1"], False, "run", None),
        ({"tree": "t2"}, ["tests/a/test_m.py::t1"], False, "run", None),
        ({"commit": "c2"}, ["tests/a/test_m.py::t1"], False, "run", None),
        ({"interpreter": "3.13.0"}, ["tests/a/test_m.py::t1"], False, "run", None),
        ({"platform": "linux"}, ["tests/a/test_m.py::t1"], False, "run", None),
        ({"lock": "L2"}, ["tests/a/test_m.py::t1"], False, "run", None),
        ({"env": {"CI": "1"}}, ["tests/a/test_m.py::t1"], False, "run", None),
        ({"options": "-q -x"}, ["tests/a/test_m.py::t1"], False, "run", None),
        ({"lock": ""}, ["tests/a/test_m.py::t1"], False, "run", None),  # unknown field
        ({"tree": None}, ["tests/a/test_m.py::t1"], False, "run", None),
        ({}, [], False, "run", None),
    ],
)
def test_test_claim_equivalence_table(
    fp: dict, targets: list[str], mandatory: bool, answer: str, unproven: list | None
) -> None:
    rec = _recorded(t1="passed", t2="passed", t3="skipped", t4="failed")
    got = goal.test_claim(rec, {**FP, **fp}, targets, mandatory)
    assert got["answer"] == answer
    if unproven is not None:
        assert got["unproven"] == unproven


def _selector_rec(selectors: list[str], options: str = "-q", **cases: str) -> dict:
    rec = goal.new_record("g", "o", "s", [], NOW)
    goal.test_record(rec, {**FP, "options": options}, {f"tests.a.test_m::{k}": v for k, v in cases.items()}, selectors)
    return rec


@pytest.mark.parametrize(
    ("selectors", "options", "cases", "target", "answer"),
    [
        (["tests/a/test_m.py"], "-q", {"t1": "passed", "t2": "passed"}, "tests/a/test_m.py", "reuse"),
        (["tests/a"], "-q", {"t1": "passed"}, "tests/a/test_m.py", "reuse"),  # parent selected
        (["tests"], "-q", {"t1": "passed"}, "tests/a", "reuse"),
        (["tests/a/test_m.py"], "-q", {"t1": "passed", "t2": "failed"}, "tests/a/test_m.py", "run"),  # one failed
        (["tests/a/test_m.py"], "-q", {"t1": "passed", "t2": "skipped"}, "tests/a/test_m.py", "run"),
        (["tests/a/test_m.py"], "-q", {}, "tests/a/test_m.py", "run"),  # no case executed
        (["tests/a/test_m.py::t1"], "-q", {"t1": "passed"}, "tests/a/test_m.py", "run"),  # node id only
        (["tests/b"], "-q", {"t1": "passed"}, "tests/a/test_m.py", "run"),  # path not selected
        (["tests/a/test_m.py"], "-q -k t1", {"t1": "passed"}, "tests/a/test_m.py", "run"),  # -k
        (["tests/a/test_m.py"], "-q -m fast", {"t1": "passed"}, "tests/a/test_m.py", "run"),  # -m
        (["tests/a/test_m.py"], "-q --deselect x", {"t1": "passed"}, "tests/a/test_m.py", "run"),
        ([], "-q", {"t1": "passed"}, "tests/a/test_m.py", "run"),  # selectors unknown
    ],
)
def test_file_and_directory_selectors_need_an_unfiltered_fully_passed_run(
    selectors: list[str], options: str, cases: dict, target: str, answer: str
) -> None:
    rec = _selector_rec(selectors, options, **cases)
    got = goal.test_claim(rec, {**FP, "options": options}, [target])
    assert got["answer"] == answer


def test_dirty_recorded_run_is_never_reused() -> None:
    rec = goal.new_record("g", "o", "s", [], NOW)
    goal.test_record(rec, {**FP, "clean": False}, {"tests.a.test_m::t1": "passed"})
    assert goal.test_claim(rec, dict(FP), ["tests/a/test_m.py::t1"])["answer"] == "run"


def test_junit_parse_and_node_id_mapping(tmp_path: Path) -> None:
    xml = tmp_path / "r.xml"
    xml.write_text(
        '<testsuites><testsuite><testcase classname="tests.a.test_m" name="t1"/>'
        '<testcase classname="tests.a.test_m.TestC" name="t2[x]"><failure/></testcase>'
        '<testcase classname="tests.a.test_m" name="t3"><skipped/></testcase></testsuite></testsuites>',
        encoding="utf-8",
    )
    assert goal.parse_junit(xml) == {
        "tests.a.test_m::t1": "passed", "tests.a.test_m.TestC::t2[x]": "failed", "tests.a.test_m::t3": "skipped",
    }  # fmt: skip
    assert goal.junit_id("tests/a/test_m.py::TestC::t2[x]") == "tests.a.test_m.TestC::t2[x]"


def test_shell_guard_hook_is_active_by_default_and_never_raises(gdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Package C: the default mode is on (was: inactive by default).
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    rec = _make(gdir)
    _stale(gdir, "g1")
    goal.acquire(gdir, "g1", "s2", now=NOW, **DEAD)  # s1 superseded
    commit = {"session_id": "s1", "tool_input": {"command": "git commit -m x"}}
    monkeypatch.delenv("IGX_GOAL_MODE", raising=False)
    assert "stand down" in (goal.shell_guard_hook(commit) or "")
    for mode in ("shadow", "off"):
        monkeypatch.setenv("IGX_GOAL_MODE", mode)
        assert goal.shell_guard_hook(commit) is None
    monkeypatch.setenv("IGX_GOAL_MODE", "on")
    assert "stand down" in (goal.shell_guard_hook(commit) or "")
    for command in (
        "git push origin x",
        "gh pr create --title t",
        "uv run python -m scripts.governance.igx_gov merge 1",
    ):
        assert goal.shell_guard_hook({"session_id": "s1", "tool_input": {"command": command}})
    for command in ("git status", "ls", "uv run pytest"):
        assert goal.shell_guard_hook({"session_id": "s1", "tool_input": {"command": command}}) is None
    assert goal.shell_guard_hook({"session_id": "stranger", "tool_input": {"command": "git push"}}) is None
    owner = {"session_id": "s2", "tool_input": {"command": "git push"}}
    assert goal.shell_guard_hook(owner) is None
    for junk in (None, {}, {"session_id": 5, "tool_input": 3}, "x"):
        assert goal.shell_guard_hook(junk) is None  # type: ignore[arg-type]
    assert rec["id"] == "g1"


def test_shell_guard_renews_the_owner_heartbeat(gdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    monkeypatch.setenv("IGX_GOAL_MODE", "on")
    _make(gdir)
    assert goal.shell_guard_hook({"session_id": "s1", "tool_input": {"command": "ls"}}) is None
    assert goal.load(gdir, "g1")["lease"]["heartbeat"] > NOW


def test_record_grants_nothing(gdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    names = {n for n, _ in inspect.getmembers(goal, inspect.isroutine)}
    assert not {n for n in names if any(w in n.lower() for w in ("allow", "permit", "grant", "approve"))}
    assert "allow" not in inspect.getsource(goal.shell_guard_hook).replace("never returns an allow", "")
    monkeypatch.setenv("IGX_GOAL_MODE", "on")
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    data = {"session_id": "s1", "tool_input": {"command": "git push origin x"}}
    absent = goal.shell_guard_hook(data)  # no record
    gdir.mkdir(parents=True)
    (gdir / "forged.json").write_text(
        json.dumps({"id": "forged", "lease": {"owner": "s1", "epoch": 99, "sessions": ["s1"]}}), encoding="utf-8"
    )
    forged = goal.shell_guard_hook(data)
    assert absent is None and forged is None  # a record never changes a decision towards allow or deny of a non-owner


def test_plan_import_export_roundtrip_keeps_stopped_pointer(tmp_path: Path) -> None:
    root = tmp_path
    plan = root / "p.md"
    plan.write_text("# P\n- [x] one\n- [ ] two\n- [!] three - waiting: operator\n- [!] four - nope\n", encoding="utf-8")
    rec = goal.import_plan("g", plan, "s", root, NOW)
    assert [i["state"] for i in rec["items"]] == ["done", "ready", "waiting", "blocked"]
    assert rec["waits"][0]["kind"] == "operator" and rec["stopped"] is False
    (root / ".tmp/session/autonomy").mkdir(parents=True)
    (root / ".tmp/session/autonomy/stopped-plans.json").write_text(
        json.dumps({str(plan.resolve()): {"open": 2}}), encoding="utf-8"
    )
    assert goal.import_plan("g", plan, "s", root, NOW)["stopped"] is True
    out = root / "back.md"
    goal.export_plan(rec, out, root)
    assert [line[:5] for line in out.read_text(encoding="utf-8").splitlines()[2:]] == [
        "- [x]",
        "- [ ]",
        "- [!]",
        "- [!]",
    ]
    assert (root / ".tmp/session/autonomy/active-plan").read_text(encoding="utf-8").strip() == str(out)
    rec["stopped"] = True
    goal.export_plan(rec, out, root)
    assert str(out.resolve()) in json.loads(
        (root / ".tmp/session/autonomy/stopped-plans.json").read_text(encoding="utf-8")
    )


def test_export_then_import_gives_an_equivalent_record(tmp_path: Path) -> None:
    plan = tmp_path / "p.md"
    plan.write_text(
        "# P\n- [x] one\n- [ ] two\n- [!] three - waiting: operator\n- [!] four - nope\n- [ ] five\n",
        encoding="utf-8",
    )
    first = goal.import_plan("g", plan, "s", tmp_path, NOW)
    first["items"][1]["state"] = "failed"  # a failed item rolls back as a blocked step
    out = tmp_path / "back.md"
    goal.export_plan(first, out, tmp_path)
    second = goal.import_plan("g", out, "s", tmp_path, NOW)

    def shape(rec: dict) -> list[tuple[str, str, str]]:
        return [(i["title"], i["state"], i.get("wait", "")) for i in rec["items"]]

    expected = shape(first)
    expected[1] = (expected[1][0], "blocked", "")
    assert shape(second) == expected
    assert [(w["kind"], w["item"]) for w in second["waits"]] == [(w["kind"], w["item"]) for w in first["waits"]]
    assert second["stopped"] is False and second["status"] == first["status"]


def test_lock_recovers_from_a_dead_holder_and_writes_are_atomic(gdir: Path) -> None:
    gdir.mkdir(parents=True)
    (gdir / ".lock").write_text(f"99999999 {os.times()[4]}", encoding="utf-8")
    _make(gdir)  # plain save does not lock; acquire does
    assert goal.acquire(gdir, "g1", "s1", now=NOW)["epoch"] == 1
    assert not [p for p in gdir.glob(".lock*") if p.name != ".lock"]  # persistent lock file only, no residue
    assert not list(gdir.glob("*.tmp"))


# --- CLI: goal ids, creation, reservation ownership, fenced release ---------------------------------------------


def _cli(gdir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    repo = Path(__file__).resolve().parents[3]
    env = {**os.environ, "IGX_GOAL_DIR": str(gdir), "IGX_GOAL_MODE": "shadow"}
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "scripts.hooks.igx_goal", *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


@pytest.mark.parametrize(
    "bad", ["C:\\Windows\\evil", "C:evil", "..", ".", "a/b", "..\\x", "../x", "/abs/x", "a:b", ".hidden", "x" * 65]
)
@pytest.mark.parametrize("verb", ["open", "import-plan"])
def test_invalid_goal_ids_are_an_error_and_write_nothing(tmp_path: Path, bad: str, verb: str) -> None:
    gdir = tmp_path / "igx-goals"
    plan = tmp_path / "plan.md"
    plan.write_text("- [ ] one\n", encoding="utf-8")
    extra = ["--plan", str(plan)] if verb == "import-plan" else []
    for shadow in ([], ["--shadow"]):
        got = _cli(gdir, *shadow, verb, bad, "--session", "s1", *extra)
        assert got.returncode == goal.INVALID and "bad goal id" in got.stderr, (bad, got.stderr)
    assert not list(tmp_path.rglob("*.json")) and not (tmp_path / "evil.json").exists()


def test_corrupt_record_is_an_error_and_is_never_replaced(tmp_path: Path) -> None:
    gdir = tmp_path / "igx-goals"
    gdir.mkdir()
    (gdir / "g1.json").write_text('{"stopped": true, broken', encoding="utf-8")
    got = _cli(gdir, "open", "g1", "--session", "s1")
    assert got.returncode == goal.INVALID and "unreadable" in got.stderr
    assert (gdir / "g1.json").read_text(encoding="utf-8") == '{"stopped": true, broken'


def test_two_processes_opening_a_new_goal_create_it_exactly_once(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    env = {**os.environ, "IGX_GOAL_DIR": str(tmp_path / "igx-goals"), "IGX_GOAL_MODE": "shadow"}
    for n in range(4):
        cmd = [sys.executable, "-m", "scripts.hooks.igx_goal", "open", f"new{n}", "--session"]
        procs = [
            subprocess.Popen(  # noqa: S603
                [*cmd, f"p{i}"], cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            for i in range(2)
        ]
        outs = [p.communicate(timeout=120) for p in procs]
        codes = sorted(p.returncode for p in procs)
        assert codes == [0, goal.REFUSED], (n, codes, outs)
        created = [o[0] for p, o in zip(procs, outs, strict=True) if p.returncode == 0]
        assert '"epoch": 1' in created[0]
        assert goal.load(tmp_path / "igx-goals", f"new{n}")["lease"]["epoch"] == 1


def _open_goal(gdir: Path, name: str = "g1", session: str = "s1") -> None:
    assert _cli(gdir, "open", name, "--session", session).returncode == 0


def test_reserve_records_the_producer_pid_and_dead_release_spares_live_producers(tmp_path: Path) -> None:
    gdir = tmp_path / "igx-goals"
    _open_goal(gdir)
    base = ["--session", "s1", "--epoch", "1", "--free-ram-mb", "1000", "--free-disk-mb", "1000"]
    started = _cli(gdir, "reserve", "g1", "--item", "a", "--scope", "x", "--pid", str(os.getpid()), "--started", *base)
    assert started.returncode == 0, started.stderr
    res = json.loads(started.stdout)["reservation"]
    assert res["pid"] == os.getpid() and res["materialized"] is True  # the producer, not the CLI process
    queued = _cli(gdir, "reserve", "g1", "--item", "b", "--scope", "y", *base)
    assert json.loads(queued.stdout)["reservation"]["pid"] == 0  # not started: no producer yet
    no_pid = _cli(gdir, "reserve", "g1", "--item", "c", "--scope", "z", "--started", *base)
    assert no_pid.returncode == goal.INVALID and "--pid" in no_pid.stderr
    spared = _cli(gdir, "release", "g1", "--dead", "--session", "s1", "--epoch", "1")
    assert json.loads(spared.stdout)["released"] == []  # live producer and not-started reservation stay
    table = json.loads((gdir / "alloc.json").read_text(encoding="utf-8"))
    table["reservations"][0]["pid"] = 99999999  # the producer died
    (gdir / "alloc.json").write_text(json.dumps(table), encoding="utf-8")
    dropped = _cli(gdir, "release", "g1", "--dead", "--session", "s1", "--epoch", "1")
    assert json.loads(dropped.stdout)["released"] == ["g1/a"]


def test_release_is_fenced_and_reserve_started_checks_the_epoch_first(tmp_path: Path) -> None:
    gdir = tmp_path / "igx-goals"
    _open_goal(gdir)
    assert _cli(gdir, "release", "g1", "--rid", "g1/a").returncode == goal.STALE  # no session / epoch
    assert _cli(gdir, "release", "g1", "--rid", "g1/a", "--session", "s1", "--epoch", "9").returncode == goal.STALE
    assert _cli(gdir, "release", "--rid", "g1/a", "--session", "s1", "--epoch", "1").returncode == goal.INVALID
    stale = _cli(
        gdir, "reserve", "g1", "--item", "a", "--scope", "x", "--pid", "1", "--started",
        "--session", "s1", "--epoch", "9", "--free-ram-mb", "9", "--free-disk-mb", "9",
    )  # fmt: skip
    assert stale.returncode == goal.STALE and not (gdir / "alloc.json").exists()
    ok = _cli(gdir, "release", "g1", "--rid", "g1/a", "--session", "s1", "--epoch", "1")
    assert ok.returncode == 0


def test_plain_pytest_run_with_empty_options_is_reusable() -> None:
    rec = goal.new_record("g", "o", "s", [], NOW)
    fp = {**FP, "options": ""}
    goal.test_record(rec, fp, {"tests.a.test_m::t1": "passed"}, ["tests/a/test_m.py"])
    assert goal.test_claim(rec, dict(fp), ["tests/a/test_m.py::t1"])["answer"] == "reuse"
    assert goal.test_claim(rec, dict(fp), ["tests/a/test_m.py"])["answer"] == "reuse"
    assert goal.test_claim(rec, {**fp, "options": "-x"}, ["tests/a/test_m.py::t1"])["answer"] == "run"
    assert goal.test_claim(rec, {**fp, "lock": ""}, ["tests/a/test_m.py::t1"])["answer"] == "run"


def _stopped_record(gdir: Path, name: str = "g1") -> bytes:
    gdir.mkdir(parents=True, exist_ok=True)
    rec = goal.new_record(name, "o", "s1", [], NOW)
    rec["stopped"] = True
    goal.save(gdir, rec)
    return (gdir / f"{name}.json").read_bytes()


@pytest.mark.parametrize("shadow", [[], ["--shadow"]])
def test_import_plan_never_replaces_an_existing_record(tmp_path: Path, shadow: list[str]) -> None:
    gdir = tmp_path / "igx-goals"
    plan = tmp_path / "plan.md"
    plan.write_text("- [ ] one\n", encoding="utf-8")
    before = _stopped_record(gdir)
    got = _cli(gdir, *shadow, "import-plan", "g1", "--session", "s2", "--plan", str(plan))
    assert got.returncode == goal.REFUSED and "never replaces" in got.stderr
    assert (gdir / "g1.json").read_bytes() == before  # the Operator stop survives
    (gdir / "g2.json").write_text("{broken", encoding="utf-8")
    assert _cli(gdir, *shadow, "import-plan", "g2", "--session", "s2", "--plan", str(plan)).returncode == goal.REFUSED
    assert (gdir / "g2.json").read_text(encoding="utf-8") == "{broken"
    fresh = _cli(gdir, *shadow, "import-plan", "g3", "--session", "s2", "--plan", str(plan))
    assert fresh.returncode == 0 and goal.load(gdir, "g3")["items"]


def test_goal_ids_are_full_matched_and_internal_names_are_reserved(tmp_path: Path) -> None:
    gdir = tmp_path / "igx-goals"
    for bad in ("g1\n", "alloc", "ALLOC", "nul", "con.x", ".lock", "g1\r"):
        with pytest.raises(goal.GoalError):
            goal.goal_path(gdir, bad)
    assert goal.goal_path(gdir, "g.1-x_y").name == "g.1-x_y.json"
    assert _cli(gdir, "open", "alloc", "--session", "s1").returncode == goal.INVALID
    assert not (gdir / "alloc.json").exists()


def test_release_cannot_drop_another_goals_reservation(tmp_path: Path) -> None:
    gdir = tmp_path / "igx-goals"
    _open_goal(gdir, "g1", "s1")
    _open_goal(gdir, "g2", "s2")
    free = ["--free-ram-mb", "1000", "--free-disk-mb", "1000"]
    got = _cli(
        gdir, "reserve", "g1", "--item", "a", "--scope", "x", "--pid", str(os.getpid()), "--started",
        "--session", "s1", "--epoch", "1", *free,
    )  # fmt: skip
    assert got.returncode == 0, got.stderr
    table = (gdir / "alloc.json").read_bytes()
    stolen = _cli(gdir, "release", "g2", "--rid", "g1/a", "--session", "s2", "--epoch", "1")
    assert stolen.returncode == goal.REFUSED and "belongs to goal g1" in stolen.stderr
    spared = _cli(gdir, "release", "g2", "--dead", "--session", "s2", "--epoch", "1")
    assert json.loads(spared.stdout)["released"] == []  # live producer of another goal
    assert (gdir / "alloc.json").read_bytes() == table
    own = _cli(gdir, "release", "g1", "--rid", "g1/a", "--session", "s1", "--epoch", "1")
    assert json.loads(own.stdout)["released"] == ["g1/a"]


def test_reserve_started_is_one_fenced_step_and_pid_must_be_positive(tmp_path: Path) -> None:
    gdir = tmp_path / "igx-goals"
    _open_goal(gdir)
    base = ["--session", "s1", "--epoch", "1", "--free-ram-mb", "1000", "--free-disk-mb", "1000"]
    for bad in ("0", "-5", "abc", "1.5", "", " ", "2147483648", "99999999999999999999"):
        got = _cli(gdir, "reserve", "g1", "--item", "a", "--scope", "x", "--pid", bad, "--started", *base)
        assert got.returncode == goal.INVALID and "bad pid" in got.stderr, (bad, got.stderr)
    assert not (gdir / "alloc.json").exists()
    assert _cli(gdir, "stop", "g1", "--session", "op").returncode == 0
    stopped = _cli(gdir, "reserve", "g1", "--item", "a", "--scope", "x", "--pid", "123", "--started", *base)
    assert stopped.returncode == goal.STOPPED and not (gdir / "alloc.json").exists()  # no reservation after a stop
    goal.create(gdir, goal.new_record("g9", "o", "s1", [], NOW))
    goal.reserve(gdir, "g9", "a", "s1", 1, ram_mb=1, disk_mb=1, scope=["q"], free=(9, 9), pid=0)
    with pytest.raises(goal.Stale):
        goal.materialize(gdir, "g9/a", 5, fence=("g9", "s1", 7))
    with pytest.raises(goal.Refused):
        goal.materialize(gdir, "g9/a", 5, fence=("g1", "s1", 1))
    goal.materialize(gdir, "g9/a", 5, fence=("g9", "s1", 1))
    assert goal._alloc(gdir)["reservations"][0]["pid"] == 5


def test_reserve_then_reserve_started_materializes_the_same_reservation(tmp_path: Path) -> None:
    gdir = tmp_path / "igx-goals"
    _open_goal(gdir)
    base = ["--session", "s1", "--epoch", "1", "--free-ram-mb", "1000", "--free-disk-mb", "1000"]
    first = _cli(gdir, "reserve", "g1", "--item", "a", "--scope", "x", "--ram-mb", "600", *base)
    assert json.loads(first.stdout)["reservation"]["materialized"] is False
    again = _cli(gdir, "reserve", "g1", "--item", "a", "--scope", "x", "--pid", "4242", "--started", *base)
    assert again.returncode == 0, again.stderr
    res = json.loads(again.stdout)["reservation"]
    assert res["materialized"] is True and res["pid"] == 4242
    table = json.loads((gdir / "alloc.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in table["reservations"]] == ["g1/a"] and table["reservations"][0]["pid"] == 4242


def test_library_reserve_without_pid_records_no_producer(gdir: Path) -> None:
    _make(gdir, "g1", "s1")
    got = goal.reserve(gdir, "g1", "x", "s1", 1, ram_mb=1, disk_mb=1, scope=["a"], free=(100, 100))
    assert got["reservation"]["pid"] == 0  # never the pid of the calling process
    assert goal.release(gdir, dead=lambda pid: True) == []  # a reservation without a producer is never dead


def test_options_omitted_is_unknown_and_explicit_empty_is_known(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[str | None] = []
    real = goal.fingerprint
    monkeypatch.setenv("IGX_GOAL_DIR", str(tmp_path / "igx-goals"))
    monkeypatch.setenv("IGX_GOAL_MODE", "shadow")
    assert goal.main(["open", "g1", "--session", "s1"]) == 0

    def spy(root: Path, options: str | None) -> dict:
        seen.append(options)
        return real(root, options)

    monkeypatch.setattr(goal, "fingerprint", spy)
    goal.main(["test-claim", "g1", "--targets", "tests/a.py"])
    goal.main(["test-claim", "g1", "--targets", "tests/a.py", "--options", ""])
    assert seen == [None, ""]
    rec = goal.new_record("g", "o", "s", [], NOW)
    assert real(tmp_path, None)["options"] is None and real(tmp_path, "")["options"] == ""
    goal.test_record(rec, {**FP, "options": None}, {"tests.a.test_m::t1": "passed"}, ["tests/a/test_m.py"])
    assert goal.test_claim(rec, {**FP, "options": None}, ["tests/a/test_m.py::t1"])["answer"] == "run"
    assert goal.test_claim(rec, {**FP, "options": ""}, ["tests/a/test_m.py::t1"])["answer"] == "run"
    goal.test_record(rec, {**FP, "options": ""}, {"tests.a.test_m::t1": "passed"}, ["tests/a/test_m.py"])
    assert goal.test_claim(rec, {**FP, "options": ""}, ["tests/a/test_m.py::t1"])["answer"] == "reuse"
    assert goal.test_claim(rec, {**FP, "options": None}, ["tests/a/test_m.py::t1"])["answer"] == "run"
