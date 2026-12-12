# © Artur Czarnecki. All rights reserved.
"""Reconcile and the reservation table: real availability, releases, reclaim, sub-agent producers, merged evidence."""

from __future__ import annotations

import dataclasses
import subprocess
import time
from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc

NOW = 100000.0
LIVE = 4242  # a pid the injected probe reports as alive


@pytest.fixture
def gdir(tmp_path: Path) -> Path:
    return tmp_path / ".git" / "igx-goals"


def _mk(gdir: Path, gid: str, session: str = "s1", *items: dict, **over: object) -> dict:
    rec = goal.new_record(gid, "order", session, [], NOW)
    for item in items:
        goal.set_item(rec, **item)
    rec.update(over)
    goal.save(gdir, rec)
    return rec


def _reserve(gdir: Path, gid: str, item: str, scope: list[str], session: str = "s1", **kw: object) -> dict:
    out = goal.reserve(
        gdir, gid, item, session, goal.load(gdir, gid)["lease"]["epoch"],
        ram_mb=1, disk_mb=1, scope=scope, free=(10**6, 10**6), now=NOW, **kw,
    )  # fmt: skip
    assert out["admitted"]
    return out


def _table(gdir: Path) -> dict[str, dict]:
    return {r["id"]: r for r in goal._alloc(gdir)["reservations"]}  # noqa: SLF001


def _probes(monkeypatch: pytest.MonkeyPatch, alive: set[int] | None = None, **kw: object) -> None:
    """The real ``local_probes`` with a controlled process table."""
    real = rc.local_probes
    live = alive or set()
    monkeypatch.setattr(
        rc,
        "local_probes",
        lambda g, n, free=None: dataclasses.replace(real(g, n, free), pid_alive=live.__contains__, **kw),
    )


def _judge(gdir: Path, gid: str, now: float = NOW) -> tuple[dict, str | None]:
    with goal.locked(gdir):
        rec = goal.load(gdir, gid)
        text, _ = rc._judge(rec, gdir, now, False)  # noqa: SLF001
        goal.save(gdir, rec)
    return goal.load(gdir, gid), text


def _agent(session: str = "s1", deadline: float = NOW + 3600, agent: str = "a-1") -> dict:
    return {"agent": agent, "session": session, "deadline": deadline}


# --- D-a: a step produced by a sub-agent of the live owning session is running, not dead ----------------------------


def test_subagent_step_of_the_owning_session_counts_as_running_and_is_not_requeued() -> None:
    rec = goal.new_record("g", "o", "s1", [], NOW)
    goal.set_item(rec, "a", state="running", producer=_agent(), attempts=0)
    d = rc.reconcile(rec, rc.Probes(now=NOW, pid_alive=lambda p: False))
    assert (d.outcome, d.waits, d.actions, d.refuse) == ("wait", ["a"], [], False)


@pytest.mark.parametrize(
    ("producer", "why"),
    [
        (_agent(session="s0"), "the session that owned the sub-agent no longer owns the goal (takeover)"),
        (_agent(deadline=NOW - 1), "deadline passed"),
        ({"agent": "a-1", "deadline": NOW + 9}, "no session recorded"),
        ({"deadline": NOW + 9}, "neither a pid nor a sub-agent"),
        (None, "no producer at all"),
    ],
)
def test_subagent_step_is_requeued_only_when_nothing_can_still_be_working(producer: dict | None, why: str) -> None:
    rec = goal.new_record("g", "o", "s1", [], NOW)
    goal.set_item(rec, "a", state="running", producer=producer, attempts=0)
    d = rc.reconcile(rec, rc.Probes(now=NOW), False)
    assert [(a["state"], a["attempts"], a["why"]) for a in d.actions] == [("ready", 1, "dead-producer")], why


def test_agent_producer_never_extends_a_lease_and_does_not_break_it() -> None:
    rec = goal.new_record("g", "o", "s1", [], NOW)
    goal.set_item(rec, "a", state="running", producer=_agent())
    assert goal.producers(rec) == []
    assert not goal.lease_alive(rec, NOW + 5000, lambda p: True, lambda s: None)


def test_cli_registers_a_subagent_producer(gdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    assert goal.main(["open", "g", "--order", "o", "--session", "s1"]) == 0
    args = ["item", "g", "--id", "a", "--state", "running", "--producer-agent", "pending", "--session", "s1"]
    assert goal.main([*args, "--epoch", "1"]) == 0
    prod = goal.load(gdir, "g")["items"][0]["producer"]
    assert prod["agent"] == "pending" and prod["session"] == "s1" and prod["deadline"] > time.time()


def _settle_payload(agent: str, message: str, session: str = "s1") -> dict:
    return {"agent_id": agent, "session_id": session, "last_assistant_message": message, "cwd": str(Path.cwd())}


@pytest.mark.parametrize(
    ("message", "state", "attempts"),
    [
        ("report\nDONE: merged", "delivered", 0),  # DONE is a hand-back, not acceptance
        ("BLOCKED: needs a decision", "blocked", 0),
        ("I ran out of turns", "ready", 1),  # failed (one attempt), re-queued at once by the post-event reconcile
    ],
)
def test_subagent_stop_settles_the_item_and_releases_its_reservation(
    gdir: Path, monkeypatch: pytest.MonkeyPatch, message: str, state: str, attempts: int
) -> None:
    (gdir.parent).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    monkeypatch.delenv("IGX_GOAL_MODE", raising=False)
    _mk(
        gdir,
        "g",
        "s1",
        {"item_id": "a", "state": "running", "producer": _agent(deadline=time.time() + 99), "scope": ["x"]},
    )
    _reserve(gdir, "g", "a", ["x"])
    other = _mk(gdir, "h", "s2", {"item_id": "a", "state": "running", "producer": _agent("s2", time.time() + 99)})
    monkeypatch.chdir(gdir.parent.parent)
    (gdir.parent.parent / ".git").mkdir(exist_ok=True)
    assert rc.settle_agent(_settle_payload("a-1", message)) == ["g/a"]
    item = goal.load(gdir, "g")["items"][0]
    assert (item["state"], item.get("attempts", 0), "producer" in item) == (state, attempts, False)
    assert "g/a" not in _table(gdir)
    assert goal.load(gdir, "h")["items"] == other["items"]  # another session's goal is never touched


def test_subagent_stop_matches_an_unregistered_agent_id_once_and_ignores_strangers(
    gdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    monkeypatch.delenv("IGX_GOAL_MODE", raising=False)
    (gdir.parent.parent / ".git").mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(gdir.parent.parent)
    soon = time.time() + 99
    _mk(gdir, "g", "s1", {"item_id": "a", "state": "running", "producer": _agent(agent="pending", deadline=soon)},
        {"item_id": "b", "state": "running", "producer": _agent(agent="pending", deadline=soon)})  # fmt: skip
    assert rc.settle_agent(_settle_payload("zz", "DONE: x")) == ["g/a"]  # exactly one pending item per hand-back
    assert [i["state"] for i in goal.load(gdir, "g")["items"]] == ["delivered", "running"]
    assert rc.settle_agent(_settle_payload("zz", "DONE: x", session="other")) == []
    assert rc.settle_agent({"session_id": "s1"}) == []


# --- item 4: local_probes reports real availability through the reservation table ---


def test_local_probes_refuse_a_scope_another_goal_holds_and_allow_a_disjoint_one(gdir: Path) -> None:
    _mk(gdir, "g1", "s1", {"item_id": "x", "scope": ["src/a"]})
    _reserve(gdir, "g1", "x", ["src/a"])
    _mk(gdir, "g2", "s2", {"item_id": "y", "scope": ["src"]}, {"item_id": "z", "scope": ["docs"]})
    probes = rc.local_probes(gdir, NOW)
    g2 = goal.load(gdir, "g2")
    assert probes.reservable({"id": "y", "goal": "g2", "scope": ["src"]}) is False  # overlaps g1's reservation
    assert probes.reservable({"id": "z", "goal": "g2", "scope": ["docs"]}) is True
    assert probes.reservable({"id": "x", "goal": "g1", "scope": ["src/a"]}) is True  # it already holds it
    d = rc.reconcile(g2, probes)
    assert d.items == ["z"] and d.outcome == "continue"  # y is starved, z runs: independent work still goes on


def test_local_probes_check_measured_headroom_minus_unstarted_reservations(gdir: Path) -> None:
    _mk(gdir, "g1", "s1", {"item_id": "x", "scope": ["a"]})
    goal.reserve(gdir, "g1", "x", "s1", 1, ram_mb=700, disk_mb=1, scope=["a"], free=(1000, 1000), now=NOW)
    probes = rc.local_probes(gdir, NOW, free=(1000, 1000))
    big = {"id": "y", "goal": "g2", "scope": ["b"], "ram_mb": 400}
    assert probes.reservable(big) is False  # 1000 - 700 pending < 400
    assert probes.reservable({**big, "ram_mb": 300}) is True
    assert probes.reservable({**big, "ram_mb": 0, "disk_mb": 1000}) is False
    goal.materialize(gdir, "g1/x", LIVE)  # now it runs: the measurement already reflects it
    assert probes.reservable(big) is True
    assert rc.local_probes(gdir, NOW, free=(0, 0)).reservable(big) is False  # unmeasurable RAM refuses


def test_two_goals_never_hold_one_scope_and_the_second_waits_on_resources(gdir: Path) -> None:
    _mk(gdir, "g1", "s1", {"item_id": "x", "scope": ["src"]})
    _mk(gdir, "g2", "s2", {"item_id": "y", "scope": ["src/a"]})
    _reserve(gdir, "g1", "x", ["src"])
    second = goal.reserve(gdir, "g2", "y", "s2", 1, ram_mb=1, disk_mb=1, scope=["src/a"], free=(9, 9), now=NOW)
    assert second["admitted"] is False
    d = rc.reconcile(goal.load(gdir, "g2"), rc.local_probes(gdir, NOW))
    assert (d.outcome, d.waits, d.items) == ("wait", ["resources"], [])
    assert [r["goal"] for r in goal._alloc(gdir)["reservations"]] == ["g1"]  # noqa: SLF001


# --- item 4: apply_actions executes the releases the actions name -----------------------------------------------------


def test_apply_actions_releases_exactly_what_the_actions_name(gdir: Path) -> None:
    rec = _mk(gdir, "g", "s1", {"item_id": "a", "state": "running"}, {"item_id": "b", "state": "running"})
    _reserve(gdir, "g", "a", ["a"])
    _reserve(gdir, "g", "b", ["b"])
    actions = [
        {"item": "a", "state": "ready", "attempts": 1, "why": "dead-producer", "release": True},
        {"item": "b", "state": "ready", "attempts": 1, "why": "input-changed", "release": False},
    ]
    assert rc.apply_actions(rec, actions) == []  # without a goals directory only the item state changes
    assert set(_table(gdir)) == {"g/a", "g/b"}
    assert rc.apply_actions(rec, actions, gdir) == ["g/a"]
    assert set(_table(gdir)) == {"g/b"}


# --- item 4: each reclaim case ----------------------------------------------------------------------------------------


def test_start_failed_before_a_pid_existed_the_unmaterialized_reservation_is_reclaimed(
    gdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probes(monkeypatch)
    _mk(gdir, "g", "s1", {"item_id": "a", "scope": ["x"]})
    r = _reserve(gdir, "g", "a", ["x"])["reservation"]
    assert (r["materialized"], r["pid"], r["deadline"]) == (False, 0, NOW + goal.RESERVE_TTL)
    rec, _ = _judge(gdir, "g", NOW + 60)  # a start may still be under way
    assert "g/a" in _table(gdir) and "reclaimed" not in rec
    rec, _ = _judge(gdir, "g", NOW + goal.RESERVE_TTL + 1)  # the deadline passed: the start never happened
    assert _table(gdir) == {} and rec["reclaimed"]["dropped"] == [{"id": "g/a", "why": "expired"}]
    assert rc.reconcile(rec, rc.local_probes(gdir, NOW)).items == ["a"]  # the item can start again


def test_failed_item_frees_its_reservation_at_once(gdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _probes(monkeypatch)
    _mk(gdir, "g", "s1", {"item_id": "a", "state": "failed"})
    _reserve(gdir, "g", "a", ["x"])
    _judge(gdir, "g", NOW + 1)
    assert _table(gdir) == {}


def test_crashed_executor_dead_pid_requeues_the_item_and_frees_the_reservation(
    gdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probes(monkeypatch, alive=set())
    prod = {"pid": 77, "deadline": NOW + 3600}
    _mk(gdir, "g", "s1", {"item_id": "a", "state": "running", "producer": prod, "scope": ["x"]})
    _reserve(gdir, "g", "a", ["x"], pid=77, started=True)
    rec, _ = _judge(gdir, "g", NOW + 5)
    assert _table(gdir) == {}
    assert (rec["items"][0]["state"], rec["items"][0]["attempts"]) == ("ready", 1)


def test_live_executor_keeps_its_reservation_past_the_start_deadline(
    gdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probes(monkeypatch, alive={77})
    prod = {"pid": 77, "deadline": NOW + 10**6}
    _mk(gdir, "g", "s1", {"item_id": "a", "state": "running", "producer": prod, "scope": ["x"]})
    _reserve(gdir, "g", "a", ["x"], pid=77, started=True)
    _judge(gdir, "g", NOW + 10 * goal.RESERVE_TTL)
    assert "g/a" in _table(gdir)


def test_executor_finished_done_item_releases_its_reservation(gdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _probes(monkeypatch, alive={77})  # even a still-living pid: the item is over
    _mk(gdir, "g", "s1", {"item_id": "a", "state": "done"})
    _reserve(gdir, "g", "a", ["x"], pid=77, started=True)
    _judge(gdir, "g", NOW + 1)
    assert _table(gdir) == {}


def test_producer_deadline_expired_requeues_and_releases_although_the_pid_lives(
    gdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probes(monkeypatch, alive={77})
    _mk(gdir, "g", "s1", {"item_id": "a", "state": "running", "producer": {"pid": 77, "deadline": NOW + 5}})
    _reserve(gdir, "g", "a", ["x"], pid=77, started=True)
    rec, _ = _judge(gdir, "g", NOW + 6)
    assert _table(gdir) == {} and rec["items"][0]["state"] == "ready"


def test_takeover_reowns_a_live_holder_and_frees_the_rest_without_double_allocation(
    gdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probes(monkeypatch, alive={77})
    prod = {"pid": 77, "deadline": NOW + 3600}
    _mk(
        gdir, "g", "old",
        {"item_id": "live", "state": "running", "producer": prod, "scope": ["a"]},
        {"item_id": "gone", "state": "running", "producer": {"pid": 78, "deadline": NOW + 3600}, "scope": ["b"]},
        {"item_id": "agent", "state": "running", "producer": _agent("old"), "scope": ["c"]},
        {"item_id": "idle", "scope": ["d"]},
    )  # fmt: skip
    _reserve(gdir, "g", "live", ["a"], "old", pid=77, started=True)
    _reserve(gdir, "g", "gone", ["b"], "old", pid=78, started=True)
    _reserve(gdir, "g", "agent", ["c"], "old")
    _reserve(gdir, "g", "idle", ["d"], "old")
    acquired = goal.acquire(gdir, "g", "new", now=NOW + 700, probe_pid=lambda p: False, transcript_mtime=lambda s: None)
    assert acquired["epoch"] == 2
    with pytest.raises(goal.Stale):  # the old owner is fenced out of the table
        goal.reserve(gdir, "g", "more", "old", 1, ram_mb=1, disk_mb=1, scope=["z"], free=(9, 9))
    _judge(gdir, "g", NOW + 701)
    table = _table(gdir)
    assert set(table) == {"g/live", "g/idle"}  # the dead pid and the old session's sub-agent are gone
    assert table["g/live"]["session"] == "new"  # the live executor now belongs to the new owner
    _mk(gdir, "h", "s9", {"item_id": "y", "scope": ["a"]})
    assert not goal.reserve(gdir, "h", "y", "s9", 1, ram_mb=1, disk_mb=1, scope=["a"], free=(9, 9))["admitted"]
    assert sorted(r["goal"] for r in goal._alloc(gdir)["reservations"]) == ["g", "g"]  # noqa: SLF001


def test_reclaim_sweeps_other_goals_too_so_a_dead_holder_cannot_starve_a_live_goal(
    gdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probes(monkeypatch)
    _mk(gdir, "dead", "gone", {"item_id": "x", "state": "running", "producer": {"pid": 9, "deadline": NOW + 9}})
    _reserve(gdir, "dead", "x", ["src"], "gone", pid=9, started=True)
    _mk(gdir, "live", "s1", {"item_id": "y", "scope": ["src/a"]})
    assert rc.reconcile(goal.load(gdir, "live"), rc.local_probes(gdir, NOW)).outcome == "wait"  # starved by it
    rec, _ = _judge(gdir, "live", NOW + 1)
    assert _table(gdir) == {}
    assert rc.reconcile(rec, rc.local_probes(gdir, NOW)).items == ["y"]


def test_reservation_of_a_missing_goal_is_dropped(gdir: Path) -> None:
    _mk(gdir, "gone", "s2")
    _reserve(gdir, "gone", "x", ["q"], "s2")
    (gdir / "gone.json").unlink()
    _mk(gdir, "g", "s1")
    with goal.locked(gdir):
        assert goal.reclaim_held(gdir, NOW, goal.load(gdir, "g")) == [{"id": "gone/x", "why": "goal-missing"}]


# --- D-b: evidence is judged against the merged remote-tracking ref, refreshed once, bounded ---


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


def test_evidence_follows_the_remote_after_one_bounded_fetch_not_the_stale_local_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin, work, other = tmp_path / "origin.git", tmp_path / "work", tmp_path / "other"
    _git(tmp_path, "init", "--bare", "-b", "development", str(origin))
    _git(tmp_path, "clone", str(origin), str(work))
    (work / "a").write_text("1", encoding="utf-8")
    _git(work, "add", "a")
    _git(work, "commit", "-m", "c1")
    _git(work, "branch", "-M", "development")
    _git(work, "push", "origin", "development")
    _git(tmp_path, "clone", str(origin), str(other))
    (other / "b").write_text("2", encoding="utf-8")
    _git(other, "add", "b")
    _git(other, "commit", "-m", "merged remotely")
    _git(other, "push", "origin", "development")
    merged = _git(other, "rev-parse", "HEAD")
    monkeypatch.chdir(work)
    gdir = work / ".git" / "igx-goals"
    rec = goal.new_record("g", "o", "s1", [], NOW)
    goal.set_item(rec, "a", state="done")
    goal.add_criterion(rec, "c1", "spec", "evidence", "v", ["a"])
    goal.mark_criterion(rec, "c1", met_sha=merged, now=NOW)
    probes = rc.local_probes(gdir, NOW)
    assert probes.evidence_valid(rec["acceptance"][0]) is False  # the SHA is not in this clone yet
    assert _git(work, "rev-parse", "--verify", "development") != merged  # the local branch is stale and stays so
    d = rc.reconcile(rec, probes)  # all done, nothing open: one fetch, then the evidence holds
    assert d.outcome == "close", d
    assert probes.refresh_remote() is False  # the pause bounds it: no second fetch for the same goals directory
    assert _git(work, "rev-parse", "origin/development") == merged
    assert _git(work, "rev-parse", "--verify", "development") != merged


def test_refresh_runs_only_when_evidence_alone_blocks_closing() -> None:
    calls: list[int] = []

    def refresh() -> bool:
        calls.append(1)
        return True

    def probes(valid: bool) -> rc.Probes:
        return rc.Probes(now=NOW, evidence_valid=lambda c: valid, refresh_remote=refresh)

    def rec(*criteria: tuple[str, str]) -> dict:
        r = goal.new_record("g", "o", "s", [], NOW)
        goal.set_item(r, "a", state="done")
        for cid, state in criteria:
            r["acceptance"].append({"id": cid, "state": state, "result": {"sha": "S"}, "check": {"inputs": ["a"]}})
        return r

    assert rc.reconcile(rec(("c", "met")), probes(True)).outcome == "close" and calls == []  # valid: no fetch
    assert rc.reconcile(rec(("c", "open"), ("d", "met")), probes(False)).derive == ["c", "d"] and calls == []
    assert rc.reconcile(rec(("c", "met")), probes(False)).outcome == "verify-goal" and calls == [1]  # one, still stale
    ready = goal.new_record("g", "o", "s", [], NOW)
    goal.set_item(ready, "a")
    assert rc.reconcile(ready, probes(False)).outcome == "continue" and calls == [1]  # work left: no fetch


def test_fetch_once_is_bounded_in_time_and_failures_are_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    def fake(argv: list[str], **kw: object) -> subprocess.CompletedProcess:
        seen.append(argv)
        assert kw["timeout"] == rc.FETCH_TIMEOUT
        return subprocess.CompletedProcess(argv, 1)

    monkeypatch.setattr(rc.subprocess, "run", fake)
    gdir = tmp_path / "igx-goals"
    assert rc._fetch_once(gdir, NOW) is False  # noqa: SLF001 - ran and failed
    assert rc._fetch_once(gdir, NOW + 10) is False  # noqa: SLF001 - paused, not repeated
    assert len(seen) == 1 and seen[0][-2:] == ["origin", "development"] and "fetch" in seen[0]
    assert rc._fetch_once(gdir, NOW + rc.FETCH_PAUSE + 1) is False  # noqa: SLF001
    assert len(seen) == 2


def test_dev_ref_falls_back_to_the_local_branch_only_without_a_remote_tracking_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = {"rc": 0}
    monkeypatch.setattr(rc.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, code["rc"]))
    assert rc._dev_ref(tmp_path) == "origin/development"  # noqa: SLF001
    code["rc"] = 1
    assert rc._dev_ref(tmp_path) == "development"  # noqa: SLF001
    assert goal.evidence_valid.__defaults__ is not None and "origin/development" in goal.evidence_valid.__defaults__
