"""Targeted tests for the read-only AUTONOMY OBSERVER (scripts/observer)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import pytest
from scripts.observer import autonomy_observer as cli
from scripts.observer import obs_lifecycle, obs_report
from scripts.observer import obs_sources as src
from scripts.observer.obs_store import Experiment, complete_lines, read_json, redact, single_instance

PREFIX = "D--repo"
SESSION = "11111111-2222-3333-4444-555555555555"


# --------------------------------------------------------------------------- fixtures


def _goal(
    items: list[dict],
    *,
    owner: str = SESSION,
    waits: list | None = None,
    sched_at: float = 1000.0,
    stopped: bool = False,
    active: list | None = None,
    dispatch: list | None = None,
) -> dict:
    return {
        "id": "g1",
        "status": "active",
        "stopped": stopped,
        "order": "test order",
        "items": items,
        "acceptance": [{"id": "A-1:acc", "state": "met", "check": {"kind": "x", "value": 1}}],
        "lease": {"owner": owner, "epoch": 1, "sessions": [owner]},
        "waits": waits or [],
        "schedule": {
            "at": sched_at,
            "active": active or [],
            "ready": ["A-2"],
            "dispatch": dispatch or [],
            "free_slots": 2,
            "blocked_by_total": 4,
            "blocked_roots": [{"item": "A-3", "reason": "r"}],
            "outcome": "wait",
        },
    }


def _items(a1: str = "done", a2: str = "ready", a3: str = "blocked", **extra: str) -> list[dict]:
    return [
        {"id": "A-1", "state": a1, "criteria": ["A-1:acc"], "after": [], "pr": "77"},
        {"id": "A-2", "state": a2, "criteria": [], "after": ["A-1"]},
        {"id": "A-3", "state": a3, "criteria": [], "after": [], "reason": extra.get("reason", "executor vanished")},
    ]


def _write_json(path: Path, data: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


class Sandbox:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.common = root / "repo" / ".git"
        self.goals = self.common / "igx-goals"
        self.goals.mkdir(parents=True)
        self.projects = root / "projects"
        self.txdir = self.projects / PREFIX
        self.txdir.mkdir(parents=True)
        self.reconcile = root / "reconcile.jsonl"
        self.reconcile.write_text("", encoding="utf-8")
        self.profile = root / "profile"
        self.profile.mkdir()
        self.data = root / "data"
        self.transcript = self.txdir / f"{SESSION}.jsonl"
        self.transcript.write_text("", encoding="utf-8")

    def args(self, **kw: object) -> argparse.Namespace:
        base = {
            "git_common_dir": str(self.common),
            "goals_dir": str(self.goals),
            "projects_dir": [str(self.projects)],
            "repo_prefix": [PREFIX],
            "reconcile_log": [str(self.reconcile)],
            "desktop_profile": [str(self.profile)],
            "no_github": True,
            "data_dir": str(self.data),
            "exp": "e1",
            "goal": ["g1"],
            "since": None,
            "interval": 0.01,
        }
        base.update(kw)
        return argparse.Namespace(**base)

    def append_tx(self, *records: dict, path: Path | None = None) -> None:
        with (path or self.transcript).open("a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")

    def observer(self, *, historical: bool = False) -> cli.Observer:
        args = self.args()
        exp = Experiment(self.data / "e1")
        if not exp.exists():
            exp = cli.cmd_init(args, mode="historical" if historical else "live")
        return cli.Observer(exp, cli.Env(args), ["g1"], historical=historical, gh_interval=1e9)

    def source_hashes(self) -> dict[str, str]:
        out = {}
        for p in [*self.goals.glob("*"), *self.projects.rglob("*"), self.reconcile]:
            if p.is_file():
                out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        return out


@pytest.fixture
def sb(tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path)


def _types(exp: Experiment) -> list[str]:
    return [e["type"] for e in exp.events()]


def _assistant(mid: str, uuid: str, text: str = "", tool: dict | None = None, out: int = 10) -> dict:
    content = [{"type": "text", "text": text}] if text else []
    if tool:
        content.append({"type": "tool_use", **tool})
    return {
        "type": "assistant",
        "uuid": uuid,
        "timestamp": "2026-12-11T10:00:00Z",
        "sessionId": SESSION,
        "message": {
            "id": mid,
            "model": "claude-x",
            "content": content,
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 5,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 20,
                "output_tokens": out,
            },
        },
    }


def _human(uuid: str, text: str) -> dict:
    return {
        "type": "user",
        "uuid": uuid,
        "timestamp": "2026-12-11T10:05:00Z",
        "origin": {"kind": "human"},
        "message": {"role": "user", "content": text},
    }


# --------------------------------------------------------------------------- store primitives


def test_redact_masks_secrets_and_caps() -> None:
    raw = "token ghp_" + "a" * 36 + " key=sk-" + "b" * 30 + " Authorization: Bearer abc.def.ghi1234 " + "x" * 500
    out = redact(raw, 120)
    assert "ghp_aaaa" not in out
    assert "sk-bbbb" not in out
    assert "abc.def.ghi1234" not in out
    assert len(out) <= 121


def test_complete_lines_keeps_partial_tail() -> None:
    lines, used = complete_lines(b'{"a":1}\n{"b":')
    assert lines == [b'{"a":1}']
    assert used == 8


def test_partial_line_is_read_once_completed(sb: Sandbox) -> None:
    ctx = src.Ctx("e", {})
    sb.reconcile.write_bytes(b'{"goal":"g1","time":5,')
    assert src.read_new_lines(ctx, sb.reconcile, "k") == []
    with sb.reconcile.open("ab") as fh:
        fh.write(b'"session":"s"}\n')
    assert len(src.read_new_lines(ctx, sb.reconcile, "k")) == 1
    assert src.read_new_lines(ctx, sb.reconcile, "k") == []


def test_truncated_file_restarts_cursor(sb: Sandbox) -> None:
    ctx = src.Ctx("e", {})
    sb.reconcile.write_text('{"x":1}\n{"x":2}\n', encoding="utf-8")
    assert len(src.read_new_lines(ctx, sb.reconcile, "k")) == 2
    sb.reconcile.write_text('{"y":1}\n', encoding="utf-8")
    assert [json.loads(x) for x in src.read_new_lines(ctx, sb.reconcile, "k")] == [{"y": 1}]


def test_small_growing_file_is_not_reread(sb: Sandbox) -> None:
    ctx = src.Ctx("e", {})
    sb.reconcile.write_text('{"x":1}\n', encoding="utf-8")
    assert len(src.read_new_lines(ctx, sb.reconcile, "k")) == 1
    for i in range(3):
        with sb.reconcile.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"x": i + 2}) + "\n")
        assert len(src.read_new_lines(ctx, sb.reconcile, "k")) == 1


def test_corrupt_goal_record_is_tolerated(sb: Sandbox) -> None:
    (sb.goals / "g1.json").write_text('{"id": "g1", "items": [', encoding="utf-8")
    obs = sb.observer()
    out = obs.tick()
    assert "goal-unreadable:g1" in out["problems"]
    assert "goal-baseline" not in _types(obs.exp)


def test_missing_sources_produce_no_events(tmp_path: Path) -> None:
    s = Sandbox(tmp_path)
    s.reconcile.unlink()
    s.transcript.unlink()
    obs = s.observer()
    out = obs.tick()
    assert out["events"] == 0


# --------------------------------------------------------------------------- goal records


def test_goal_diff_emits_state_changes_and_phases(sb: Sandbox) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items(a2="running", a3="ready")))
    obs = sb.observer()
    obs.tick()
    assert "goal-baseline" in _types(obs.exp)
    time.sleep(0.02)
    waits = [{"key": "w1", "kind": "operator", "item": "A-3", "arg": "need decision", "state": "live"}]
    _write_json(
        sb.goals / "g1.json", _goal(_items(a2="done", a3="blocked"), waits=waits, sched_at=2000.0, owner="new-owner")
    )
    obs.tick()
    evs = obs.exp.events()
    by = {(e["type"], e["item"]): e for e in evs}
    assert by[("item-state-change", "A-2")]["phase"] == "delivered"
    assert by[("item-state-change", "A-3")]["phase"] == "blocked"
    assert by[("operator-wait-opened", "A-3")]["phase"] == "escalated"
    assert ("lease-owner-change", "") in by
    assert sum(1 for e in evs if e["type"] == "schedule") == 2
    assert "new-owner" in obs.state["links"]


def test_restart_does_not_duplicate_events(sb: Sandbox) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items()))
    sb.reconcile.write_text(
        json.dumps({"time": 900, "goal": "g1", "session": SESSION, "item": "A-3", "agent": "a1", "settled": "failed"})
        + "\n",
        encoding="utf-8",
    )
    sb.append_tx(_assistant("m1", "u1", "ESCALATION: scope-cost budget"))
    obs = sb.observer()
    obs.tick()
    first = obs.exp.events_path.read_bytes()
    assert first
    # a new process: fresh Observer from the persisted state; also drop the cursors to force a full re-read
    st = obs.exp.load_state()
    st["cursors"] = {}
    st.pop("goals")
    obs.exp.save_state(st)
    obs2 = cli.Observer(Experiment(obs.exp.root), cli.Env(sb.args()), ["g1"], gh_interval=1e9)
    obs2.tick()
    assert obs2.exp.events_path.read_bytes() == first
    ids = [e["id"] for e in obs2.exp.events()]
    assert len(ids) == len(set(ids))


def test_schedule_from_goal_and_reconcile_log_is_one_event(sb: Sandbox) -> None:
    g = _goal(_items(), sched_at=1234.5)
    _write_json(sb.goals / "g1.json", g)
    sb.reconcile.write_text(
        json.dumps({"time": 1234.6, "goal": "g1", "session": SESSION, "new": "allow", "schedule": g["schedule"]})
        + "\n",
        encoding="utf-8",
    )
    obs = sb.observer()
    obs.tick()
    assert _types(obs.exp).count("schedule") == 1
    assert "stop-decision" in _types(obs.exp)


def test_reconcile_log_settles_reclaims_and_filters_goals(sb: Sandbox) -> None:
    rows = [
        {"time": 10, "goal": "g1", "session": "s1", "item": "A-3", "agent": "x", "settled": "failed"},
        {
            "time": 11,
            "goal": "g1",
            "session": "s1",
            "reclaimed": [{"id": "g1/A-2", "why": "stale"}],
            "recovery": "executor finished, notification lost",
            "new": "block",
        },
        {"time": 12, "goal": "other", "session": "s9", "new": "allow"},
    ]
    sb.reconcile.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    obs = sb.observer()
    obs.tick()
    evs = obs.exp.events()
    t = [e["type"] for e in evs]
    assert "executor-settled" in t
    assert "reservation-reclaimed" in t
    assert "recovery-signal" in t
    assert all(e["goal"] in ("g1", "") for e in evs)
    assert obs.state["links"]["s1"] == ["g1"]
    assert "s9" not in obs.state["links"]


# --------------------------------------------------------------------------- transcripts


def test_transcript_tokens_dedup_and_events(sb: Sandbox) -> None:
    spawn = {
        "id": "tu1",
        "name": "Agent",
        "input": {"description": "Implement A-2", "subagent_type": "igx-implementer", "prompt": "do A-2"},
    }
    sb.append_tx(
        _assistant("m1", "u1", out=3),
        _assistant("m1", "u2", tool=spawn, out=40),  # same API message, later usage
        _human("u3", "please resume ghp_" + "z" * 36),
        {
            "type": "user",
            "uuid": "u4",
            "timestamp": "2026-12-11T10:06:00Z",
            "origin": {"kind": "human"},
            "message": {"content": "<command-name>/igx-run-plan</command-name><command-args>stop</command-args>"},
        },
        {
            "type": "user",
            "uuid": "u5",
            "isMeta": True,
            "timestamp": "2026-12-11T10:07:00Z",
            "message": {"content": "Stop hook feedback: [goal g1] Dispatch now A-2"},
        },
        {"type": "api-request", "credential": "SECRET-SHOULD-NOT-APPEAR"},
    )
    sub = sb.txdir / SESSION / "subagents" / "agent-abc123.jsonl"
    sub.parent.mkdir(parents=True)
    (sub.parent / "agent-abc123.meta.json").write_text(
        json.dumps({"agentType": "igx-reviewer", "description": "Review A-2"}), encoding="utf-8"
    )
    sb.append_tx(_assistant("m9", "s1", "BLOCKED: missing fixture for A-2"), path=sub)
    obs = sb.observer(historical=True)
    obs.tick()
    obs.tick()
    evs = obs.exp.events()
    t = [e["type"] for e in evs]
    assert "executor-spawned" in t
    assert "operator-message" in t
    assert "operator-stop" in t
    assert "stop-hook-directive" in t
    assert "executor-blocked" in t
    assert obs.state["links"][SESSION] == ["g1"]
    assert obs.state["links"]["abc123"] == ["g1"]  # child linked through its parent
    raw = obs.exp.events_path.read_text(encoding="utf-8") + obs.exp.tokens_path.read_text(encoding="utf-8")
    assert "SECRET-SHOULD-NOT-APPEAR" not in raw
    assert "zzzzzzzz" not in raw
    rep = obs_report.build(obs.exp)
    tok = rep["goals"]["g1"]["metrics"]["tokens"]["by_role"]
    assert tok["orchestrator"]["requests"] == 1
    assert tok["orchestrator"]["output"] == 40
    assert tok["reviewer"]["requests"] == 1


def test_live_baseline_ignores_existing_history(sb: Sandbox) -> None:
    sb.append_tx(_human("old", "historical message"))
    args = sb.args(foreground=False)
    exp = cli.cmd_init(args, mode="live")
    obs = cli.Observer(exp, cli.Env(args), ["g1"], gh_interval=1e9)
    obs.baseline()
    obs.tick()
    assert "operator-message" not in _types(exp)
    sb.append_tx(_human("new", "new message"))
    obs.tick()
    assert _types(exp).count("operator-message") == 1


# --------------------------------------------------------------------------- safety


def test_observer_never_modifies_sources(sb: Sandbox) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items()))
    _write_json(sb.goals / "alloc.json", {"reservations": [], "seq": 3})
    sb.reconcile.write_text(json.dumps({"time": 1, "goal": "g1", "session": "s"}) + "\n", encoding="utf-8")
    sb.append_tx(_assistant("m1", "u1", "hello"))
    before = sb.source_hashes()
    obs = sb.observer(historical=True)
    for _ in range(3):
        obs.tick()
    assert sb.source_hashes() == before
    assert not any(p.is_relative_to(sb.goals) for p in obs.exp.root.rglob("*"))


def test_reading_never_blocks_a_concurrent_atomic_replace(sb: Sandbox) -> None:
    """The goal-record writer (igx_goal: temp file + os.replace with bounded retry) never fails while we read."""
    from scripts.hooks.igx_goal import _write_json as goal_write  # the real writer, used read-only here

    path = sb.goals / "g1.json"
    goal_write(path, _goal(_items()))
    errors: list[BaseException] = []
    stop = threading.Event()

    def writer() -> None:
        for i in range(300):
            try:
                goal_write(path, _goal(_items(), sched_at=float(i)))
            except PermissionError as exc:  # the writer gave up: the reader blocked it
                errors.append(exc)
        stop.set()

    th = threading.Thread(target=writer)
    th.start()
    reads = 0
    while not stop.is_set():
        data = read_json(path)
        assert data is None or isinstance(data, dict)
        reads += 1
    th.join()
    assert not errors
    assert reads > 0


def test_single_instance_lock(sb: Sandbox) -> None:
    from scripts.observer.obs_store import single_instance

    lock = sb.root / "x.lock"
    with single_instance(lock) as a:
        assert a
        with single_instance(lock) as b:
            assert not b


# --------------------------------------------------------------------------- CLI, manual marks, report


def test_mark_classify_and_report(sb: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items(a3="blocked")))
    obs = sb.observer()
    obs.tick()
    time.sleep(0.02)  # the schedule below is written before the mark, inside the LIVE window
    _write_json(sb.goals / "g1.json", _goal(_items(a3="ready"), sched_at=time.time(), dispatch=["A-3"]))
    time.sleep(0.02)
    common = ["--data-dir", str(sb.data), "--exp", "e1"]
    assert (
        cli.main(
            ["mark", *common, "--kind", "intervention", "--goal", "g1", "--item", "A-3", "--note", "unblocked by hand"]
        )
        == 0
    )
    obs.tick()
    esc = obs.exp.events()[0]
    assert cli.main(["classify", *common, "--event", esc["id"], "--verdict", "unnecessary", "--by", "auditor"]) == 0
    assert cli.main(["report", *common, "--json"]) == 0
    printed = capsys.readouterr().out
    assert '"goals"' in printed
    rep = obs_report.build(obs.exp)
    m = rep["goals"]["g1"]["metrics"]
    assert m["hic"]["value"] == 1
    assert m["hic"]["by_type"] == {"operator-intervention": 1}
    assert m["ttfi"]["value"] is not None
    assert m["unnecessary_escalation_rate"]["basis"] in ("fact", "unavailable")
    assert (obs.exp.root / "reports" / "latest.md").is_file()
    links = rep["goals"]["g1"]["interventions"]
    assert links and links[0]["type"] == "operator-intervention"


def test_unnecessary_escalation_rate_needs_classification(sb: Sandbox) -> None:
    sb.append_tx(_assistant("m1", "u1", "ESCALATION: contradiction two rules"))
    sb.append_tx(_human("h1", "[goal g1] continue"))
    obs = sb.observer(historical=True)
    obs.state.setdefault("links", {})[SESSION] = ["g1"]
    obs.tick()
    m = obs_report.build(obs.exp)["goals"]["g1"]["metrics"]
    assert m["unnecessary_escalation_rate"]["basis"] == "unavailable"
    esc = next(e for e in obs.exp.events() if e["type"] == "escalation")
    obs.exp.append_manual({"kind": "classification", "event": esc["id"], "verdict": "unnecessary", "by": "a"})
    m = obs_report.build(obs.exp)["goals"]["g1"]["metrics"]
    assert m["unnecessary_escalation_rate"]["value"] == 1.0


def test_report_metrics_from_schedule_series(sb: Sandbox) -> None:
    obs = sb.observer(historical=True)
    rows = [
        {
            "time": 1000,
            "goal": "g1",
            "session": "s",
            "schedule": {
                "at": 1000,
                "active": ["A"],
                "ready": ["B"],
                "free_slots": 1,
                "blocked_by_total": 6,
                "blocked_roots": [{"item": "C"}, {"item": "D"}],
            },
        },
        {
            "time": 1600,
            "goal": "g1",
            "session": "s",
            "schedule": {
                "at": 1600,
                "active": [],
                "ready": ["B"],
                "free_slots": 2,
                "blocked_by_total": 6,
                "blocked_roots": [{"item": "C"}, {"item": "D"}],
            },
        },
        {
            "time": 2200,
            "goal": "g1",
            "session": "s",
            "schedule": {"at": 2200, "active": [], "ready": [], "free_slots": 2},
        },
    ]
    sb.reconcile.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    obs.tick()
    m = obs_report.build(obs.exp)["goals"]["g1"]["metrics"]
    assert m["blockage_amplification"]["value"] == 3.0
    assert m["idle_with_ready_work"]["value"] == 600.0
    # 1 of 2 slots busy for 600 s, 0 of 2 for 600 s, then the last state holds to the window end (capped at 1 h)
    assert m["executor_utilization"]["value"] == pytest.approx(600 / (1200 + 1200 + 2 * 3600), abs=0.001)
    assert m["escalation_rate"]["basis"] == "unavailable"  # no delivered item: never reported as zero


def test_incident_chain_links_intervention_to_recovery() -> None:
    def ev(t: float, typ: str, **kw: object) -> dict:
        return {
            "id": f"{typ}{t}",
            "t": t,
            "ts": str(t),
            "type": typ,
            "goal": "g",
            "item": kw.get("item", ""),
            "phase": kw.get("phase", ""),
            "operator": kw.get("operator", "none"),
            "after": kw.get("after"),
            "source": "x",
            "reason": "",
        }

    evs = [
        ev(1, "item-state-change", item="A", phase="blocked", after="blocked"),
        ev(2, "operator-message", phase="intervention", operator="confirmed"),
        ev(3, "item-state-change", item="A", phase="unblocked", after="ready"),
        ev(4, "item-state-change", item="A", phase="delivered", after="done"),
        ev(5, "item-state-change", item="B", phase="blocked", after="blocked"),
        ev(6, "item-state-change", item="B", phase="delivered", after="done"),
    ]
    inc = {i["key"]: i for i in obs_report.build_incidents(evs)}
    assert inc["A"]["autonomous"] is False
    assert set(inc["A"]["phases"]) >= {"blocked", "intervention", "unblocked", "recovered"}
    assert inc["B"]["autonomous"] is True
    links = obs_report.link_interventions(evs)
    assert links[0]["next_recovery"] == "item-state-change"
    assert links[0]["latency_s"] == 1.0


def test_stop_command_writes_stop_file(sb: Sandbox) -> None:
    cli.cmd_init(sb.args(), mode="live")
    assert cli.main(["stop", "--data-dir", str(sb.data), "--exp", "e1", "--wait", "0"]) == 0
    assert (sb.data / "e1" / "STOP").is_file()


def test_run_loop_resumes_and_stops(sb: Sandbox) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items()))
    exp = cli.cmd_init(sb.args(), mode="live")
    env = cli.Env(sb.args())
    assert cli.run_loop(exp, env, ["g1"], 0.01, max_ticks=2) == 0
    assert cli.run_loop(exp, env, ["g1"], 0.01, max_ticks=2) == 0
    t = _types(exp)
    assert t.count("observer-start") == 2
    assert t.count("observer-stop") == 2
    assert t.count("goal-baseline") == 1
    assert not exp.pid_path.exists()


def test_app_injected_blocks_are_not_operator_messages(sb: Sandbox) -> None:
    sb.append_tx(
        _human("n1", '<system-reminder>\nThe session "P0" you started finished.\n</system-reminder>\n'),
        _human("n2", "<system-reminder>note</system-reminder> please merge the ready PRs"),
    )
    obs = sb.observer(historical=True)
    obs.tick()
    msgs = [e for e in obs.exp.events() if e["type"] == "operator-message"]
    assert [m["reason"] for m in msgs] == ["please merge the ready PRs"]
    assert "app-notice" in _types(obs.exp)


def test_ttfi_ignores_the_launching_order(sb: Sandbox) -> None:
    from scripts.observer.obs_store import parse_iso

    t0 = parse_iso("2026-12-11T10:00:00Z")
    launch = _human("h0", "run the campaign [goal g1]")
    launch["timestamp"] = "2026-12-11T10:00:00Z"
    later = _human("h1", "unblock A-3")
    later["timestamp"] = "2026-12-11T10:06:00Z"
    sb.append_tx(launch, later)
    sb.reconcile.write_text(
        json.dumps(
            {
                "time": t0 + 60,
                "goal": "g1",
                "session": SESSION,
                "schedule": {"at": t0 + 60, "active": ["A-1"], "ready": [], "free_slots": 1},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    obs = sb.observer(historical=True)
    obs.tick()
    m = obs_report.build(obs.exp)["goals"]["g1"]["metrics"]
    assert m["ttfi"]["value"] == 300.0
    assert m["ttfi"]["interventions_before_autonomy"] == 1
    assert m["hic"]["value"] == 1
    assert m["hic"]["by_category"] == {"initial-order": 1, "required": 1}


# --------------------------------------------------------------------------- review follow-ups


def test_failing_collector_does_not_lose_other_events(sb: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items()))
    obs = sb.observer()
    obs.tick()

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("source exploded")

    monkeypatch.setattr(src, "collect_alloc", boom)
    _write_json(sb.goals / "g1.json", _goal(_items(a3="ready")))
    out = obs.tick()
    assert "collector-error:alloc" in out["problems"]
    assert any(e["type"] == "item-state-change" and e["item"] == "A-3" for e in obs.exp.events())
    assert "source exploded" in (obs.exp.root / "observer.log").read_text(encoding="utf-8")


def test_over_long_line_is_skipped_not_stalled(sb: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(src, "MAX_CHUNK", 64)
    ctx = src.Ctx("e", {})
    sb.reconcile.write_bytes(b"x" * 200 + b"\n" + b'{"ok":1}\n')
    got: list[bytes] = []
    for _ in range(6):
        got += src.read_new_lines(ctx, sb.reconcile, "k")
    assert got == [b'{"ok":1}']
    assert any(p.startswith("line-too-long:") for p in ctx.problems)


def test_worktree_reconcile_logs_are_discovered(sb: Sandbox) -> None:
    wt_log = sb.root / "_wt" / "repo" / "wt1" / ".tmp" / "session" / "autonomy" / "reconcile.jsonl"
    wt_log.parent.mkdir(parents=True)
    wt_log.write_text(json.dumps({"time": 10, "goal": "g1", "session": "s7", "new": "block"}) + "\n", encoding="utf-8")
    env = cli.Env(sb.args(reconcile_log=None))
    paths = env.reconcile_paths()
    assert wt_log in paths
    assert paths[0] == sb.root / "repo" / ".tmp" / "session" / "autonomy" / "reconcile.jsonl"
    exp = cli.cmd_init(sb.args(reconcile_log=None), mode="historical")
    obs = cli.Observer(exp, env, ["g1"], historical=True, gh_interval=1e9)
    obs.tick()
    assert obs.state["links"]["s7"] == ["g1"]
    label = obs._label(wt_log)
    assert label.startswith("log-") and label == obs._label(wt_log)  # stable per path, not per position


def test_live_window_excludes_pre_start_time(sb: Sandbox) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items(), sched_at=1000.0, active=["A-2"]))
    obs = sb.observer()
    obs.tick()
    rep = obs_report.build(obs.exp)["goals"]["g1"]
    created = float(obs.exp.meta["created_t"])
    assert all(r["t"] >= created for r in rep["slots"])
    util = rep["metrics"]["executor_utilization"]
    assert util["observed_s"] <= rep["window"]["hours"] * 3600 + 60


def test_redaction_covers_json_keys_and_structured_fields() -> None:
    assert "abc123secret" not in redact('{"api_key": "abc123secret"}')
    ev = src.make_event("e", key="k", type="x", source="s", ts=1.0, after={"note": "token=abc123secret"})
    assert "abc123secret" not in json.dumps(ev)


def test_append_events_never_glues_onto_a_torn_line(sb: Sandbox) -> None:
    exp = cli.cmd_init(sb.args(), mode="live")
    exp.events_path.write_text('{"torn": ', encoding="utf-8")
    exp.append_events([src.make_event("e1", key="a", type="x", source="s", ts=1.0)])
    lines = exp.events_path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[-1])["type"] == "x"


def test_operator_wait_closes_on_goal_recovery(sb: Sandbox) -> None:
    exp = cli.cmd_init(sb.args(), mode="historical")
    mk = src.make_event
    exp.append_events(
        [
            mk("e1", key="a", type="escalation", source="s", ts=1000.0, goal="g1", phase="escalated"),
            mk("e1", key="b", type="goal-status-change", source="s", ts=1100.0, goal="g1", after={"stopped": False}),
            mk("e1", key="c", type="item-state-change", source="s", ts=2000.0, goal="g1", item="A-1", after="done"),
        ]
    )
    rt = obs_report.build(exp)["goals"]["g1"]["metrics"]["autonomous_runtime"]
    assert rt["waiting_for_operator_s"] == 100.0


# --------------------------------------------------------------------------- operator interface (igx-observer skill)


def _json_out(capsys: pytest.CaptureFixture[str]) -> dict:
    return json.loads(capsys.readouterr().out)


def test_start_without_goals_monitors_every_open_goal(sb: Sandbox) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items(), stopped=True))
    _write_json(sb.goals / "g2.json", {**_goal(_items()), "id": "g2"})
    _write_json(sb.goals / "old.json", {**_goal(_items()), "id": "old", "status": "done"})
    _write_json(sb.goals / "alloc.json", {"reservations": {}, "seq": 1})
    found = cli.detect_goals(sb.goals)
    assert [g["goal"] for g in found] == ["g1", "g2"]
    assert found[0]["stopped"] is True
    exp = cli.cmd_init(sb.args(goal=None, exp=None), mode="live")
    assert exp.root.name.startswith("live-")
    assert exp.meta["goals"] == ["g1", "g2"]
    for p in sb.goals.glob("*.json"):
        p.unlink()
    with pytest.raises(SystemExit, match="no goal found"):
        cli.cmd_init(sb.args(goal=None, exp="e2"), mode="live")
    assert not (sb.data / "e2").exists()  # a refused start leaves nothing behind
    assert cli.cmd_init(sb.args(goal=["x"], exp="e2"), mode="live").meta["goals"] == ["x"]


def test_start_and_resume_refuse_a_second_running_observer(sb: Sandbox) -> None:
    exp = cli.cmd_init(sb.args(), mode="live")
    exp.pid_path.write_text(str(os.getpid()), encoding="utf-8")
    assert cli.running_observers(sb.data) == []  # a live pid without the experiment lock is a stale pid file
    with single_instance(exp.lock_path):  # a live process holds the experiment
        assert cli.running_observers(sb.data) == [{"experiment": "e1", "pid": os.getpid()}]
        with pytest.raises(SystemExit, match="already running"):
            cli.cmd_start(sb.args(exp="e2", foreground=True))
        with pytest.raises(SystemExit, match="already running"):
            cli.cmd_resume(sb.args(goal=None, interval=None))
        with single_instance(sb.data / "start.lock"):  # a start in progress elsewhere
            with pytest.raises(SystemExit, match="in progress"):
                cli.cmd_start(sb.args(exp="e3", foreground=True))
    with pytest.raises(SystemExit, match="already exists"):
        cli.cmd_init(sb.args(), mode="live")  # an existing experiment is never overwritten
    assert not (sb.data / "e2").exists() and not (sb.data / "e3").exists()


def test_resume_restores_sources_goals_and_keeps_data(sb: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items()))
    exp = cli.cmd_init(sb.args(interval=7.0), mode="live")
    env = cli.Env(sb.args())
    assert cli.run_loop(exp, env, ["g1"], 0.01, max_ticks=2) == 0
    before = [e["id"] for e in exp.events()]
    assert exp.meta.get("stopped_at")
    seen: dict = {}
    monkeypatch.setattr(cli, "spawn_daemon", lambda e, a, g: seen.update(exp=e.root.name, args=a, goals=g) or 0)
    bare = argparse.Namespace(**{k: None for k in vars(sb.args())}, allow_concurrent=False)
    bare.data_dir = str(sb.data)
    (sb.data / "CURRENT").write_text("e1", encoding="utf-8")
    assert cli.cmd_resume(bare) == 0
    assert seen["goals"] == ["g1"] and seen["args"].interval == 7.0
    assert seen["args"].goals_dir == str(sb.goals) and seen["args"].no_github is True
    assert (sb.data / "CURRENT").read_text(encoding="utf-8") == "e1"
    assert cli.run_loop(exp, env, ["g1"], 0.01, max_ticks=1) == 0  # the resumed daemon
    after = [e["id"] for e in exp.events()]
    assert after[: len(before)] == before and len(after) > len(before)
    assert len(exp.meta["resumed_at"]) == 1


def test_manual_mark_is_not_counted_twice(sb: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    exp = cli.cmd_init(sb.args(goal=["g1", "g2"]), mode="historical")
    now = time.time()
    auto = src.make_event(
        "e1", key="m", type="operator-message", source="transcript", ts=now - 60, goal="g1",
        operator="confirmed", phase="intervention",
    )  # fmt: skip
    exp.append_events([auto])
    common = ["--data-dir", str(sb.data), "--exp", "e1"]
    assert cli.main(["mark", *common, "--kind", "merge", "--goal", "g1", "--pr", "#1600"]) == 0
    first = _json_out(capsys)
    assert first["duplicate_of"] == auto["id"] and first["counted"] is False
    assert cli.main(["mark", *common, "--kind", "merge", "--goal", "g2", "--pr", "1600"]) == 0
    g2 = _json_out(capsys)
    assert g2["counted"] is True and g2["goals"] == ["g2"]
    assert cli.main(["mark", *common, "--kind", "merge", "--goal", "g2", "--pr", "1600"]) == 0
    assert _json_out(capsys)["duplicate_of"] == g2["marked"]  # the same mark twice
    assert cli.main(["mark", *common, "--kind", "approval", "--goal", "g1", "--distinct"]) == 0
    assert _json_out(capsys)["counted"] is True
    assert cli.main(["mark", *common, "--kind", "answer"]) == 0
    assert "warning" in _json_out(capsys)  # two goals monitored, none named
    rep = obs_report.build(exp)["goals"]
    assert rep["g1"]["metrics"]["hic"]["value"] == 2  # transcript message + distinct approval
    assert rep["g1"]["metrics"]["hic"]["duplicate_marks"] == 1
    assert rep["g2"]["metrics"]["hic"]["value"] == 1
    assert exp.manual_path.read_text(encoding="utf-8").count('"pr": "1600"') == 3  # nothing is deleted


def test_repeat_of_a_distinct_mark_counts_once(sb: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    cli.cmd_init(sb.args(), mode="live")
    common = ["--data-dir", str(sb.data), "--exp", "e1", "--kind", "merge", "--pr", "5"]
    assert cli.main(["mark", *common, "--distinct"]) == 0
    first = _json_out(capsys)
    assert first["counted"] is True
    assert cli.main(["mark", *common]) == 0
    assert _json_out(capsys)["duplicate_of"] == first["marked"]


def test_historical_default_includes_finished_goals(sb: Sandbox) -> None:
    _write_json(sb.goals / "open.json", {**_goal(_items()), "id": "open"})
    _write_json(sb.goals / "old.json", {**_goal(_items()), "id": "old", "status": "done"})
    assert cli.cmd_init(sb.args(goal=None, exp="h1"), mode="historical").meta["goals"] == ["old", "open"]
    assert cli.cmd_init(sb.args(goal=None, exp="l1"), mode="live").meta["goals"] == ["open"]


def test_mark_defaults_to_the_only_monitored_goal(sb: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    cli.cmd_init(sb.args(), mode="live")
    assert cli.main(["mark", "--data-dir", str(sb.data), "--exp", "e1", "--kind", "intervention"]) == 0
    out = _json_out(capsys)
    assert out["goals"] == ["g1"] and out["counted"] is True
    common = ["--data-dir", str(sb.data), "--exp", "e1"]
    assert cli.main(["mark", *common, "--kind", "merge", "--pr", "#4242", "--distinct"]) == 0
    out = _json_out(capsys)  # a PR that is no goal item still counts in the only monitored goal
    assert out["goals"] == ["g1"] and out["counted"] is True


def test_spawn_verification_ignores_a_stale_pid_file(sb: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    exp = cli.cmd_init(sb.args(), mode="live")
    exp.pid_path.write_text(str(os.getpid()), encoding="utf-8")  # a reused pid, no experiment lock

    class Failed:
        pid = 1

        def poll(self) -> int:
            return 3

    assert cli._await_daemon(exp, 0.5, Failed()) == 0  # type: ignore[arg-type]
    with single_instance(exp.lock_path):  # the experiment is really observed: no second daemon
        assert cli.spawn_daemon(exp, sb.args(interval=1.0), ["g1"]) == 1
    assert _json_out(capsys)["error"] == "this experiment is already observed"


def test_status_list_and_summary(sb: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items(), stopped=True))
    obs = sb.observer()
    obs.tick()
    obs.snapshot([])
    obs.exp.save_state(obs.state)
    (sb.data / "CURRENT").write_text("e1", encoding="utf-8")
    common = ["--data-dir", str(sb.data)]
    assert cli.main(["status", *common]) == 0
    st = _json_out(capsys)
    assert st["experiment"] == "e1" and st["running"] is False and st["duration_s"] >= 0
    assert st["goals"]["g1"]["stopped"] is True and st["goals"]["g1"]["total"] == 3
    assert st["last_pass_age_s"] is not None and st["last_snapshot_age_s"] is not None
    assert st["collector_problems"] == []
    assert cli.main(["list", *common]) == 0
    rows = _json_out(capsys)["experiments"]
    assert rows == [{**rows[0], "experiment": "e1", "current": True, "running": False}]
    assert cli.main(["report", *common, "--summary"]) == 0
    summary = capsys.readouterr().out
    for part in ("## g1", "progress:", "executors:", "escalations:", "operator interventions:", "blockages:",
                 "recovery:", "tokens:", "reliability:", "Full report:"):  # fmt: skip
        assert part in summary
    assert len(summary) < 4000
    assert (obs.exp.root / "reports" / "latest-summary.md").is_file()


def test_stop_finalizes_with_report_and_bundle(sb: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    _write_json(sb.goals / "g1.json", _goal(_items()))
    exp = cli.cmd_init(sb.args(), mode="live")
    assert cli.run_loop(exp, cli.Env(sb.args()), ["g1"], 0.01, max_ticks=1) == 0
    before = sb.source_hashes()
    assert cli.main(["stop", "--data-dir", str(sb.data), "--exp", "e1", "--wait", "0"]) == 0
    out = _json_out(capsys)
    assert out["stopped"] is True and out["was_running"] is False
    assert Path(out["report"]).is_file() and Path(out["summary"]).is_file()
    assert Path(out["bundle"]).is_file() and out["bundle_files"] > 3
    assert sb.source_hashes() == before


# --------------------------------------------------------------------------- campaign measurement correctness

EXECUTOR = "a1111111111111111"


def _campaign(item_state: str = "running", *, stopped: bool = True, pr: str = "77", **kw: object) -> dict:
    items = [
        {"id": "A-1", "state": item_state, "criteria": [], "after": [], "pr": pr, "executor": EXECUTOR},
        {"id": "A-2", "state": "ready", "criteria": [], "after": []},
        {"id": "A-3", "state": "blocked", "criteria": [], "after": [], "reason": "inherited"},
    ]
    return _goal(items, stopped=stopped, active=["A-1"], **kw)  # type: ignore[arg-type]


def _touch(path: Path, *, active: bool) -> None:
    stamp = time.time() + 1 if active else time.time() - 3600
    os.utime(path, (stamp, stamp))


def _campaign_sandbox(sb: Sandbox) -> tuple[cli.Observer, Path]:
    """A stopped campaign with a stale ``running`` item, an old schedule and an idle executor transcript."""
    _write_json(sb.goals / "g1.json", _campaign())
    sub = sb.txdir / SESSION / "subagents"
    sub.mkdir(parents=True)
    executor = sub / f"agent-{EXECUTOR}.jsonl"
    executor.write_text("", encoding="utf-8")
    _touch(executor, active=False)
    _touch(sb.transcript, active=False)
    obs = sb.observer()
    obs.baseline()
    obs.tick()
    return obs, executor


def _report(obs: cli.Observer, goal: str = "g1") -> dict:
    return obs_report.build(obs.exp)["goals"][goal]


def _merged(obs: cli.Observer, pr: str, ts: float) -> None:
    obs.exp.append_events([src.make_event("e1", key=f"m{pr}", type="pr-merged", source="github", ts=ts, pr=pr)])


def test_stopped_campaign_with_stale_running_and_old_schedule_measures_nothing(sb: Sandbox) -> None:
    obs, _ = _campaign_sandbox(sb)
    obs.tick()
    rep = _report(obs)
    m = rep["metrics"]
    assert rep["current"]["phase"] == "awaiting-start" and rep["current"]["executors_observed"] == 0
    assert rep["current"]["executors_unconfirmed"][0]["executor"] == EXECUTOR
    assert m["executor_utilization"]["value"] is None and m["executor_utilization"]["basis"] == "unavailable"
    assert m["autonomous_runtime"]["value"] == 0 and m["autonomous_runtime"]["active_work_start"] is None
    assert rep["slots"] == [] and m["hic"]["value"] == 0
    assert rep["baseline"]["stale_schedule"]["active"] == ["A-1"]
    assert rep["baseline"]["blocked"] == ["A-3"] and rep["delta"]["blockages_new"] == []
    full = obs_report.build(obs.exp)
    assert "BASELINE" in obs_report.render_markdown(full) and "new 0, inherited 1" in obs_report.render_summary(full)


def test_resume_is_recovery_until_an_executor_is_observed(sb: Sandbox) -> None:
    obs, executor = _campaign_sandbox(sb)
    _write_json(sb.goals / "g1.json", _campaign(stopped=False))
    obs.tick()
    assert _report(obs)["current"]["phase"] == "recovery"
    _touch(executor, active=True)
    obs.tick()
    rep = _report(obs)
    assert rep["current"]["phase"] == "executing" and rep["current"]["executors_observed"] == 1
    assert rep["metrics"]["autonomous_runtime"]["active_work_start"]
    assert rep["metrics"]["autonomous_runtime"]["recovery_s"] >= 0
    _write_json(sb.goals / "g1.json", _campaign(stopped=True))
    obs.tick()
    assert _report(obs)["current"]["phase"] == "stopped"


def test_executor_recorded_by_type_is_observed_through_its_spawn(sb: Sandbox) -> None:
    obs, executor = _campaign_sandbox(sb)
    record = _campaign(stopped=False)
    record["items"][0]["executor"] = "igx-implementer"
    record["items"].append({"id": "A-1-SKILL", "state": "running", "criteria": [], "after": []})
    _write_json(sb.goals / "g1.json", record)
    sub = executor.parent
    for agent, tool_use, desc in (
        ("aaa111", "t1", "Fix review defects"),
        ("bbb222", "t2", "A-2 closure"),
        ("ccc333", "t3", "Fix SKILL-X defects"),
    ):
        sb.append_tx(_assistant(f"m-{agent}", agent, "working"), path=sub / f"agent-{agent}.jsonl")
        meta = {"agentType": "igx-implementer", "description": desc, "toolUseId": tool_use}
        _write_json(sub / f"agent-{agent}.meta.json", meta)
        _touch(sub / f"agent-{agent}.jsonl", active=True)
    obs._tx_cache = None  # new transcripts are discovered every few passes
    obs.state["spawn_items"] = {"t1": "A-1", "t3": "A-1"}  # the description does not name the item; the spawn call did
    obs.tick()
    current = _report(obs)["current"]
    assert current["phase"] == "executing"
    assert current["executors_observed"] == 3  # A-2 is worked on although the record still says "ready"
    assert current["executors_recorded_running"] == 2 and current["executors_unconfirmed"] == []


def _implementer(sb: Sandbox, folder: Path, agent: str, tool_use: str, desc: str) -> None:
    sb.append_tx(_assistant(f"m-{agent}", agent, "working"), path=folder / f"agent-{agent}.jsonl")
    meta = {"agentType": "igx-implementer", "description": desc, "toolUseId": tool_use}
    _write_json(folder / f"agent-{agent}.meta.json", meta)
    _touch(folder / f"agent-{agent}.jsonl", active=True)


@pytest.mark.parametrize("older_state", [False, True])
def test_executor_item_comes_from_the_spawn_call(sb: Sandbox, older_state: bool) -> None:
    obs, executor = _campaign_sandbox(sb)
    record = _campaign(stopped=False)
    record["items"][0].update(id="AFS-W1-01", executor="igx-implementer")  # a real id: only these are recognised
    _write_json(sb.goals / "g1.json", record)
    call = {"id": "t9", "name": "Agent", "input": {"description": "Fix defects", "prompt": "Item AFS-W1-01."}}
    sb.append_tx(_assistant("m-call", "call", tool=call))
    obs.tick()
    if older_state:  # an observer of the previous version kept no map: only its event log has the call
        del obs.state["spawn_items"]
    _implementer(sb, executor.parent, "aaa111", "t9", "Fix defects")
    obs._tx_cache = None
    obs.tick()
    current = _report(obs)["current"]
    assert current["phase"] == "executing" and current["executors_observed"] == 1
    assert current["executors_unconfirmed"] == []


@pytest.mark.parametrize(("desc", "spawned"), [("A-2: regression after A-1", {}), ("Redo A-1 for A-2", {"t1": "A-2"})])
def test_description_naming_two_items_picks_the_ordered_one(sb: Sandbox, desc: str, spawned: dict) -> None:
    obs, executor = _campaign_sandbox(sb)
    _write_json(sb.goals / "g1.json", _campaign("done", stopped=False))
    _implementer(sb, executor.parent, "aaa111", "t1", desc)
    obs.state["spawn_items"] = spawned
    obs._tx_cache = None
    obs.tick()
    assert _report(obs)["current"]["executors_observed"] == 1  # A-2, not the finished A-1


def test_recorded_state_change_of_a_working_executor_is_reported(sb: Sandbox) -> None:
    obs, executor = _campaign_sandbox(sb)
    _write_json(sb.goals / "g1.json", _campaign("done", stopped=False))
    _implementer(sb, executor.parent, "aaa111", "t1", "A-2 closure")
    obs._tx_cache = None
    obs.tick()
    assert _report(obs)["current"]["executors_recorded_running"] == 0
    record = _campaign("done", stopped=False)
    record["items"][1]["state"] = "running"
    _write_json(sb.goals / "g1.json", record)
    obs.tick()
    current = _report(obs)["current"]
    assert current["executors_recorded_running"] == 1 and current["executors_observed"] == 1


@pytest.mark.parametrize("base_state", ["running", "done"])
def test_suffixed_item_wins_over_its_named_base(sb: Sandbox, base_state: str) -> None:
    obs, executor = _campaign_sandbox(sb)
    record = _campaign(base_state, stopped=False)
    record["items"].append({"id": "A-1-SKILL", "state": "running", "criteria": [], "after": []})
    _write_json(sb.goals / "g1.json", record)
    _implementer(sb, executor.parent, "aaa111", "t1", "A-1, SKILL part")
    obs._tx_cache = None
    obs.tick()
    unconfirmed = [e["item"] for e in _report(obs)["current"]["executors_unconfirmed"]]
    assert _report(obs)["current"]["executors_observed"] == 1 and "A-1-SKILL" not in unconfirmed


def test_reconciled_backlog_is_not_new_delivery(sb: Sandbox) -> None:
    obs, _ = _campaign_sandbox(sb)
    _merged(obs, "77", float(obs.exp.meta["created_t"]) - 600)
    _write_json(sb.goals / "g1.json", _campaign("done", stopped=False))
    obs.tick()
    rep = _report(obs)
    work = rep["delta"]["work"]
    assert work["accepted_during_experiment"] == ["A-1"] and work["recovered"] == ["A-1"]
    assert work["new_work"] == [] and rep["metrics"]["sustained_throughput"]["delivered"] == 0


def test_new_work_needs_observed_start_and_in_window_merge(sb: Sandbox) -> None:
    _write_json(sb.goals / "g1.json", _campaign("ready", stopped=False, pr="88"))
    obs = sb.observer()
    obs.tick()
    _write_json(sb.goals / "g1.json", _campaign("running", stopped=False, pr="88"))
    obs.tick()
    _merged(obs, "88", time.time())
    _write_json(sb.goals / "g1.json", _campaign("done", stopped=False, pr="88"))
    obs.tick()
    rep = _report(obs)
    assert rep["delta"]["work"]["new_work"] == ["A-1"]
    assert rep["metrics"]["sustained_throughput"]["delivered"] == 1


def test_replayed_historical_tokens_are_excluded(sb: Sandbox) -> None:
    obs, _ = _campaign_sandbox(sb)
    old = _assistant("old", "u-old", "x")
    old["timestamp"] = "2020-01-01T00:00:00Z"
    sb.append_tx(old)
    obs.tick()
    tok = _report(obs)["metrics"]["tokens"]
    assert tok["weighted_total"] == 0 and tok["excluded_before_window"] == 1


def test_initial_order_is_not_a_forced_intervention_but_a_later_one_is(sb: Sandbox) -> None:
    obs, _ = _campaign_sandbox(sb)
    t0 = float(obs.exp.meta["created_t"])

    def ev(key: str, typ: str, dt: float, **kw: object) -> dict:
        kw.setdefault("operator", "confirmed" if typ.startswith("operator") else "none")
        kw.setdefault("phase", "intervention" if typ.startswith("operator") else "")
        return src.make_event("e1", key=key, type=typ, source="s", ts=t0 + dt, goal="g1", **kw)  # type: ignore[arg-type]

    obs.exp.append_events(
        [
            ev("o", "operator-message", 1, reason="run the campaign"),
            ev("r", "operator-resume", 2),
            ev("q", "operator-message", 3, reason="how far are you?"),
            ev("s", "executor-spawned", 4),
            ev("x", "escalation", 5, phase="escalated"),
            ev("f", "operator-message", 6, reason="use the other branch"),
        ]
    )
    m = _report(obs)["metrics"]
    assert m["hic"]["by_category"] == {"initial-order": 1, "initial-resume": 1, "informational": 1, "required": 1}
    assert m["hic"]["value"] == 1 and m["escalation_rate"]["escalations"] == 1


def test_two_campaigns_have_independent_work_starts(sb: Sandbox) -> None:
    for gid in ("g1", "g2"):
        _write_json(sb.goals / f"{gid}.json", _campaign())
    args = sb.args(goal=["g1", "g2"])
    exp = cli.cmd_init(args, mode="live")
    obs = cli.Observer(exp, cli.Env(args), ["g1", "g2"], gh_interval=1e9)
    obs.tick()
    _write_json(sb.goals / "g1.json", _campaign(stopped=False))
    obs.tick()
    time.sleep(1.1)
    _write_json(sb.goals / "g2.json", _campaign(stopped=False))
    obs.tick()
    rep = obs_report.build(exp)["goals"]
    starts = [rep[g]["metrics"]["autonomous_runtime"]["active_work_start"] for g in ("g1", "g2")]
    assert all(starts) and starts[0] < starts[1]


def test_state_changes_within_one_clock_instant_are_all_recorded(tmp_path: Path) -> None:
    exp = Experiment(tmp_path / "e1")
    exp.root.mkdir(parents=True)
    goal = {"sig": [1, 1], "snap": {"stopped": True, "status": "active", "items": {}, "waits": {}}}
    state: dict = {"goals": {"g1": goal}}
    for stopped in (True, False):  # two passes that read the same time
        goal["snap"]["stopped"] = stopped
        ctx = src.Ctx("e1", state, now=lambda: 1000.0)
        obs_lifecycle.observe(ctx, [], 0.0)
        exp.append_events(ctx.events)
    phases = sorted(e["after"]["phase"] for e in exp.events() if e["type"] == "lifecycle-state")
    assert phases == sorted([obs_lifecycle.AWAITING, obs_lifecycle.INITIALIZATION])


def test_campaign_already_running_at_baseline_is_not_a_fresh_start(sb: Sandbox) -> None:
    _write_json(sb.goals / "g1.json", _campaign(stopped=False))
    _touch(sb.transcript, active=False)
    obs = sb.observer()
    obs.baseline()
    obs.tick()
    assert _report(obs)["current"]["phase"] == "unconfirmed"
    obs.exp.append_events(
        [
            src.make_event(
                "e1",
                key="c",
                type="operator-message",
                source="s",
                ts=time.time(),
                goal="g1",
                reason="continue",
                operator="confirmed",
                phase="intervention",
            )
        ]
    )
    m = _report(obs)["metrics"]
    assert m["hic"]["by_category"] == {"required": 1} and m["autonomous_runtime"]["value"] == 0


@pytest.mark.parametrize("marker", ["observer-start", "observer-gap"])
def test_observer_downtime_without_a_stop_is_not_campaign_time(marker: str) -> None:
    def ev(typ: str, t: float, **kw: object) -> dict:
        return {"type": typ, "t": t, "goal": "g1", **kw}

    events = [
        ev("lifecycle-state", 100.0, after={"phase": "executing"}),
        ev(marker, 10_000.0, data={"last_pass": 160.0}),
        ev("lifecycle-state", 10_001.0, after={"phase": "waiting"}),
    ]
    spent = obs_lifecycle.phase_seconds(obs_lifecycle.segments(events, "g1", 10_011.0))
    assert spent["executing"] == 60.0 and spent["waiting"] == 10.0


def test_gap_marker_wins_a_timestamp_tie_with_the_new_state() -> None:
    def ev(typ: str, t: float, **kw: object) -> dict:
        return {"type": typ, "t": t, "goal": "g1", **kw}

    events = [
        ev("lifecycle-state", 100.0, after={"phase": "executing"}),
        ev("lifecycle-state", 10_000.0, after={"phase": "waiting"}),
        ev("observer-gap", 10_000.0, data={"last_pass": 160.0}),
    ]
    spent = obs_lifecycle.phase_seconds(obs_lifecycle.segments(events, "g1", 10_010.0))
    assert spent["executing"] == 60.0 and spent["waiting"] == 10.0


def test_open_campaign_with_no_evidence_is_not_autonomous_time(sb: Sandbox) -> None:
    obs, executor = _campaign_sandbox(sb)
    _write_json(sb.goals / "g1.json", _campaign(stopped=False))
    _touch(executor, active=True)
    obs.tick()
    assert _report(obs)["current"]["phase"] == "executing"
    _touch(executor, active=False)
    _write_json(sb.goals / "g1.json", _campaign("done", stopped=False))
    _touch(sb.transcript, active=False)
    obs.tick()
    assert _report(obs)["current"]["phase"] == "unconfirmed"


def test_restart_records_the_last_observed_pass(sb: Sandbox) -> None:
    _write_json(sb.goals / "g1.json", _campaign())
    exp = cli.cmd_init(sb.args(), mode="live")
    for _ in range(2):
        assert cli.run_loop(exp, cli.Env(sb.args()), ["g1"], 0.01, max_ticks=1) == 0
    starts = [json.loads(x) for x in exp.events_path.read_text(encoding="utf-8").splitlines() if "observer-start" in x]
    assert starts[-1]["data"]["last_pass"]


def test_reset_keeps_old_data_and_never_touches_goals(sb: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    _write_json(sb.goals / "g1.json", _campaign())
    exp = cli.cmd_init(sb.args(exp="EXP-03"), mode="live")
    assert cli.run_loop(exp, cli.Env(sb.args()), ["g1"], 0.01, max_ticks=1) == 0
    (sb.data / "CURRENT").write_text("EXP-03", encoding="utf-8")
    old_events = exp.events_path.read_bytes()
    before = sb.source_hashes()
    new = sb.data / "EXP-04"
    try:
        assert cli.main(["reset", "--data-dir", str(sb.data), "--no-github", "--interval", "0.2"]) == 0
        out = _json_out(capsys)
        assert out["reset"] is True and out["new"]["experiment"] == "EXP-04" and out["new"]["verified"] is True
        assert Path(out["previous"]["report"]).is_file()
        assert exp.events_path.read_bytes().startswith(old_events)
        assert (sb.data / "CURRENT").read_text(encoding="utf-8") == "EXP-04"
        assert sb.source_hashes() == before
    finally:
        if new.is_dir():
            cli.main(["stop", "--data-dir", str(sb.data), "--exp", "EXP-04", "--no-finalize", "--wait", "30"])
