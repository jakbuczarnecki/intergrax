# ruff: noqa: F811
"""A helper session (``review-run`` / ``publish-run`` child) never settles another session's executors.

The helper starts with the parent's environment, so its own CLI id X meets the orchestrator's host id ``local_P`` in
``CLAUDE_CODE_HOST_SESSION_ID``. The desktop registry says ``local_P`` is P, not X: such a pair is no alias. Every
scenario runs through the real hook entries (Stop, SubagentStop, SessionStart) on the host layout of the liveness
tests, in a temporary goal directory.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest
from scripts.governance.igx_gov import review_run
from scripts.hooks import igx_bounded as bounded
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc
from tests.unit.governance.test_igx_executor_liveness import (
    CLI,
    HOST,
    OTHER,
    _agent,
    _gdir,
    _goal,
    _item,
    _items,
    _rec,
    _reserve,
    _state,
    _stop,
    _subagent_stop,
    _table,
    env,  # noqa: F401 - the fixture of the liveness tests
)

X = "77777777-6666-5555-4444-333333333333"  # the helper's own CLI id
X2 = "66666666-5555-4444-3333-222222222222"
HOST2 = "local_cccccccc-dddd-eeee-ffff-000000000000"
VARS = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_HOST_SESSION_ID")


def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod in (goal, sys.modules.get("igx_goal")):
        if mod is not None:
            monkeypatch.setattr(mod, "_ALIASES", {})


def _registry(host: str, cli: str) -> None:
    reg = Path(os.environ["CLAUDE_CONFIG_DIR"]).parent / "desktop" / "claude-code-sessions" / "a" / "b"
    reg.mkdir(parents=True, exist_ok=True)
    (reg / f"{host}.json").write_text(json.dumps({"sessionId": host, "cliSessionId": cli}), encoding="utf-8")


def _transcript(session: str) -> None:
    (Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / f"{session}.jsonl").write_text("{}\n", "utf-8")


def _as(monkeypatch: pytest.MonkeyPatch, cli: str | None, host: str | None) -> None:
    """The environment of a hook process: its CLI id and the host id it inherited."""
    for name, value in zip(VARS, (cli, host), strict=True):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    _fresh(monkeypatch)


def _running(agent: str = "a1", session: str = HOST, age: float = 600.0) -> dict:
    now = time.time()
    return {
        "state": "running",
        "producer": {"agent": agent, "session": session, "deadline": now + 3600, "since": now - age},
    }


def _snap(root: Path, gid: str = "g") -> tuple[list[tuple], set[str]]:
    rec = _rec(root, gid)
    items = [
        (i["id"], i["state"], i.get("attempts", 0), json.dumps(i.get("producer"), sort_keys=True)) for i in rec["items"]
    ]
    return items, _table(root)


def _log(root: Path) -> str:
    path = root / rc.LIVE_LOG
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _orchestrator(env: Path) -> None:
    """Goal g of the orchestrator (host id HOST <-> CLI): T-01 runs under the live executor a1, T-02 waits."""
    _registry(HOST, CLI)
    _goal(
        env, "g",
        {"item_id": "T-01", "title": "task 1", "scope": ["area/1"], **_running()},
        {"item_id": "T-02", "title": "task 2", "scope": ["area/2"]},
        owner=HOST,
    )  # fmt: skip
    _agent("a1", "T-01")
    _transcript(X)
    _reserve(env, "g", "T-01", ["area/1"])


# --- 1. a helper session's events change nothing of the orchestrator's goal ---


@pytest.mark.parametrize("helper_env", [(X, HOST), (X, None), (None, None)], ids=["both", "cli-only", "none"])
def test_1_a_helper_stop_leaves_the_orchestrators_running_item_and_reservation_unchanged(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], helper_env: tuple
) -> None:
    _orchestrator(env)
    before = _snap(env)
    assert before[0][0][1:3] == ("running", 0) and "g/T-01" in before[1]
    _as(monkeypatch, *helper_env)
    reason = _stop(env, monkeypatch, capsys, session=X)
    assert _snap(env) == before  # state, attempts, producer and reservation of the orchestrator's item
    assert reason == ""  # nothing of the helper's: allowed
    assert "never started" not in _log(env) and "T-01" not in _log(env)  # nothing logged as observed for it
    assert not (_rec(env).get("schedule") or {}).get("observed")


def test_1_helper_subagent_stop_and_session_start_change_nothing(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _orchestrator(env)
    before = _snap(env)
    _as(monkeypatch, X, HOST)
    for source in ("startup", "resume", "compact"):
        start = rc.session_start({"cwd": str(env), "session_id": X, "source": source})
        assert "goal g" not in json.dumps(start or {})  # the orchestrator's goal is not the helper's digest
    done = {"session_id": X, "cwd": str(env), "last_assistant_message": "DONE: x"}
    assert rc.settle_agent({**done, "agent_id": "a1"}) == [] and rc.settle_agent({**done, "agent_id": "h9"}) == []
    assert _snap(env) == before and "T-01" not in _log(env)


def test_1_the_observation_of_another_sessions_view_changes_nothing_even_when_the_ids_alias(env: Path) -> None:
    """Defence in depth: whatever ``same_session`` says, only the owner's own view settles its executors."""
    _orchestrator(env)
    rec = _rec(env)
    rec["items"][0]["producer"]["agent"] = "gone"  # the host shows nothing of it
    view = rc.HostView(observable=True, session=X)  # the helper's view: observable, no sub-agents
    assert rc.observe(rec, view, time.time(), _gdir(env), rc.STOP_GRACE) == []
    first = rec["items"][0]
    assert (first["state"], first.get("attempts", 0), "producer" in first) == ("running", 0, True)
    assert "g/T-01" in _table(env)


def test_5_a_helper_event_binds_nothing_twice_and_offers_the_running_item_for_no_dispatch(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _orchestrator(env)
    _as(monkeypatch, X, HOST)
    _stop(env, monkeypatch, capsys, session=X)
    _as(monkeypatch, CLI, HOST)
    reason = _stop(env, monkeypatch, capsys, session=CLI)  # the owner's own turn
    item = _item(env, "T-01")
    assert (item["state"], item["producer"]["agent"], item.get("attempts", 0)) == ("running", "a1", 0)
    assert "T-01" not in reason and "T-01" not in _rec(env)["schedule"]["dispatch"]  # no second executor for it
    assert "T-02" in _rec(env)["schedule"]["dispatch"]  # the free item is still offered


# --- 2. launch isolation ---


def _done(code: int) -> object:
    return type("Done", (), {"returncode": code, "stdout": "", "stderr": ""})()


def test_2_the_direct_claude_child_gets_neither_session_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict = {}
    monkeypatch.setattr(review_run, "resolve_claude", lambda: "claude-x")
    monkeypatch.setattr(review_run.subprocess, "run", lambda cmd, **kw: seen.update(cmd=cmd, **kw) or _done(0))
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CLI)
    monkeypatch.setenv("CLAUDE_CODE_HOST_SESSION_ID", HOST)
    monkeypatch.setenv("IGX_KEEP_ME", "yes")
    review_run.default_claude(["claude", "-p", "x"], tmp_path)
    child = seen["env"]
    assert not set(VARS) & set(child) and child["IGX_KEEP_ME"] == "yes"  # the rest of the environment is kept


def test_2_the_bounded_path_asks_the_wrapper_to_drop_the_variables_and_keeps_its_own_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict = {}
    monkeypatch.setattr(review_run, "resolve_claude", lambda: "claude-x")
    monkeypatch.setattr(review_run, "bounded_dir", lambda: tmp_path)
    monkeypatch.setattr(review_run.subprocess, "run", lambda cmd, **kw: seen.update(cmd=cmd, **kw) or _done(124))
    review_run.bounded_claude("n", 60.0)(["claude", "-p", "x"], tmp_path)
    cmd = seen["cmd"]
    assert "--drop-session-env" in cmd[: cmd.index("--")]  # an option of the wrapper, before the command
    assert seen.get("env") is None  # the wrapper itself keeps the parent's environment (it records ``session``)


def _probe(tmp_path: Path, *extra: str) -> tuple[dict, str]:
    code = (
        "import os;print('S=' + os.environ.get('CLAUDE_CODE_SESSION_ID', '-')"
        " + ' H=' + os.environ.get('CLAUDE_CODE_HOST_SESSION_ID', '-'))"
    )
    argv = ["run", "--name", "p", "--limit", "60", "--dir", str(tmp_path), *extra, "--", sys.executable, "-c", code]
    assert bounded.main(argv) == 0
    record = json.loads((tmp_path / "p.task.json").read_text(encoding="utf-8"))
    return record, (tmp_path / "p.log").read_text(encoding="utf-8").strip()


def test_2_the_wrapper_drops_the_variables_for_its_command_only_and_still_records_the_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CLI)
    monkeypatch.setenv("CLAUDE_CODE_HOST_SESSION_ID", HOST)
    record, out = _probe(tmp_path / "drop", "--drop-session-env")
    assert out == "S=- H=-" and record["session"] == CLI  # the child lost both; the record names its owner
    record, out = _probe(tmp_path / "keep")
    assert out == f"S={CLI} H={HOST}" and record["session"] == CLI  # every other bounded command: unchanged


# --- 3. a genuinely lost executor is still recovered by its own session ---


def test_3_the_owners_own_view_requeues_a_vanished_executor_blocks_at_the_third_and_keeps_the_reason(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _registry(HOST, CLI)
    _goal(env, "g", {"item_id": "T-01", "title": "task 1", "scope": ["area/1"], **_running("gone")}, owner=HOST)
    _as(monkeypatch, CLI, HOST)
    for attempt in (1, 2, 3):
        rec = _rec(env)
        if rec["items"][0]["state"] == "ready":
            rec["items"][0].update(_running("gone"))
            goal.save(_gdir(env), rec)
        _stop(env, monkeypatch, capsys, session=CLI)
        item = _item(env, "T-01")
        assert item["attempts"] == attempt and "producer" not in item
        assert item["state"] == ("blocked" if attempt == 3 else "ready")
        assert "never started or vanished" in item["reason"]  # kept on the item, not only in the log
    assert _state(env) == {"T-01": "blocked"}


def test_3_a_failed_hand_back_keeps_its_reason_on_the_item(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _registry(HOST, CLI)
    _goal(env, "g", {"item_id": "T-01", "title": "task 1", "scope": ["area/1"], **_running("a1")}, owner=HOST)
    _agent("a1", "T-01")
    _as(monkeypatch, CLI, HOST)
    assert _subagent_stop(env, "a1", "no verdict here") == ["g/T-01"]
    item = _item(env, "T-01")
    assert item["state"] in ("failed", "ready") and "without a hand-back" in item["reason"]  # the retry keeps it


# --- 4. a genuine Desktop/CLI pair still aliases ---


def test_4_a_genuine_pair_with_a_registry_record_reconciles_the_goal(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _registry(HOST, CLI)
    _goal(env, "g", *_items(2), owner=HOST)
    _as(monkeypatch, CLI, HOST)
    assert goal.same_session(HOST, CLI) and "Dispatch now (2 ready" in _stop(env, monkeypatch, capsys, session=CLI)


def test_4_a_genuine_pair_without_a_registry_record_still_aliases(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(2), owner=HOST)
    _as(monkeypatch, CLI, HOST)
    assert goal.session_aliases(CLI) == {CLI, HOST}
    assert "Dispatch now (2 ready" in _stop(env, monkeypatch, capsys, session=CLI)


def test_4_a_pair_the_registry_contradicts_is_no_alias_and_a_pair_it_agrees_with_is(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _registry(HOST, CLI)
    _as(monkeypatch, X, HOST)
    assert goal.session_aliases(X) == {X} and not goal.same_session(HOST, X)
    _as(monkeypatch, CLI, HOST)
    assert goal.session_aliases(CLI) == {CLI, HOST} and goal.same_session(HOST, CLI)


# --- 6. two independent campaigns ---


def test_6_an_event_of_one_campaign_or_of_its_helper_never_changes_the_other(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _registry(HOST, CLI)
    _registry(HOST2, OTHER)
    _goal(env, "g", {"item_id": "T-01", "title": "task 1", "scope": ["area/1"], **_running("a1")}, owner=HOST)
    _goal(env, "h", {"item_id": "U-01", "title": "unit 1", "scope": ["area/9"], **_running("b1", HOST2)}, owner=HOST2)
    _agent("a1", "T-01")
    _agent("b1", "U-01", session=OTHER)
    for session in (X, X2):
        _transcript(session)
    _reserve(env, "g", "T-01", ["area/1"])
    _reserve(env, "h", "U-01", ["area/9"])
    first, second = _snap(env, "g"), _snap(env, "h")
    _as(monkeypatch, X, HOST)  # a helper of the first campaign
    _stop(env, monkeypatch, capsys, session=X)
    _as(monkeypatch, X2, HOST2)  # a helper of the second
    _stop(env, monkeypatch, capsys, session=X2)
    assert (_snap(env, "g")[0], _snap(env, "h")[0]) == (first[0], second[0])
    assert _table(env) >= {"g/T-01", "h/U-01"}
    _as(monkeypatch, CLI, HOST)  # the first campaign's own event reconciles only its goal
    _stop(env, monkeypatch, capsys, session=CLI)
    assert _snap(env, "h") == second and _item(env, "T-01", "g")["state"] == "running"


# --- 7. diagnostics ---


def test_7_dependency_blocked_and_blocked_by_report_real_numbers_roots_and_reasons(env: Path) -> None:
    waiting_on_ready = 25  # wait on R, which is not done: dependency-blocked
    held_by_root = 7  # wait on B (blocked) or on an item that does: blocked-by
    items = [
        {"item_id": "R-00", "title": "ready root", "scope": ["r/0"], "state": "running",
         "producer": {"pid": os.getpid(), "deadline": time.time() + 3600}},
        {"item_id": "B-00", "title": "blocked root", "scope": ["b/0"], "state": "blocked", "attempts": 3,
         "reason": "executor never started or vanished"},
    ]  # fmt: skip
    items += [
        {"item_id": f"W-{k:02d}", "title": f"w{k}", "scope": [f"w/{k}"], "after": ["R-00"]}
        for k in range(waiting_on_ready)
    ]
    items += [
        {"item_id": f"H-{k:02d}", "title": f"h{k}", "scope": [f"h/{k}"], "after": ["B-00" if k < 4 else "H-00"]}
        for k in range(held_by_root)
    ]
    _goal(env, "g", *items, wake=False)
    rec = _rec(env)
    for it in rec["items"]:
        it["last_digest"] = it.get("input")  # a blocked item whose input did not change stays blocked
    goal.save(_gdir(env), rec)
    before = rc.progress(_rec(env))
    sched = rc.status_view(_rec(env), _gdir(env), CLI, env)["schedule"]
    assert (sched["dep_blocked_total"], len(sched["dep_blocked"])) == (waiting_on_ready, 20)  # real count, capped list
    assert sched["blocked_by_total"] == held_by_root and len(sched["blocked_by"]) == held_by_root
    assert {e["item"]: e["roots"] for e in sched["blocked_by"]}["H-06"] == ["B-00"]  # transitive: via H-00
    assert sched["blocked_roots"] == [
        {"item": "B-00", "state": "blocked", "reason": "executor never started or vanished"}
    ]
    line = rc.schedule_line(sched)
    assert f"dependency-blocked {waiting_on_ready}" in line and f"blocked-by {held_by_root}" in line
    assert "B-00" in line and "never started or vanished" in line
    assert rc.progress(_rec(env)) == before  # diagnostics are no progress and decide nothing
