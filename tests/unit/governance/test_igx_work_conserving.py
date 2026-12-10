# © Artur Czarnecki. All rights reserved.
"""Work-conserving scheduling of goal records, through the real hook entries.

The host is faked on disk the way Claude Code keeps it: ``<CLAUDE_CONFIG_DIR>/projects/<key>/<cli session>.jsonl``
(the session transcript) and ``<cli session>/subagents/agent-<id>.meta.json`` beside ``agent-<id>.jsonl`` per
executor; the desktop registry maps ``local_<uuid>`` to the CLI uuid. Every scenario runs without an Operator message:
the Stop and SubagentStop hooks alone keep the free executor slots filled with the ready items.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc
from scripts.hooks import igx_stop_guard as guard

CLI = "11111111-2222-3333-4444-555555555555"
HOST = "local_aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    conf = tmp_path / "profile" / "code"
    (conf / "projects" / "proj").mkdir(parents=True)
    (conf / "projects" / "proj" / f"{CLI}.jsonl").write_text("{}\n", encoding="utf-8")  # the session is observable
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
    monkeypatch.chdir(root)
    return root


def _gdir(root: Path) -> Path:
    return root / ".git" / "igx-goals"


def _registry(root: Path) -> None:
    """The desktop record of the session: ``local_<uuid>`` (lease owner) <-> the CLI uuid (hook ``session_id``)."""
    reg = Path(os.environ["CLAUDE_CONFIG_DIR"]).parent / "desktop" / "claude-code-sessions" / "a" / "b"
    reg.mkdir(parents=True, exist_ok=True)
    (reg / f"{HOST}.json").write_text(json.dumps({"sessionId": HOST, "cliSessionId": CLI}), encoding="utf-8")


def _goal(root: Path, gid: str, *items: dict, owner: str = CLI) -> None:
    rec = goal.new_record(gid, f"order of {gid}", owner, [], time.time())
    for item in items:
        goal.set_item(rec, **item)
    goal.save(_gdir(root), rec)


def _wake(root: Path, gid: str = "g") -> None:
    """The goal's one scheduled wake-up is registered: what notices an executor that stops working."""
    rec = goal.load(_gdir(root), gid)
    goal.set_wakeup(rec, "job-1", time.time(), 900)
    goal.save(_gdir(root), rec)


def _items(n: int, start: int = 1, **kw: object) -> list[dict]:
    ks = range(start, start + n)
    return [{"item_id": f"T-{k:02d}", "title": f"task {k}", "scope": [f"area/{k}"], **kw} for k in ks]


def _rec(root: Path, gid: str = "g") -> dict:
    return goal.load(_gdir(root), gid)


def _state(root: Path, gid: str = "g") -> dict[str, str]:
    return {i["id"]: i["state"] for i in _rec(root, gid)["items"]}


def _line(role: str, text: str) -> str:
    """One transcript line as the host writes it (assistant content: a list of parts)."""
    hand_back = {"type": "tool_use", "name": rc.HAND_BACK_TOOL, "input": {"message": text}}
    content = [{"type": "text", "text": "Reporting."}, hand_back] if role == "assistant" else text
    return json.dumps({"type": role, "message": {"role": role, "content": content}}) + "\n"


def _agent(aid: str, items: list[str], kind: str = "igx-implementer", description: str = "", prompt: str = "") -> None:
    sub = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / CLI / "subagents"
    sub.mkdir(parents=True, exist_ok=True)
    meta = {"agentType": kind, "description": description or f"implement {items[0]}"}
    (sub / f"agent-{aid}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    text = prompt or f"Item: {', '.join(items)}\nDo the work."
    (sub / f"agent-{aid}.jsonl").write_text(_line("user", text), encoding="utf-8")


def _finish(aid: str, tail: str = "DONE: PR #1") -> None:
    meta = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / CLI / "subagents" / f"agent-{aid}.meta.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    meta.write_text(json.dumps({**data, "finished": True}), encoding="utf-8")
    with meta.with_name(f"agent-{aid}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_line("assistant", tail))


def _stop(root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], **extra: object) -> dict:
    capsys.readouterr()
    payload = {"cwd": str(root), "session_id": CLI, **extra}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert guard.hook() == 0
    out = capsys.readouterr().out.strip()
    return json.loads(out) if out else {}


def _subagent_stop(root: Path, aid: str, message: str = "report\nDONE: PR #1") -> list[str]:
    return rc.settle_agent({"session_id": CLI, "agent_id": aid, "cwd": str(root), "last_assistant_message": message})


def _dispatch(out: dict) -> str:
    return out.get("reason", "")


# --- identity: the hooks send the CLI id, the lease may hold the desktop id ---------------------------------------


def test_lease_owned_by_the_desktop_id_is_reconciled_for_the_cli_hook_id(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(1), owner=HOST)
    assert _stop(env, monkeypatch, capsys) == {}  # without the registry the ids do not match: nothing is judged
    _registry(env)
    goal._ALIASES.clear()  # noqa: SLF001
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (1 ready" in out["reason"] and "T-01" in out["reason"]
    assert goal.same_session(HOST, CLI) and goal.cli_session(HOST) == CLI


def test_the_env_pair_of_this_session_is_one_identity(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CLI)
    monkeypatch.setenv("CLAUDE_CODE_HOST_SESSION_ID", HOST)
    assert goal.same_session(CLI, HOST) and not goal.same_session(CLI, "other")


# --- slots: 6 executors, 5 finish, 1 runs, 5 more ready ----------------------------------------------------------


def test_six_executors_five_finish_one_runs_and_the_five_free_slots_are_refilled(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(11))
    _wake(env)
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (6 ready, 6 free executor slot(s))" in out["reason"]  # every free slot, not one item
    assert all(f"T-{k:02d}" in out["reason"] for k in range(1, 7)) and "T-07" not in out["reason"]
    for k in range(1, 7):  # the orchestrator launched six executors; it registered none of them
        _agent(f"a{k}", [f"T-{k:02d}"])
    assert _stop(env, monkeypatch, capsys) == {}  # slots full: completion notifications resume the session
    sched = _rec(env)["schedule"]
    assert (len(sched["active"]), sched["free_slots"], sched["queued"]) == (6, 0, [f"T-{k:02d}" for k in range(7, 12)])
    for k in range(1, 6):
        _finish(f"a{k}")
        assert _subagent_stop(env, f"a{k}") == [f"g/T-{k:02d}"]
    state = _state(env)
    assert [state[f"T-{k:02d}"] for k in range(1, 7)] == ["delivered"] * 5 + ["running"]
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (5 ready, 5 free executor slot(s))" in out["reason"]
    assert all(f"T-{k:02d}" in out["reason"] for k in range(7, 12))
    assert "verify and accept" in out["reason"] and "T-01" in out["reason"]


def test_a_reader_agent_naming_an_item_never_takes_it_or_its_slot(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(1))
    _agent("r1", ["T-01"], kind="Explore")
    out = _stop(env, monkeypatch, capsys)
    assert _state(env)["T-01"] == "ready" and "Dispatch now (1 ready, 6 free" in out["reason"]
    _finish("r1", "found it")
    assert _subagent_stop(env, "r1", "found it") == [] and _state(env)["T-01"] == "ready"


# --- multi-stage: executors finish at different times, slots refill with no Operator message --------------------


def test_multi_stage_refill_with_dependencies_and_staggered_completions(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _items(3)
    second = [{"item_id": f"U-{k:02d}", "title": f"stage two {k}", "scope": [f"two/{k}"], "after": [f"T-{k:02d}"]}
              for k in range(1, 4)]  # fmt: skip
    _goal(env, "g", *first, *second)
    launched: set[str] = set()
    for _round in range(12):  # each round: one Stop, then the orchestrator does exactly what the refusal names
        out = _stop(env, monkeypatch, capsys)
        state = _state(env)
        if all(s == "done" for s in state.values()):
            break
        reason = _dispatch(out)
        for iid, s in state.items():
            if s == "delivered" and iid in reason:  # accepted after verification
                rec = _rec(env)
                goal.set_item(rec, iid, state="done")
                goal.save(_gdir(env), rec)
        for iid in [i for i, s in state.items() if s == "ready" and i in reason and i not in launched]:
            launched.add(iid)
            _agent(f"x-{iid}", [iid])
        running = sorted(i for i, s in _state(env).items() if s == "running" or i in launched and s == "ready")
        if running:  # one executor finishes per round: completions arrive at different times
            iid = running[0]
            _finish(f"x-{iid}")
            _subagent_stop(env, f"x-{iid}")
            assert _state(env)[iid] == "delivered"
            for dep in second:  # DONE of an executor never unblocks its dependents
                if dep["after"] == [iid]:
                    assert dep["item_id"] not in _rec(env)["schedule"]["dispatch"]
    assert all(s == "done" for s in _state(env).values()), _state(env)


# --- a long test, an Operator-class PR: waiting never holds back independent work --------------------------------


def test_a_long_running_test_does_not_hold_back_independent_ready_work(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    producer = {"pid": os.getpid(), "deadline": time.time() + 3600}  # a bounded test process, alive
    _goal(env, "g", {"item_id": "T-01", "title": "full test run", "state": "running", "producer": producer},
          *_items(2, start=2))  # fmt: skip
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (2 ready" in out["reason"] and "T-02" in out["reason"] and "T-03" in out["reason"]
    assert _state(env)["T-01"] == "running"


def test_an_operator_class_pr_waiting_for_authorization_does_not_hold_back_other_work(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wait = {"key": "operator merge 12", "kind": "operator", "arg": "merge 12", "state": "live"}
    _goal(env, "g", {"item_id": "T-01", "title": "operator merge", "state": "waiting", "wait": wait["key"]},
          *_items(2, start=2))  # fmt: skip
    rec = _rec(env)
    rec["waits"] = [wait]
    goal.save(_gdir(env), rec)
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (2 ready" in out["reason"] and "T-02" in out["reason"]
    assert _state(env)["T-01"] == "waiting"  # the Operator decision stays the Operator's


# --- resources: shortage, then release ---------------------------------------------------------------------------


def test_ram_or_disk_shortage_waits_with_one_wakeup_then_dispatches_on_release(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(2, ram_mb=4096, disk_mb=4096))
    monkeypatch.setattr(goal, "measure_free", lambda path: (100, 100))
    out = _stop(env, monkeypatch, capsys)
    assert "wake-up" in out["reason"] and "Dispatch now" not in out["reason"]  # asked once for one wake-up
    assert _stop(env, monkeypatch, capsys) == {}  # no loop
    assert _rec(env)["schedule"]["resource_refusals"] == ["T-01", "T-02"]
    monkeypatch.setattr(goal, "measure_free", lambda path: (10**6, 10**6))  # memory and disk freed
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (2 ready" in out["reason"]


# --- a lost completion notification, a failed launch, a stale reservation -----------------------------------------


def test_a_lost_completion_notification_is_recovered_from_the_host_record(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(2), {"item_id": "T-09", "title": "after one", "after": ["T-01"], "scope": ["z"]})
    _agent("a1", ["T-01"])
    _agent("a2", ["T-02"])
    _stop(env, monkeypatch, capsys)
    assert _state(env)["T-01"] == "running"
    _finish("a1", "report\nDONE: PR #4")  # SubagentStop never ran
    _finish("a2", "BLOCKED: needs a decision")
    out = _stop(env, monkeypatch, capsys)
    assert _state(env) == {"T-01": "delivered", "T-02": "blocked", "T-09": "ready"}
    assert "verify and accept" in out["reason"] and "T-01" in out["reason"]
    assert "T-09" not in _rec(env)["schedule"]["dispatch"]  # delivered is not done


def test_a_failed_executor_launch_is_requeued_and_dispatched_again(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    since = time.time() - rc.LAUNCH_GRACE - 5
    producer = {"agent": "pending", "session": CLI, "deadline": time.time() + 3600, "since": since}
    _goal(env, "g", {"item_id": "T-01", "title": "task 1", "state": "running", "producer": producer})
    out = _stop(env, monkeypatch, capsys)
    item = _rec(env)["items"][0]
    assert (item["state"], item["attempts"]) == ("ready", 1)
    assert "Dispatch now (1 ready" in out["reason"]
    assert _rec(env)["schedule"]["observed"][0]["why"] == "executor never started or vanished"


def test_a_dead_executor_without_an_end_marker_frees_its_item_and_its_slot(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(7))
    _wake(env)  # the turn that notices the dead executor: a dead executor notifies nobody
    for k in range(1, 7):
        _agent(f"a{k}", [f"T-{k:02d}"])
    assert _stop(env, monkeypatch, capsys) == {}  # six live executors: no free slot
    sub = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / CLI / "subagents"
    old = time.time() - rc.AGENT_IDLE - 60  # killed: no ``finished``, the transcript stopped moving
    for name in ("agent-a1.meta.json", "agent-a1.jsonl"):
        os.utime(sub / name, (old, old))
    out = _stop(env, monkeypatch, capsys)
    assert _rec(env)["schedule"]["observed"][0]["why"].startswith("executor silent for")
    assert "Dispatch now (1 ready, 1 free" in out["reason"] and "T-01" in out["reason"]  # requeued, slot free
    assert _rec(env)["schedule"]["queued"] == ["T-07"]


@pytest.mark.parametrize("marker", ["stoppedByUser", "worktreeCleanlyRemoved"])
def test_host_records_ended_without_finished_are_not_live(env: Path, marker: str) -> None:
    _agent("a1", ["T-01"])
    meta = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / CLI / "subagents" / "agent-a1.meta.json"
    data = {k: v for k, v in json.loads(meta.read_text(encoding="utf-8")).items() if k != "finished"}
    meta.write_text(json.dumps({**data, marker: True}), encoding="utf-8")
    assert rc.host_view(CLI).active() == []


def test_a_reader_never_settles_or_binds_a_pending_executor_item(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    producer = {"agent": "pending", "session": CLI, "deadline": time.time() + 3600, "since": time.time()}
    _goal(env, "g", {"item_id": "T-01", "title": "task 1", "state": "running", "producer": producer})
    _agent("r1", ["T-01"], kind="Explore")
    _stop(env, monkeypatch, capsys)
    assert _rec(env)["items"][0]["producer"]["agent"] == "pending"  # not bound to the reader
    _finish("r1", "found it")
    assert _subagent_stop(env, "r1", "found it") == []
    assert _state(env)["T-01"] == "running"
    _agent("x1", ["T-01"])  # the real executor
    _stop(env, monkeypatch, capsys)
    assert _rec(env)["items"][0]["producer"]["agent"] == "x1"


def test_a_pending_registration_and_its_live_executor_take_one_slot(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    producer = {"agent": "pending", "session": CLI, "deadline": time.time() + 3600, "since": time.time()}
    registered = [{**i, "state": "running", "producer": dict(producer)} for i in _items(3)]
    _goal(env, "g", *registered, *_items(3, start=4))
    for k in range(1, 4):
        _agent(f"a{k}", [f"T-{k:02d}"])
    rec = _rec(env)
    assert rc.free_slots([rec], rc.host_view(CLI), 6) == 3  # before ``observe`` binds them
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (3 ready, 3 free" in out["reason"]


def test_a_prompt_naming_the_verdicts_is_no_hand_back(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(1))
    _agent("a1", ["T-01"], prompt="Item: T-01\nEnd with DONE: <pr> or BLOCKED: <reason>.")
    _stop(env, monkeypatch, capsys)
    sub = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / CLI / "subagents"
    with (sub / "agent-a1.jsonl").open("a", encoding="utf-8") as handle:  # tool output quoting the wording
        handle.write(_line("user", "file text: DONE: never mind"))
    _finish("a1", "cut off mid-work")
    _stop(env, monkeypatch, capsys)
    item = _rec(env)["items"][0]
    assert (item["state"], item["attempts"]) == ("ready", 1)  # no hand-back: retried, never delivered


def test_plan_steps_bind_by_their_plan_id_named_as_the_refusal_says(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = env / "plan.md"
    plan.write_text("# order\n\n- [ ] add the parser\n- [ ] wire the parser\n- [ ] document it\n", encoding="utf-8")
    assert goal.main(["import-plan", "pl", "--plan", str(plan), "--session", CLI]) == 0
    capsys.readouterr()
    ids = [i["id"] for i in _rec(env, "pl")["items"]]
    assert all(i.startswith("p") and "-" not in i for i in ids)
    out = _stop(env, monkeypatch, capsys)
    assert "`Item: <id>` line" in out["reason"] and all(i in out["reason"] for i in ids)
    _agent("x1", [ids[0]], description=f"{ids[0]}: add the parser", prompt="Add the parser.")  # description only
    _agent("x2", [ids[1]])  # prompt line only
    _stop(env, monkeypatch, capsys)
    items = {i["id"]: i for i in _rec(env, "pl")["items"]}
    assert [items[i]["producer"]["agent"] for i in ids[:2]] == ["x1", "x2"]
    _finish("x1")
    assert _subagent_stop(env, "x1") == [f"pl/{ids[0]}"] and _state(env, "pl")[ids[0]] == "delivered"


def test_a_registered_plan_step_is_bound_not_requeued_while_its_executor_runs(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    since = time.time() - rc.LAUNCH_GRACE - 5
    producer = {"agent": "pending", "session": CLI, "deadline": time.time() + 3600, "since": since}
    _goal(env, "g", {"item_id": "p0123456789", "title": "plain step", "state": "running", "producer": producer})
    _agent("x1", ["p0123456789"], description="p0123456789 plain step", prompt="Do the plain step.")
    assert rc.free_slots([_rec(env)], rc.host_view(CLI), 6) == 5
    _stop(env, monkeypatch, capsys)
    item = _rec(env)["items"][0]
    assert (item["state"], item["producer"]["agent"], item.get("attempts", 0)) == ("running", "x1", 0)


def test_a_mentioned_item_or_one_with_open_dependencies_is_never_bound(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    extra = [{"item_id": "a", "title": "a", "scope": ["area/a"]}]
    _goal(env, "g", *_items(2), *extra, {"item_id": "T-03", "title": "after", "scope": ["area/3"], "after": ["T-01"]})
    prompt = "Item: T-01\nT-02 depends on this, do not touch it; a test file and T-03 come later."
    _agent("x1", ["T-01"], description="T-01: the parser", prompt=prompt)
    _agent("x2", ["T-03"])  # assigned, but its dependency is not accepted
    _stop(env, monkeypatch, capsys)
    assert _state(env) == {"T-01": "running", "T-02": "ready", "a": "ready", "T-03": "ready"}
    _finish("x1")
    assert _subagent_stop(env, "x1") == ["g/T-01"]
    assert _state(env) == {"T-01": "delivered", "T-02": "ready", "a": "ready", "T-03": "ready"}


def test_a_late_hand_back_after_observation_settles_nothing_else(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(1))
    _agent("x1", ["T-01"])
    _stop(env, monkeypatch, capsys)
    _finish("x1", "cut off")  # the notification is lost: the next Stop requeues T-01
    _stop(env, monkeypatch, capsys)
    assert (_state(env)["T-01"], _rec(env)["items"][0]["attempts"]) == ("ready", 1)
    assert _subagent_stop(env, "x1") == []  # the late notification arrives
    assert (_state(env)["T-01"], _rec(env)["items"][0]["attempts"]) == ("ready", 1)


def test_subagent_stop_reads_the_hand_back_tool_verdict_even_with_text_after_it(env: Path) -> None:
    _goal(env, "g", *_items(2))
    for aid, item, word in (("x1", "T-01", "DONE"), ("x2", "T-02", "BLOCKED")):
        _agent(aid, [item])
        _finish(aid, f"{word}: see report")  # the verdict lives only in the SubagentHandback call
        sub = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / CLI / "subagents"
        with (sub / f"agent-{aid}.jsonl").open("a", encoding="utf-8") as handle:
            text = {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}}
            handle.write(json.dumps(text) + "\n")
        goal_rec = _rec(env)
        for it in goal_rec["items"]:
            if it["id"] == item:
                it["state"] = "running"
                it["producer"] = {"agent": aid, "session": CLI, "deadline": time.time() + 3600}
        goal.save(_gdir(env), goal_rec)
        assert _subagent_stop(env, aid, message="Reporting.") == [f"g/{item}"]
    assert _state(env) == {"T-01": "delivered", "T-02": "blocked"}
    assert all(i.get("attempts", 0) == 0 for i in _rec(env)["items"])


def test_a_resumed_executor_is_bound_again_and_its_hand_back_counts(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(1))
    _agent("x1", ["T-01"])
    _stop(env, monkeypatch, capsys)
    _finish("x1", "need input")  # stops without a verdict: requeued
    assert _subagent_stop(env, "x1", message="need input") == ["g/T-01"] and _state(env)["T-01"] == "ready"
    sub = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / CLI / "subagents"
    meta = sub / "agent-x1.meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text(encoding="utf-8")), "finished": False}), encoding="utf-8")
    later = time.time() + 5  # resumed by a message: its transcript moves after the settlement
    os.utime(sub / "agent-x1.jsonl", (later, later))
    monkeypatch.setattr(rc.time, "time", lambda: later + 1)
    out = _stop(env, monkeypatch, capsys)
    assert _state(env)["T-01"] == "running" and "Dispatch now" not in out.get("reason", "")
    _finish("x1")
    assert _subagent_stop(env, "x1") == ["g/T-01"] and _state(env)["T-01"] == "delivered"


def test_a_pending_item_is_not_requeued_under_a_live_agent_nobody_can_place(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    since = time.time() - rc.LAUNCH_GRACE - 5
    producer = {"agent": "pending", "session": CLI, "deadline": time.time() + 3600, "since": since}
    _goal(env, "g", {"item_id": "T-01", "title": "t", "scope": ["area/1"], "state": "running", "producer": producer})
    _agent("r1", ["x"], kind="general-purpose", description="look into it", prompt="Do the thing.")
    _stop(env, monkeypatch, capsys)
    item = _rec(env)["items"][0]
    assert (item["state"], item["producer"]["agent"], item.get("attempts", 0)) == ("running", "pending", 0)


def _pending(since: float) -> dict:
    return {"state": "running", "producer": {"agent": "pending", "session": CLI, "deadline": time.time() + 3600,
                                             "since": since}}  # fmt: skip


def test_dead_pending_registrations_filling_every_slot_are_requeued_before_slots_are_counted(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dead = _pending(time.time() - rc.LAUNCH_GRACE - 5)
    _goal(env, "g", *[{**i, **dead} for i in _items(6)])
    out = _stop(env, monkeypatch, capsys)
    assert set(_state(env).values()) == {"ready"}
    assert "Dispatch now (6 ready, 6 free" in _dispatch(out)


def test_a_launch_that_failed_in_this_turn_is_requeued_at_stop_within_the_launch_grace(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", {**_items(1)[0], **_pending(time.time() - rc.STOP_GRACE - 5)})
    out = _stop(env, monkeypatch, capsys)
    assert _state(env)["T-01"] == "ready" and "Dispatch now (1 ready" in _dispatch(out)


def test_an_executor_that_finished_before_any_stop_bound_it_is_settled_from_its_hand_back(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", {**_items(1)[0], **_pending(time.time() - rc.LAUNCH_GRACE - 5)})
    _agent("x1", ["T-01"])
    _finish("x1")  # its SubagentStop is lost
    _stop(env, monkeypatch, capsys)
    item = _rec(env)["items"][0]
    assert (item["state"], item.get("attempts", 0)) == ("delivered", 0)


def test_a_failed_launch_is_requeued_while_a_sibling_goals_executor_or_a_reader_runs(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "a", {**_items(1)[0], "id": "A-01", "title": "A-01 sibling"})
    _goal(env, "b", {**_items(1)[0], **_pending(time.time() - rc.LAUNCH_GRACE - 5)})
    _agent("x1", ["A-01"])  # the sibling goal's live executor
    _agent("r1", [], kind="Explore", description="read the plan")  # a live reader
    _stop(env, monkeypatch, capsys)
    assert _state(env, "b")["T-01"] == "ready"


def test_one_executor_assigned_several_pending_items_keeps_all_of_them(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dead = _pending(time.time() - rc.LAUNCH_GRACE - 5)
    _goal(env, "g", *[{**i, **dead} for i in _items(2)])
    _agent("x1", ["T-01", "T-02"])
    _stop(env, monkeypatch, capsys)
    rec = _rec(env)
    assert {i["id"]: (i["state"], i["producer"]["agent"]) for i in rec["items"]} == {
        "T-01": ("running", "x1"),
        "T-02": ("running", "x1"),
    }
    _finish("x1")
    assert sorted(_subagent_stop(env, "x1")) == ["g/T-01", "g/T-02"]
    assert set(_state(env).values()) == {"delivered"}


def test_subagent_stop_settles_every_pending_item_the_executor_names(env: Path) -> None:
    dead = _pending(time.time())
    _goal(env, "g", *[{**i, **dead} for i in _items(3)])
    _agent("x1", ["T-01", "T-02"])
    _finish("x1")
    assert sorted(_subagent_stop(env, "x1")) == ["g/T-01", "g/T-02"]
    assert _state(env) == {"T-01": "delivered", "T-02": "delivered", "T-03": "running"}


def test_a_release_wait_never_weakens_an_explicit_success_wait_on_the_same_key() -> None:
    rec = goal.new_record("g", "o", CLI, [], 0.0)
    goal.set_wait(rec, "item", "h/x")
    goal.set_wait(rec, "item", "h/x", release=True)
    assert "release" not in rec["waits"][0]
    goal.set_wait(rec, "item", "h/y", release=True)  # the reservation first, the explicit dependency after
    goal.set_wait(rec, "item", "h/y", item="me", release=False)
    assert "release" not in rec["waits"][1]


def test_a_resumed_executor_does_not_inherit_its_earlier_done(env: Path) -> None:
    _goal(env, "g", *_items(1))
    _agent("x1", ["T-01"])
    _finish("x1", "DONE: PR #1")  # round one handed back DONE
    sub = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "proj" / CLI / "subagents"
    with (sub / "agent-x1.jsonl").open("a", encoding="utf-8") as handle:  # resumed for a fix round, cut off
        handle.write(_line("user", "Fix the review finding."))
        text = {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Working"}]}}
        handle.write(json.dumps(text) + "\n")
    assert rc._tail_verdict(sub / "agent-x1.jsonl") == ""
    rec = _rec(env)
    rec["items"][0].update(state="running", producer={"agent": "x1", "session": CLI, "deadline": time.time() + 9})
    goal.save(_gdir(env), rec)
    assert _subagent_stop(env, "x1", message="BLOCKED: tests red") == ["g/T-01"]
    assert _state(env)["T-01"] == "blocked"


def test_a_released_reservation_unblocks_the_waiting_item_even_if_its_holder_did_not_succeed(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "h", {"item_id": "x", "title": "holder", "scope": ["src"]}, owner="other")
    _goal(env, "g", {"item_id": "T-01", "title": "needs src", "scope": ["src/a"]})
    assert goal.reserve(_gdir(env), "h", "x", "other", 1, ram_mb=1, disk_mb=1, scope=["src"], free=(9, 9))["admitted"]
    got = goal.reserve(_gdir(env), "g", "T-01", CLI, 1, ram_mb=1, disk_mb=1, scope=["src/a"], free=(9, 9))
    assert got == {"admitted": False, "wait": "item h/x"}
    rec = _rec(env, "h")
    goal.set_item(rec, "x", state="blocked")  # the holder failed; it will never be done
    goal.save(_gdir(env), rec)
    goal.release(_gdir(env), "h/x")
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (1 ready" in out["reason"] and "needs src" in out["reason"]


# --- refusal bound, Operator stop, nothing ready ------------------------------------------------------------------


def test_the_refusal_bound_ends_with_one_wakeup_request_and_an_explicit_recovery_state(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(2))
    outs = [_stop(env, monkeypatch, capsys, stop_hook_active=True) for _ in range(4)]
    assert [bool(o) for o in outs] == [True, True, False, False]
    assert "wake-up" not in outs[0]["reason"] and "wake-up" in outs[1]["reason"]  # the last refusal asks for one
    assert _rec(env)["recovery"]["reason"].startswith("ready work left after the refusal bound")
    _agent("a1", ["T-01"])  # the next event (an executor appeared) is progress: the free slot is named again
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (1 ready, 5 free" in out["reason"] and "T-02" in out["reason"]


def test_operator_stop_is_supreme_and_never_cleared_by_the_hooks(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(3))
    _agent("a1", ["T-01"])
    _stop(env, monkeypatch, capsys)
    goal.stop(_gdir(env), "g", CLI)
    _finish("a1")
    assert _subagent_stop(env, "a1") == ["g/T-01"]
    item = _rec(env)["items"][0]  # the result is kept, the goal stays stopped
    assert (item["state"], "producer" in item, _rec(env)["stopped"]) == ("delivered", False, True)
    assert [_stop(env, monkeypatch, capsys, stop_hook_active=flag) for flag in (False, True, False)] == [{}, {}, {}]
    rec = _rec(env)
    assert rec["stopped"] is True and rec["lease"].get("wakeup") is None
    assert rc.session_start({"cwd": str(env), "session_id": CLI, "source": "compact"}) is not None
    assert _rec(env)["stopped"] is True  # only `igx_goal resume` clears it


def test_no_ready_work_means_one_wakeup_request_then_no_refusal_and_no_token_burn(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(2))
    _agent("a1", ["T-01"])
    _agent("a2", ["T-02"])
    out = _stop(env, monkeypatch, capsys)  # executors run: a lost notice or a deadlock would strand the goal
    assert "has no wake-up" in out["reason"] and "T-01 on executor (sub-agent a1)" in out["reason"]
    assert _stop(env, monkeypatch, capsys) == {}  # asked once, never again for the unchanged state
    _wake(env)
    assert [_stop(env, monkeypatch, capsys) for _ in range(3)] == [{}, {}, {}]  # nothing to start, nothing asked
    rec = _rec(env)
    assert rec["refusal"]["count"] == 1 and rec.get("recovery") is None


# --- compaction and resume, parallel roadmaps ---------------------------------------------------------------------


def test_after_compaction_the_digest_carries_the_schedule_and_the_next_stop_refills(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(3))
    _agent("a1", ["T-01"])
    _stop(env, monkeypatch, capsys)
    start = rc.session_start({"cwd": str(env), "session_id": CLI, "source": "compact"})
    text = start["hookSpecificOutput"]["additionalContext"]
    assert "goal g" in text and "schedule: active 1, ready 2" in text and "free slots 5" in text
    _finish("a1")  # finished during the compaction; its notification is gone with the old context
    out = _stop(env, monkeypatch, capsys)
    assert "Dispatch now (2 ready, 6 free" in out["reason"] and "verify and accept" in out["reason"]


def test_session_start_never_shows_another_sessions_plan_or_background_tasks(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auto = env / ".tmp" / "session" / "autonomy"
    auto.mkdir(parents=True)
    plan = env / "plan.md"
    plan.write_text("- [ ] someone else's step\n", encoding="utf-8")
    (auto / "active-plan").write_text(str(plan) + "\n", encoding="utf-8")
    (auto / "stop-state.json").write_text(json.dumps({"owner": "another-session"}), encoding="utf-8")
    assert rc._goal_digest({"cwd": str(env), "session_id": CLI}) == ""  # noqa: SLF001
    assert not list(_gdir(env).glob("plan-*.json"))  # nor leased to this session
    import igx_bounded  # noqa: PLC0415 - the hooks' own module (igx_reconcile puts its directory on sys.path)

    tasks = env / igx_bounded.TASK_DIR
    tasks.mkdir(parents=True)
    for name, session in (("mine", CLI), ("theirs", "another-session")):
        record = {"name": name, "state": "running", "pid": os.getpid(), "session": session, "started": "2026"}
        (tasks / f"{name}{igx_bounded.SUFFIX}").write_text(json.dumps(record), encoding="utf-8")
    text = rc.task_state_for(env, "compact", CLI) or ""
    assert "mine" in text and "theirs" not in text


def test_parallel_roadmaps_of_one_session_share_one_executor_pool(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g1", *_items(4))
    _goal(env, "g2", *[{**i, "scope": [f"other/{n}"]} for n, i in enumerate(_items(4, start=5))])
    out = _stop(env, monkeypatch, capsys)
    first, second = _rec(env, "g1")["schedule"], _rec(env, "g2")["schedule"]
    assert len(first["dispatch"]) + len(second["dispatch"]) == 6  # max_parallel, across both goals
    assert len(first["queued"]) + len(second["queued"]) == 2
    assert "[goal g1]" in out["reason"] and "[goal g2]" in out["reason"]


def test_status_reconciles_and_prints_the_schedule(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _goal(env, "g", *_items(2))
    before = json.dumps(_rec(env), sort_keys=True)
    capsys.readouterr()
    assert goal.main(["status", "g", "--session", CLI]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["schedule"]["dispatch"] == ["T-01", "T-02"] and out["outcome"] == "continue"
    assert json.dumps(_rec(env), sort_keys=True) == before  # read only
