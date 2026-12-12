"""Cross-cutting cycle of the goal engine after the R1-R9 remediation: real Goal Record files, the Stop hook, a fake
GitHub. Covers parallel goals, records written before wait refs existed, an orchestrator restart (a new hook process
reads the same files), a lost notification, a manual Operator merge, a changed head, no network, and a real Operator
decision that no probe can answer. A merge only satisfies a wait: acceptance stays the orchestrator's."""

from __future__ import annotations

import dataclasses
import io
import json
import sys
import time
from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc
from scripts.hooks import igx_stop_guard as guard
from tests.unit.governance.conftest import hook_modules

CLI = "11111111-2222-3333-4444-555555555555"
SHA = "7de2d2c153f3962c65bf84b9f153bcbb86d208f9"
NEW = "a720d60a4881caf1fb0fa0ec039a3597bded6f59"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    conf = tmp_path / "profile" / "code"
    (conf / "projects" / "proj").mkdir(parents=True)
    (conf / "projects" / "proj" / f"{CLI}.jsonl").write_text("{}\n", encoding="utf-8")
    for name in ("IGX_GOAL_MODE", "IGX_HOOKS", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_HOST_SESSION_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("IGX_GOAL_DIR", str(root / ".git" / "igx-goals"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(conf))
    for var in ("APPDATA", "USERPROFILE", "HOME"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    for mod in (goal, sys.modules.get("igx_goal")):
        if mod is not None:
            monkeypatch.setattr(mod, "_ALIASES", {})
    monkeypatch.setattr(rc, "sweep", lambda payload: None)
    real = rc.local_probes  # no git fetch, no process probes: only the GitHub wait probes answer
    monkeypatch.setattr(
        rc, "local_probes", lambda g, n=None, free=None: dataclasses.replace(real(g, n, free), wait=lambda k, a: "live")
    )
    monkeypatch.chdir(root)
    return root


class GitHub:
    """A fake ``gh``: PR states by number; ``None`` answers nothing (offline). Counts calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.prs: dict[str, dict] | None = {}
        self.calls = 0
        for mod in hook_modules():
            monkeypatch.setattr(mod, "_gh_json", self)

    def __call__(self, args: list[str], cwd: Path) -> object | None:
        self.calls += 1
        if self.prs is None or args[:2] != ["pr", "view"]:
            return None
        return self.prs.get(args[2])


def _gdir(root: Path) -> Path:
    return root / ".git" / "igx-goals"


def _old_goal(root: Path, gid: str, item: str, kind: str, arg: str, **extra: object) -> None:
    """A record as written before this change: the wait has no ``ref`` nor ``text``."""
    rec = goal.new_record(gid, f"order of {gid}", CLI, [], time.time())
    goal.set_item(rec, item, title=item)
    goal.set_item(rec, f"{item}-next", title="next", after=[item])
    rec["items"][0].update(state="waiting", wait=f"{kind} {arg}", **extra)
    goal.set_wakeup(rec, "job-1", time.time(), 900)
    rec["waits"] = [{"key": f"{kind} {arg}", "kind": kind, "arg": arg, "state": "live", "item": item}]
    goal.save(_gdir(root), rec)


def _stop(root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    capsys.readouterr()
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"cwd": str(root), "session_id": CLI})))
    assert guard.hook() == 0
    out = capsys.readouterr().out.strip()
    return json.loads(out).get("reason", "") if out else ""


def _item(root: Path, gid: str, item: str) -> dict:
    return next(i for i in goal.load(_gdir(root), gid)["items"] if i["id"] == item)


def test_an_operator_merge_reopens_its_item_in_one_goal_and_leaves_a_parallel_goal_waiting(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = GitHub(monkeypatch)
    _old_goal(env, "a", "W2-05", "operator", f"PR 1594 @ {SHA}")
    _old_goal(env, "b", "S2-01", "pr-merged", "1603")
    gh.prs = {"1594": {"state": "MERGED", "headRefOid": SHA}, "1603": {"state": "OPEN", "headRefOid": NEW}}
    reason = _stop(env, monkeypatch, capsys)
    assert _item(env, "a", "W2-05")["state"] == "ready"  # verified against git by the orchestrator, not done
    assert _item(env, "b", "S2-01")["state"] == "waiting"
    assert "W2-05" in reason


def test_a_restart_reads_the_same_records_and_a_lost_merge_notification_is_found_by_the_probe(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = GitHub(monkeypatch)
    _old_goal(env, "a", "S2-01", "pr-merged", "1623")
    gh.prs = {"1623": {"state": "OPEN", "headRefOid": SHA}}
    _stop(env, monkeypatch, capsys)
    assert _item(env, "a", "S2-01")["state"] == "waiting"
    gh.prs["1623"] = {"state": "MERGED", "headRefOid": SHA}  # merged while nobody listened
    (_gdir(env) / ".probe-cache").unlink()  # a new process after the cache pause
    _stop(env, monkeypatch, capsys)
    assert _item(env, "a", "S2-01")["state"] == "ready"


def test_a_merge_of_another_head_kills_a_pinned_wait_and_the_item_is_decided_again(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = GitHub(monkeypatch)
    _old_goal(env, "a", "S2-03", "pr-merged", f"PR 1629 @ {SHA}")
    gh.prs = {"1629": {"state": "MERGED", "headRefOid": NEW}}
    _stop(env, monkeypatch, capsys)
    it = _item(env, "a", "S2-03")
    assert it["state"] == "ready" and it["attempts"] == 1  # a dead wait: one more attempt, never closed


def test_without_network_every_wait_stays_live_and_nothing_escalates(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = GitHub(monkeypatch)
    gh.prs = None
    _old_goal(env, "a", "W2-08", "pr-merged", "1540")
    reason = _stop(env, monkeypatch, capsys)
    assert _item(env, "a", "W2-08")["state"] == "waiting"
    assert "ESCALATION" not in reason
    rec = goal.load(_gdir(env), "a")
    assert rc.reconcile(rec, rc.local_probes(_gdir(env))).outcome == "wait"


def test_a_real_operator_decision_is_never_answered_by_a_probe(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = GitHub(monkeypatch)
    gh.prs = {"1594": {"state": "MERGED", "headRefOid": SHA}}
    _old_goal(env, "a", "Q-01", "operator", "approve the qualification exception")
    _stop(env, monkeypatch, capsys)
    assert _item(env, "a", "Q-01")["state"] == "waiting" and gh.calls == 0
    d = rc.reconcile(goal.load(_gdir(env), "a"), rc.local_probes(_gdir(env)))
    assert (d.outcome, d.escalation) == ("escalate", "scope-cost")


def test_ecs_s2_01_replay_a_result_handed_back_past_the_attempt_limit_waits_for_acceptance(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """EXP-04: ECS-S2-01 had PR 1623 merged and its criteria reported met, yet ended blocked after 8 attempts."""
    gh = GitHub(monkeypatch)
    gh.prs = {"1623": {"state": "MERGED", "headRefOid": SHA}}
    at = time.time() - 60
    _old_goal(
        env, "a", "ECS-S2-01", "task", "b3y7b9dbx", attempts=8,
        settled_by={"agent": "afdb6", "at": at}, handed_back={"agent": "afdb6", "at": at},
    )  # fmt: skip
    rec = goal.load(_gdir(env), "a")
    rec["waits"][0]["text"] = "merge PR 1623 (task b3y7b9dbx)"
    goal.save(_gdir(env), rec)
    reason = _stop(env, monkeypatch, capsys)
    it = _item(env, "a", "ECS-S2-01")
    assert (it["state"], it["attempts"]) == ("delivered", 8)  # history kept, no new implementation
    assert "ECS-S2-01" in reason and "accept" in reason  # DONE only when the orchestrator verifies and accepts it
    assert _item(env, "a", "ECS-S2-01-next")["state"] == "ready"  # its dependent is not released by the merge


def _blocked(root: Path, reason: str, **extra: object) -> None:
    """ECS-S2-01 as recorded: blocked after a run that ended without a hand-back, its delivery PR recorded."""
    rec = goal.new_record("a", "order of a", CLI, [], time.time())
    goal.set_item(rec, "S2-01", title="S2-01")
    goal.set_item(rec, "S2-01-next", title="next", after=["S2-01"])
    rec["items"][0].update(state="blocked", attempts=9, reason=reason, pr="1585", head=SHA, unchanged_retries=1)
    goal.set_wakeup(rec, "job-1", time.time(), 900)
    rec["waits"] = list(extra.get("waits", []))  # type: ignore[call-overload]
    goal.save(_gdir(root), rec)


LOST = "ineffective-retry: executor a0ad716517514ccfb ended without a hand-back"


def test_a_blocked_item_whose_recorded_pr_is_merged_is_offered_for_acceptance_not_redone(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = GitHub(monkeypatch)
    gh.prs = {"1585": {"state": "MERGED", "headRefOid": SHA}}
    _blocked(env, LOST)
    reason = _stop(env, monkeypatch, capsys)
    it = _item(env, "a", "S2-01")
    assert it["state"] == "delivered" and it["attempts"] == 9 and it["unchanged_retries"] == 1  # history kept
    assert it["reason"] == f"result-kept: PR 1585 merged; was: {LOST}" and "S2-01" in reason
    assert _item(env, "a", "S2-01-next")["state"] == "ready" and "S2-01-next" not in reason  # not done by the merge


def test_a_blocked_hand_back_with_a_merged_pr_is_re_diagnosed_from_that_result_never_accepted_by_the_merge(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = GitHub(monkeypatch)
    gh.prs = {"1585": {"state": "MERGED", "headRefOid": SHA}}
    _blocked(env, "executor x handed back BLOCKED")
    reason = _stop(env, monkeypatch, capsys)
    it = _item(env, "a", "S2-01")
    assert (it["state"], it["attempts"], it["block"]["rediagnosed"]) == ("ready", 9, 1)  # no counter reset
    assert it["rediagnose"]["pr"] == "1585" and "re-diagnose" in reason and "do not start over" in reason
    assert _item(env, "a", "S2-01-next")["state"] == "ready" and "S2-01-next" not in reason  # still waits for it


@pytest.mark.parametrize(
    ("why", "pr", "waits"),
    [
        (LOST, {"state": "MERGED", "headRefOid": NEW}, []),  # merged at another head: not this revision's result
        (LOST, {"state": "OPEN", "headRefOid": SHA}, []),
        (LOST, None, []),  # no network
        (
            LOST,
            {"state": "MERGED", "headRefOid": SHA},
            [{"key": "operator D-2", "kind": "operator", "arg": "D-2", "state": "live", "item": "S2-01"}],
        ),  # fmt: skip
    ],
    ids=["other-head", "open", "offline", "operator-decision"],
)
def test_a_blocked_item_stays_blocked_without_a_merged_result_of_its_own(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], why: str, pr: dict, waits: list
) -> None:
    gh = GitHub(monkeypatch)
    gh.prs = {"1585": pr} if pr else None
    _blocked(env, why, waits=waits)
    _stop(env, monkeypatch, capsys)
    assert _item(env, "a", "S2-01")["state"] == "blocked" and _item(env, "a", "S2-01")["reason"] == why


def test_a_merge_of_the_items_own_pr_hands_it_to_acceptance_once_not_to_another_executor(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh = GitHub(monkeypatch)
    _old_goal(env, "a", "W2-05", "operator", f"PR 1594 @ {SHA}", pr="1594", head=SHA, attempts=5)
    gh.prs = {"1594": {"state": "MERGED", "headRefOid": SHA}}  # merged by the Operator
    reason = _stop(env, monkeypatch, capsys)
    it = _item(env, "a", "W2-05")
    assert (it["state"], it["attempts"], it["reason"]) == ("delivered", 5, "result-kept: PR 1594 merged")
    assert "W2-05" in reason and _item(env, "a", "W2-05-next")["state"] == "ready"
