"""BLOCKED handling of the goal engine: a structured cause, revalidation, bounded re-diagnosis that keeps the
existing result, automatic resume when the cause clears, independent items continuing, and escalation only for a
real Operator need. Replays the blocked roots of the ARCH-FREEZE and Enterprise Campaign Goal Records (state of
2026-12-12, trimmed to the roots, their dependencies, one dependent each and their waits)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc

NOW = 1797030000.0
REPLAY = json.loads((Path(__file__).parent / "fixtures" / "blocked_replay_records.json").read_text(encoding="utf-8"))
MERGED = {"1540", "1581", "1583", "1587", "1463", "1467", "1479", "1618"}  # every PR the roots name was merged


def _rec(items: list[dict], waits: list[dict] | None = None) -> dict:
    rec = goal.new_record("g", "order", "s", [], NOW - 3600)
    rec["items"] = [{"after": [], "scope": [], "attempts": 0, "state": "ready", **dict(i)} for i in items]
    rec["waits"] = [dict(w) for w in waits or []]
    rec["acceptance"] = []
    return rec


def _replay(gid: str) -> dict:
    return _rec(REPLAY[gid]["items"], REPLAY[gid]["waits"])


def _merged(kind: str, ref: str) -> str:
    return "satisfied" if ref.split(":", 1)[-1].split("@")[0] in MERGED else "live"


def _probes(**kw: object) -> rc.Probes:
    return rc.Probes(now=NOW, **kw)  # type: ignore[arg-type]


def _step(rec: dict, probes: rc.Probes) -> rc.Decision:
    d = rc.reconcile(rec, probes)
    rc.apply_actions(rec, d.actions)
    return d


def _item(rec: dict, iid: str) -> dict:
    return next(i for i in rec["items"] if i["id"] == iid)


def _hand_back_blocked(rec: dict, iid: str, text: str, agent: str = "a" * 17) -> None:
    """What ``settle_agent`` does for a ``BLOCKED:`` hand-back (state, reason, structured cause)."""
    it = _item(rec, iid)
    prev = it.get("block") or {}
    it.pop("rediagnose", None)
    it["state"], it["reason"] = "blocked", f"executor {agent} handed back BLOCKED"
    it["settled_by"] = {"agent": agent, "at": NOW}
    it["block"] = {**rc.block_cause(text), "at": NOW, "fp": "", "rediagnosed": prev.get("rediagnosed", 0)}


# --- classification -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "cls"),
    [
        (" transient: GitHub API 502 on the merge probe", "transient"),
        ("[technical] - flaky runner, CI never started", "technical"),
        ("Decision: bind one owner for W4", "decision"),
        ("substantive: criterion C3 still red", "substantive"),
        ("needs PR 1540 merged first", "substantive"),  # untyped: substantive, never an Operator wait
        ("operator: please approve", "substantive"),  # an unknown class is no Operator escalation either
    ],
)
def test_a_blocked_hand_back_is_classified_and_untyped_is_substantive(text: str, cls: str) -> None:
    assert rc.block_cause(text)["class"] == cls


def test_the_cause_text_of_the_last_blocked_verdict_is_read() -> None:
    text = "work...\nBLOCKED: decision: bind one owner\nfor W4"
    assert rc.block_cause(rc._blocked_text(text)) == {"class": "decision", "cause": "bind one owner for W4"}


# --- revalidation and re-diagnosis ----------------------------------------------------------------------------------


def test_a_legacy_blocked_item_whose_cause_cleared_is_re_diagnosed_once_keeping_attempts_and_result() -> None:
    rec = _rec([{"id": "a", "state": "blocked", "attempts": 2, "pr": "7", "reason": "executor x handed back BLOCKED"}])
    d = _step(rec, _probes())
    it = _item(rec, "a")
    assert (d.outcome, d.items) == ("continue", ["a"])
    assert (it["state"], it["attempts"], it["block"]["rediagnosed"]) == ("ready", 2, 1)
    assert it["rediagnose"] == {"was": "executor x handed back BLOCKED", "class": "substantive", "pr": "7"}
    brief = rc._block_reason(rec, d)
    assert "a: re-diagnose its substantive block" in brief and "(PR 7)" in brief and "do not start over" in brief


def test_a_fresh_block_is_recorded_not_redispatched_and_an_unchanged_cause_stays_blocked() -> None:
    rec = _rec([{"id": "a", "state": "running"}], [{"key": "pr-merged 9", "kind": "pr-merged", "arg": "9", "item": "a",
                                                    "state": "live"}])  # fmt: skip
    _hand_back_blocked(rec, "a", "substantive: needs PR 9 merged")
    _item(rec, "a")["state"] = "blocked"
    d = _step(rec, _probes(wait=lambda k, a: "live"))
    assert _item(rec, "a")["state"] == "blocked" and not d.items  # its own probed wait is live: stays
    d = _step(rec, _probes(wait=lambda k, a: "satisfied"))
    assert (_item(rec, "a")["state"], d.items) == ("ready", ["a"])  # the wait was answered: re-diagnosed


def test_an_unchanged_block_is_never_redispatched_and_the_re_diagnosis_bound_holds() -> None:
    rec = _rec([{"id": "a", "state": "blocked", "reason": "executor x handed back BLOCKED"}])
    assert _step(rec, _probes()).items == ["a"]  # legacy: re-diagnosed once
    _hand_back_blocked(rec, "a", "substantive: criterion C3 still red")
    assert _step(rec, _probes()).actions[0]["why"] == "block-recorded"
    for _ in range(3):
        d = _step(rec, _probes())
        assert (_item(rec, "a")["state"], d.items, d.outcome) == ("blocked", [], "escalate")
    assert "a:blocked[substantive]" in d.reason
    # the input changes (a new head): re-diagnosed by the input-changed path or here, never past the bound
    for n in range(5):
        _item(rec, "a")["input"] = f"in-{n}"
        _step(rec, _probes())
        _hand_back_blocked(rec, "a", "substantive: criterion C3 still red")
        _item(rec, "a")["last_digest"] = _item(rec, "a")["input"]
        _step(rec, _probes())
    assert _item(rec, "a")["block"]["rediagnosed"] <= rc.REDIAGNOSE_LIMIT


def test_a_decision_block_is_never_re_diagnosed_and_escalates_only_when_nothing_else_can_run() -> None:
    rec = _rec([{"id": "a", "state": "blocked"}, {"id": "b"}, {"id": "c", "after": ["a"]}])
    _hand_back_blocked(rec, "a", "decision: bind one owner for W4")
    d = _step(rec, _probes())
    assert (d.outcome, d.items) == ("continue", ["b"])  # independent work continues
    _item(rec, "b")["state"] = "done"
    d = _step(rec, _probes())
    assert d.outcome == "escalate" and "a:blocked[decision]" in d.reason and "c:blocked-by" in d.reason


def test_a_block_with_an_open_dependency_or_a_live_operator_wait_is_never_bypassed() -> None:
    rec = _rec(
        [
            {"id": "dep"},
            {"id": "a", "state": "blocked", "after": ["dep"], "reason": "executor x handed back BLOCKED"},
            {"id": "b", "state": "blocked", "reason": "dead-wait"},
        ],
        [{"key": "operator D-1", "kind": "operator", "arg": "D-1", "item": "b", "state": "live"}],
    )
    d = _step(rec, _probes())
    assert d.items == ["dep"]
    assert (_item(rec, "a")["state"], _item(rec, "b")["state"]) == ("blocked", "blocked")


def test_a_transient_block_is_re_diagnosed_after_its_cooldown_within_the_bound() -> None:
    rec = _rec([{"id": "a", "state": "blocked"}])
    _hand_back_blocked(rec, "a", "transient: GitHub API 502")
    _step(rec, _probes())  # recorded
    assert _step(rec, _probes()).items == []
    later = rc.Probes(now=NOW + rc.TRANSIENT_COOLDOWN + 1)
    assert rc.reconcile(rec, later).items == ["a"]


def test_a_re_diagnosis_that_hands_back_done_is_delivered_for_acceptance_never_done() -> None:
    rec = _rec(
        [{"id": "a", "state": "blocked", "reason": "executor x handed back BLOCKED"}, {"id": "c", "after": ["a"]}]
    )
    _step(rec, _probes())
    it = _item(rec, "a")
    assert it["state"] == "ready" and _item(rec, "c")["state"] == "ready"
    d = rc.reconcile(rec, _probes())
    assert "c" not in d.items and "c" in d.schedule["dep_blocked"]  # the dependent waits for acceptance
    it["state"] = "delivered"
    assert rc.reconcile(rec, _probes()).accept == ["a"]


# --- replay of the real blocked roots -------------------------------------------------------------------------------


def test_replay_arch_freeze_w2_03_w2_08_w2_09_are_re_diagnosed_and_their_dependents_stay_blocked() -> None:
    rec = _replay("arch-freeze")
    before = {i["id"]: i["attempts"] for i in rec["items"]}
    d = _step(rec, _probes(ref_state=_merged))
    assert sorted(a["item"] for a in d.actions if a["why"] == "re-diagnose") == ["AFS-W2-03", "AFS-W2-08", "AFS-W2-09"]
    assert {i["id"]: i["attempts"] for i in rec["items"]} == before  # no counter reset, no increment
    assert _item(rec, "AFS-W2-08")["rediagnose"]["pr"] == "1540"  # its merged PR is named: recovered, not redone
    assert _item(rec, "AFS-W2-03")["rediagnose"]["was"] == "blocked without a recorded reason"
    dependents = [i["id"] for i in rec["items"] if set(i["after"]) & {"AFS-W2-03", "AFS-W2-08", "AFS-W2-09"}]
    assert dependents and not set(dependents) & set(d.items)
    for iid in ("AFS-W2-03", "AFS-W2-08", "AFS-W2-09"):
        assert _item(rec, iid)["state"] == "ready" and "done" not in _item(rec, iid)["state"]


def test_replay_ecs_only_items_without_an_operator_decision_are_re_diagnosed() -> None:
    rec = _replay("enterprise-campaign")
    d = _step(rec, _probes(ref_state=_merged))
    again = sorted(a["item"] for a in d.actions if a["why"] == "re-diagnose")
    # S3-12, S5-34 and S5-39 hold live Operator waits (D-2-owner-confirmation-120, s5-34-b1-b5, s5-39-eder-...);
    # S3-09 (dead-wait, attempts 5): PR 1587 merged; its task waits name background jobs of ended sessions
    assert again == ["ECS-S1-16", "ECS-S3-09"]
    assert _item(rec, "ECS-S3-09")["attempts"] == 5


def test_an_unverifiable_task_wait_holds_nothing_but_a_live_verifiable_wait_holds_the_block() -> None:
    waits = [
        {"key": "task bjob1", "kind": "task", "arg": "bjob1", "item": "a", "state": "live"},  # an ended shell job
        {"key": "pr-merged 7", "kind": "pr-merged", "arg": "7", "item": "a", "state": "live"},
    ]
    rec = _rec([{"id": "a", "state": "blocked", "reason": "dead-wait", "attempts": 3}], waits)
    open_pr = _probes(ref_state=lambda k, r: "live")
    assert rc.reconcile(rec, open_pr).actions == []  # PR 7 still open: the block holds
    d = rc.reconcile(rec, _probes(ref_state=lambda k, r: "satisfied"))  # PR 7 merged; the job is unknowable
    assert [(a["item"], a["why"], a["attempts"]) for a in d.actions] == [("a", "re-diagnose", 3)]


def test_replay_ecs_s1_16_blocked_again_on_the_same_decision_is_not_redispatched() -> None:
    rec = _replay("enterprise-campaign")
    _step(rec, _probes(ref_state=_merged))
    _hand_back_blocked(rec, "ECS-S1-16", "decision: independent NOT ACCEPTED: bind one owner for W4")
    for _ in range(3):
        d = _step(rec, _probes(ref_state=_merged))
        assert "ECS-S1-16" not in d.items
    assert _item(rec, "ECS-S1-16")["block"] == {**_item(rec, "ECS-S1-16")["block"], "class": "decision"}
