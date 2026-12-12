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
CI_SHA = "abc123" + "0" * 34  # a CI wait names the commit its probe reads (K12)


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
    it["block"] = {
        **rc.block_cause(text),
        "at": NOW,
        "fp": "",
        "rediagnosed": prev.get("rediagnosed", 0),
        "cycle": prev.get("cycle", 0),
    }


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


def test_a_decision_block_is_re_diagnosed_after_its_cooldown_and_escalates_only_when_spent() -> None:
    """K2: a ``decision`` an executor states is unconfirmed: no Operator wait is created, it is re-diagnosed within
    its bound, independent work continues, and once spent the escalation names it precisely."""
    rec = _rec([{"id": "a", "state": "blocked"}, {"id": "b"}, {"id": "c", "after": ["a"]}])
    _hand_back_blocked(rec, "a", "decision: bind one owner for W4")
    d = _step(rec, _probes())
    assert (d.outcome, d.items) == ("continue", ["b"])  # independent work continues
    _item(rec, "b")["state"] = "done"
    d = _step(rec, _probes())
    assert (d.outcome, d.waits, d.wake) == ("wait", ["cooldown"], True)  # no premature "no work" escalation
    t = NOW
    for _ in range(rc.REDIAGNOSE_LIMIT):
        t += rc.BLOCK_COOLDOWN + 1
        assert _step(rec, rc.Probes(now=t)).items == ["a"]
        _hand_back_blocked(rec, "a", "decision: bind one owner for W4")
        _item(rec, "a")["block"]["at"] = t
        _step(rec, rc.Probes(now=t))  # recorded
    d = _step(rec, rc.Probes(now=t + 10 * rc.BLOCK_COOLDOWN))
    assert d.outcome == "escalate" and "a:blocked[decision: no Operator wait recorded, 2 re-diagnoses" in d.reason
    assert "c:blocked-by" in d.reason and rec["waits"] == []  # never an Operator decision made up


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
    later = rc.Probes(now=NOW + rc.BLOCK_COOLDOWN + 1)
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


# --- K1, K2, K3, K11: recovery after the limit, unconfirmed decisions, cooldown wake-up, one hold predicate ---------


def _spent(cls: str = "technical", **item: object) -> dict:
    """An item blocked on its PR whose cycle spent ``REDIAGNOSE_LIMIT`` (two re-diagnoses, nothing confirmed)."""
    rec = _rec([{"id": "a", "state": "blocked", "attempts": 2, "pr": "7", **item}, {"id": "b", "state": "done"}])
    _hand_back_blocked(rec, "a", f"{cls}: PR 7 not merged yet")
    _item(rec, "a")["block"]["rediagnosed"] = rc.REDIAGNOSE_LIMIT
    _step(rec, _probes(ref_state=lambda k, r: "live"))  # recorded: nothing has cleared
    return rec


def test_k1_a_spent_block_is_recovered_when_its_pr_merges_on_an_unchanged_input_never_done() -> None:
    rec = _spent()
    open_pr = lambda k, r: "live"  # noqa: E731
    for t in (NOW, NOW + 10 * rc.BLOCK_COOLDOWN):  # the cause is unchanged: no dispatch, however long
        d = _step(rec, rc.Probes(now=t, ref_state=open_pr))
        assert (d.items, _item(rec, "a")["state"]) == ([], "blocked")
    assert "2 re-diagnoses without a confirmed change" in d.reason
    d = _step(rec, rc.Probes(now=NOW + 11 * rc.BLOCK_COOLDOWN, ref_state=lambda k, r: "satisfied"))
    it = _item(rec, "a")
    assert (d.items, it["state"], it["attempts"], d.accept) == (["a"], "ready", 2, [])  # recovered, not accepted
    assert it["rediagnose"]["pr"] == "7" and it["block"]["rediagnosed"] == 3 and it["block"]["cycle"] == 2
    assert "input" not in it or it["input"] == it.get("last_digest")


def test_k1_a_passing_ci_wait_recovers_a_spent_block() -> None:
    waits = [{"key": f"checks {CI_SHA}", "kind": "checks", "arg": f"{CI_SHA}", "item": "a", "state": "live"}]
    rec = _rec([{"id": "a", "state": "blocked"}], waits)
    _hand_back_blocked(rec, "a", "technical: CI run red on a flaky runner")
    _item(rec, "a")["block"]["rediagnosed"] = rc.REDIAGNOSE_LIMIT
    assert _step(rec, _probes()).actions[0]["why"] == "block-recorded"
    d = _step(rec, _probes())
    assert (d.outcome, d.items, d.waits) == ("wait", [], [f"checks {CI_SHA}"])  # its CI wait is live: no escalation
    rec["waits"][0]["state"] = "satisfied"
    assert _step(rec, _probes()).items == ["a"]


def test_k1_hand_back_text_executor_id_and_elapsed_time_start_no_new_cycle() -> None:
    rec = _spent()
    _hand_back_blocked(rec, "a", "technical: PR 7 still waits for review, other words", agent="b" * 17)
    later = rc.Probes(now=NOW + 50 * rc.BLOCK_COOLDOWN, ref_state=lambda k, r: "live")
    assert _step(rec, later).actions[0]["why"] == "block-recorded"
    for _ in range(3):
        assert _step(rec, later).items == []
    assert _item(rec, "a")["block"]["rediagnosed"] == rc.REDIAGNOSE_LIMIT


def test_k1_a_probe_that_cannot_answer_is_no_change() -> None:
    rec = _rec([{"id": "a", "state": "blocked", "pr": "7"}])
    _hand_back_blocked(rec, "a", "substantive: criterion C3 still red although PR 7 merged")
    _step(rec, _probes(ref_state=lambda k, r: "satisfied"))  # recorded with its PR merged
    for state in ("live", "satisfied", "live"):  # an unknown answer (live) and back: nothing newly cleared
        assert _step(rec, _probes(ref_state=lambda k, r, s=state: s)).items == []


def test_k2_a_real_operator_wait_holds_until_resolved_then_the_item_is_re_examined() -> None:
    waits = [{"key": "operator D-3", "kind": "operator", "arg": "D-3", "item": "a", "state": "live"}]
    rec = _rec([{"id": "a", "state": "blocked"}, {"id": "b"}], waits)
    _hand_back_blocked(rec, "a", "decision: bind one owner for W4")
    _step(rec, _probes())
    late = rc.Probes(now=NOW + 10 * rc.BLOCK_COOLDOWN)
    assert _step(rec, late).items == ["b"]  # independent work continues; the held item is never re-diagnosed
    _item(rec, "b")["state"] = "done"
    d = _step(rec, late)
    assert (d.outcome, d.waits) == ("escalate", ["operator D-3"])
    rec["waits"][0]["state"] = "satisfied"  # the Operator decided
    assert _step(rec, late).items == ["a"]


def test_k3_an_unverifiable_technical_block_waits_on_its_cooldown_through_the_wake_up() -> None:
    rec = _rec([{"id": "a", "state": "blocked"}])
    _hand_back_blocked(rec, "a", "technical: runner pool exhausted")
    _step(rec, _probes())
    d = rc.reconcile(rec, _probes())
    assert (d.outcome, d.waits, d.wake) == ("wait", ["cooldown"], True)
    assert rc._needs_wakeup(rec, d, False)  # the existing wake-up mechanism resumes the goal
    rec["lease"]["wakeup"] = {"id": "w1"}
    assert not rc._needs_wakeup(rec, rc.reconcile(rec, _probes()), False)  # one wake-up, not one per stop
    assert rc.reconcile(rec, rc.Probes(now=NOW + rc.BLOCK_COOLDOWN + 1)).items == ["a"]


def test_k3_a_substantive_block_has_no_cooldown_and_escalates() -> None:
    rec = _rec([{"id": "a", "state": "blocked"}])
    _hand_back_blocked(rec, "a", "substantive: the specification contradicts ADR-12")
    _step(rec, _probes())
    d = rc.reconcile(rec, rc.Probes(now=NOW + 10 * rc.BLOCK_COOLDOWN))
    assert (d.outcome, d.items) == ("escalate", []) and "a:blocked[substantive]" in d.reason


def test_k3_no_unbounded_re_diagnosis_of_an_unverifiable_block() -> None:
    rec = _rec([{"id": "a", "state": "blocked"}])
    _hand_back_blocked(rec, "a", "transient: GitHub API 502")
    t, runs = NOW, 0
    for _ in range(20):
        t += rc.BLOCK_COOLDOWN + 1
        d = _step(rec, rc.Probes(now=t))
        if d.items == ["a"]:
            runs += 1
            _hand_back_blocked(rec, "a", "transient: GitHub API 502")
            _item(rec, "a")["block"]["at"] = t
    assert runs == rc.REDIAGNOSE_LIMIT and d.outcome == "escalate" and d.waits != ["cooldown"]


@pytest.mark.parametrize("hold", ["operator", "held", "producer"])
def test_k11_no_recovery_path_bypasses_a_hold_when_the_input_or_the_result_changes(hold: str) -> None:
    waits = [{"key": "operator D-1", "kind": "operator", "arg": "D-1", "item": "a", "state": "live"}]
    extra = {"held": True} if hold == "held" else {"producer": {"agent": "x"}} if hold == "producer" else {}
    rec = _rec(
        [{"id": "a", "state": "blocked", "pr": "7", "input": "new", "last_digest": "old", "reason": "dead-wait",
          **extra}],
        waits if hold == "operator" else [],
    )  # fmt: skip
    d = rc.reconcile(rec, rc.Probes(now=NOW + 10 * rc.BLOCK_COOLDOWN, ref_state=lambda k, r: "satisfied"))
    assert d.actions == [] and "a" not in d.items and d.accept == []


def test_k11_a_changed_input_without_a_hold_requeues_and_a_lost_result_is_recovered_not_redone() -> None:
    rec = _rec(
        [
            {"id": "a", "state": "blocked", "input": "new", "last_digest": "old", "reason": "dead-wait"},
            {"id": "b", "state": "failed", "pr": "7", "reason": "executor x ended without a hand-back"},
        ]
    )
    d = rc.reconcile(rec, _probes(ref_state=lambda k, r: "satisfied"))
    whys = {a["item"]: a["why"] for a in d.actions}
    assert whys["a"] == "input-changed" and whys["b"].startswith("result-kept: PR 7 merged") and d.accept == ["b"]


@pytest.mark.parametrize("cls", ["technical", "transient", "decision"])
def test_k3_a_fresh_unverifiable_block_waits_on_its_cooldown_in_the_stop_that_records_it(cls: str) -> None:
    rec = _rec([{"id": "a", "state": "blocked"}])
    _hand_back_blocked(rec, "a", f"{cls}: cause")
    d = _step(rec, _probes())  # the first stop after the hand-back: never an escalation before the cooldown
    assert (d.outcome, d.waits, d.wake) == ("wait", ["cooldown"], True)


def test_k1_a_block_left_from_an_earlier_hand_back_never_reopens_a_retry_bound_block() -> None:
    rec = _rec([{"id": "a", "state": "blocked"}])
    _hand_back_blocked(rec, "a", "technical: runner pool exhausted")
    _step(rec, _probes())
    late = rc.Probes(now=NOW + rc.BLOCK_COOLDOWN + 1)
    assert _step(rec, late).items == ["a"]  # re-diagnosed once
    it = _item(rec, "a")
    it["state"], it["reason"], it["attempts"] = "blocked", "ineffective-retry", rc.MAX_ATTEMPTS  # the retry bound
    for t in (2, 10):
        d = _step(rec, rc.Probes(now=NOW + t * rc.BLOCK_COOLDOWN))
        assert (d.outcome, d.items) == ("escalate", []) and d.reason.endswith("a:blocked")
    assert _item(rec, "a")["block"]["rediagnosed"] == 1  # the history stays


@pytest.mark.parametrize("hold", ["operator", "held"])
def test_k11_a_late_hand_back_is_not_recovered_past_a_hold(hold: str) -> None:
    waits = [{"key": "operator D-1", "kind": "operator", "arg": "D-1", "item": "a", "state": "live"}]
    rec = _rec(
        [{"id": "a", "state": "failed", "reason": "executor x ended without a hand-back", "settled_by": {"agent": "x"},
          **({"held": True} if hold == "held" else {})}],
        waits if hold == "operator" else [],
    )  # fmt: skip
    assert not rc.recover_hand_back(rec, _item(rec, "a"), "x", "DONE", NOW)
    rec["waits"], _item(rec, "a")["held"] = [], False
    assert rc.recover_hand_back(rec, _item(rec, "a"), "x", "DONE", NOW) and _item(rec, "a")["state"] == "delivered"


def test_k1_a_legacy_block_whose_wait_dies_again_is_re_diagnosed_within_one_bounded_cycle() -> None:
    rec = _rec([{"id": "a", "state": "blocked", "reason": "dead-wait", "attempts": rc.MAX_ATTEMPTS}])
    runs = 0
    for _ in range(6):  # each round: re-diagnosed, run, its wait dies again (``_requeue`` at the retry bound)
        d = _step(rec, _probes())
        if d.items != ["a"]:
            break
        runs += 1
        _item(rec, "a").update(state="blocked", reason="dead-wait")
    assert runs == rc.REDIAGNOSE_LIMIT and d.outcome == "escalate" and _item(rec, "a")["state"] == "blocked"
    assert f"a:blocked[dead-wait: {rc.REDIAGNOSE_LIMIT} re-diagnoses without a confirmed change]" in d.reason
    assert _item(rec, "a")["attempts"] == rc.MAX_ATTEMPTS  # never reset


def test_k1_a_re_diagnosis_reason_naming_a_hand_back_is_no_current_executor_block() -> None:
    it = {"id": "a", "state": "blocked", "reason": "re-diagnose: executor x handed back BLOCKED",
          "block": {"class": "technical", "fp": [], "at": NOW}}  # fmt: skip
    assert rc.executor_block(it) == {} and rc.block_cooling(it, NOW + rc.BLOCK_COOLDOWN) is None


def test_k11_a_live_wait_never_turns_a_retry_bound_block_into_an_endless_wait() -> None:
    waits = [{"key": f"checks {CI_SHA}", "kind": "checks", "arg": f"{CI_SHA}", "item": "a", "state": "live"}]
    rec = _rec([{"id": "a", "state": "blocked", "reason": "ineffective-retry: failed twice"}], waits)
    d = _step(rec, _probes())
    assert d.outcome == "escalate" and "a:blocked" in d.reason  # the retry bound reaches the Operator now


# --- K12: no active technical wait without a source a probe can read ------------------------------------------------


def _plan(tmp_path: Path, *lines: str) -> dict:
    (tmp_path / "plan.md").write_text("\n".join(["# plan", "", *lines, ""]), encoding="utf-8")
    return goal.import_plan("g", tmp_path / "plan.md", "s1", tmp_path, NOW)


def _step_of(rec: dict, key: str) -> dict:
    return next(i for i in rec["items"] if i.get("plan_key") == key)


@pytest.mark.parametrize("text", ["CI", "checks on the head", "PR merged", "merge by Operator", "the reviewer"])
def test_k12_a_plan_wait_naming_no_ref_or_producer_records_no_wait_and_is_re_diagnosed_bounded(
    tmp_path: Path, text: str
) -> None:
    """CI without a PR, commit or run; a merge of a PR without its number; a task with no producer."""
    rec = _plan(tmp_path, f"- [!] wait - waiting: {text}", "- [ ] other")
    it = _step_of(rec, "wait")
    assert rec["waits"] == [] and "wait" not in it  # never an active wait nothing could answer
    assert (it["state"], it["reason"], it["plan_wait"]) == ("blocked", "dead-wait", text)
    d = _step(rec, _probes(ref_state=lambda k, r: "satisfied"))  # nothing is satisfied for it: there is no ref
    assert {a["item"]: a["why"] for a in d.actions} == {it["id"]: "re-diagnose"}
    assert it["state"] == "ready" and it["attempts"] == 0 and _step_of(rec, "other")["id"] in d.items
    it.update(state="blocked", reason="dead-wait")  # blocked again, nothing changed: the cycle is bounded
    it["block"]["rediagnosed"] = rc.REDIAGNOSE_LIMIT
    d = _step(rec, _probes())
    assert it["state"] == "blocked" and it["id"] not in d.items


def test_k12_an_existing_dead_wait_is_dead_never_satisfied_and_keeps_the_progress_counters(tmp_path: Path) -> None:
    plan = ("- [!] ci - waiting: CI", "- [!] fin - waiting: CI")
    old = _plan(tmp_path, *plan)
    for key in ("ci", "fin"):  # what the import wrote before K12: an active ``checks`` wait without a ref
        it = _step_of(old, key)
        it.update(state="waiting", wait=f"checks {it['id']}", attempts=1)
        old["waits"].append({"key": f"checks {it['id']}", "kind": "checks", "arg": it["id"], "item": it["id"],
                             "text": "CI", "state": "live"})  # fmt: skip
    _step_of(old, "fin").update(state="done", attempts=2)  # progress the engine already made
    rc._merge_plan(old, _plan(tmp_path, *plan))  # noqa: SLF001 - the plan merge every Stop runs
    ci, fin = _step_of(old, "ci"), _step_of(old, "fin")
    assert (ci["state"], fin["state"]) == ("waiting", "done")  # nothing is reset by the re-import
    assert not rc.wait_verifiable(old["waits"][0]) and rc._verifiable(old, ci) == []  # noqa: SLF001
    d = _step(old, _probes(wait=lambda k, a: "live", ref_state=lambda k, r: "satisfied"))
    assert [(a["item"], a["why"], a["attempts"]) for a in d.actions] == [(ci["id"], "dead-wait", 2)]
    assert (fin["state"], fin["attempts"]) == ("done", 2)


def test_k12_a_plan_step_edited_to_a_dead_wait_drops_its_own_old_wait_even_behind_other_waits(tmp_path: Path) -> None:
    sha = "cd" * 20
    first = ("- [!] a - waiting: operator sign-off", "- [!] b - waiting: operator review")
    rec = _plan(tmp_path, *first)
    a, b = _step_of(rec, "a"), _step_of(rec, "b")
    assert [w["item"] for w in rec["waits"]] == [a["id"], b["id"]]  # b's wait is not the first one
    rc._merge_plan(rec, _plan(tmp_path, first[0], "- [!] b - waiting: CI"))  # noqa: SLF001
    assert [w["item"] for w in rec["waits"]] == [a["id"]]  # b's operator wait is gone: it never holds b again
    assert (b.get("wait"), b["reason"]) == (None, "dead-wait") and not rc.operator_held(rec, b["id"])
    rc._merge_plan(rec, _plan(tmp_path, first[0], f"- [!] b - waiting: CI of PR 7 @ {sha}"))  # noqa: SLF001
    rc._merge_plan(rec, _plan(tmp_path, first[0], "- [!] b - waiting: CI"))  # noqa: SLF001 - a valid wait goes too
    assert [w["item"] for w in rec["waits"]] == [a["id"]] and b.get("wait") is None


def test_k12_a_valid_ci_wait_from_the_plan_or_the_cli_stays_a_live_verifiable_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = "ab" * 20
    rec = _plan(tmp_path, f"- [!] ci - waiting: CI of PR 7 @ {sha}", f"- [!] run - waiting: CI ci:pt_b01@{sha}")
    assert [(w["kind"], w["ref"]) for w in rec["waits"]] == [("checks", f"pr:7@{sha}"), ("checks", f"ci:pt_b01@{sha}")]
    assert all(rc.wait_verifiable(w) for w in rec["waits"])
    d = _step(rec, _probes(ref_state=lambda k, r: "live"))
    assert (d.outcome, d.actions, sorted(d.waits)) == ("wait", [], sorted(w["key"] for w in rec["waits"]))
    d = _step(rec, _probes(ref_state=lambda k, r: "satisfied" if r.startswith("pr:") else "live"))
    assert [(a["item"], a["why"]) for a in d.actions] == [(_step_of(rec, "ci")["id"], "wait-satisfied")]
    gdir = tmp_path / "goals"
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    goal.save(gdir, goal.new_record("c", "order", "s1", [], NOW))
    fence = ["--session", "s1", "--epoch", "1"]
    assert goal.main(["wait", "c", "--kind", "checks", "--arg", f"ci:pt_b01@{sha}", *fence]) == 0
    assert goal.main(["wait", "c", "--kind", "pr-merged", "--arg", "1497", *fence]) == 0
    for kind, arg in (("checks", "head"), ("pr-merged", "x"), ("task", "bjob1")):  # K12: refused, nothing recorded
        assert goal.main(["wait", "c", "--kind", kind, "--arg", arg, *fence]) != 0
    assert goal.main(["wait", "c", "--kind", "task", "--arg", "bjob2", "--producer-pid", "4242", *fence]) == 0
    keys = [w["key"] for w in goal.load(gdir, "c")["waits"]]
    assert keys == [f"checks ci:pt_b01@{sha}", "pr-merged 1497", "task bjob2"]


def test_k12_a_real_operator_wait_stays_an_operator_wait_without_a_ref(tmp_path: Path) -> None:
    rec = _plan(tmp_path, "- [!] budget - waiting: operator approve the budget", "- [ ] other")
    w = rec["waits"][0]
    assert (w["kind"], w.get("ref"), rc.wait_verifiable(w)) == ("operator", None, True)
    d = _step(rec, _probes(ref_state=lambda k, r: "satisfied"))
    it = _step_of(rec, "budget")
    assert it["state"] == "waiting" and it["id"] not in d.items and w["state"] == "live"
    assert rc.reconcile(rec, _probes()).actions == []  # live until the Operator decides: never dead


def test_k12_a_handed_back_result_on_a_dead_wait_goes_to_acceptance_not_done_and_not_redispatched() -> None:
    waits = [{"key": "checks a", "kind": "checks", "arg": "a", "item": "a", "text": "CI", "state": "live"}]
    rec = _rec([{"id": "a", "state": "waiting", "wait": "checks a", "attempts": 2}], waits)
    _item(rec, "a").update(settled_by={"agent": "x1", "at": NOW}, handed_back={"agent": "x1", "at": NOW})
    d = _step(rec, _probes(ref_state=lambda k, r: "satisfied"))
    it = _item(rec, "a")
    assert (it["state"], it["attempts"], it["reason"]) == ("delivered", 2, "result-kept: wait dead")
    assert "a" not in d.items and it["state"] != "done"  # the orchestrator's acceptance (qualification) decides
