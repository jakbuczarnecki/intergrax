"""Waits on PRs, commits and CI are probed deterministically (R4); the frontier is re-read before an escalation
that says nothing can run (R8). A merge only satisfies a wait: it never accepts an item."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc

NOW = 1_000_000.0
PIN = "7de2d2c153f3962c65bf84b9f153bcbb86d208f9"
OTHER = "a720d60a4881caf1fb0fa0ec039a3597bded6f59"


def _pr(state: str, head: str = PIN, checks: list | None = None) -> dict:
    return {"state": state, "headRefOid": head, "statusCheckRollup": checks or []}


def _run(conclusion: str = "", status: str = "COMPLETED") -> dict:
    return {"status": status, "conclusion": conclusion}


@pytest.mark.parametrize(
    ("kind", "ref", "pr", "runs", "want"),
    [
        ("operator", f"pr:1594@{PIN}", _pr("MERGED"), None, "satisfied"),  # the Operator merged it
        ("operator", f"pr:1594@{PIN}", _pr("MERGED", OTHER), None, "dead"),  # another head: not the one decided
        ("operator", f"pr:1594@{PIN}", _pr("OPEN"), None, "live"),
        ("operator", f"pr:1594@{PIN}", _pr("CLOSED"), None, "dead"),  # the caller keeps an Operator wait live
        ("pr-merged", "pr:1497", _pr("MERGED"), None, "satisfied"),  # merged by the orchestrator
        ("pr-merged", f"pr:1497@{PIN[:9]}", _pr("MERGED", OTHER), None, "dead"),  # another head merged
        ("pr-merged", "pr:1497", _pr("CLOSED"), None, "dead"),
        ("task", "pr:1623", _pr("MERGED"), None, "satisfied"),
        ("checks", f"pr:7@{PIN}", _pr("OPEN", checks=[_run("SUCCESS"), {"state": "SUCCESS"}]), None, "satisfied"),
        ("checks", f"pr:7@{PIN}", _pr("OPEN", checks=[_run("SUCCESS"), _run("FAILURE")]), None, "dead"),
        ("checks", f"pr:7@{PIN}", _pr("OPEN", checks=[_run("SUCCESS"), _run("", "IN_PROGRESS")]), None, "live"),
        ("checks", f"pr:7@{PIN}", _pr("OPEN", OTHER, [_run("SUCCESS")]), None, "dead"),  # a new head was pushed
        ("checks", f"sha:{PIN}", None, [_run("SUCCESS"), _run("SKIPPED")], "satisfied"),
        ("checks", f"sha:{PIN}", None, [], "live"),  # CI has not started
        ("pr-merged", "pr:1497", None, None, "live"),  # offline, no gh, no access: nothing is concluded
        ("checks", f"sha:{PIN}", None, None, "live"),
    ],
)
def test_ref_verdict(kind: str, ref: str, pr: dict | None, runs: list | None, want: str) -> None:
    assert rc.ref_verdict(kind, ref, pr, runs) == want


def test_wait_target_reads_refs_of_waits_recorded_before_refs_existed() -> None:
    assert rc.wait_target({"kind": "operator", "arg": f"PR 1594 @ {PIN}"}) == f"pr:1594@{PIN}"
    assert rc.wait_target({"kind": "pr-merged", "arg": "1497"}) == "pr:1497"
    assert rc.wait_target({"kind": "checks", "arg": PIN}) == f"sha:{PIN}"
    assert rc.wait_target({"kind": "task", "arg": "b3y7b9dbx", "text": "merge PR 1623"}) == "pr:1623"
    assert rc.wait_target({"kind": "operator", "arg": "approve the budget"}) == ""  # nothing a probe can verify
    assert rc.wait_target({"kind": "task", "arg": "x", "ref": "pr:9"}) == "pr:9"


def _rec(kind: str, arg: str, **item: object) -> dict:
    rec = goal.new_record("g", "order", "s", [], NOW)
    goal.set_item(rec, "a", title="a")
    rec["items"][0].update(state="waiting", wait=f"{kind} {arg}", **item)
    goal.set_wait(rec, kind, arg, item="a", release=False)
    return rec


def _probes(answer: dict[str, str], refresh: list[bool] | None = None) -> rc.Probes:
    flips = refresh if refresh is not None else []
    return rc.Probes(
        now=NOW,
        ref_state=lambda kind, ref: answer.get(ref, "live"),
        refresh_waits=lambda: bool(flips) and flips.pop(0),
    )


def test_an_operator_merge_satisfies_the_operator_wait_and_reopens_the_item_without_accepting_it() -> None:
    rec = _rec("operator", f"PR 1594 @ {PIN}")
    d = rc.reconcile(rec, _probes({f"pr:1594@{PIN}": "satisfied"}))
    assert [(a["item"], a["state"], a["why"]) for a in d.actions] == [("a", "ready", "wait-satisfied")]
    closed = rc.reconcile(rec, _probes({f"pr:1594@{PIN}": "dead"}))  # closed unmerged: still the Operator's call
    assert closed.outcome == "escalate" and closed.escalation == "scope-cost" and not closed.actions


def test_a_merge_of_a_handed_back_result_keeps_it_delivered_for_acceptance() -> None:
    """ECS-S2-01, 18:13: the delivered item waited on a helper task merging PR 1623; the merge kept the result."""
    rec = _rec("task", "b3y7b9dbx", attempts=7)
    rec["waits"][0]["text"] = "merge PR 1623 (task b3y7b9dbx)"
    rec["items"][0].update(settled_by={"agent": "afdb6", "at": NOW}, handed_back={"agent": "afdb6", "at": NOW})
    d = rc.reconcile(rec, _probes({"pr:1623": "satisfied"}))
    assert [(a["state"], a["attempts"]) for a in d.actions] == [("delivered", 7)]
    rc.apply_actions(rec, d.actions)
    assert rec["items"][0]["state"] == "delivered"  # never done: the orchestrator verifies and accepts it
    assert rc.reconcile(rec, _probes({})).accept == ["a"]


def test_the_frontier_is_read_again_before_an_escalation() -> None:
    rec = _rec("operator", f"PR 1603 @ {OTHER}")
    answers = {f"pr:1603@{OTHER}": "live"}
    refresh = [True]

    def ref_state(kind: str, ref: str) -> str:
        return "satisfied" if not refresh else answers[ref]  # the cached answer was stale

    probes = rc.Probes(now=NOW, ref_state=ref_state, refresh_waits=lambda: bool(refresh) and refresh.pop(0))
    d = rc.reconcile(rec, probes)
    assert d.outcome != "escalate" and [a["why"] for a in d.actions] == ["wait-satisfied"]
    still = rc.reconcile(rec, _probes({}, [True]))  # read again, still open: then it escalates, once
    assert still.outcome == "escalate"


def test_local_probes_ask_github_once_per_pause_and_again_before_an_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gdir = tmp_path / ".git" / "igx-goals"
    gdir.mkdir(parents=True)
    calls: list[list[str]] = []

    def gh(args: list[str], cwd: Path) -> object:
        calls.append(args)
        return _pr("MERGED")

    monkeypatch.setattr(rc, "_gh_json", gh)
    probes = rc.local_probes(gdir, NOW)
    assert probes.refresh_waits() is False  # nothing was probed: nothing to read again
    assert probes.ref_state("pr-merged", "pr:5") == "satisfied"
    assert rc.local_probes(gdir, NOW + 10).ref_state("pr-merged", "pr:5") == "satisfied"  # another hook: cached
    assert len(calls) == 1 and calls[0][:3] == ["pr", "view", "5"]
    assert probes.refresh_waits() is True and probes.refresh_waits() is False  # once per decision
    probes.ref_state("pr-merged", "pr:5")
    assert len(calls) == 2
    assert rc.local_probes(gdir, NOW + rc.PROBE_PAUSE + 20).ref_state("pr-merged", "pr:5") == "satisfied"
    assert len(calls) == 3


def test_an_unanswered_probe_is_live_and_is_not_repeated_on_every_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gdir = tmp_path / ".git" / "igx-goals"
    gdir.mkdir(parents=True)
    calls: list[int] = []
    monkeypatch.setattr(rc, "_gh_json", lambda args, cwd: calls.append(1))  # no network: no answer
    for k in range(3):
        assert rc.local_probes(gdir, NOW + k).ref_state("checks", f"sha:{PIN}") == "live"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "arg", ["D-07 waiver (context in #1585)", f"approve after ci:enterprise@{PIN}", "PR 1585 sign-off after review"]
)
def test_an_operator_decision_is_never_answered_by_a_merge_or_ci_result_its_text_mentions(arg: str) -> None:
    rec = _rec("operator", arg)
    assert rc.wait_target(rec["waits"][0]) == ""
    d = rc.reconcile(rec, _probes({"pr:1585": "satisfied", f"ci:enterprise@{PIN}": "satisfied"}))
    assert (d.outcome, d.escalation, d.actions) == ("escalate", "scope-cost", [])


def test_k7_only_an_operator_wait_loses_its_probe_ref_not_a_technical_wait_naming_the_operator() -> None:
    assert goal.wait_ref("operator security approval, PR 1700 checks") == ""  # an Operator wait: never a merge
    assert goal.wait_kind("security approval by the Operator, PR 1700 checks") == "checks"
    assert goal.wait_ref("security approval by the Operator, PR 1700 checks") == "pr:1700"  # technical: probed
    assert goal.wait_ref("CI after the Operator decision table refresh, PR 1700") == "pr:1700"
    assert goal.wait_ref("PR 1700 checks") == "pr:1700"


def test_a_rejected_wait_on_a_handed_back_result_requeues_it_instead_of_accepting_it() -> None:
    back = {"agent": "a1", "at": NOW}
    rec = _rec("pr-merged", "1700", handed_back=back, settled_by=back, attempts=1)
    d = rc.reconcile(rec, _probes({"pr:1700": "dead"}))  # closed unmerged, or another head merged
    assert [(a["item"], a["state"], a["attempts"], a["why"]) for a in d.actions] == [("a", "ready", 2, "rejected-wait")]
    assert "a" not in d.accept


def test_an_item_wait_is_not_satisfied_by_a_merge_its_text_names() -> None:
    d = rc.reconcile(_rec("item", "other/X (PR 1650)"), _probes({"pr:1650": "satisfied"}))
    assert d.actions == []


def test_an_item_still_held_by_the_operator_is_neither_accepted_nor_dispatched_when_its_wait_ends() -> None:
    back = {"agent": "a1", "at": NOW}
    rec = _rec("pr-merged", "1700", handed_back=back, settled_by=back, attempts=1)
    goal.set_wait(rec, "operator", "security sign-off", item="a", release=False)
    for state in ("satisfied", "dead"):
        d = rc.reconcile(rec, _probes({"pr:1700": state}))
        assert (d.actions, d.accept, d.outcome, d.escalation) == ([], [], "escalate", "scope-cost")
    rec["items"][0].pop("handed_back")  # never handed back: held all the same, not dispatched
    assert rc.reconcile(rec, _probes({"pr:1700": "satisfied"})).actions == []


def test_a_rejected_wait_reason_is_kept_on_the_item() -> None:
    rec = _rec("pr-merged", "1700", attempts=1)
    d = rc.reconcile(rec, _probes({"pr:1700": "dead"}))
    rc.apply_actions(rec, d.actions)
    assert (rec["items"][0]["state"], rec["items"][0]["reason"]) == ("ready", "rejected-wait")
