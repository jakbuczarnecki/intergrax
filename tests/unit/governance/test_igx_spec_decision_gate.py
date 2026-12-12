# © Artur Czarnecki. All rights reserved.
"""K14: the first W2 stage of the Adaptive Harness specification starts only on a recorded ACCEPTED AHE-0004.

AHS-W1-04 completes on either outcome (accepted or rejected by record); AHS-W2-01 depends on AHS-W1-06, whose
acceptance is the ACCEPTED record and which an Operator wait holds until that record exists. Only the existing
Depends grammar and the existing Operator wait are used; the real specification is read."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc

NOW = 100000.0
REPO = Path(__file__).resolve().parents[3]
SPEC = "docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md"
GATE, DECISION, W2_FIRST = "AHS-W1-06", "AHS-W1-04", "AHS-W2-01"
DONE_BEFORE = ("AHS-W0-01", "AHS-W0-02", "AHS-W0-03", "AHS-W1-01", DECISION)
INDEPENDENT = ("AHS-W1-02", "AHS-XP-01", "AHS-W2-07")  # runnable without any AHE-0004 decision


def _tasks() -> dict[str, dict]:
    found = goal.spec_tasks((REPO / SPEC).read_text(encoding="utf-8"))
    return {t["id"]: t for t in found if not t["withdrawn"]}


def _record() -> dict:
    """A goal pinned to the real specification: W0, AHS-W1-01 and the decision task AHS-W1-04 done."""
    rec = goal.new_record("g", "adaptive harness", "s1", [goal.pin_spec(SPEC, REPO)], NOW)
    goal.spec_scope(rec, SPEC, REPO)
    for item in rec["items"]:
        if item["id"] in DONE_BEFORE:
            item["state"] = "done"
    return rec


def _item(rec: dict, iid: str) -> dict:
    return next(i for i in rec["items"] if i["id"] == iid)


def _hold_for_the_decision(rec: dict) -> dict:
    """The existing Operator wait on the gate task (``operator AHE-0004 accepted``), as the plan or CLI records it."""
    gate = _item(rec, GATE)
    gate["state"], gate["wait"] = "waiting", "operator AHE-0004 accepted"
    return goal.set_wait(rec, "operator", "AHE-0004 accepted", item=GATE, release=False)


def _started(rec: dict) -> rc.Decision:
    return rc.reconcile(rec, rc.Probes(now=NOW, evidence_valid=lambda c: True))


def test_the_specification_puts_the_accepted_gate_between_the_decision_and_the_first_w2_stage() -> None:
    tasks = _tasks()
    assert tasks[GATE]["after"] == [DECISION]
    assert tasks[W2_FIRST]["after"] == [GATE]  # never the decision task alone
    acc = tasks[GATE]["acceptance"]
    assert "ACCEPTED" in acc and "REJECTED record or no record does not meet" in acc
    assert "accepted or rejected by record" in tasks[DECISION]["acceptance"]  # either outcome completes AHS-W1-04
    assert not [t for t in tasks.values() if t["unreadable"]]


def test_the_done_decision_task_alone_does_not_start_the_first_w2_stage() -> None:
    rec = _record()
    d = _started(rec)
    assert W2_FIRST not in d.items and W2_FIRST in d.schedule["dep_blocked"]
    assert GATE in d.items  # the gate is the next step, not W2


@pytest.mark.parametrize("decision", ["none", "rejected"])
def test_no_decision_or_a_rejection_keeps_the_first_w2_stage_from_starting_and_others_run(decision: str) -> None:
    rec = _record()
    _hold_for_the_decision(rec)
    if decision == "rejected":  # the record says REJECTED: the gate's executor hands back BLOCKED, the wait stays
        gate = _item(rec, GATE)
        gate["state"], gate["reason"] = "blocked", "AHE-0004 recorded as REJECTED"
    for _ in range(3):  # never released by repetition
        d = _started(rec)
        assert W2_FIRST not in d.items and GATE not in d.items
        assert all(i in d.items for i in INDEPENDENT)
        assert _item(rec, GATE)["state"] != "done"
        assert next(w for w in rec["waits"] if w["item"] == GATE)["state"] == "live"


def test_an_accepted_record_resolves_the_wait_and_the_first_w2_stage_starts_after_the_gate() -> None:
    rec = _record()
    _hold_for_the_decision(rec)
    goal.set_wait(rec, "operator", "AHE-0004 accepted", state="satisfied", release=False)  # the authority's record
    d = _started(rec)
    assert {"item": GATE, "state": "ready", "attempts": 0, "why": "wait-satisfied"} in d.actions
    assert W2_FIRST not in d.items  # the gate cites the record first
    _item(rec, GATE).update(state="done", wait=None)
    d = _started(rec)
    assert W2_FIRST in d.items and all(i in d.items for i in INDEPENDENT)
