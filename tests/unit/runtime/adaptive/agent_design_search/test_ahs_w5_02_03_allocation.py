# © Artur Czarnecki. All rights reserved.

"""AHS-W5-02/03: justified dispatch, budget allocation, pruning and hopeless stop."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import (
    AdasStopReason,
    AdasTrialObservation,
    AdasValueAssumptions,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_allocation import (
    AdasExperimentProposal,
    allocate_experiments,
    dominated_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasBudgetVerdict,
    AdasExperimentScope,
    AdasRemainingBudget,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from tests.unit.runtime.adaptive.agent_design_search.test_w5_stopping_and_economics import _evaluation

ROOM = AdasBudgetVerdict(None, AdasRemainingBudget(executions=3, tokens=250.0, monetary=5.0, seconds=60.0))
ASSUMPTIONS = AdasValueAssumptions(0.5, 0.2, 2.0, 0.04, 3)


def _proposal(candidate_id: str, **changes: object) -> AdasExperimentProposal:
    return replace(AdasExperimentProposal(candidate_id, 100.0, 1.0), **changes)


def _failed(candidate_id: str) -> AdasTrialObservation:
    return AdasTrialObservation(candidate_id, True, tokens_consumed=10.0, monetary_consumed=0.1)


def test_allocation_stays_inside_budget_and_cap_and_records_inputs() -> None:
    allocation = allocate_experiments(
        [_proposal("a"), _proposal("b", prior_gain=0.9), _proposal("c")],
        budget=ROOM,
        history=[],
        assumptions=ASSUMPTIONS,
        max_trials=3,
    )
    assert allocation.dispatch == ("b", "a")
    last = allocation.justifications[-1]
    assert (last.reason, last.remaining_tokens) == ("exceeds_remaining_budget", 50.0)
    assert last.expected_improvement == last.success_probability * last.gain


def test_no_positive_expected_value_is_not_dispatched_and_hopeless_search_stops() -> None:
    history = [_failed(f"c{index}") for index in range(6)]
    allocation = allocate_experiments(
        [_proposal("x")], budget=ROOM, history=history, assumptions=ASSUMPTIONS, max_trials=3
    )
    assert allocation.dispatch == ()
    assert allocation.justifications[0].reason == "no_positive_expected_value"
    assert allocation.stop_reason is AdasStopReason.NO_CANDIDATE_CAN_BEAT_BASELINE


def test_dominated_candidate_gets_no_further_trial_and_keeps_its_evidence(tmp_path: Path) -> None:
    history = [
        AdasTrialObservation("cheap", True, _evaluation("e1"), tokens_consumed=10.0, monetary_consumed=0.1),
        AdasTrialObservation("dear", True, _evaluation("e2"), tokens_consumed=20.0, monetary_consumed=0.2),
    ]
    assert dominated_candidates(history) == {"dear": "cheap"}
    allocation = allocate_experiments(
        [_proposal("dear")], budget=ROOM, history=history, assumptions=ASSUMPTIONS, max_trials=1
    )
    assert allocation.justifications[0].reason == "dominated_by:cheap"
    assert len(history) == 2

    scope = AdasExperimentScope("tenant-a", "ws-a", "scope-1")
    with SQLiteAdasTrialJournal(tmp_path / "journal.db") as journal:
        journal.record_allocation(scope, "run-1", allocation)
        assert journal.allocations(scope, "run-1") == (allocation,)
