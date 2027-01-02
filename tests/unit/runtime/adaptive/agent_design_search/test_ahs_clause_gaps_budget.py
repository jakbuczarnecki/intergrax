# © Artur Czarnecki. All rights reserved.

"""AHS-W2-09 clause gaps: the envelope while arms are in flight and the trial cap of an allocation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.experiment_allocation import allocate_experiments
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionRequest
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasBudgetVerdict,
    AdasExperimentScope,
    AdasRemainingBudget,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import SQLiteAdasAggregateAccounting
from intergrax.runtime.adaptive.agent_design_search.trials import AdasTrialStopped

from .test_ahs_w2_03_probing import _Port, _Trace, _TrackedAccounting
from .test_ahs_w5_01_budget_enforcement import _ALLOWANCE_TOKENS, _arms, _foreign_reservation, _make, _run
from .test_ahs_w5_02_03_allocation import ASSUMPTIONS, _proposal

pytestmark = pytest.mark.unit


def test_a_batch_that_would_cross_the_envelope_while_tokens_are_in_flight_reserves_nothing(tmp_path: Path) -> None:
    holder: list = []

    def other_consumer(_: AdasRootExecutionRequest) -> None:
        probe = holder[0]
        if "foreign-call" not in probe.accounting.reserved_ids:
            _foreign_reservation(probe, tokens=300.0, monetary=0.0)

    probe = _make(tmp_path, 2, max_executions=8, port=_Port(_Trace(), on_dispatch=other_consumer))
    holder.append(probe)

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(4))

    assert (stopped.value.reason, stopped.value.detail) == ("admission_rejected_budget", "aggregate_tokens_exhausted")
    assert len(probe.port.requests) == 2
    # The crossing batch is refused whole: none of its arms was reserved, not even the one that still fitted.
    records = probe.accounting.read_records(probe.runner.scope)
    assert records is not None and len(records) == 3


class _RacingAccounting(_TrackedAccounting):
    """Another consumer takes most of the allowance between the batch precheck and the first reservation."""

    raced = False

    def _race(self, scope: AdasExperimentScope, now: datetime) -> None:
        if not self.raced:
            self.raced = True
            SQLiteAdasAggregateAccounting.reserve(self, scope, "foreign-call", tokens=350.0, monetary=0.0, now=now)

    def reserve(self, scope: AdasExperimentScope, execution_id: str, **amounts: object) -> None:
        self._race(scope, amounts["now"])  # type: ignore[arg-type]
        super().reserve(scope, execution_id, **amounts)  # type: ignore[arg-type]

    def reserve_candidate(self, scope: AdasExperimentScope, execution_id: str, **amounts: object) -> None:
        self._race(scope, amounts["now"])  # type: ignore[arg-type]
        super().reserve_candidate(scope, execution_id, **amounts)  # type: ignore[arg-type]


def test_a_reservation_that_no_longer_fits_is_refused_atomically(tmp_path: Path) -> None:
    probe = _make(tmp_path, 2)
    racing = _RacingAccounting(tmp_path / "accounting.db", probe.trace)
    probe.runner.accounting = racing

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(2))

    assert racing.raced
    assert (stopped.value.reason, stopped.value.detail) == ("admission_rejected_budget", "aggregate_tokens_exhausted")
    assert probe.port.requests == []
    usage = racing.read_usage(probe.runner.scope)
    assert usage is not None and usage.tokens is not None and usage.tokens <= _ALLOWANCE_TOKENS


@pytest.mark.parametrize(("max_trials", "dispatched"), [(0, 0), (1, 1), (2, 2)])
def test_the_allocation_dispatches_no_more_trials_than_the_open_cap(max_trials: int, dispatched: int) -> None:
    ample = AdasBudgetVerdict(None, AdasRemainingBudget(executions=10, tokens=1000.0, monetary=50.0, seconds=60.0))

    allocation = allocate_experiments(
        [_proposal("a"), _proposal("b"), _proposal("c")],
        budget=ample,
        history=[],
        assumptions=ASSUMPTIONS,
        max_trials=max_trials,
    )

    assert len(allocation.dispatch) == dispatched
    refused = [item.reason for item in allocation.justifications if not item.dispatch]
    assert refused == ["trial_cap_reached"] * (3 - dispatched)
