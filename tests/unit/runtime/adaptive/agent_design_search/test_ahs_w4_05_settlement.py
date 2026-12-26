# © Artur Czarnecki. All rights reserved.

"""AHS-W4-05: under canonical settlement the search counts the authority's amounts once.

The arms below report money as a token proxy (one unit per token). The accounting authority prices
the same tokens from the execution usage records, and only that price may reach the search totals,
the trial records and the money limits.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAggregateUsage,
    AdasExperimentLimits,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import OwnerAggregateAccountingAdapter
from intergrax.runtime.adaptive.agent_design_search.trials import AdasTrialStopped, W2TrialRunner
from intergrax.runtime.adaptive.agent_design_search.w2_search import _ArmMeter
from intergrax.runtime.execution.budget.aggregate_accounting import (
    ExecutionAggregateAccounting,
    ModelPrice,
    ModelUsage,
    StaticPriceSource,
)

from .cost_bound import fixture_cost_bound
from .test_ahs_w2_03_probing import _request, _Trace, _TracedLedger
from .test_search_controller import FinalResponseLabRootPort, _controller, sample_w1_objective, seed_baseline_profile
from .test_static_gate import InMemoryProfileVersionStore

pytestmark = pytest.mark.unit

_MODEL = "lab-model"
_PRICES = StaticPriceSource({_MODEL: ModelPrice("lab@1", 0.001, 0.001)})
_UNPRICED = StaticPriceSource({})


class _UsageRecords:
    """Execution usage records: the canonical source the authority re-reads."""

    def __init__(self) -> None:
        self.usages: dict[str, tuple[ModelUsage, ...]] = {}

    def add(self, execution_id: str, tokens: int) -> None:
        self.usages[execution_id] = (ModelUsage(_MODEL, tokens, 0),)

    def usages_for_execution(self, execution_id: str) -> tuple[ModelUsage, ...] | None:
        return self.usages.get(execution_id)


class _ProxyMoneyPort:
    def __init__(self, records: _UsageRecords, tokens: int) -> None:
        self.records = records
        self.tokens = tokens
        self.sent = 0

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        self.sent += 1
        execution_id = f"exec_{self.sent:032x}"
        self.records.add(execution_id, self.tokens)
        return AdasRootExecutionOutcome(
            execution_id=execution_id,
            final_response="answer",
            effective_merge_strategy=request.merge_strategy,
            tokens_consumed=float(self.tokens),
            monetary_consumed=float(self.tokens),
            succeeded=True,
        )


def _runner(prices: StaticPriceSource) -> tuple[W2TrialRunner, OwnerAggregateAccountingAdapter]:
    records = _UsageRecords()
    accounting = OwnerAggregateAccountingAdapter(ExecutionAggregateAccounting(prices, execution_records=records))
    runner = W2TrialRunner(
        bridge=AdasExperimentBridge(_ProxyMoneyPort(records, 96)),
        ledger=_TracedLedger(_Trace()),
        accounting=accounting,
        scope=AdasExperimentScope("tenant-a", "ws-a", "scope-w4"),
        limits=AdasExperimentLimits(
            max_executions=4,
            token_allowance=4_000.0,
            monetary_allowance=4.0,
            deadline_at=datetime.now(UTC) + timedelta(hours=1),
        ),
        width=1,
        cost_bound=fixture_cost_bound(),
        cancelled=lambda: False,
        meter=_ArmMeter(),
        canonical_settlement=True,
    )
    runner.open()
    return runner, accounting


def _go(runner: W2TrialRunner, label: str) -> AdasRootExecutionOutcome:
    (outcome,) = asyncio.run(runner.run([_request(label)]))
    return outcome


def test_search_totals_equal_the_authority_sum_and_later_arms_are_admitted() -> None:
    runner, accounting = _runner(_PRICES)

    outcomes = [_go(runner, f"arm-{index}") for index in range(4)]

    usage = accounting.read_usage(runner.scope)
    assert runner.monetary_consumed == usage.monetary == math.fsum([96 / 1000.0 * 0.001] * 4)
    assert runner.tokens_consumed == usage.tokens == 384.0
    assert [item.monetary_consumed for item in outcomes] == [96 / 1000.0 * 0.001] * 4


def test_reading_below_the_search_totals_is_still_refused_as_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, accounting = _runner(_PRICES)
    _go(runner, "arm-0")
    usage = accounting.read_usage(runner.scope)
    assert usage.monetary is not None
    below = AdasAggregateUsage(usage.executions, usage.tokens, math.nextafter(usage.monetary, 0.0))
    monkeypatch.setattr(accounting, "read_usage", lambda scope: below)

    with pytest.raises(AdasTrialStopped) as stopped:
        _go(runner, "arm-1")

    assert stopped.value.detail == "aggregate_accounting_stale"


def test_an_arm_the_authority_cannot_price_leaves_money_unknown_not_the_proxy() -> None:
    runner, _ = _runner(_UNPRICED)

    with pytest.raises(AdasTrialStopped) as stopped:
        _go(runner, "arm-0")

    assert stopped.value.reason == "accounting_incomplete"
    assert runner.monetary_unknown is True
    assert runner.monetary_consumed == 0.0
    assert runner.tokens_consumed == 96.0


class _RecordedLabPort(FinalResponseLabRootPort):
    """The lab arms, with money reported as a token proxy far above any allowance."""

    def __init__(self, records: _UsageRecords) -> None:
        super().__init__()
        self.records = records

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        self.records.add(outcome.execution_id, 10)
        return replace(outcome, monetary_consumed=1_000_000.0)


def _controller_run(prices: StaticPriceSource, tmp_path: Path):
    records = _UsageRecords()
    controller, _ = _controller(_RecordedLabPort(records))
    controller._canonical_settlement = True
    controller._owner_default = OwnerAggregateAccountingAdapter(
        ExecutionAggregateAccounting(prices, execution_records=records)
    )
    profiles = InMemoryProfileVersionStore()
    objective = sample_w1_objective(baseline=seed_baseline_profile(profiles))
    return asyncio.run(controller.run(objective))


def test_controller_counts_the_priced_amount_under_canonical_settlement(tmp_path: Path) -> None:
    result = _controller_run(_PRICES, tmp_path)

    assert result.status == "completed"
    assert result.resource_accounting.monetary_consumed == math.fsum([10 / 1000.0 * 0.001] * 2)


def test_controller_never_reports_the_proxy_when_the_authority_cannot_price(tmp_path: Path) -> None:
    result = _controller_run(_UNPRICED, tmp_path)

    assert result.status == "failed"
    assert result.resource_accounting.monetary_consumed is None
