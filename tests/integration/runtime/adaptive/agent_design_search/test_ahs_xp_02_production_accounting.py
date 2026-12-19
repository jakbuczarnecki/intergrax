# © Artur Czarnecki. All rights reserved.

"""AHS-XP-02 acceptance fixes: accounting of a real LAB search arm through the canonical port.

The arms run on the Execution-owned port; the host records per-model usage in the execution
usage log. The owner re-derives the aggregate from that log (not from reported totals).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.llm_adapters.base.usage_log import LLMAdapterUsageLog
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.contracts import AggregateResourceLimits
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController, _ArmMeter
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingScope,
    ConsumptionKind,
    ModelUsage,
)
from intergrax.runtime.execution.budget.owner_accounting_factory import build_owner_accounting
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_contract import TaskExecutionMetrics, TaskIsolationSummary, TaskResultSummary
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.task_state import TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_admission, lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.root_port_seam import accept_seam_ports, seam_root_execution_port
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    AdasLabBudgetLedger,
    AppendRecordingArchive,
    sample_w1_objective,
    seed_baseline_profile,
)

pytestmark = pytest.mark.integration

_PRICE_TABLE = Path(__file__).resolve().parents[4] / "fixtures" / "ahs_xp_02" / "example_price_table.json"


class _AppliedRunner(UnifiedTaskRunner):
    def __init__(self, host: object, configuration: dict) -> None:  # type: ignore[type-arg]
        super().__init__(host)  # type: ignore[arg-type]
        self.applied_configuration = dict(configuration)


class _Factory:
    supported_configuration_fields = frozenset({"merge_strategy", "max_parallel_nodes"})

    def __init__(self, host: object) -> None:
        self._host = host

    def __call__(self, _budget: object, configuration: dict) -> _AppliedRunner:  # type: ignore[type-arg]
        return _AppliedRunner(self._host, configuration)


@pytest.fixture(autouse=True)
def _seam(monkeypatch: pytest.MonkeyPatch) -> None:
    accept_seam_ports(monkeypatch)


def _port(host: object):  # noqa: ANN202
    return seam_root_execution_port(_Factory(host))  # type: ignore[arg-type]


class _UsageHost:
    """Canonical host double: every execution logs its model usage in the execution usage log."""

    def __init__(self, log: LLMAdapterUsageLog, *, model: str = "lab-model-arm", logged: tuple[int, int] = (1000, 500)):
        self.log = log
        self.model = model
        self.logged = logged
        self.reported_total = sum(logged)
        self.tasks: list[Task] = []

    async def execute(self, task: Task, *, run_id=None, attempt_id=None, **_) -> TaskResult:  # noqa: ANN001, ANN003
        self.tasks.append(task)
        call = self.log.begin_call(run_id=str(run_id))
        call.model = self.model
        self.log.end_call(call, input_tokens=self.logged[0], output_tokens=self.logged[1])
        return TaskResult(
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
            answer="ADAS_MARKER_A ADAS_MARKER_B",
            summary=TaskResultSummary(
                isolation=TaskIsolationSummary(sandbox_session_id="sbx"),
                metrics=TaskExecutionMetrics(total_tokens=self.reported_total, cost=0.01),
            ),
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )


def _search(
    host: _UsageHost,
    *,
    token_allowance: float = 10_000.0,
    owner=None,  # noqa: ANN001
    strategy=None,  # noqa: ANN001
    production_mode: bool = False,
):
    owner = owner or build_owner_accounting(price_table_path=_PRICE_TABLE, execution_usage_logs=[host.log])
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=token_allowance,
        aggregate_monetary_allowance=100.0,
        deadline_at=datetime.now(UTC) + timedelta(hours=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    controller = AgentDesignSearchController(
        archive=AppendRecordingArchive(),
        static_gate=AgentStaticGate(store),
        strategy=strategy or RuleBasedVariantStrategy(),
        evaluator=lab_evaluator(),
        policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
        production_execution=AdasProductionExecution(
            _port(host),
            agent_id="agent-1",
            user_id="user-1",
        ),
        owner_accounting=owner,
        production_mode=production_mode,
    )
    scope = AccountingScope(
        objective.envelope.tenant_id, objective.envelope.workspace_id, objective.envelope.accepted_scope_ref
    )
    return controller, objective, owner, scope


@pytest.mark.asyncio
async def test_rederived_totals_from_execution_records_equal_the_aggregate() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    result = await controller.run(objective)
    assert result.status == "completed"
    records = owner.records(scope)
    assert [r.kind for r in records] == [ConsumptionKind.ARM_EXECUTION] * 2
    assert all(r.execution_id.startswith("exec_") for r in records)
    aggregate = owner.read_usage(scope)
    derived = owner.rederive(scope)
    assert (aggregate.executions, aggregate.tokens) == (2, 3000.0)
    assert aggregate.monetary == pytest.approx(4.0)  # 2 x (1000/1k * 1.0 + 500/1k * 2.0), from the price table
    assert (derived.executions, derived.tokens) == (2, 3000.0)
    assert derived.monetary == pytest.approx(aggregate.monetary)
    assert owner.verify(scope).ok


@pytest.mark.asyncio
async def test_tampered_aggregate_and_tampered_execution_record_are_detected() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    assert (await controller.run(objective)).status == "completed"
    assert owner.verify(scope).ok
    # The aggregate claims fewer tokens than the canonical execution records show.
    book = owner._books[scope]
    original = book.records[0]
    book.records[0] = replace(original, tokens=1.0)
    tampered = owner.verify(scope)
    assert not tampered.ok and tampered.reason == "tokens_mismatch"
    book.records[0] = original
    assert owner.verify(scope).ok
    # The canonical execution record itself changes: the aggregate no longer re-derives.
    host.log.reset_run_stats()
    assert not owner.verify(scope).ok


@pytest.mark.asyncio
async def test_run_fails_when_reported_totals_disagree_with_execution_records() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    host.reported_total = 100  # the run reports less than its usage log records
    controller, objective, owner, scope = _search(host)
    result = await controller.run(objective)
    assert result.status != "completed"
    assert len(host.tasks) == 1  # the unreconciled baseline blocks the candidate
    assert owner.read_usage(scope).tokens is None


@pytest.mark.asyncio
async def test_unpriced_model_stays_not_measurable_and_blocks_admission() -> None:
    host = _UsageHost(LLMAdapterUsageLog(), model="model-without-price")
    controller, objective, owner, scope = _search(host)
    result = await controller.run(objective)
    assert result.status != "completed"
    assert len(host.tasks) == 1
    usage = owner.read_usage(scope)
    assert usage.monetary is None
    assert not owner.verify(scope).ok


@pytest.mark.asyncio
async def test_empty_price_source_default_blocks_every_model() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    owner = build_owner_accounting(execution_usage_logs=[host.log])  # no price table configured
    controller, objective, _, scope = _search(host, owner=owner)
    result = await controller.run(objective)
    assert result.status != "completed"
    assert owner.read_usage(scope).monetary is None


class _CallingStrategy:
    """A strategy that makes accounted model calls (it reports them as the owner expects)."""

    def __init__(self) -> None:
        self._inner = RuleBasedVariantStrategy()
        self._pending = (ModelUsage("lab-model-aux", 400, 100),)

    def propose(self, **kwargs):  # noqa: ANN003, ANN201
        return self._inner.propose(**kwargs)

    def drain_model_usages(self) -> tuple[ModelUsage, ...]:
        drained, self._pending = self._pending, ()
        return drained


@pytest.mark.asyncio
async def test_proposal_model_call_appears_in_the_aggregate_of_a_completed_search() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host, strategy=_CallingStrategy())
    result = await controller.run(objective)
    assert result.status == "completed"
    kinds = owner.aggregate(scope).model_calls_by_kind
    assert kinds[ConsumptionKind.PROPOSAL_CALL] == 1
    assert owner.read_usage(scope).tokens == 3000 + 500
    assert owner.verify(scope).ok


@pytest.mark.asyncio
async def test_assessment_model_call_is_recorded_through_the_owner() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    controller._settings(objective)  # opens the scope with the authorized limits

    class _Assessor:
        def drain_model_usages(self) -> tuple[ModelUsage, ...]:
            return (ModelUsage("lab-model-aux", 200, 50),)

    error = controller._account_model_calls(objective, "run_x", ConsumptionKind.ASSESSMENT_CALL, _Assessor())
    assert error is None
    assert owner.aggregate(scope).model_calls_by_kind[ConsumptionKind.ASSESSMENT_CALL] == 1
    assert owner.read_usage(scope).tokens == 250
    assert owner.verify(scope).ok  # a model call is its own canonical record: it re-derives to itself


@pytest.mark.asyncio
async def test_candidate_is_not_refused_after_the_baseline_consumes_tokens() -> None:
    # Each arm used to reserve the whole allowance: the candidate was refused once the baseline had consumed.
    host = _UsageHost(LLMAdapterUsageLog(), logged=(1000, 500))
    controller, objective, owner, scope = _search(host, token_allowance=3000.0)
    result = await controller.run(objective)
    assert result.status == "completed"
    assert len(host.tasks) == 2
    assert owner.read_usage(scope).tokens == 3000.0


@pytest.mark.asyncio
async def test_arm_records_carry_the_measured_wall_time_and_parallel_work() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    ticks = iter(float(n) * 0.5 for n in range(100))
    controller._arm_meter = _ArmMeter(clock=lambda: next(ticks))
    result = await controller.run(objective)
    assert result.status == "completed"
    records = owner.records(scope)
    assert len(records) == 2
    # Real measurements: a positive wall time and one arm in flight (arms run one after the other).
    assert all(r.wall_seconds > 0.0 for r in records)
    assert all(r.parallel_work == 1 for r in records)
    assert owner.aggregate(scope).wall_seconds == pytest.approx(sum(r.wall_seconds for r in records))
    assert owner.verify(scope).ok


@pytest.mark.asyncio
async def test_missing_measurement_is_not_measurable_and_fails_closed() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)

    def _broken_clock() -> float:
        raise OSError("no clock")

    controller._arm_meter = _ArmMeter(clock=_broken_clock)
    result = await controller.run(objective)
    assert result.status != "completed"
    assert owner.records(scope) == ()
    assert owner.read_usage(scope).tokens is None  # unknown, never zero
    assert not owner.verify(scope).ok


def test_arm_meter_reports_peak_parallel_work_of_overlapping_arms() -> None:
    ticks = iter(float(n) for n in range(10))
    meter = _ArmMeter(clock=lambda: next(ticks))
    first, t1 = meter.start()
    second, t2 = meter.start()
    a = meter.finish(first, t1)
    b = meter.finish(second, t2)
    assert (a.parallel_work, b.parallel_work) == (2, 2)
    assert a.wall_seconds is not None and a.wall_seconds > 0
    third, t3 = meter.start()
    assert meter.finish(third, t3).parallel_work == 1


def test_strict_controller_refuses_a_volatile_owner_and_accepts_a_durable_one(  # noqa: ANN001
    tmp_path, monkeypatch
) -> None:
    from intergrax.runtime.execution.budget.owner_accounting_factory import DurableAccountingStoreRequired

    host = _UsageHost(LLMAdapterUsageLog())
    with pytest.raises(DurableAccountingStoreRequired):
        _search(host, production_mode=True)  # the helper's default owner is in-memory
    durable = build_owner_accounting(
        db_path=tmp_path / "x.sqlite", price_table_path=_PRICE_TABLE, execution_usage_logs=[host.log]
    )
    # Production mode also needs a durable selection report store (PS 30.11).
    monkeypatch.setenv("INTERGRAX_SELECTION_REPORT_DB", str(tmp_path / "reports.sqlite"))
    _search(host, owner=durable, production_mode=True)


class _TimedAssessor:
    def __init__(self, seconds: object) -> None:
        self._seconds = seconds

    def drain_model_usages(self) -> tuple[ModelUsage, ...]:
        return (ModelUsage("lab-model-aux", 200, 50),)

    def drain_model_wall_seconds(self) -> object:
        return self._seconds


@pytest.mark.asyncio
async def test_model_call_records_the_measured_wall_time() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    controller._settings(objective)
    assert (
        controller._account_model_calls(objective, "r1", ConsumptionKind.ASSESSMENT_CALL, _TimedAssessor(1.75)) is None
    )
    record = owner.records(scope)[0]
    assert record.wall_seconds == pytest.approx(1.75)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [None, -1.0, float("nan"), True, "1"])
async def test_model_call_without_a_valid_measurement_is_unknown_not_zero(bad: object) -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    controller._settings(objective)
    assert (
        controller._account_model_calls(objective, "r1", ConsumptionKind.ASSESSMENT_CALL, _TimedAssessor(bad)) is None
    )
    record = owner.records(scope)[0]
    assert record.wall_seconds is None
    assert owner.aggregate(scope).wall_seconds is None


@pytest.mark.asyncio
async def test_model_call_of_a_component_that_does_not_report_time_is_unknown() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host, strategy=_CallingStrategy())
    result = await controller.run(objective)
    assert result.status == "completed"
    proposal = next(r for r in owner.records(scope) if r.kind is ConsumptionKind.PROPOSAL_CALL)
    assert proposal.wall_seconds is None  # _CallingStrategy reports usage but no duration
    assert owner.aggregate(scope).wall_seconds is None
    assert owner.verify(scope).ok
