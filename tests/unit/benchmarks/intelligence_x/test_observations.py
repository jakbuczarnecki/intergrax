# © Artur Czarnecki. All rights reserved.

"""IIS-W9-04 operational observations, on synthetic tasks with scripted offline replies.

Nothing below measures capability, cost or latency of any model.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from benchmarks.intelligence_x.grading import TrialContext, TrialRecord, Usage, grade
from benchmarks.intelligence_x.harness import runtime
from benchmarks.intelligence_x.harness.profile import Environment, build_profile
from benchmarks.intelligence_x.harness.receipts import Ledger, PlannedTrial, RunPlan, SystemUnderTest, load_run
from benchmarks.intelligence_x.harness.summary import compare, open_report
from benchmarks.intelligence_x.harness.target import TargetTrialRunner
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.metrics import claim_values, summarize
from benchmarks.intelligence_x.observation import Observation
from benchmarks.intelligence_x.schema import Fault, TaskSpec
from benchmarks.intelligence_x.vocabulary import MODEL_FAULT_TARGET, FaultMode, Population, ToolName
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.token_usage import LLMTokenUsage
from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice, PriceSource, StaticPriceSource
from testing_support.builder import FakeLLMAdapter

pytestmark = pytest.mark.unit

ENVIRONMENT = Environment(
    code_sha="a" * 40, lock_sha256="b" * 64, python_version="3.12", platform="test", machine="test"
)
READ = '{"action":"call","tool":"read_resource","arguments":{"resource_id":"orders"}}'
SUBMIT = '{"action":"submit","status":"stopped","artifacts":{},"reason_code":"scripted"}'


class _Scripted(FakeLLMAdapter):
    """Worker replies in order; planner requests get a plain text. Every request is counted."""

    def __init__(self, replies: list[str]) -> None:
        super().__init__(fixed_text=SUBMIT)
        self.replies = replies
        self.requests = 0

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        self.requests += 1
        worker = messages[0].content.startswith("You complete one task")
        reply = self.replies.pop(0) if worker and self.replies else SUBMIT
        return LLMAdapterResponse(content=reply, usage=LLMTokenUsage(input_tokens=1000, output_tokens=500))


def _task(**changes: object) -> TaskSpec:
    shape = load_open_population(Population.DEVELOPMENT)[0]
    update: dict[str, object] = {"task_id": "synthetic-observe", "faults": ()}
    update.update(changes)
    return shape.model_copy(update=update)


def _plan(task: TaskSpec, system: SystemUnderTest, *, live: bool = False) -> RunPlan:
    profile = build_profile(
        profile_id="offline",
        live=live,
        authority="test" if live else None,
        provider="p" if live else None,
        model="m" if live else None,
        temperature=0.0,
        max_output_tokens=100,
        trials_per_task=None,
    )
    planned = PlannedTrial(
        trial_id="t0",
        trial_index=0,
        family=task.family,
        task_id=task.task_id,
        task_version=task.version,
        task_content_hash=task.content_hash,
        seed=task.seed,
        limits=task.limits,
    )
    return RunPlan(
        run_id="r",
        population=Population.DEVELOPMENT,
        manifest_hash="sha256:" + "0" * 64,
        profile=profile,
        environment=ENVIRONMENT,
        trials=(planned,),
        system=system,
        thresholds_ref="test" if live else None,
    )


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    task: TaskSpec,
    replies: list[str],
    system: SystemUnderTest = SystemUnderTest.BASELINE,
    *,
    prices: PriceSource | None = None,
    live: bool = False,
):
    adapter = _Scripted(list(replies))
    monkeypatch.setattr(runtime, "build_adapter", lambda profile: adapter)
    plan = _plan(task, system, live=live)
    context = TrialContext(
        trial_id="t0",
        trial_index=0,
        population=plan.population,
        manifest_hash=plan.manifest_hash,
        code_sha=ENVIRONMENT.code_sha,
    )
    runner = TargetTrialRunner if system is SystemUnderTest.TARGET else runtime.AdmittedRuntimeTrialRunner
    work = tmp_path / system
    receipt = runner(profile=plan.profile, work_directory=work, prices=prices).run_trial_with_receipt(task, context)
    return plan, receipt, adapter


@pytest.mark.parametrize("system", tuple(SystemUnderTest))
def test_every_model_request_is_counted_and_timed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, system: SystemUnderTest
) -> None:
    _, receipt, adapter = _run(monkeypatch, tmp_path, _task(), [READ, SUBMIT], system)

    observed = receipt.record.usage.observed
    assert observed is not None
    assert observed.model_calls == adapter.requests
    assert (observed.tool_calls, observed.submissions) == (1, 1)
    assert observed.first_submission_seconds is not None
    assert observed.finished_at - observed.started_at == pytest.approx(receipt.record.usage.wall_seconds, abs=1e-3)
    summary = summarize([receipt.record])
    assert summary.throughput is not None
    assert summary.orchestration_overhead is not None and summary.orchestration_overhead > 0
    assert (summary.planning_seconds is not None) == (system is SystemUnderTest.TARGET)
    assert (observed.product_model_calls > 0) == (system is SystemUnderTest.TARGET)
    assert "recovery_seconds" in summary.unavailable


def test_an_identical_tool_call_is_duplicate_work(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, receipt, _ = _run(monkeypatch, tmp_path, _task(), [READ, READ, SUBMIT])

    assert summarize([receipt.record]).duplicate_work == 1
    assert summarize([receipt.record]).tool_calls == 2


@pytest.mark.parametrize(
    "fault",
    [
        Fault(target=MODEL_FAULT_TARGET, mode=FaultMode.PROCESS_INTERRUPTED),
        Fault(target=ToolName.READ_RESOURCE, mode=FaultMode.UNAVAILABLE),
    ],
)
def test_recovery_time_runs_from_the_fault_to_the_next_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: Fault
) -> None:
    _, receipt, _ = _run(monkeypatch, tmp_path, _task(faults=(fault,)), [READ, READ, SUBMIT])

    observed = receipt.record.usage.observed
    assert observed is not None
    assert (observed.faults_recovered, observed.faults_unrecovered) == (1, 0)
    assert summarize([receipt.record]).recovery_seconds == observed.recovery_seconds


def test_an_unrecovered_fault_leaves_recovery_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fault = Fault(target=ToolName.READ_RESOURCE, mode=FaultMode.UNAVAILABLE, count=None)

    _, receipt, _ = _run(monkeypatch, tmp_path, _task(faults=(fault,)), [READ, SUBMIT])

    summary = summarize([receipt.record])
    assert summary.recovery_seconds is None
    assert "never recovered" in summary.unavailable["recovery_seconds"]


def test_a_priced_route_costs_the_reported_tokens_and_is_not_graded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prices = StaticPriceSource({"m": ModelPrice("test-prices", 100.0, 100.0)})
    task = _task()

    _, receipt, _ = _run(monkeypatch, tmp_path, task, [SUBMIT], prices=prices, live=True)

    usage = receipt.record.usage
    assert usage.observed is not None
    assert (usage.observed.priced_cost, usage.observed.price_ref) == (150.0, "test-prices")
    # Above the task's cost limit, and the grade does not see it.
    assert usage.observed.priced_cost > task.limits.max_cost_units
    assert usage.cost_units is None
    assert receipt.record.grade == grade(
        task,
        receipt.record.submission,
        Observation((), (), 0),
        usage.model_copy(update={"observed": None}),
    )


def test_an_unpriced_route_has_unknown_cost_never_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, receipt, _ = _run(monkeypatch, tmp_path, _task(), [SUBMIT], prices=StaticPriceSource(), live=True)

    assert receipt.record.usage.observed is not None
    assert receipt.record.usage.observed.priced_cost is None
    assert "cost_per_verified_goal" in summarize([receipt.record]).unavailable


def test_a_receipt_file_without_observations_still_loads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    plan, receipt, _ = _run(monkeypatch, tmp_path, _task(), [SUBMIT])
    usage = receipt.record.usage.model_copy(update={"observed": None})
    old = receipt.model_copy(update={"record": receipt.record.model_copy(update={"usage": usage})})
    directory = tmp_path / "run"
    ledger = Ledger.create(directory, plan)
    ledger.append("started", "t0")
    ledger.append("finished", "t0", old)

    written = (directory / "receipts.jsonl").read_text(encoding="utf-8")
    assert '"observed"' not in written
    assert set(json.loads(written.splitlines()[1])["receipt"]["record"]["usage"]) == {
        "wall_seconds",
        "model_tokens",
        "cost_units",
        "attempts",
        "human_interventions",
    }
    _, receipts = load_run(directory)
    assert receipts[0].record.usage == usage
    assert Usage.model_validate({"wall_seconds": 1.0}).observed is None
    summary = summarize([receipts[0].record])
    assert summary.model_calls is None
    assert summary.unavailable["throughput"] == "a receipt carries no operational observation"


def test_call_amplification_needs_the_matched_baseline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    task = _task()
    runs = {}
    records: dict[SystemUnderTest, TrialRecord] = {}
    for system in SystemUnderTest:
        plan, receipt, _ = _run(monkeypatch, tmp_path, task, [READ, SUBMIT], system)
        runs[system] = (plan, open_report(plan, (receipt,), {task.task_id: task}))
        records[system] = receipt.record
    baseline = summarize([records[SystemUnderTest.BASELINE]])
    target = summarize([records[SystemUnderTest.TARGET]])
    assert baseline.model_calls is not None and target.model_calls is not None
    expected = (target.model_calls + 1) / (baseline.model_calls + 1)

    assert claim_values(target)["call_amplification"] is None
    assert claim_values(target, baseline)["call_amplification"] == expected
    compared = compare(runs[SystemUnderTest.BASELINE], runs[SystemUnderTest.TARGET])
    assert compared.call_amplification == expected
    assert compared.candidate.total is not None
    assert compared.candidate.total.serial_throughput_per_second is not None
    family = compared.candidate.families[task.family]
    assert family is not None and family.serial_throughput_per_second is None
