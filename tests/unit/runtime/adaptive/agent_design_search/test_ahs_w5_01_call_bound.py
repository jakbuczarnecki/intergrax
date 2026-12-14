# © Artur Czarnecki. All rights reserved.

"""AHS-W5-01: the per-call token bound is a hard bound before every model call (finding 2)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import BudgetEnforcementMode, BudgetPolicy, RunBudget
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    CanonicalAdasRootExecutionAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionRequest
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.call_bound import (
    CallTokenBound,
    admit_model_call,
    bind_call_token_bound,
    peek_call_token_bound,
    reset_call_token_bound,
)
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.budget.models import BudgetUsageTotals
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetEnforcer, BudgetExceededError
from intergrax.runtime.task.root_execution_port import (
    BUDGET_ENFORCEMENT_ABORT,
    CanonicalRootExecutionPort,
    DefaultRootExecutionAdmission,
    RootExecutionRequest,
    RootTaskRunner,
)
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_contract import TaskIsolationSummary, TaskResultSummary
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.task_state import TaskState
from tests.unit.runtime.adaptive.agent_design_search.root_port_seam import accept_seam_ports, seam_root_execution_port


class _FakeAdapter(BaseLLMAdapter):
    """Signature-compatible fake: records every dispatch and the max_tokens it was sent with."""

    provider = "fake"
    model = "fake"

    def __init__(self) -> None:
        self.dispatched: list[int | None] = []

    @property
    def context_window_tokens(self) -> int:
        return 8192

    def generate_messages(
        self,
        messages: Any,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        del messages, temperature, run_id
        self.dispatched.append(max_tokens)
        return LLMAdapterResponse(content="ok")


_MSG = [ChatMessage(role="user", content="hi")]


@contextmanager
def _arm(grant: int, ceiling: int | None, *, consumed: int = 0, bind: bool = True) -> Iterator[Any]:
    """One arm: its own ledger holding ``grant`` tokens, with ``consumed`` already charged."""
    execution_id = mint_execution_id()
    budget = RunBudget(max_total_tokens=grant)
    ledger = create_execution_budget_ledger(budget)
    budget_token = bind_root_execution_budget(execution_id=execution_id, ledger=ledger, run_budget=budget)
    bound_token = None
    if bind:
        bound_token = bind_call_token_bound(CallTokenBound(grant=budget, ceiling=ceiling, run_id="run_test"))
    if consumed:
        ledger.consume_budget(execution_id, BudgetUsageTotals(total_tokens=consumed))
    try:
        yield (ledger, execution_id)
    finally:
        if bound_token is not None:
            reset_call_token_bound(bound_token)
        reset_active_execution_budget(budget_token)


def _charge(arm: Any, tokens: int) -> None:
    ledger, execution_id = arm
    ledger.consume_budget(execution_id, BudgetUsageTotals(total_tokens=tokens))


def test_unbound_call_is_unchanged() -> None:
    adapter = _FakeAdapter()
    adapter.generate_messages(_MSG)
    adapter.generate_messages(_MSG, max_tokens=50_000)
    assert adapter.dispatched == [None, 50_000]
    assert admit_model_call(None) is None
    assert peek_call_token_bound() is None


def test_bound_call_is_capped_to_the_ceiling() -> None:
    adapter = _FakeAdapter()
    with _arm(1_000, 400):
        adapter.generate_messages(_MSG)
        adapter.generate_messages(_MSG, max_tokens=10_000)
        adapter.generate_messages(_MSG, max_tokens=100)
    assert adapter.dispatched == [400, 400, 100]


def test_the_last_call_that_would_overshoot_is_refused_before_dispatch() -> None:
    adapter = _FakeAdapter()
    with _arm(1_000, 400) as arm:
        adapter.generate_messages(_MSG)
        _charge(arm, 600)  # remaining 400: exactly one worst-case call still fits
        adapter.generate_messages(_MSG)
        _charge(arm, 100)  # remaining 300 < ceiling 400: the worst case would cross the grant
        with pytest.raises(BudgetExceededError):
            adapter.generate_messages(_MSG)
    assert adapter.dispatched == [400, 400]


def test_without_a_ceiling_each_call_is_bounded_by_the_grant_left_and_arms_keep_several_calls() -> None:
    adapter = _FakeAdapter()
    with _arm(1_000, None) as arm:
        for used in (300, 300, 300):
            adapter.generate_messages(_MSG)
            _charge(arm, used)
        adapter.generate_messages(_MSG, max_tokens=5_000)  # 100 left: the call is capped to it
        _charge(arm, 100)
        with pytest.raises(BudgetExceededError):  # nothing left: refused before dispatch
            adapter.generate_messages(_MSG)
    assert adapter.dispatched == [1_000, 700, 400, 100]


def test_a_bound_without_a_visible_ledger_refuses_instead_of_assuming_zero() -> None:
    adapter = _FakeAdapter()
    token = bind_call_token_bound(CallTokenBound(grant=RunBudget(max_total_tokens=1_000), ceiling=100))
    try:
        with pytest.raises(BudgetExceededError):
            adapter.generate_messages(_MSG)
    finally:
        reset_call_token_bound(token)
    assert adapter.dispatched == []


def test_bind_rejects_an_unbounded_grant_and_a_non_positive_ceiling() -> None:
    with pytest.raises(ValueError):
        bind_call_token_bound(CallTokenBound(grant=RunBudget(), ceiling=10))
    with pytest.raises(ValueError):
        bind_call_token_bound(CallTokenBound(grant=RunBudget(max_total_tokens=10), ceiling=0))


@pytest.mark.asyncio
async def test_parallel_arms_in_flight_never_dispatch_past_their_grants() -> None:
    adapters = {"a": _FakeAdapter(), "b": _FakeAdapter()}
    grants = {"a": 1_000, "b": 1_000}
    refused: dict[str, int] = {"a": 0, "b": 0}

    async def run_arm(name: str, per_call_usage: int) -> None:
        with _arm(grants[name], 400) as arm:
            for _ in range(5):
                await asyncio.sleep(0)  # interleave with the other arm
                try:
                    adapters[name].generate_messages(_MSG)
                except BudgetExceededError:
                    refused[name] += 1
                    continue
                _charge(arm, per_call_usage)

    await asyncio.gather(run_arm("a", 350), run_arm("b", 150))
    # Arm a: 350 per call; a call is admitted while remaining >= 400: 1000, 650 admitted; 300 is refused.
    assert adapters["a"].dispatched == [400, 400]
    assert refused["a"] == 3
    # Arm b: 150 per call; admitted while remaining >= 400: 1000, 850, 700, 550, 400 -> 5 calls.
    assert len(adapters["b"].dispatched) == 5 and refused["b"] == 0
    # Worst-case consumption (every admitted call at its ceiling) never exceeds a grant it was refused for.
    assert sum(c or 0 for c in adapters["a"].dispatched) <= grants["a"]


def test_enforcer_pre_call_check_honours_the_enforcement_mode() -> None:
    grant = RunBudget(max_total_tokens=100)
    abort = BudgetEnforcer(grant, BudgetPolicy(enforcement_mode=BudgetEnforcementMode.ABORT))
    abort.check_call_worst_case(run_id="r", consumed_tokens=60, worst_case_tokens=40)
    with pytest.raises(BudgetExceededError):
        abort.check_call_worst_case(run_id="r", consumed_tokens=61, worst_case_tokens=40)
    hitl = BudgetEnforcer(grant, BudgetPolicy(enforcement_mode=BudgetEnforcementMode.HITL))
    hitl.check_call_worst_case(run_id="r", consumed_tokens=61, worst_case_tokens=40)


# ---- port: admission, binding, the ADAS adapter -----------------------------------------------------


def _request(**extra: Any) -> RootExecutionRequest:
    return RootExecutionRequest(
        tenant_id="t",
        user_id="u",
        agent_id="a",
        message="m",
        effective_configuration={},
        run_budget=RunBudget(max_total_tokens=1_000),
        **extra,
    )


def test_admission_requires_abort_and_a_ceiling_within_the_grant() -> None:
    admission = DefaultRootExecutionAdmission()
    assert admission.refusal(_request()) is None
    assert admission.refusal(_request(per_call_token_ceiling=500, budget_enforcement="abort")) is None
    assert admission.refusal(_request(per_call_token_ceiling=500)) == "call_bound_requires_abort"
    assert admission.refusal(_request(budget_enforcement="abort")) is None  # each call bounded by the grant left
    assert admission.refusal(_request(per_call_token_ceiling=500, budget_enforcement="hitl")) == (
        "call_bound_requires_abort"
    )
    assert admission.refusal(_request(per_call_token_ceiling=0, budget_enforcement="abort")) == "call_ceiling_invalid"
    assert admission.refusal(_request(per_call_token_ceiling=1_001, budget_enforcement="abort")) == (
        "call_ceiling_invalid"
    )


class _ModelCallingRunner:
    """A runner whose execution makes model calls through the adapter, as the engine does."""

    supported_configuration_fields = frozenset({"merge_strategy", "max_parallel_nodes"})
    seen_bounds: list[CallTokenBound | None] = []

    def __init__(self, adapter: _FakeAdapter, usage: int, calls: int, configuration: Mapping[str, Any]) -> None:
        self._adapter = adapter
        self._usage = usage
        self._calls = calls
        self._configuration = dict(configuration)

    @property
    def applied_configuration(self) -> Mapping[str, Any]:
        return dict(self._configuration)

    async def run_task(self, task: Task, *, run_id: Any, attempt_id: Any) -> TaskResult:
        del attempt_id
        _ModelCallingRunner.seen_bounds.append(peek_call_token_bound())
        with _arm(1_000, None, bind=False) as arm:
            # The engine charges the ledger after each call; the bound is the one the port bound.
            for _ in range(self._calls):
                self._adapter.generate_messages(_MSG)
                _charge(arm, self._usage)
        return TaskResult(
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
            answer="done",
            summary=TaskResultSummary(isolation=TaskIsolationSummary(sandbox_session_id="sbx")),
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )


class _Factory:
    supported_configuration_fields = _ModelCallingRunner.supported_configuration_fields

    def __init__(self, adapter: _FakeAdapter, usage: int, calls: int) -> None:
        self._args = (adapter, usage, calls)

    def __call__(self, budget: RunBudget, configuration: Mapping[str, Any]) -> RootTaskRunner:
        del budget
        return _ModelCallingRunner(*self._args, configuration)


def _port(adapter: _FakeAdapter, usage: int, calls: int) -> CanonicalRootExecutionPort:
    return seam_root_execution_port(_Factory(adapter, usage, calls))


@pytest.mark.asyncio
async def test_port_binds_the_bound_for_the_run_and_resets_it() -> None:
    _ModelCallingRunner.seen_bounds = []
    adapter = _FakeAdapter()
    outcome = await _port(adapter, usage=100, calls=2).execute(
        _request(per_call_token_ceiling=300, budget_enforcement=BUDGET_ENFORCEMENT_ABORT)
    )
    assert outcome.succeeded
    seen = _ModelCallingRunner.seen_bounds[0]
    assert seen is not None and seen.ceiling == 300 and seen.grant == RunBudget(max_total_tokens=1_000)
    assert peek_call_token_bound() is None
    assert adapter.dispatched == [300, 300]


@pytest.mark.asyncio
async def test_port_without_the_bound_does_not_bind_and_does_not_refuse() -> None:
    _ModelCallingRunner.seen_bounds = []
    adapter = _FakeAdapter()
    outcome = await _port(adapter, usage=300, calls=3).execute(_request())
    assert outcome.succeeded
    assert _ModelCallingRunner.seen_bounds == [None]
    assert adapter.dispatched == [None, None, None]


@pytest.mark.asyncio
async def test_port_records_the_refusal_as_a_failed_dispatched_outcome() -> None:
    adapter = _FakeAdapter()
    request = _request(per_call_token_ceiling=300, budget_enforcement=BUDGET_ENFORCEMENT_ABORT)
    # The runner binds its own ledger; the bound in force is the one the port bound for the run.
    outcome = await _port(adapter, usage=400, calls=3).execute(request)
    assert not outcome.succeeded
    assert outcome.failure_reason == "BudgetExceededError" and outcome.dispatched
    assert len(adapter.dispatched) == 2  # the third call was refused before dispatch


@pytest.mark.asyncio
async def test_adas_arms_always_run_under_the_ceiling_and_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    accept_seam_ports(monkeypatch)
    _ModelCallingRunner.seen_bounds = []
    adapter = _FakeAdapter()
    port = _port(adapter, usage=10, calls=1)

    def adas(ceiling: int | None) -> CanonicalAdasRootExecutionAdapter:
        return CanonicalAdasRootExecutionAdapter(port, agent_id="a", user_id="u", per_call_token_ceiling=ceiling)

    def request() -> AdasRootExecutionRequest:
        return AdasRootExecutionRequest(
            tenant_id="t",
            workspace_id="w",
            task_input="x",
            merge_strategy=MergeStrategy.CONCAT,
            search_run_id="s",
            objective_id="o",
            label="arm-1",
            admitted_run_budget=RunBudget(max_total_tokens=1_000),
            max_parallel_nodes=None,
        )

    assert (await adas(None).execute_root(request())).succeeded
    assert (await adas(250).execute_root(request())).succeeded
    assert (await adas(5_000).execute_root(request())).succeeded
    ceilings = [b.ceiling for b in _ModelCallingRunner.seen_bounds if b is not None]
    assert ceilings == [None, 250, 1_000]  # default: the grant left at the call; never above the arm grant
