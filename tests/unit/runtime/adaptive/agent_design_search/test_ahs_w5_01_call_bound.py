# © Artur Czarnecki. All rights reserved.

"""AHS-W5-01: the per-call token bound is a hard bound before every model call (finding 2)."""

from __future__ import annotations

import asyncio
import contextvars
import gc
import threading
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import BudgetEnforcementMode, BudgetPolicy, RunBudget
from intergrax.llm.messages import AttachmentRef, ChatMessage
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    CanonicalAdasRootExecutionAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionRequest
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.call_bound import (
    CallTokenBound,
    admit_model_call,
    bind_call_token_bound,
    estimate_input_tokens_upper_bound,
    note_call_charged,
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

    def __init__(self, model: str = "fake") -> None:
        self.dispatched: list[int | None] = []
        self.model = model
        self.fail = False
        self.inside: threading.Event | threading.Barrier | None = None
        # Tokens the provider usage reports (and charges) for a call; None: the call reports no usage.
        self.usage: int | None = None
        self.stream_usage_at_end: int | None = None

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
        if self.inside is not None:
            self.inside.wait(timeout=5)  # stays in flight until the test lets the admitted calls settle
        if self.fail:
            raise RuntimeError("provider failure")
        self._report(self.usage)
        return LLMAdapterResponse(content="ok")

    @staticmethod
    def _report(tokens: int | None) -> None:
        """What the usage log does at the end of a call: charge the ledger and tell the call bound."""
        if tokens is None:
            return
        state = peek_active_execution_budget()
        assert state is not None
        state.ledger.consume_budget(state.execution_id, BudgetUsageTotals(total_tokens=tokens))
        note_call_charged(tokens)

    def stream_messages(
        self,
        messages: Any,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> Iterable[Any]:
        del messages, temperature, run_id
        self.dispatched.append(max_tokens)
        yield "a"
        yield "b"
        self._report(self.stream_usage_at_end)


_MSG = [ChatMessage(role="user", content="hi")]
_N = estimate_input_tokens_upper_bound((_MSG,), {})  # input estimate of every call below


@contextmanager
def _arm(
    grant: int,
    ceiling: int | None,
    *,
    consumed: int = 0,
    bind: bool = True,
    routes: tuple[tuple[str, str], ...] | None = None,
) -> Iterator[Any]:
    """One arm: its own ledger holding ``grant`` tokens, with ``consumed`` already charged."""
    execution_id = mint_execution_id()
    budget = RunBudget(max_total_tokens=grant)
    ledger = create_execution_budget_ledger(budget)
    budget_token = bind_root_execution_budget(execution_id=execution_id, ledger=ledger, run_budget=budget)
    bound_token = None
    if bind:
        bound_token = bind_call_token_bound(
            CallTokenBound(grant=budget, ceiling=ceiling, run_id="run_test", routes=routes)
        )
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
    assert admit_model_call(None, input_tokens=_N) is None
    assert peek_call_token_bound() is None


def test_the_input_estimate_is_an_upper_bound_of_the_text_not_of_a_redacted_repr() -> None:
    long_prompt = [ChatMessage(role="user", content="x" * 10_000)]
    assert estimate_input_tokens_upper_bound((long_prompt,), {}) >= 10_000
    tools = [{"type": "function", "function": {"name": "t" * 500}}]
    assert estimate_input_tokens_upper_bound((_MSG,), {"tools": tools}) >= _N + 500
    assert estimate_input_tokens_upper_bound((_MSG,), {"temperature": 0.2, "max_tokens": 9}) == _N


def test_bound_call_is_capped_to_the_ceiling_less_its_input() -> None:
    adapter = _FakeAdapter()
    adapter.usage = 10
    with _arm(2_000, _N + 400):
        adapter.generate_messages(_MSG)
        adapter.generate_messages(_MSG, max_tokens=10_000)
        adapter.generate_messages(_MSG, max_tokens=100)
    assert adapter.dispatched == [400, 400, 100]


def test_the_last_call_that_would_overshoot_is_refused_before_dispatch() -> None:
    adapter = _FakeAdapter()
    with _arm(1_500, _N + 400):
        adapter.usage = 756
        adapter.generate_messages(_MSG)  # remaining _N + 400: exactly one worst-case call still fits
        adapter.usage = 700
        adapter.generate_messages(_MSG)  # remaining 44 < the input alone: nothing can be dispatched
        with pytest.raises(BudgetExceededError):
            adapter.generate_messages(_MSG)
    assert adapter.dispatched == [400, 400]


def test_a_large_prompt_against_a_small_remaining_grant_is_refused_before_dispatch() -> None:
    adapter = _FakeAdapter()
    big = [ChatMessage(role="user", content="x" * 2_000)]
    medium = [ChatMessage(role="user", content="x" * 500)]
    with _arm(1_000, None):
        with pytest.raises(BudgetExceededError):  # input alone exceeds the grant, max_tokens is irrelevant
            adapter.generate_messages(big, max_tokens=1)
        assert adapter.dispatched == []
        adapter.generate_messages(medium, max_tokens=5_000)
    # the cap leaves room for the input the ledger will charge: grant - input estimate
    assert adapter.dispatched == [1_000 - estimate_input_tokens_upper_bound((medium,), {})]


def test_without_a_ceiling_each_call_is_bounded_by_the_grant_left_and_arms_keep_several_calls() -> None:
    adapter = _FakeAdapter()
    with _arm(2_000, None):
        adapter.usage = 600
        adapter.generate_messages(_MSG)
        adapter.generate_messages(_MSG)
        adapter.usage = 800 - _N
        adapter.generate_messages(_MSG, max_tokens=5_000)  # remaining 800: capped to what the input leaves
        with pytest.raises(BudgetExceededError):  # remaining _N: no output room left
            adapter.generate_messages(_MSG)
    assert adapter.dispatched == [2_000 - _N, 1_400 - _N, 800 - _N]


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


def test_a_call_on_a_route_that_is_not_declared_is_refused_before_dispatch() -> None:
    declared = _FakeAdapter("priced-model")
    other = _FakeAdapter("some-other-model")
    with _arm(2_000, None, routes=(("fake", "priced-model"),)):
        declared.generate_messages(_MSG)
        with pytest.raises(BudgetExceededError):
            other.generate_messages(_MSG)
    assert declared.dispatched != [] and other.dispatched == []


def test_concurrent_calls_of_one_arm_cannot_jointly_exceed_the_grant() -> None:
    adapter = _FakeAdapter()
    adapter.inside = threading.Event()
    refused_seen = threading.Event()
    outcomes: list[str] = []
    with _arm(2_000, None):
        bound = peek_call_token_bound()
        assert bound is not None

        def call() -> None:
            try:
                adapter.generate_messages(_MSG, max_tokens=700)
                outcomes.append("ok")
            except BudgetExceededError:
                outcomes.append("refused")
                refused_seen.set()

        threads = [threading.Thread(target=contextvars.copy_context().run, args=(call,)) for _ in range(3)]
        for thread in threads:
            thread.start()
        assert refused_seen.wait(timeout=10)  # the third call was refused while two were in flight
        assert bound._book.reserved > 0
        adapter.inside.set()
        for thread in threads:
            thread.join(timeout=10)
        assert bound._book.reserved == 0  # everything is released once the calls settled
        # no usage was reported: each admitted call is charged at its reserved worst case, never at 0
        assert bound.consumed_tokens() == sum(_N + (cap or 0) for cap in adapter.dispatched)
    assert sorted(outcomes) == ["ok", "ok", "refused"]
    # in flight together, the worst cases (input plus output cap) never exceeded the grant
    assert sum(_N + (cap or 0) for cap in adapter.dispatched) <= 2_000


def test_a_failed_call_is_charged_its_reserved_worst_case_and_releases_the_reservation() -> None:
    adapter = _FakeAdapter()
    with _arm(3_000, None):
        bound = peek_call_token_bound()
        assert bound is not None
        adapter.fail = True
        with pytest.raises(RuntimeError):
            adapter.generate_messages(_MSG, max_tokens=700)
        assert bound._book.reserved == 0
        assert bound.consumed_tokens() == _N + 700  # not 0: the provider may have spent it


def test_a_call_that_reports_no_usage_is_charged_its_worst_case_and_one_that_reports_is_charged_that() -> None:
    adapter = _FakeAdapter()
    with _arm(3_000, None):
        bound = peek_call_token_bound()
        assert bound is not None
        adapter.generate_messages(_MSG, max_tokens=500)  # usage unknown
        assert bound.consumed_tokens() == _N + 500
        adapter.usage = 120
        adapter.generate_messages(_MSG, max_tokens=500)  # usage reported: exactly that is charged
        assert bound.consumed_tokens() == _N + 500 + 120


def test_a_stream_is_charged_when_it_ends_and_at_the_worst_case_when_it_is_cut_short() -> None:
    adapter = _FakeAdapter()
    with _arm(5_000, None):
        bound = peek_call_token_bound()
        assert bound is not None
        adapter.stream_usage_at_end = 200
        done = iter(adapter.stream_messages(_MSG, max_tokens=700))
        assert next(done) == "a"
        assert bound._book.reserved == _N + 700  # held while the stream is open
        assert list(done) == ["b"]
        assert bound._book.reserved == 0
        assert bound.consumed_tokens() == 200
        cut = iter(adapter.stream_messages(_MSG, max_tokens=700))
        assert next(cut) == "a"
        cut.close()  # type: ignore[attr-defined]  # abandoned before the usage was reported
        assert bound._book.reserved == 0
        assert bound.consumed_tokens() == 200 + _N + 700  # settled at the worst case, not 0 or a part
        dropped = iter(adapter.stream_messages(_MSG, max_tokens=700))
        assert next(dropped) == "a"
        del dropped  # dropped mid-stream
        gc.collect()
        assert bound._book.reserved == 0
        assert bound.consumed_tokens() == 200 + 2 * (_N + 700)


def test_a_stream_that_is_never_started_releases_its_reservation_and_charges_nothing() -> None:
    adapter = _FakeAdapter()
    with _arm(3_000, None):
        bound = peek_call_token_bound()
        assert bound is not None
        stream = adapter.stream_messages(_MSG, max_tokens=700)
        assert bound._book.reserved == _N + 700
        del stream
        gc.collect()
        assert bound._book.reserved == 0  # no leak
        assert bound.consumed_tokens() == 0  # nothing was dispatched, so nothing was spent
        assert adapter.dispatched == []


def test_a_call_with_non_text_attachments_is_refused_before_dispatch() -> None:
    adapter = _FakeAdapter()
    images = [
        ChatMessage(
            role="user",
            content="see",
            attachments=[AttachmentRef(id=f"i{n}", type="image", uri="s3://b/i") for n in range(3)],
        )
    ]
    parts = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
    with _arm(100_000, None):
        for prompt in (images, parts):
            with pytest.raises(BudgetExceededError):  # a short URI says nothing about the tokens of an image
                adapter.generate_messages(prompt)
        adapter.generate_messages(_MSG)  # text is still admitted
    assert len(adapter.dispatched) == 1


def test_default_settings_give_each_call_a_fair_share_so_parallel_calls_are_admitted() -> None:
    adapter = _FakeAdapter()
    adapter.inside = threading.Barrier(2)  # both calls must be admitted and in flight at the same time
    outcomes: list[str] = []

    def call() -> None:
        try:
            adapter.generate_messages(_MSG)  # default settings: no max_tokens, no ceiling
            outcomes.append("ok")
        except (BudgetExceededError, threading.BrokenBarrierError):
            outcomes.append("failed")

    bound = CallTokenBound(grant=RunBudget(max_total_tokens=2_000), call_parallelism=2, run_id="r")
    execution_id = mint_execution_id()
    ledger = create_execution_budget_ledger(bound.grant)
    budget_token = bind_root_execution_budget(execution_id=execution_id, ledger=ledger, run_budget=bound.grant)
    bound_token = bind_call_token_bound(bound)
    try:
        threads = [threading.Thread(target=contextvars.copy_context().run, args=(call,)) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
    finally:
        reset_call_token_bound(bound_token)
        reset_active_execution_budget(budget_token)
    assert outcomes == ["ok", "ok"]
    assert adapter.dispatched == [1_000 - _N, 1_000 - _N]  # the cap is enforced as max_tokens, not left open
    assert sum(_N + (cap or 0) for cap in adapter.dispatched) <= 2_000


@pytest.mark.asyncio
async def test_parallel_arms_in_flight_never_dispatch_past_their_grants() -> None:
    adapters = {"a": _FakeAdapter(), "b": _FakeAdapter()}
    refused: dict[str, int] = {"a": 0, "b": 0}

    async def run_arm(name: str, per_call_usage: int | None) -> None:
        adapters[name].usage = per_call_usage  # None: no usage reported, charged at the worst case
        with _arm(2_000, _N + 400):
            for _ in range(5):
                await asyncio.sleep(0)  # interleave with the other arm
                try:
                    adapters[name].generate_messages(_MSG)
                except BudgetExceededError:
                    refused[name] += 1

    await asyncio.gather(run_arm("a", None), run_arm("b", 150))
    # Arm a charges the worst case each time: 744, 744, then what is left (512); then nothing fits.
    assert adapters["a"].dispatched == [400, 400, 2_000 - 2 * (_N + 400) - _N]
    assert refused["a"] == 2
    assert len(adapters["b"].dispatched) == 5 and refused["b"] == 0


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
        with _arm(1_000, None, bind=False):
            # The provider usage is charged by each call; the bound is the one the port bound.
            self._adapter.usage = self._usage
            for _ in range(self._calls):
                self._adapter.generate_messages(_MSG)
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
        _request(per_call_token_ceiling=_N + 300, budget_enforcement=BUDGET_ENFORCEMENT_ABORT)
    )
    assert outcome.succeeded
    seen = _ModelCallingRunner.seen_bounds[0]
    assert seen is not None and seen.ceiling == _N + 300 and seen.grant == RunBudget(max_total_tokens=1_000)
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
    request = _request(per_call_token_ceiling=_N + 300, budget_enforcement=BUDGET_ENFORCEMENT_ABORT)
    # The runner binds its own ledger; the bound in force is the one the port bound for the run.
    outcome = await _port(adapter, usage=400, calls=3).execute(request)
    assert not outcome.succeeded
    assert outcome.failure_reason == "BudgetExceededError" and outcome.dispatched
    assert len(adapter.dispatched) == 2  # the third call was refused before dispatch
    # the arm settles at what the canonical ledger already charged, not at an unknown amount
    assert outcome.tokens == 800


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
    assert (await adas(700).execute_root(request())).succeeded
    assert (await adas(5_000).execute_root(request())).succeeded
    ceilings = [b.ceiling for b in _ModelCallingRunner.seen_bounds if b is not None]
    assert ceilings == [None, 700, 1_000]  # default: the grant left at the call; never above the arm grant


def test_a_declared_route_without_provider_prices_the_model_for_any_provider() -> None:
    adapter = _FakeAdapter("priced-model")
    with _arm(2_000, None, routes=(("", "priced-model"),)):
        adapter.generate_messages(_MSG)
    assert adapter.dispatched != []


@pytest.mark.asyncio
async def test_a_refused_arm_settles_at_its_known_tokens_and_their_worst_case_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accept_seam_ports(monkeypatch)
    adapter = _FakeAdapter()
    port = _port(adapter, usage=400, calls=3)
    outcome = await CanonicalAdasRootExecutionAdapter(
        port, agent_id="a", user_id="u", per_call_token_ceiling=_N + 300
    ).execute_root(
        AdasRootExecutionRequest(
            tenant_id="t",
            workspace_id="w",
            task_input="x",
            merge_strategy=MergeStrategy.CONCAT,
            search_run_id="s",
            objective_id="o",
            label="arm-1",
            admitted_run_budget=RunBudget(max_total_tokens=1_000),
            max_parallel_nodes=None,
            max_cost_per_token=0.001,
        )
    )
    assert not outcome.succeeded and outcome.failure_reason == "execution:BudgetExceededError"
    assert outcome.tokens_consumed == 800.0  # known, not None
    assert outcome.monetary_consumed is None  # not a measured cost
    assert outcome.monetary_upper_bound == pytest.approx(0.8)  # tokens at the highest declared price: a labelled bound


@pytest.mark.asyncio
async def test_a_bounded_completed_run_reports_what_the_ledger_charged() -> None:
    adapter = _FakeAdapter()
    outcome = await _port(adapter, usage=100, calls=2).execute(
        _request(per_call_token_ceiling=_N + 300, budget_enforcement=BUDGET_ENFORCEMENT_ABORT)
    )
    assert outcome.succeeded
    # The runner's own metrics say nothing was spent; the canonical ledger charged both calls.
    assert outcome.tokens == 200
    assert outcome.cost == 200.0


@pytest.mark.asyncio
async def test_an_unbounded_run_keeps_the_metrics_of_the_run() -> None:
    outcome = await _port(_FakeAdapter(), usage=100, calls=2).execute(_request())
    metrics = TaskResultSummary().metrics
    assert outcome.succeeded
    assert (outcome.tokens, outcome.cost) == (metrics.total_tokens, metrics.cost)
