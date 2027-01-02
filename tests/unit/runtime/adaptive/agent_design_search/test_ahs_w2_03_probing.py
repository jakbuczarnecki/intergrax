# © Artur Czarnecki. All rights reserved.

"""AHS-W2-03: sequential and parallel probing under the existing budget authority.

Trial width is 1 or 2 (W2D-4); the arm ``max_parallel_nodes`` takes 1, 2 or 4 (W2D-1'). Every
acceptance clause is witnessed for each trial width and each ``max_parallel_nodes`` value.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    SearchSelectionOutcome,
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
    AdasScenarioDispatch,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasExperimentLimits,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedW2VariantStrategy
from intergrax.runtime.adaptive.agent_design_search.trials import AdasTrialStopped, W2TrialRunner
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store, W2SearchResult
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from tests.unit.runtime.adaptive.agent_design_search.w2_settings_fixture import lab_w2_settings

from .cost_bound import fixture_cost_bound
from .lab_eval import LAB_DATASET_DIGEST, LAB_MARKERS, LAB_TASK_INPUT, lab_admission, lab_evaluator
from .test_search_controller import AdasLabBudgetLedger
from .test_static_gate import w2_objective

NODES = (1, 2, 4)
WIDTHS = (1, 2)


@dataclass
class _Trace:
    """Shared event log; ``in_flight`` is the number of arms currently executing."""

    in_flight: int = 0
    events: list[tuple[str, str, int]] = field(default_factory=list)


class _Port:
    """The baseline lacks the second marker; an arm that changes either surface adds it."""

    def __init__(
        self,
        trace: _Trace,
        *,
        baseline_nodes: int | None = None,
        unknown_first_candidate: bool = False,
        shared_id: str | None = None,
        on_dispatch: Any = None,
    ) -> None:
        self.trace = trace
        self.baseline_nodes = baseline_nodes
        self.unknown_first_candidate = unknown_first_candidate
        self.shared_id = shared_id
        self.on_dispatch = on_dispatch
        self.requests: list[AdasRootExecutionRequest] = []
        self.peak = 0
        self._unknown_sent = False

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        self.requests.append(request)
        if self.on_dispatch is not None:
            self.on_dispatch(request)
        unknown = False
        if self.unknown_first_candidate and request.label != "baseline" and not self._unknown_sent:
            self._unknown_sent = unknown = True
        self.trace.in_flight += 1
        self.peak = max(self.peak, self.trace.in_flight)
        await asyncio.sleep(0)
        self.trace.in_flight -= 1
        better = request.merge_strategy is MergeStrategy.CONCAT or request.max_parallel_nodes != self.baseline_nodes
        return AdasRootExecutionOutcome(
            execution_id=self.shared_id or mint_execution_id(),
            final_response=" ".join(LAB_MARKERS if better else LAB_MARKERS[:1]),
            effective_merge_strategy=request.merge_strategy,
            effective_max_parallel_nodes=request.max_parallel_nodes,
            tokens_consumed=None if unknown else 10.0,
            monetary_consumed=0.0,
            succeeded=True,
        )


class _TrackedAccounting(SQLiteAdasAggregateAccounting):
    """The existing accounting authority, observed: nothing is held here."""

    def __init__(self, path: Path, trace: _Trace) -> None:
        super().__init__(path)
        self.trace = trace
        self.reserved: dict[str, float] = {}
        self.reserved_ids: list[str] = []
        self.peak_reserved = 0.0

    def reserve(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None:
        super().reserve(scope, execution_id, tokens=tokens, monetary=monetary, now=now)
        self._observe(execution_id, tokens)

    def reserve_candidate(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None:
        super().reserve_candidate(scope, execution_id, tokens=tokens, monetary=monetary, now=now)
        self._observe(execution_id, tokens)

    def _observe(self, execution_id: str, tokens: float) -> None:
        self.trace.events.append(("reserve", execution_id, self.trace.in_flight))
        self.reserved[execution_id] = tokens
        self.reserved_ids.append(execution_id)
        self.peak_reserved = max(self.peak_reserved, sum(self.reserved.values()))

    def settle(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float | None,
        monetary: float | None,
    ) -> None:
        super().settle(scope, execution_id, tokens=tokens, monetary=monetary)
        self.trace.events.append(("settle", execution_id, self.trace.in_flight))
        self.reserved.pop(execution_id, None)


class _TracedLedger(AdasLabBudgetLedger):
    def __init__(self, trace: _Trace, available: int = 1_000_000) -> None:
        self.trace = trace
        self.available = available

    def snapshot_root_available(self) -> RunBudget:
        return RunBudget(max_total_tokens=self.available)

    def consume_budget(self, execution_id: Any, amounts: Any) -> None:
        self.trace.events.append(("consume", str(execution_id), self.trace.in_flight))


# ---------------------------------------------------------------- runner level


@dataclass
class _Runner:
    runner: W2TrialRunner
    port: _Port
    accounting: _TrackedAccounting
    trace: _Trace
    cancelled: list[bool]


def _runner(
    tmp_path: Path,
    width: int,
    *,
    max_executions: int = 4,
    available: int = 1_000_000,
    port: _Port | None = None,
    clock: Any = None,
) -> _Runner:
    trace = _Trace()
    port = port or _Port(trace)
    port.trace = trace
    objective = w2_objective(InMemoryProfileVersionStore())
    accounting = _TrackedAccounting(tmp_path / "accounting.db", trace)
    cancelled = [False]
    options: dict[str, Any] = {} if clock is None else {"clock": clock}
    runner = W2TrialRunner(
        bridge=AdasExperimentBridge(port),
        ledger=_TracedLedger(trace, available),
        accounting=accounting,
        scope=AdasExperimentScope.from_envelope(objective.envelope),
        limits=AdasExperimentLimits(
            max_executions=max_executions,
            token_allowance=400.0,
            monetary_allowance=40.0,
            deadline_at=datetime.now(UTC) + timedelta(hours=1),
        ),
        width=width,
        cost_bound=fixture_cost_bound(),
        cancelled=lambda: cancelled[0],
        **options,
    )
    runner.open()
    return _Runner(runner, port, accounting, trace, cancelled)


def _request(label: str, nodes: int | None = None, **overrides: Any) -> AdasRootExecutionRequest:
    request = AdasRootExecutionRequest(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_input=LAB_TASK_INPUT,
        merge_strategy=MergeStrategy.LAST_WINS,
        search_run_id="run-probe",
        objective_id="obj-w2-lab",
        label=label,
        admitted_run_budget=RunBudget(),
        max_parallel_nodes=nodes,
    )
    return replace(request, **overrides)


def _arms(nodes: int, count: int = 2) -> list[AdasRootExecutionRequest]:
    return [_request(f"arm-{index}", nodes) for index in range(count)]


def _run(runner: _Runner, requests: list[AdasRootExecutionRequest]) -> tuple[AdasRootExecutionOutcome, ...]:
    return asyncio.run(runner.runner.run(requests))


_MISMATCHES: dict[str, dict[str, Any]] = {
    "task_input": {"task_input": "another task"},
    "dataset": {"scenario_inputs": (AdasScenarioDispatch("s-1", LAB_TASK_INPUT),)},
    "model_settings": {"model_settings_digest": "sha256:other"},
    "arm_envelope": {"admitted_run_budget": RunBudget(max_total_tokens=5)},
    "scope": {"workspace_id": "ws-b"},
}


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("mismatch", sorted(_MISMATCHES))
def test_comparability_mismatch_fails_closed_before_dispatch(
    tmp_path: Path, width: int, nodes: int, mismatch: str
) -> None:
    probe = _runner(tmp_path, width)
    _run(probe, [_request("baseline", nodes)])
    dispatched, reserved = len(probe.port.requests), list(probe.accounting.reserved_ids)

    arms = _arms(nodes)
    arms[1] = replace(arms[1], **_MISMATCHES[mismatch])
    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, arms)

    assert stopped.value.reason == "comparability_mismatch"
    # The valid sibling of the same batch is not dispatched either, and nothing was reserved.
    assert len(probe.port.requests) == dispatched
    assert probe.accounting.reserved_ids == reserved


@pytest.mark.parametrize("width", WIDTHS)
def test_comparable_arms_pass_the_same_binding(tmp_path: Path, width: int) -> None:
    probe = _runner(tmp_path, width)
    _run(probe, [_request("baseline", 1)])

    outcomes = _run(probe, _arms(4))

    assert len(outcomes) == 2


@pytest.mark.parametrize("width", WIDTHS)
def test_duplicate_arm_identity_is_refused_before_dispatch(tmp_path: Path, width: int) -> None:
    probe = _runner(tmp_path, width)

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, [_request("same", 1), _request("same", 2)])

    assert (stopped.value.reason, stopped.value.detail) == ("comparability_mismatch", "arm_identity")
    assert probe.port.requests == []


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_every_arm_has_a_distinct_root_and_its_own_grant(tmp_path: Path, width: int, nodes: int) -> None:
    probe = _runner(tmp_path, width)

    outcomes = _run(probe, [_request(f"arm-{index}", nodes) for index in range(4)])

    assert len({item.execution_id for item in outcomes}) == 4
    assert len(set(probe.runner.execution_ids)) == 4
    grants = [item.admitted_run_budget for item in probe.port.requests]
    assert len({id(item) for item in grants}) == 4
    assert len({item.max_total_tokens for item in grants}) == 1
    assert len(set(probe.accounting.reserved_ids)) == 4


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_shared_root_identity_is_refused(tmp_path: Path, width: int, nodes: int) -> None:
    probe = _runner(tmp_path, width, port=_Port(_Trace(), shared_id=mint_execution_id()))

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(nodes))

    assert stopped.value.reason in {"trial_isolation_violated"}
    with pytest.raises(AdasTrialStopped):
        _run(probe, [_request("later", nodes)])


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_parallel_reservations_never_exceed_the_search_limit(tmp_path: Path, width: int, nodes: int) -> None:
    probe = _runner(tmp_path, width, max_executions=4)

    _run(probe, [_request(f"arm-{index}", nodes) for index in range(4)])

    assert probe.port.peak == width
    assert 0 < probe.accounting.peak_reserved <= 400.0
    assert probe.accounting.peak_reserved <= width * probe.runner.envelope.tokens

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, [_request("one-too-many", nodes)])
    assert stopped.value.reason == "admission_rejected_budget"
    assert len(probe.port.requests) == 4


@pytest.mark.parametrize("nodes", NODES)
def test_batch_that_does_not_fit_the_canonical_pool_is_rejected_whole(tmp_path: Path, nodes: int) -> None:
    # The pool holds one arm envelope (100) but not two.
    sequential = _runner(tmp_path / "seq", 1, available=150) if (tmp_path / "seq").mkdir() is None else None
    parallel = _runner(tmp_path / "par", 2, available=150) if (tmp_path / "par").mkdir() is None else None
    assert sequential is not None and parallel is not None

    _run(sequential, _arms(nodes, 1))
    with pytest.raises(AdasTrialStopped) as stopped:
        _run(parallel, _arms(nodes))

    assert stopped.value.reason == "admission_rejected_budget"
    assert parallel.port.requests == []
    assert parallel.accounting.reserved_ids == []


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_only_trial_execution_runs_in_parallel(tmp_path: Path, width: int, nodes: int) -> None:
    probe = _runner(tmp_path, width)

    _run(probe, [_request(f"arm-{index}", nodes) for index in range(4)])

    accounting_events = probe.trace.events
    assert accounting_events
    # Reservation, settlement and ledger consumption never overlap a running trial.
    assert all(in_flight == 0 for _, _, in_flight in accounting_events)
    # Reconciliation is serial and in request order.
    settled = [name for kind, name, _ in accounting_events if kind == "settle"]
    assert settled == [f"run-probe:arm-{index}" for index in range(4)]
    assert [kind for kind, _, _ in accounting_events].count("consume") == 4


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_one_unknown_accounting_arm_blocks_further_admission(tmp_path: Path, width: int, nodes: int) -> None:
    probe = _runner(tmp_path, width, port=_Port(_Trace(), unknown_first_candidate=True))

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(nodes))
    dispatched = len(probe.port.requests)
    reserved = list(probe.accounting.reserved_ids)
    with pytest.raises(AdasTrialStopped) as blocked:
        _run(probe, [_request("later", nodes)])

    assert stopped.value.reason == "accounting_incomplete"
    assert blocked.value.reason == "accounting_incomplete"
    assert len(probe.port.requests) == dispatched
    assert probe.accounting.reserved_ids == reserved
    assert probe.runner.tokens_unknown is True
    # The unknown arm's reference is kept.
    assert len(probe.runner.execution_ids) == dispatched


@pytest.mark.parametrize("width", WIDTHS)
def test_cancellation_before_dispatch_dispatches_nothing(tmp_path: Path, width: int) -> None:
    probe = _runner(tmp_path, width)
    probe.cancelled[0] = True

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(1))

    assert stopped.value.reason == "cancelled"
    assert probe.port.requests == []
    assert probe.accounting.reserved_ids == []


@pytest.mark.parametrize("width", WIDTHS)
def test_expired_deadline_dispatches_nothing_new(tmp_path: Path, width: int) -> None:
    now = [datetime.now(UTC)]
    probe = _runner(tmp_path, width, clock=lambda: now[0])
    _run(probe, [_request("baseline", 1)])
    now[0] += timedelta(hours=2)

    with pytest.raises(AdasTrialStopped) as stopped:
        _run(probe, _arms(2))

    assert stopped.value.reason == "admission_rejected_deadline"
    assert len(probe.port.requests) == 1
    assert len(probe.runner.execution_ids) == 1


# --------------------------------------------------------------- search level


@dataclass
class _Search:
    controller: W2DesignSearchController
    objective: W2AgentDesignObjective
    port: _Port
    accounting: _TrackedAccounting
    trace: _Trace
    archive: InMemoryAgentDesignArchive
    profiles: InMemoryProfileVersionStore


def _search(
    tmp_path: Path,
    width: int,
    nodes: int,
    *,
    strategy: Any = None,
    limits: dict[str, object] | None = None,
    port_options: dict[str, Any] | None = None,
    **controller_options: Any,
) -> _Search:
    trace = _Trace()
    port = _Port(trace, baseline_nodes=nodes, **(port_options or {}))
    profiles = InMemoryProfileVersionStore()
    base = w2_objective(profiles, max_parallel_nodes=nodes).model_dump()
    base["dataset_content_digest"] = LAB_DATASET_DIGEST
    base["aggregate_limits"]["max_parallel_trials"] = width
    base["aggregate_limits"].update(limits or {})
    objective = W2AgentDesignObjective.model_validate(base)
    accounting = _TrackedAccounting(tmp_path / "accounting.db", trace)
    archive = InMemoryAgentDesignArchive()
    controller = W2DesignSearchController(
        settings=lab_w2_settings(tmp_path),
        archive=archive,
        store=InMemoryW2Store(),
        static_gate=AgentStaticGate(profiles),
        strategy=strategy or RuleBasedW2VariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        ledger=_TracedLedger(trace),
        accounting=accounting,
        cost_bound=fixture_cost_bound(),
        task_input=controller_options.pop("task_input", LAB_TASK_INPUT),
        admission_context=lab_admission(),
        **controller_options,
    )
    return _Search(controller, objective, port, accounting, trace, archive, profiles)


def _go(search: _Search) -> W2SearchResult:
    return asyncio.run(search.controller.run(search.objective))


def _evidence(search: _Search, result: W2SearchResult) -> dict[str, Any]:
    """Everything the search produced except timing and per-run random identities."""
    digests = {item.candidate_id: item.configuration_digest for item in result.candidates}
    return {
        "status": result.status,
        "stop_reason": result.stop_reason,
        "outcome": result.selection_outcome,
        "selected": digests.get(result.selected_candidate_id or ""),
        "accounting": result.resource_accounting.model_dump(),
        "candidates": sorted(
            (item.configuration_digest, item.composite, item.outcome, item.utility_delta, item.gate_rule_ids)
            for item in result.candidates
        ),
        "dispatched": sorted(
            (str(item.merge_strategy), item.max_parallel_nodes, item.admitted_run_budget.max_total_tokens)
            for item in search.port.requests
        ),
        "distinct_roots": len(set(result.execution_ids)) == len(result.execution_ids),
    }


@pytest.mark.parametrize("nodes", NODES)
def test_sequential_and_parallel_searches_produce_equivalent_evidence(tmp_path: Path, nodes: int) -> None:
    evidence = []
    for width in WIDTHS:
        (tmp_path / str(width)).mkdir()
        search = _search(tmp_path / str(width), width, nodes)
        result = _go(search)
        assert result.status == "completed"
        assert search.port.peak == width
        assert len(result.execution_ids) == 4
        evidence.append(_evidence(search, result))

    assert evidence[0] == evidence[1]
    assert evidence[0]["stop_reason"] == "composite_verified"


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_search_arms_are_isolated_and_reservations_stay_inside_the_limit(
    tmp_path: Path, width: int, nodes: int
) -> None:
    search = _search(tmp_path, width, nodes)

    result = _go(search)

    assert len(set(result.execution_ids)) == 4
    assert len(set(search.accounting.reserved_ids)) == 4
    assert search.accounting.peak_reserved <= search.objective.aggregate_limits.aggregate_token_allowance
    assert result.resource_accounting.root_executions_consumed == 4
    assert all(in_flight == 0 for _, _, in_flight in search.trace.events)


class _TamperedStrategy:
    """Proposes the rule-based drafts, with the first ``tamper`` of them violating the static gate."""

    def __init__(self, tamper: int) -> None:
        self._tamper = tamper

    def propose(
        self,
        *,
        objective: W2AgentDesignObjective,
        search_run_id: str,
        baseline_merge_strategy: MergeStrategy,
        baseline_max_parallel_nodes: int | None,
        context: AgentDesignContext,
    ) -> tuple[W2AgentCandidateDraft, ...]:
        drafts = RuleBasedW2VariantStrategy().propose(
            objective=objective,
            search_run_id=search_run_id,
            baseline_merge_strategy=baseline_merge_strategy,
            baseline_max_parallel_nodes=baseline_max_parallel_nodes,
            context=context,
        )
        bad = "0" * 64
        return tuple(
            draft.model_copy(update={"candidate_configuration_digest": bad}) if index < self._tamper else draft
            for index, draft in enumerate(drafts)
        )


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_repeated_gate_failure_stops_the_search(tmp_path: Path, width: int, nodes: int) -> None:
    search = _search(tmp_path, width, nodes, strategy=_TamperedStrategy(2))

    result = _go(search)

    assert result.stop_reason == "repeated_gate_failure"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert [item.label for item in search.port.requests] == ["baseline"]
    assert all(item.gate_rule_ids for item in result.candidates)


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_one_gate_failure_does_not_stop_the_search(tmp_path: Path, width: int, nodes: int) -> None:
    search = _search(tmp_path, width, nodes, strategy=_TamperedStrategy(1))

    result = _go(search)

    assert result.stop_reason != "repeated_gate_failure"
    assert [item.label for item in search.port.requests].count("baseline") == 1
    assert len(search.port.requests) == 2


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_search_comparability_mismatch_fails_closed_before_dispatch(tmp_path: Path, width: int, nodes: int) -> None:
    # A task input that is not the one the dataset scenarios dispatch.
    task_search = (
        _search(tmp_path / "task", width, nodes, task_input="another task") if _mk(tmp_path / "task") else None
    )
    assert task_search is not None
    task_result = _go(task_search)
    # A dataset whose digest is not the objective's.
    dataset_search = _search(_mk(tmp_path / "data"), width, nodes)
    objective = dataset_search.objective.model_copy(update={"dataset_content_digest": "c" * 64})
    dataset_result = asyncio.run(dataset_search.controller.run(objective))

    assert task_result.status == dataset_result.status == "failed"
    assert task_result.stop_reason == dataset_result.stop_reason == "evaluation_dataset_rejected"
    assert task_search.port.requests == []
    assert dataset_search.port.requests == []
    assert task_search.accounting.reserved_ids == []


def _mk(path: Path) -> Path:
    path.mkdir()
    return path


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_search_with_one_unknown_accounting_arm_admits_nothing_more(tmp_path: Path, width: int, nodes: int) -> None:
    search = _search(tmp_path, width, nodes, port_options={"unknown_first_candidate": True})

    result = _go(search)

    assert result.stop_reason == "accounting_incomplete"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.resource_accounting.tokens_consumed is None
    # Baseline plus the first batch only: the second candidate arm waits behind a sequential
    # unknown arm, a parallel batch is already in flight, and no composite is ever dispatched.
    assert len(search.port.requests) == (2 if width == 1 else 3)
    assert search.accounting.reserved_ids == [f"{result.search_run_id}:{item.label}" for item in search.port.requests]
    assert len(result.execution_ids) == len(search.port.requests)


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_search_cancellation_keeps_dispatched_references_and_dispatches_nothing_new(
    tmp_path: Path, width: int, nodes: int
) -> None:
    holder: list[_Search] = []

    def cancel_on_first_candidate(request: AdasRootExecutionRequest) -> None:
        if request.label != "baseline":
            holder[0].controller.request_cancel()

    search = _search(tmp_path, width, nodes, port_options={"on_dispatch": cancel_on_first_candidate})
    holder.append(search)

    result = _go(search)

    assert result.status == "cancelled"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    # Baseline and the candidate batch that was already admitted; nothing after the cancel.
    assert len(search.port.requests) == (2 if width == 1 else 3)
    assert len(result.execution_ids) == len(search.port.requests)
    # Cancel is checked before composition: no composite is built, stored or archived.
    assert not any(item.composite for item in result.candidates)


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_search_deadline_stops_dispatch_and_keeps_references(tmp_path: Path, width: int, nodes: int) -> None:
    holder: list[_Search] = []
    jump = [False]

    def clock() -> datetime:
        late = timedelta(days=1) if jump[0] else timedelta()
        return datetime.now(UTC) + late

    def deadline_after_first_candidate(request: AdasRootExecutionRequest) -> None:
        if request.label != "baseline":
            jump[0] = True

    search = _search(tmp_path, width, nodes, port_options={"on_dispatch": deadline_after_first_candidate}, clock=clock)
    holder.append(search)

    result = _go(search)

    assert result.stop_reason == "admission_rejected_deadline"
    assert len(search.port.requests) == (2 if width == 1 else 3)
    assert len(result.execution_ids) == len(search.port.requests)


@pytest.mark.parametrize("width", WIDTHS)
def test_cancelled_before_start_dispatches_nothing(tmp_path: Path, width: int) -> None:
    search = _search(tmp_path, width, 2)
    search.controller.request_cancel()

    result = _go(search)

    assert result.status == "cancelled"
    assert search.port.requests == []
    assert result.execution_ids == ()


def test_trial_width_above_the_cap_is_refused(tmp_path: Path) -> None:
    for width in (0, 3, 4):
        with pytest.raises(ValueError, match="trial width"):
            _runner(_mk(tmp_path / f"w{width}"), width)


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_every_search_arm_carries_the_resolved_model_settings_digest(tmp_path: Path, width: int, nodes: int) -> None:
    search = _search(tmp_path, width, nodes)

    _go(search)

    digests = {item.model_settings_digest for item in search.port.requests}
    assert len(search.port.requests) == 4
    assert len(digests) == 1
    assert None not in digests


@pytest.mark.parametrize("nodes", NODES)
@pytest.mark.parametrize("width", WIDTHS)
def test_search_arm_with_different_resolved_model_settings_fails_closed_before_dispatch(
    tmp_path: Path, width: int, nodes: int
) -> None:
    holder: list[_Search] = []

    def change_settings_during_baseline(request: AdasRootExecutionRequest) -> None:
        # The resolved baseline settings change after the baseline arm was bound.
        record = holder[0].profiles.get("baseline-w2")
        assert record is not None
        record.artifact_payload["model"] = "other-model"

    search = _search(tmp_path, width, nodes, port_options={"on_dispatch": change_settings_during_baseline})
    holder.append(search)

    result = _go(search)

    assert result.status == "failed"
    assert result.stop_reason == "comparability_mismatch"
    assert result.detail == "model_settings"
    assert [item.label for item in search.port.requests] == ["baseline"]
    assert len(search.accounting.reserved_ids) == 1
