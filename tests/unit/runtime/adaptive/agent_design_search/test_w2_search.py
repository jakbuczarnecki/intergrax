# © Artur Czarnecki. All rights reserved.

"""W2 propose-probe-compose: positive witness, fail-closed paths, composition and lineage."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchiveError,
    InMemoryAgentDesignArchive,
)
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    AdasProductionExecution,
    CanonicalAdasRootExecutionAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.composition import (
    CompositionRejected,
    W2EvaluatedParent,
    compose_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    SearchSelectionOutcome,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasAdmissionContext
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedW2VariantStrategy
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
from intergrax.runtime.adaptive.agent_design_search.w2_store import (
    InMemoryW2Store,
    SQLiteW2Store,
    W2SearchResult,
)
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from tests.unit.runtime.adaptive.agent_design_search.test_strategies import w2_context
from tests.unit.runtime.adaptive.agent_design_search.w2_settings_fixture import lab_w2_settings

from .cost_bound import fixture_cost_bound
from .lab_eval import LAB_DATASET_DIGEST, LAB_MARKERS, LAB_TASK_INPUT, lab_admission, lab_evaluator
from .root_port_seam import accept_seam_ports, seam_root_execution_port
from .test_search_controller import AdasLabBudgetLedger
from .test_static_gate import w2_objective


@dataclass
class _Port:
    """Both admitted changes add the missing marker; the baseline lacks it."""

    tokens: float | None = 10.0
    ignore_width: bool = False
    shared_id: str | None = None
    regress_composite: bool = False
    on_dispatch: Any = None
    requests: list[AdasRootExecutionRequest] = field(default_factory=list)
    in_flight: int = 0
    peak: int = 0

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        self.requests.append(request)
        if self.on_dispatch is not None:
            self.on_dispatch(request)
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        await asyncio.sleep(0)
        self.in_flight -= 1
        concat = request.merge_strategy is MergeStrategy.CONCAT
        width = request.max_parallel_nodes
        better = concat or width is not None
        if self.regress_composite and concat and width is not None:
            better = False
        return AdasRootExecutionOutcome(
            execution_id=self.shared_id or mint_execution_id(),
            final_response=" ".join(LAB_MARKERS if better else LAB_MARKERS[:1]),
            effective_merge_strategy=request.merge_strategy,
            effective_max_parallel_nodes=None if self.ignore_width else width,
            tokens_consumed=self.tokens,
            monetary_consumed=0.0,
            succeeded=True,
        )


@dataclass
class _Lab:
    controller: W2DesignSearchController
    objective: W2AgentDesignObjective
    archive: InMemoryAgentDesignArchive
    store: InMemoryW2Store
    gate: AgentStaticGate


def _lab(
    tmp_path: Path,
    port: _Port,
    *,
    limits: dict[str, object] | None = None,
    store: InMemoryW2Store | None = None,
    admission: AdasAdmissionContext | None = None,
    ledger: AdasLabBudgetLedger | None = None,
    **controller_options: Any,
) -> _Lab:
    profiles = InMemoryProfileVersionStore()
    base = w2_objective(profiles).model_dump()
    base["dataset_content_digest"] = LAB_DATASET_DIGEST
    base["aggregate_limits"].update(limits or {})
    objective = W2AgentDesignObjective.model_validate(base)
    archive = InMemoryAgentDesignArchive()
    store = store or InMemoryW2Store()
    gate = AgentStaticGate(profiles)
    controller = W2DesignSearchController(
        settings=controller_options.pop("settings", None) or lab_w2_settings(tmp_path),
        archive=archive,
        store=store,
        static_gate=gate,
        strategy=controller_options.pop("strategy", None) or RuleBasedW2VariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=controller_options.pop("evaluator", None) or lab_evaluator(),
        ledger=ledger or AdasLabBudgetLedger(),
        accounting=controller_options.pop("accounting", None)
        or SQLiteAdasAggregateAccounting(tmp_path / "accounting.db"),
        cost_bound=fixture_cost_bound(),
        task_input=LAB_TASK_INPUT,
        admission_context=admission or lab_admission(),
        **controller_options,
    )
    return _Lab(controller, objective, archive, store, gate)


def _run(lab: _Lab) -> W2SearchResult:
    return asyncio.run(lab.controller.run(lab.objective))


def test_propose_probe_compose_select_survives_restart(tmp_path: Path) -> None:
    port = _Port()
    lab = _lab(tmp_path, port, store=SQLiteW2Store(tmp_path / "w2.db"))

    result = _run(lab)

    assert result.status == "completed"
    assert result.stop_reason == "composite_verified"
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.resource_accounting.root_executions_consumed == 4
    assert result.resource_accounting.tokens_consumed == 40.0
    assert len(set(result.execution_ids)) == 4
    assert port.peak == 2
    assert len({item.admitted_run_budget.max_total_tokens for item in port.requests}) == 1
    composite = next(item for item in result.candidates if item.composite)
    assert composite.evaluation is not None
    assert composite.evaluation.candidate_id == composite.candidate_id

    restarted = SQLiteW2Store(tmp_path / "w2.db")
    scope = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
    assert restarted.get_search_result(result.search_run_id, **scope) == result
    lineage = restarted.get_composite(composite.candidate_id, **scope)
    assert lineage is not None
    assert len(set(lineage.parent_candidate_ids)) == 2
    foreign = {"tenant_id": "tenant-b", "workspace_id": "ws-a"}
    assert restarted.get_composite(composite.candidate_id, **foreign) is None
    assert restarted.get_search_result(result.search_run_id, **foreign) is None


def test_sequential_and_parallel_evidence_is_equivalent(tmp_path: Path) -> None:
    verdicts = []
    for width in (1, 2):
        port = _Port()
        (tmp_path / f"{width}").mkdir()
        lab = _lab(tmp_path / f"{width}", port, limits={"max_parallel_trials": width})
        result = _run(lab)
        assert port.peak == width
        verdicts.append([(item.configuration_digest, item.outcome, item.utility_delta) for item in result.candidates])
    assert verdicts[0] == verdicts[1]


@pytest.mark.parametrize(
    ("port", "reason"),
    [
        (_Port(tokens=None), "accounting_incomplete"),
        (_Port(tokens=1_000_000.0), "accounting_incomplete"),
        (_Port(shared_id=mint_execution_id()), "trial_isolation_violated"),
    ],
)
def test_untrustworthy_trials_stop_and_abstain(tmp_path: Path, port: _Port, reason: str) -> None:
    result = _run(_lab(tmp_path, port))

    assert result.stop_reason == reason
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.selected_candidate_id is None


def test_delta_that_does_not_reach_the_trial_is_not_evidence(tmp_path: Path) -> None:
    result = _run(_lab(tmp_path, _Port(ignore_width=True)))

    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN


def test_cancel_stops_dispatch_and_keeps_references(tmp_path: Path) -> None:
    port = _Port()
    lab = _lab(tmp_path, port)
    port.on_dispatch = lambda _request: lab.controller.request_cancel()

    result = _run(lab)

    assert result.status == "cancelled"
    assert len(port.requests) == 1
    assert len(result.execution_ids) == 1


def test_root_execution_limit_skips_the_composite(tmp_path: Path) -> None:
    port = _Port()
    result = _run(_lab(tmp_path, port, limits={"max_root_executions": 3}))

    assert result.stop_reason == "composite_skipped:search_limits"
    assert len(port.requests) == 3


def test_expired_deadline_dispatches_nothing(tmp_path: Path) -> None:
    port = _Port()
    lab = _lab(tmp_path, port, limits={"deadline_at": datetime.now(UTC) - timedelta(seconds=1)})

    result = _run(lab)

    assert result.stop_reason == "admission_rejected_deadline"
    assert port.requests == []


def test_regressing_composite_is_not_selected(tmp_path: Path) -> None:
    result = _run(_lab(tmp_path, _Port(regress_composite=True)))

    composite = next(item for item in result.candidates if item.composite)
    assert composite.outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.selected_candidate_id != composite.candidate_id


def test_foreign_scope_search_reads_and_writes_nothing(tmp_path: Path) -> None:
    port = _Port()
    admission = AdasAdmissionContext(tenant_id="tenant-b", workspace_id="ws-a")

    result = _run(_lab(tmp_path, port, admission=admission))

    assert result.detail == "scope_mismatch"
    assert port.requests == []


def _parents(lab: _Lab) -> list[W2EvaluatedParent]:
    drafts = RuleBasedW2VariantStrategy().propose(
        objective=lab.objective,
        search_run_id="run-w2",
        context=w2_context(lab.objective),
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        baseline_max_parallel_nodes=None,
    )
    source = _run(lab).candidates[0].evaluation
    assert source is not None
    return [
        W2EvaluatedParent(draft, source.model_copy(update={"candidate_id": draft.candidate_id}), 0.25)
        for draft in drafts
    ]


def _compose(lab: _Lab, parents: list[W2EvaluatedParent], **overrides: str) -> Any:
    scope = {"authoritative_tenant_id": "tenant-a", "authoritative_workspace_id": "ws-a"}
    scope.update(overrides)
    return compose_candidates(
        parents,
        objective=lab.objective,
        search_run_id="run-w2",
        static_gate=lab.gate,
        **scope,
    )


def test_composition_is_order_independent_and_rejects_bad_parents(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port())
    first, second = _parents(lab)

    assert _compose(lab, [first, second]) == _compose(lab, [second, first])
    regressed = W2EvaluatedParent(second.draft, second.evaluation, -0.1)
    unevaluated = W2EvaluatedParent(second.draft, first.evaluation, 0.25)
    for parents, overrides, rule in (
        ([first, regressed], {}, "unsupported_parent"),
        ([first, unevaluated], {}, "unevaluated_parent"),
        ([first, first], {}, "parent_count"),
        ([first, second], {"authoritative_tenant_id": "tenant-b"}, None),
    ):
        with pytest.raises(CompositionRejected) as rejected:
            _compose(lab, parents, **overrides)
        assert rule is None or rejected.value.rule_id == rule


def test_lineage_needs_archived_evaluated_parents(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port())
    composite = _compose(lab, _parents(lab))

    with pytest.raises(AgentDesignArchiveError):
        lab.store.append_composite(composite, archive=lab.archive, tenant_id="tenant-a", workspace_id="ws-a")


class _DebitLedger(AdasLabBudgetLedger):
    def __init__(self) -> None:
        self.debits: list[int] = []

    def consume_budget(self, execution_id: Any, amounts: Any) -> None:
        self.debits.append(amounts.total_tokens)


def test_every_arm_is_debited_on_the_canonical_ledger(tmp_path: Path) -> None:
    ledger = _DebitLedger()

    _run(_lab(tmp_path, _Port(), ledger=ledger))

    assert ledger.debits == [10, 10, 10, 10]


def test_task_cancellation_keeps_finished_arm_accounting(tmp_path: Path) -> None:
    hanging_started: list[AdasRootExecutionRequest] = []
    returned: list[AdasRootExecutionRequest] = []

    class _Hanging(_Port):
        async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
            if request.max_parallel_nodes is not None:
                hanging_started.append(request)
                await asyncio.Event().wait()
            outcome = await super().execute_root(request)
            returned.append(request)
            return outcome

    ledger = _DebitLedger()
    store = InMemoryW2Store()
    saved: list[W2SearchResult] = []
    store.append_search_result = saved.append  # type: ignore[method-assign]
    lab = _lab(tmp_path, _Hanging(), ledger=ledger, store=store)

    async def scenario() -> None:
        task = asyncio.ensure_future(lab.controller.run(lab.objective))

        async def one_arm_finished_and_one_hanging() -> None:
            # Baseline and one candidate arm have returned, the other arm hangs.
            while len(returned) < 2 or not hanging_started:
                assert not task.done()
                await asyncio.sleep(0)

        await asyncio.wait_for(one_arm_finished_and_one_hanging(), timeout=30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    (result,) = saved
    assert result.status == "cancelled"
    assert len(result.execution_ids) == 2
    assert ledger.debits == [10, 10]
    assert result.resource_accounting.tokens_consumed is None


def test_low_execution_limit_runs_what_fits(tmp_path: Path) -> None:
    port = _Port()

    result = _run(_lab(tmp_path, port, limits={"max_root_executions": 2}))

    assert result.status == "completed"
    assert result.stop_reason == "composite_skipped:search_limits"
    assert len(port.requests) == 2


def test_failed_candidate_does_not_hide_its_evaluated_sibling(tmp_path: Path) -> None:
    class _OneFails(_Port):
        async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
            outcome = await super().execute_root(request)
            if request.merge_strategy is MergeStrategy.CONCAT:
                return replace(outcome, succeeded=False, failure_reason="boom")
            return outcome

    result = _run(_lab(tmp_path, _OneFails()))

    assert result.stop_reason == "candidate_execution_failed"
    assert [item.evaluation is not None for item in result.candidates] == [False, True]


def test_deadline_passed_before_selection_abstains(tmp_path: Path) -> None:
    port = _Port()

    def clock() -> datetime:
        late = timedelta(days=1) if len(port.requests) == 4 else timedelta()
        return datetime.now(UTC) + late

    result = _run(_lab(tmp_path, port, clock=clock))

    assert result.stop_reason == "admission_rejected_deadline"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN


def test_lineage_rejects_parents_of_another_run(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port())
    result = _run(lab)
    composite_id = next(item.candidate_id for item in result.candidates if item.composite)
    scope = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
    stored = lab.store.get_composite(composite_id, **scope)
    assert stored is not None
    assert stored.static_gate_rule_ids

    foreign = stored.model_copy(update={"search_run_id": "run-other"})
    with pytest.raises(AgentDesignArchiveError, match="parent is not an evaluated candidate"):
        lab.store.append_composite(foreign, archive=lab.archive, **scope)


class _NeverCalledFactory:
    """Runner factory of a seam port; these tests only compose the controller and never execute."""

    supported_configuration_fields = frozenset({"merge_strategy", "max_parallel_nodes"})

    def __call__(self, _budget: object, _configuration: dict) -> Any:  # type: ignore[type-arg]
        raise AssertionError("composition must not execute")


def _w2_controller(tmp_path: Path, **execution: Any) -> W2DesignSearchController:
    profiles = InMemoryProfileVersionStore()
    return W2DesignSearchController(
        settings=lab_w2_settings(tmp_path),
        archive=InMemoryAgentDesignArchive(),
        store=InMemoryW2Store(),
        static_gate=AgentStaticGate(profiles),
        strategy=RuleBasedW2VariantStrategy(),
        evaluator=lab_evaluator(),
        ledger=AdasLabBudgetLedger(),
        accounting=SQLiteAdasAggregateAccounting(tmp_path / "accounting.db"),
        cost_bound=fixture_cost_bound(),
        task_input=LAB_TASK_INPUT,
        admission_context=lab_admission(),
        **execution,
    )


def test_w2_search_without_an_execution_path_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="an execution path is required"):
        _w2_controller(tmp_path)


def test_w2_search_with_both_execution_paths_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    accept_seam_ports(monkeypatch)
    production = AdasProductionExecution(
        seam_root_execution_port(_NeverCalledFactory()),  # type: ignore[arg-type]
        agent_id="agent-1",
        user_id="user-1",
    )
    with pytest.raises(ValueError, match="not both"):
        _w2_controller(
            tmp_path,
            experiment_bridge=AdasExperimentBridge(_Port()),
            production_execution=production,
        )


def test_w2_search_with_production_execution_builds_the_owner_port_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_seam_ports(monkeypatch)
    production = AdasProductionExecution(
        seam_root_execution_port(_NeverCalledFactory()),  # type: ignore[arg-type]
        agent_id="agent-1",
        user_id="user-1",
    )
    controller = _w2_controller(tmp_path, production_execution=production)
    bridge = controller._bridge
    assert isinstance(bridge, AdasExperimentBridge)
    assert isinstance(bridge._port, CanonicalAdasRootExecutionAdapter)


def test_w2_search_with_an_explicit_bridge_uses_that_bridge(tmp_path: Path) -> None:
    bridge = AdasExperimentBridge(_Port())
    assert _w2_controller(tmp_path, experiment_bridge=bridge)._bridge is bridge
