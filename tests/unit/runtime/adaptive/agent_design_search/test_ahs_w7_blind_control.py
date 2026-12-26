# © Artur Czarnecki. All rights reserved.

"""AHS-W7 blind control: seeded uniform draw, no diagnosis or experience, the shared W2 path."""

from __future__ import annotations

import asyncio
import inspect
from collections import Counter
from pathlib import Path

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import W2AgentDesignObjective
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import (
    BlindControlRefused,
    BlindUniformW2Strategy,
    w2_blind_draw,
    w2_blind_population,
    w2_configuration_label,
)
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController, W2RecallingStrategy
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store, W2SearchResult
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore

from .cost_bound import fixture_cost_bound
from .lab_eval import LAB_DATASET_DIGEST, LAB_MARKERS, LAB_TASK_INPUT, lab_admission, lab_evaluator
from .test_search_controller import AdasLabBudgetLedger
from .test_static_gate import w2_objective
from .test_strategies import w2_context
from .w2_settings_fixture import lab_w2_settings


def _lab() -> ExperienceEnvironment:
    return ExperienceEnvironment.LAB


def _strategy(seed: int = 101) -> BlindUniformW2Strategy:
    return BlindUniformW2Strategy(seed=seed, environment=_lab)


def _objective(profiles: InMemoryProfileVersionStore | None = None, **options: object) -> W2AgentDesignObjective:
    base = w2_objective(profiles or InMemoryProfileVersionStore(), **options).model_dump()
    base["dataset_content_digest"] = LAB_DATASET_DIGEST
    return W2AgentDesignObjective.model_validate(base)


def _population(objective: W2AgentDesignObjective) -> tuple[tuple[MergeStrategy, int | None], ...]:
    return w2_blind_population(objective, MergeStrategy.LAST_WINS, None)


def _propose(objective: W2AgentDesignObjective, seed: int = 101):
    return _strategy(seed).propose(
        objective=objective,
        search_run_id="run-w2",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        baseline_max_parallel_nodes=None,
        context=w2_context(objective),
    )


def test_population_is_every_admitted_configuration_except_the_baseline() -> None:
    objective = _objective()
    population = _population(objective)

    assert (MergeStrategy.LAST_WINS, None) not in population
    merges = {MergeStrategy.LAST_WINS, *objective.allowed_merge_strategies}
    widths = {None, *objective.allowed_max_parallel_nodes}
    assert len(population) == len(merges) * len(widths) - 1
    assert len(set(population)) == len(population)


def test_population_stays_inside_the_admitted_surface() -> None:
    population = _population(_objective(surfaces=("merge_strategy",)))

    assert population == ((MergeStrategy.CONCAT, None),)


def test_draw_is_reproducible_without_replacement_and_seed_dependent() -> None:
    population = _population(_objective())

    first = w2_blind_draw(population, seed=101, count=3)
    assert first == w2_blind_draw(tuple(reversed(population)), seed=101, count=3)
    assert len(set(first)) == 3
    assert len({w2_blind_draw(population, seed=seed, count=3) for seed in range(20)}) > 1


def test_draw_is_uniform_over_the_population() -> None:
    population = _population(_objective())
    seeds = 4000

    seen = Counter(item for seed in range(seeds) for item in w2_blind_draw(population, seed=seed, count=3))

    expected = seeds * 3 / len(population)
    assert set(seen) == set(population)
    assert all(abs(count - expected) < expected * 0.08 for count in seen.values())


def test_drafts_record_the_seed_population_and_draw() -> None:
    objective = _objective()
    drafts = _propose(objective)

    labels = tuple(w2_configuration_label(item) for item in _population(objective))
    drawn = w2_blind_draw(_population(objective), seed=101, count=3)
    assert [draft.blind_draw.position for draft in drafts] == [0, 1, 2]
    for draft, (merge, width) in zip(drafts, drawn, strict=True):
        assert draft.blind_draw.seed == 101
        assert draft.blind_draw.population == labels
        replaced = {
            delta.admitted_field: delta.replacement_value
            for delta in (draft.configuration_delta, draft.additional_delta)
            if delta is not None
        }
        assert replaced.get("merge_strategy", "last_wins") == merge.value
        assert replaced.get("max_parallel_nodes") == width


def test_propose_takes_no_diagnosis_probe_history_or_experience() -> None:
    parameters = set(inspect.signature(BlindUniformW2Strategy.propose).parameters) - {"self"}

    assert parameters == {
        "objective",
        "search_run_id",
        "baseline_merge_strategy",
        "baseline_max_parallel_nodes",
        "context",
    }
    assert not isinstance(_strategy(), W2RecallingStrategy)


def test_refused_outside_the_lab() -> None:
    with pytest.raises(BlindControlRefused):
        BlindUniformW2Strategy(seed=1, environment=lambda: ExperienceEnvironment.PRODUCTION)


class _Port:
    """A changed configuration adds the marker the baseline lacks."""

    def __init__(self) -> None:
        self.requests: list[AdasRootExecutionRequest] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        from intergrax.contracts.execution_identity import mint_execution_id

        self.requests.append(request)
        changed = request.merge_strategy is MergeStrategy.CONCAT or request.max_parallel_nodes is not None
        return AdasRootExecutionOutcome(
            execution_id=mint_execution_id(),
            final_response=" ".join(LAB_MARKERS if changed else LAB_MARKERS[:1]),
            effective_merge_strategy=request.merge_strategy,
            effective_max_parallel_nodes=request.max_parallel_nodes,
            tokens_consumed=10.0,
            monetary_consumed=0.0,
            succeeded=True,
        )


def _search(tmp_path: Path, seed: int) -> tuple[W2SearchResult, _Port, InMemoryAgentDesignArchive]:
    profiles = InMemoryProfileVersionStore()
    objective = _objective(profiles)
    port = _Port()
    archive = InMemoryAgentDesignArchive()
    controller = W2DesignSearchController(
        settings=lab_w2_settings(tmp_path),
        archive=archive,
        store=InMemoryW2Store(),
        static_gate=AgentStaticGate(profiles),
        strategy=_strategy(seed),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        ledger=AdasLabBudgetLedger(),
        accounting=SQLiteAdasAggregateAccounting(tmp_path / "accounting.db"),
        cost_bound=fixture_cost_bound(),
        task_input=LAB_TASK_INPUT,
        admission_context=lab_admission(),
    )
    return asyncio.run(controller.run(objective)), port, archive


def test_the_draw_goes_through_the_shared_gate_budget_and_selection(tmp_path: Path) -> None:
    result, port, archive = _search(tmp_path, 101)

    assert result.status == "completed"
    # Baseline plus the same candidate count as the adaptive arm; no composite on top.
    assert len(port.requests) == 4
    assert result.resource_accounting.root_executions_consumed == 4
    assert len(result.candidates) == 3
    assert not any(item.composite for item in result.candidates)
    assert result.stop_reason.startswith("composite_skipped:blind_control")
    for verdict in result.candidates:
        record = archive.get_latest_candidate_snapshot(
            verdict.candidate_id, tenant_id=result.tenant_id, workspace_id=result.workspace_id
        )
        assert record.static_gate_result is not None
        assert record.agent_contract_snapshot["blind_draw"]["seed"] == 101
