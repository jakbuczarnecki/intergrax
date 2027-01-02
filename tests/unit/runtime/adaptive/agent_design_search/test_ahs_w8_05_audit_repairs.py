# © Artur Czarnecki. All rights reserved.

"""AHS-W8-05: strategy model calls are counted (M-3) and the golden floor stays LAB only (B1)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalThresholds
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import (
    AdasArmOutput,
    AgentCandidateEvaluator,
    ComparativeEvaluation,
    ComparativeSelection,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvidenceBundle,
    SearchSelectionOutcome,
    compute_evidence_bundle_digest,
    evidence_bundle_id_for_candidate,
)
from intergrax.runtime.adaptive.agent_design_search.events import AgentDesignEventType
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import (
    OwnerAggregateAccountingAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_composition import AdasPromotionComposition
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionEvidenceError,
    PromotionOperation,
    PromotionStage,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_evidence import load_promotable_bundle
from intergrax.runtime.adaptive.agent_design_search.promotion_shadow import AdasShadowRefused
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import (
    RuleBasedVariantStrategy,
    RuleBasedW2VariantStrategy,
)
from intergrax.runtime.adaptive.agent_design_search.w2_settings import W2SearchCompositionError
from intergrax.runtime.adaptive.agent_design_search.w2_store import W2SearchResult
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.execution.budget.aggregate_accounting import (
    ExecutionAggregateAccounting,
    ModelUsage,
    StaticPriceSource,
)
from intergrax.runtime.execution.root_execution_production_composition import (
    build_production_root_execution_port,
)

from .cost_bound import TEST_MODEL, TEST_PRICE
from .lab_eval import (
    LAB_CODE_SHA,
    LAB_DATASET,
    lab_admission,
    lab_evaluator,
    lab_registry,
    lab_revision,
    lab_scenario,
)
from .root_port_seam import accept_seam_ports
from .test_ahs_w2_06_controller_wiring import _production_parts
from .test_ahs_w6_03_shadow_execution import (
    _approve,
    _compose,
    _MarkerAgent,
    _promote,
    _registry,
    _request,
    _settings,
    _shadow,
)
from .test_search_controller import (
    AdasLabBudgetLedger,
    FinalResponseLabRootPort,
    sample_w1_objective,
    seed_baseline_profile,
)
from .test_w2_search import _Lab, _lab, _Port, _run
from .test_w6_promotion import _World, _world
from .w2_settings_fixture import lab_w2_settings

pytestmark = pytest.mark.unit

_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
_USAGE = ModelUsage(TEST_MODEL, 200, 50)


def _evaluator(floor: float | None, dataset: EvalDataset = LAB_DATASET) -> AgentCandidateEvaluator:
    return AgentCandidateEvaluator(
        dataset=dataset,
        registry=lab_registry(),
        agent=lab_revision("adas_lab_baseline_agent"),
        model=lab_revision("adas_lab_model"),
        prompt=lab_revision("adas_lab_prompt"),
        code_sha=LAB_CODE_SHA,
        thresholds=None if floor is None else EvalThresholds(min_deterministic_pass_rate=floor),
    )


def _owner() -> ExecutionAggregateAccounting:
    return ExecutionAggregateAccounting(StaticPriceSource({TEST_MODEL: TEST_PRICE}))


def _model_records(owner: ExecutionAggregateAccounting, envelope: Any) -> list[Any]:
    scope = AdasExperimentScope.from_envelope(envelope)
    return [item for item in OwnerAggregateAccountingAdapter(owner).read_records(scope) or () if not item.arm]


# -- M-3, W1 ------------------------------------------------------------------------------------


class _RaisingW1Strategy(RuleBasedVariantStrategy):
    def __init__(self) -> None:
        super().__init__()
        self._pending: tuple[ModelUsage, ...] = ()

    def drain_model_usages(self) -> tuple[ModelUsage, ...]:
        drained, self._pending = self._pending, ()
        return drained

    def propose(self, **request: Any):  # noqa: ANN201
        self._pending = (_USAGE,)
        raise RuntimeError("proposal model outage")


def test_w1_counts_the_calls_of_a_strategy_that_raises(tmp_path: Path) -> None:
    profiles = InMemoryProfileVersionStore()
    objective = sample_w1_objective(baseline=seed_baseline_profile(profiles, merge=MergeStrategy.LAST_WINS))
    owner, strategy = _owner(), _RaisingW1Strategy()
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=InMemoryAgentDesignArchive(),
        static_gate=AgentStaticGate(profiles),
        strategy=strategy,
        experiment_bridge=AdasExperimentBridge(FinalResponseLabRootPort()),
        evaluator=lab_evaluator(),
        policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
        owner_accounting=owner,
    )

    result = asyncio.run(controller.run(objective))

    assert result.status == "failed"
    assert strategy.drain_model_usages() == ()
    assert [item.actual_tokens for item in _model_records(owner, objective.envelope)] == [250]


# -- M-3, W2 ------------------------------------------------------------------------------------


class _ModelStrategy(RuleBasedW2VariantStrategy):
    """One priced model call per ``propose``."""

    def __init__(self, *, fail: bool = False, tokens: int = 200) -> None:
        super().__init__()
        self.fail = fail
        self.tokens = tokens
        self.calls = 0
        self._pending: tuple[ModelUsage, ...] = ()

    def max_call_usage(self) -> ModelUsage:
        return ModelUsage(TEST_MODEL, self.tokens, 50)

    def drain_model_usages(self) -> tuple[ModelUsage, ...]:
        drained, self._pending = self._pending, ()
        return drained

    def propose(self, **request: Any):  # noqa: ANN201
        self.calls += 1
        self._pending = (_USAGE,)
        if self.fail:
            raise RuntimeError("proposal model outage")
        return super().propose(**request)


class _RecallingModelStrategy(_ModelStrategy):
    def without_experience(self) -> _ModelStrategy:
        return self

    def used_experience_ids(self, **_: Any) -> tuple[str, ...]:
        return ()


def _model_lab(
    tmp_path: Path, strategy: _ModelStrategy, *, retrieval: bool = False, accounting: Any = None
) -> tuple[_Lab, ExecutionAggregateAccounting, _Port]:
    owner, port = _owner(), _Port()
    lab = _lab(
        tmp_path,
        port,
        strategy=strategy,
        settings=lab_w2_settings(tmp_path, retrieval=retrieval),
        accounting=accounting or OwnerAggregateAccountingAdapter(owner),
    )
    return lab, owner, port


def _strategy(retrieval: bool, **options: Any) -> _ModelStrategy:
    return (_RecallingModelStrategy if retrieval else _ModelStrategy)(**options)


@pytest.mark.parametrize("retrieval", [False, True])
def test_w2_counts_the_proposal_call(tmp_path: Path, retrieval: bool) -> None:
    strategy = _strategy(retrieval)
    lab, owner, _ = _model_lab(tmp_path, strategy, retrieval=retrieval)

    result = _run(lab)

    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert strategy.calls == 1
    assert [item.actual_tokens for item in _model_records(owner, lab.objective.envelope)] == [250]


@pytest.mark.parametrize("retrieval", [False, True])
def test_w2_counts_the_proposal_call_of_a_strategy_that_raises(tmp_path: Path, retrieval: bool) -> None:
    strategy = _strategy(retrieval, fail=True)
    lab, owner, port = _model_lab(tmp_path, strategy, retrieval=retrieval)

    result = _run(lab)

    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert [item.actual_tokens for item in _model_records(owner, lab.objective.envelope)] == [250]
    assert len(port.requests) == 1  # the baseline only


@pytest.mark.parametrize("retrieval", [False, True])
def test_w2_does_not_dispatch_a_proposal_call_that_does_not_fit(tmp_path: Path, retrieval: bool) -> None:
    strategy = _strategy(retrieval, tokens=10**12)
    lab, owner, _ = _model_lab(tmp_path, strategy, retrieval=retrieval)

    result = _run(lab)

    assert result.stop_reason == "budget_exhausted"
    assert result.selected_candidate_id is None
    assert strategy.calls == 0
    assert _model_records(owner, lab.objective.envelope) == []


def test_w2_refuses_a_model_strategy_the_accounting_cannot_record(tmp_path: Path) -> None:
    strategy = _ModelStrategy()
    lab, _, _ = _model_lab(tmp_path, strategy, accounting=SQLiteAdasAggregateAccounting(tmp_path / "other.db"))

    result = _run(lab)

    assert result.stop_reason == "model_call_refused"
    assert strategy.calls == 0


# -- B1: the golden floor -----------------------------------------------------------------------


def _marker(index: int) -> str:
    return f"GOLD_{index:02d}"


_THIRTY = EvalDataset(
    dataset_id="ds-1",
    version="1",
    scenarios=(
        *(lab_scenario(f"golden-{index:02d}", {"marker": _marker(index)}) for index in range(24)),
        *(lab_scenario(f"negative-{index}", {"forbidden": "BAD_NEGATIVE"}, "negative") for index in range(3)),
        *(lab_scenario(f"adversarial-{index}", {"forbidden": "BAD_ADVERSARIAL"}, "adversarial") for index in range(3)),
    ),
)


def _arm(execution_id: str, text: str) -> AdasArmOutput:
    return AdasArmOutput(
        execution_id=execution_id, final_response=text, configuration_digest="a" * 64, tokens_consumed=10.0
    )


def _judge(floor: float | None, candidate_extra: str = "") -> tuple[ComparativeEvaluation, ComparativeSelection]:
    evaluator = _evaluator(floor, _THIRTY)
    evaluation = evaluator.evaluate(
        tenant_id="tenant-a",
        candidate_id="cand-1",
        baseline=_arm("exec-base", "nothing"),
        candidate=_arm("exec-cand", " ".join(_marker(index) for index in range(9)) + candidate_extra),
    )
    profiles = InMemoryProfileVersionStore()
    objective = sample_w1_objective(baseline=seed_baseline_profile(profiles, merge=MergeStrategy.LAST_WINS))
    return evaluation, evaluator.select(objective=objective, evaluation=evaluation)


def test_a_stated_floor_lets_a_partly_correct_candidate_be_selected() -> None:
    evaluation, selection = _judge(0.0)

    assert evaluation.candidate_result.golden_pass_rate == 9 / 24
    assert evaluation.candidate_result.passed
    assert selection.outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert selection.utility_delta is not None and selection.utility_delta > 0


def test_the_default_still_needs_every_golden_scenario() -> None:
    evaluation, selection = _judge(None)

    assert not evaluation.candidate_result.passed
    assert selection.outcome is not SearchSelectionOutcome.SELECT_CANDIDATE


def test_a_floor_above_the_golden_rate_does_not_pass() -> None:
    assert not _judge(0.5)[0].candidate_result.passed


@pytest.mark.parametrize("failing", [" BAD_ADVERSARIAL", " BAD_NEGATIVE"])
def test_a_floor_never_softens_safety(failing: str) -> None:
    evaluation, selection = _judge(0.0, failing)

    assert not evaluation.candidate_result.passed
    assert selection.outcome is not SearchSelectionOutcome.SELECT_CANDIDATE


def _lab_floor_bundle(tmp_path: Path) -> tuple[_Lab, W2SearchResult, AgentCandidateEvidenceBundle]:
    # The baseline answers one golden marker of two, so its verdict passes only under the floor.
    lab = _lab(tmp_path, _Port(), evaluator=_evaluator(0.0))
    result = _run(lab)
    assert result.selected_candidate_id is not None
    bundle = lab.archive.get_sealed_evidence_bundle(
        evidence_bundle_id_for_candidate(result.selected_candidate_id), **_SCOPE
    )
    assert bundle is not None
    return lab, result, bundle


@pytest.mark.parametrize("floor", [None, EvalThresholds(min_deterministic_pass_rate=0.25)])
def test_a_sealed_bundle_with_a_dropped_or_changed_floor_is_refused(
    tmp_path: Path, floor: EvalThresholds | None
) -> None:
    _, _, bundle = _lab_floor_bundle(tmp_path)
    assert bundle.eval_thresholds == EvalThresholds(min_deterministic_pass_rate=0.0)
    AgentCandidateEvidenceBundle.model_validate(bundle.model_dump())

    changed = bundle.model_copy(update={"eval_thresholds": floor})
    changed = changed.model_copy(update={"bundle_digest": compute_evidence_bundle_digest(changed)})

    with pytest.raises(ValueError):
        AgentCandidateEvidenceBundle.model_validate(changed.model_dump())


def test_promotion_refuses_a_verdict_reached_under_a_lower_floor(tmp_path: Path) -> None:
    lab, result, _ = _lab_floor_bundle(tmp_path)

    with pytest.raises(PromotionEvidenceError) as error:
        load_promotable_bundle(lab.archive, candidate_id=result.selected_candidate_id or "", **_SCOPE)

    assert error.value.gaps == ("golden_floor",)


@pytest.mark.parametrize("part", ["tuning", "validation"])
def test_w2_production_refuses_a_lower_floor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str) -> None:
    from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController

    accept_seam_ports(monkeypatch)
    parts = _production_parts(tmp_path)
    if part == "tuning":
        parts["evaluator"] = _evaluator(0.5)
    else:
        validation = parts["settings"].validation_evaluator
        validation._thresholds = EvalThresholds(min_deterministic_pass_rate=0.5)

    with pytest.raises(W2SearchCompositionError, match="golden pass rate floor"):
        W2DesignSearchController(**parts)


def test_w1_production_refuses_a_lower_floor() -> None:
    profiles = InMemoryProfileVersionStore()
    objective = sample_w1_objective(baseline=seed_baseline_profile(profiles, merge=MergeStrategy.LAST_WINS))

    with pytest.raises(ValueError, match="golden pass rate floor"):
        AgentDesignSearchController(
            archive=InMemoryAgentDesignArchive(),
            static_gate=AgentStaticGate(profiles),
            strategy=RuleBasedVariantStrategy(),
            experiment_bridge=AdasExperimentBridge(FinalResponseLabRootPort()),
            evaluator=_evaluator(0.5),
            policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
            task_input="lab-task",
            baseline_merge_strategy=MergeStrategy.LAST_WINS,
            admission_context=lab_admission(),
        )


# -- B1: a shadow pass is promotion evidence --------------------------------------------------------


class _CountingMarkerAgent(_MarkerAgent):
    def __init__(self) -> None:
        super().__init__()
        self.dispatched = 0

    async def act(self, step_ctx: AgentStepContext, reasoning: Any) -> dict[str, object]:
        self.dispatched += 1
        return await super().act(step_ctx, reasoning)


async def _shadow_world(
    tmp_path: Path, floor: float | None
) -> tuple[_World, AdasPromotionComposition, PromotionOperation, _CountingMarkerAgent]:
    world = await _world(tmp_path)
    agent = _CountingMarkerAgent()
    port = build_production_root_execution_port(_registry(agent))
    composition = _compose(world, tmp_path, _settings(port, evaluator=_evaluator(floor)))
    return world, composition, _promote(composition, world, PromotionStage.SHADOW, {}), agent


async def test_shadow_refuses_a_lower_floor_before_any_dispatch_or_record(tmp_path: Path) -> None:
    world, composition, shadow, agent = await _shadow_world(tmp_path, 0.5)

    with pytest.raises(AdasShadowRefused, match="golden pass rate floor"):
        await _shadow(composition, shadow)

    assert agent.dispatched == 0
    assert composition.bridge.journal.shadow_run(shadow.operation_id, **_SCOPE) is None
    assert AgentDesignEventType.CANDIDATE_EVALUATION_COMPLETED not in [
        event.event_type for event in world.events.emitted
    ]
    canary = _request(composition, world, PromotionStage.CANARY)
    with pytest.raises(PromotionEvidenceError, match="shadow_evaluation:missing"):
        _approve(composition, canary, {PromotionStage.SHADOW: shadow.operation_id})


@pytest.mark.parametrize("floor", [None, 1.0])
async def test_shadow_runs_under_the_full_floor(tmp_path: Path, floor: float | None) -> None:
    _, composition, shadow, agent = await _shadow_world(tmp_path, floor)

    record = await _shadow(composition, shadow)

    assert record.passed and agent.dispatched > 0
    assert composition.bridge.journal.shadow_run(shadow.operation_id, **_SCOPE) == record
