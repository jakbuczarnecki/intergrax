# © Artur Czarnecki. All rights reserved.

"""AHS-W4-04: only a harmful counterexample blocks a change for its task class; a non-improving one only ranks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import pytest
from intergrax.contracts.evaluation_contracts import EvalSubject, EvaluatorOutcome, EvaluatorOutcomeStatus
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search import experience_contracts
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive, InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentDesignObjective,
    SearchSelectionOutcome,
    evidence_bundle_id_for_candidate,
)
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperienceDelta,
    ExperienceOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experience_memory import (
    ApplicableExperience,
    ExperienceQuery,
    ExperienceRecall,
)
from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import (
    ArchiveExperienceProvenanceVerifier,
    PortExperienceMemory,
)
from intergrax.runtime.adaptive.agent_design_search.experience_strategy import (
    ExperienceGuidedVariantStrategy,
    propose_w2_with_experience,
)
from intergrax.runtime.adaptive.agent_design_search.experience_usage import InMemoryExperienceUsageJournal
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import (
    RuleBasedVariantStrategy,
    RuleBasedW2VariantStrategy,
)
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import MarkerEvaluator, lab_admission, lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.test_experience import (
    _IDENTITY,
    _RETENTION,
    _published,
    _query,
    _world,
)
from tests.unit.runtime.adaptive.agent_design_search.test_experience_port_integration import _spy
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    AdasLabBudgetLedger,
    FinalResponseLabRootPort,
    sample_w1_objective,
    seed_baseline_profile,
)
from tests.unit.runtime.adaptive.agent_design_search.test_strategies import w2_context, w2_objective

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _lab_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_ENV", "dev")
    monkeypatch.setenv("INTERGRAX_ADAS_LAB", "1")


class _EveryCriterionPasses(MarkerEvaluator):
    """Both arms pass every criterion, so the change neither helps nor harms."""

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome:
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED,
            score=1.0,
        )


async def _neutral_search(archive: AgentDesignArchive) -> tuple[AgentDesignObjective, str]:
    versions = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(versions, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=archive,
        static_gate=AgentStaticGate(versions),
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(FinalResponseLabRootPort()),
        evaluator=lab_evaluator(rule=_EveryCriterionPasses()),
        policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
    )
    run = await controller.run(objective)
    assert run.selection_outcome is SearchSelectionOutcome.RETAIN_BASELINE
    (candidate_id,) = run.generated_candidate_ids
    return objective, candidate_id


class _Recalled:
    def __init__(self, *references: AdasExperienceReference) -> None:
        self._recall = ExperienceRecall(experiences=tuple(ApplicableExperience(item, 0.9) for item in references))

    def recall(self, identity: object, query: ExperienceQuery) -> ExperienceRecall:
        return self._recall


@dataclass
class _Proposed:
    changes: list[tuple[str, object]]
    used: tuple[str, ...]
    blocking: tuple[str, ...]


def _w2(memory: object, *, surfaces: tuple[str, ...] = ("merge_strategy", "max_parallel_nodes")) -> _Proposed:
    objective = w2_objective(InMemoryProfileVersionStore(), surfaces=surfaces)
    usage = InMemoryExperienceUsageJournal()
    drafts = propose_w2_with_experience(
        memory=memory,  # type: ignore[arg-type]
        identity=_IDENTITY,
        objective=objective,
        search_run_id="run-w2",
        context=w2_context(objective),
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        baseline_max_parallel_nodes=None,
        reference_time=datetime.now(UTC) + timedelta(seconds=1),
        base=RuleBasedW2VariantStrategy(max_proposals=3),
        usage=usage,
    )
    records = usage.for_search(tenant_id="tenant-a", workspace_id="ws-a", search_run_id="run-w2")
    return _Proposed(
        changes=[(d.configuration_delta.admitted_field, d.configuration_delta.replacement_value) for d in drafts],
        used=tuple(found for record in records for found in record.used_experience_ids),
        blocking=tuple(dict.fromkeys(found for record in records for found in record.blocking_experience_ids)),
    )


def _later() -> ExperienceQuery:
    return _query(reference_time=datetime.now(UTC) + timedelta(seconds=1))


_FLIP = ("merge_strategy", "concat")


async def _memory_of(kind: str, archive: AgentDesignArchive) -> object:
    if kind == "procedural":
        return _world(archive).memory
    return PortExperienceMemory(port=_spy(archive).inner, archive=archive)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["procedural", "port"])
async def test_a_non_improving_counterexample_ranks_last_and_does_not_block(kind: str) -> None:
    archive = InMemoryAgentDesignArchive()
    memory = await _memory_of(kind, archive)
    objective, candidate_id = await _neutral_search(archive)
    published = memory.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION)

    (item,) = memory.recall(_IDENTITY, _later()).experiences
    assert item.reference == published
    assert item.reference.outcome is ExperienceOutcome.COUNTEREXAMPLE
    assert item.reference.harmful is False

    # Three untried widths go first and fill the limit; alone on its surface the change is still admitted.
    proposed = _w2(memory)
    assert proposed.changes == [("max_parallel_nodes", width) for width in (1, 2, 4)]
    assert proposed.blocking == ()
    alone = _w2(memory, surfaces=("merge_strategy",))
    assert alone.changes == [_FLIP] and alone.blocking == ()

    guided = ExperienceGuidedVariantStrategy(memory=memory, identity=_IDENTITY)
    explained = guided.propose_explained(
        objective=objective,
        search_run_id="run-w1",
        baseline=objective.baseline,
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
    )
    assert explained.draft is not None and explained.blocked_by == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["procedural", "port"])
async def test_an_improvement_survives_a_non_improving_counterexample_of_the_same_change(kind: str) -> None:
    archive = InMemoryAgentDesignArchive()
    world = _world(archive)
    memory = await _memory_of(kind, archive)
    objective, improved = await _published(world)
    candidate_id = improved.candidate_id
    improvement = memory.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION)
    neutral_objective, neutral_id = await _neutral_search(archive)
    memory.publish(_IDENTITY, objective=neutral_objective, candidate_id=neutral_id, retention=_RETENTION)

    recall = memory.recall(_IDENTITY, _later())
    assert len(recall.experiences) == 2
    assert [item.reference for item in recall.supporting(improvement.delta)] == [improvement]
    proposed = _w2(memory)
    assert proposed.changes[0] == _FLIP
    assert proposed.used == (improvement.experience_id,)
    assert proposed.blocking == ()


@pytest.mark.asyncio
async def test_ranking_and_blocking_follow_the_kind_of_evidence() -> None:
    world = _world()
    _, improved = await _published(world)

    def about(width: int, **changes: object) -> AdasExperienceReference:
        delta = ExperienceDelta("max_parallel_nodes", None, width)
        return replace(improved, delta=delta, candidate_id=f"cand-{width}", **changes)

    best = about(2)
    proposed = _w2(_Recalled(best))
    assert proposed.changes == [("max_parallel_nodes", 2), _FLIP, ("max_parallel_nodes", 1)]
    assert proposed.used == (best.experience_id,)

    harmful = about(2, outcome=ExperienceOutcome.COUNTEREXAMPLE, harmful=True)
    elsewhere = about(8, outcome=ExperienceOutcome.COUNTEREXAMPLE, harmful=True)  # width 8 is never proposed
    neutral = about(1, outcome=ExperienceOutcome.COUNTEREXAMPLE, harmful=False)
    proposed = _w2(_Recalled(best, harmful, elsewhere, neutral))
    assert proposed.changes == [_FLIP, ("max_parallel_nodes", 4), ("max_parallel_nodes", 1)]
    assert proposed.used == ()  # a harmful counterexample contradicts the support
    assert proposed.blocking == (harmful.experience_id,)  # only what really excluded a variant


@pytest.mark.asyncio
async def test_evidence_that_cannot_tell_the_kinds_apart_is_harmful() -> None:
    archive = InMemoryAgentDesignArchive()
    _, candidate_id = await _neutral_search(archive)
    world = _world(archive)
    _, harmful = await _published(world, baseline_merge=MergeStrategy.CONCAT)
    assert harmful.harmful is True

    bundle = archive.get_sealed_evidence_bundle(
        evidence_bundle_id_for_candidate(candidate_id), tenant_id="tenant-a", workspace_id="ws-a"
    )
    assert bundle is not None and experience_contracts.shows_no_regression(bundle)
    # Held-out and repeat results are not sealed, so a run under a robustness policy cannot tell.
    assert not experience_contracts.shows_no_regression(
        bundle.model_copy(update={"selection_policy": {"robustness": {}}})
    )
    run = bundle.candidate_eval_run
    assert run is not None
    pending = run.outcomes[0].model_copy(update={"status": EvaluatorOutcomeStatus.PENDING})
    unfinished = run.model_copy(update={"outcomes": (pending, *run.outcomes[1:])})
    assert not experience_contracts.shows_no_regression(bundle.model_copy(update={"candidate_eval_run": unfinished}))
    partial = run.model_copy(update={"outcomes": run.outcomes[1:]})
    assert not experience_contracts.shows_no_regression(bundle.model_copy(update={"candidate_eval_run": partial}))


@pytest.mark.asyncio
async def test_memory_refuses_to_call_a_harmful_counterexample_non_improving() -> None:
    archive = InMemoryAgentDesignArchive()
    spy = _spy(archive)
    memory = PortExperienceMemory(port=spy, archive=archive)
    objective, harmful = await _published(_world(archive), baseline_merge=MergeStrategy.CONCAT)
    memory.publish(_IDENTITY, objective=objective, candidate_id=harmful.candidate_id, retention=_RETENTION)
    (request,) = spy.published
    verifier = ArchiveExperienceProvenanceVerifier(archive=archive)
    assert verifier.verify(request)
    assert not verifier.verify(replace(request, failure_modes=("baseline_retained", "no_regression")))
