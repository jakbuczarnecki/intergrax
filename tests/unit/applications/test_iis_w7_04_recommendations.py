# © Artur Czarnecki. All rights reserved.

"""IIS-W7-04: model/tool recommendations from matched verified outcomes; nothing is activated."""

from __future__ import annotations

from dataclasses import replace

import pytest
from intergrax.applications._shared.optimization_recommendation_wiring import (
    AttemptedWork,
    ModelToolStrategy,
    OptimizationRecommender,
    QualificationVerdict,
    RecommendationRefusal,
    RecommendationRequest,
    RecommendationThresholds,
    WorkCost,
)
from intergrax.runtime.adaptive.contracts import HarnessOutcomeSignal, ProfileArtifactType
from intergrax.runtime.adaptive.governance_pipeline import AdaptationGovernancePipeline
from intergrax.runtime.adaptive.proposal_builder import ProposalBuilder
from intergrax.runtime.adaptive.signal_store import InMemorySignalStore
from intergrax.runtime.architecture.adaptive_governance import AdaptiveAuthorityLevel

pytestmark = [pytest.mark.unit]

CURRENT = ModelToolStrategy("vendor", "large", ("search",))
CANDIDATE = ModelToolStrategy("vendor", "small", ("search",))
THRESHOLDS = RecommendationThresholds(
    min_matched_works=4,
    max_quality_loss=0.0,
    min_quality_gain=0.1,
    max_cost_increase=0.2,
    min_cost_saving=0.1,
    max_delta_percent=10.0,
)
KEYS = ("w1", "w2", "w3", "w4")


class _Qualification:
    def __init__(self, verdict: QualificationVerdict) -> None:
        self._verdict = verdict

    def verdict(self, *, tenant_id: str, strategy: ModelToolStrategy) -> QualificationVerdict:
        return self._verdict


def _cost(model: float | None) -> WorkCost:
    return WorkCost(model=model, retries=0.0, failed_attempts=0.0, tools=0.0, verification=0.0)


def _works(store: InMemorySignalStore, side: str, cost: float, *, failed: int = 0) -> list[AttemptedWork]:
    works = []
    for index, key in enumerate(KEYS):
        if index < failed:
            works.append(AttemptedWork(work_key=key, cost=_cost(cost), failed=True))
            continue
        signal_id = f"sig_verified_{side}_{key}"
        store.append(
            HarnessOutcomeSignal(
                signal_id=signal_id,
                run_id=f"run_{side}_{key}",
                tenant_id="t1",
                application_id="app",
                agent_id="agent",
                task_class="triage",
                quality_score=1.0,
            )
        )
        works.append(AttemptedWork(work_key=key, cost=_cost(cost), signal_id=signal_id))
    return works


def _request(
    store: InMemorySignalStore,
    *,
    current_cost: float = 10.0,
    candidate_cost: float = 5.0,
    current_failed: int = 0,
    candidate_failed: int = 0,
) -> RecommendationRequest:
    return RecommendationRequest(
        tenant_id="t1",
        task_class="triage",
        current=CURRENT,
        candidate=CANDIDATE,
        current_works=_works(store, "cur", current_cost, failed=current_failed),
        candidate_works=_works(store, "new", candidate_cost, failed=candidate_failed),
        thresholds=THRESHOLDS,
        human_approver_id="owner:ops",
    )


def _recommender(
    store: InMemorySignalStore, verdict: QualificationVerdict = QualificationVerdict.QUALIFIED
) -> OptimizationRecommender:
    return OptimizationRecommender(
        signal_store=store,
        qualification=_Qualification(verdict),
        proposal_builder=ProposalBuilder(AdaptationGovernancePipeline()),
    )


def test_cheaper_strategy_with_equal_quality_is_proposed_for_human_approval() -> None:
    store = InMemorySignalStore()
    result = _recommender(store).recommend(_request(store))

    assert result.refusal is None
    assert result.package is not None
    assert result.package.candidate.proposal.envelope.requires_human_approval
    assert result.package.candidate.proposal.envelope.authority is AdaptiveAuthorityLevel.RECOMMEND
    assert result.package.candidate.profile_draft is not None
    assert result.package.candidate.profile_draft.artifact_type is ProfileArtifactType.LLM_ROUTING
    assert len(store.list_signals(tenant_id="t1")) == 8


@pytest.mark.parametrize(
    ("verdict", "refusal"),
    [
        (QualificationVerdict.UNQUALIFIED, RecommendationRefusal.UNQUALIFIED_STRATEGY),
        (QualificationVerdict.UNKNOWN, RecommendationRefusal.UNKNOWN_STRATEGY),
    ],
)
def test_candidate_must_be_qualified(verdict: QualificationVerdict, refusal: RecommendationRefusal) -> None:
    store = InMemorySignalStore()
    assert _recommender(store, verdict).recommend(_request(store)).refusal is refusal


def test_failures_count_against_quality_of_a_cheaper_strategy() -> None:
    store = InMemorySignalStore()
    result = _recommender(store).recommend(_request(store, candidate_failed=1))

    assert result.refusal is RecommendationRefusal.COST_ONLY_GAIN
    assert result.package is None
    assert result.comparison is not None
    assert result.comparison.candidate.failed == 1


@pytest.mark.parametrize(
    ("candidate_cost", "candidate_failed", "refusal"),
    [
        (10.0, 1, RecommendationRefusal.QUALITY_LOSS),
        (10.0, 0, RecommendationRefusal.NO_BENEFIT),
        (20.0, 0, RecommendationRefusal.COST_INCREASE),
    ],
)
def test_no_measured_benefit_is_refused(
    candidate_cost: float, candidate_failed: int, refusal: RecommendationRefusal
) -> None:
    store = InMemorySignalStore()
    request = _request(store, candidate_cost=candidate_cost, candidate_failed=candidate_failed)
    assert _recommender(store).recommend(request).refusal is refusal


def test_unknown_cost_is_not_zero() -> None:
    store = InMemorySignalStore()
    request = _request(store)
    works = [replace(request.candidate_works[0], cost=_cost(None)), *request.candidate_works[1:]]
    result = _recommender(store).recommend(replace(request, candidate_works=works))
    assert result.refusal is RecommendationRefusal.UNKNOWN_COST


def test_work_without_outcome_is_unknown_quality() -> None:
    store = InMemorySignalStore()
    request = _request(store)
    works = [replace(request.candidate_works[0], signal_id=None), *request.candidate_works[1:]]
    result = _recommender(store).recommend(replace(request, candidate_works=works))
    assert result.refusal is RecommendationRefusal.UNKNOWN_QUALITY


def test_signal_outside_the_verified_feed_is_refused() -> None:
    store = InMemorySignalStore()
    request = _request(store)
    works = [replace(request.candidate_works[0], signal_id="sig_abc"), *request.candidate_works[1:]]
    result = _recommender(store).recommend(replace(request, candidate_works=works))
    assert result.refusal is RecommendationRefusal.UNVERIFIED_SIGNAL


def test_unmatched_and_small_samples_are_refused() -> None:
    store = InMemorySignalStore()
    request = _request(store)
    recommender = _recommender(store)

    unmatched = replace(request, candidate_works=request.candidate_works[:3])
    assert recommender.recommend(unmatched).refusal is RecommendationRefusal.UNMATCHED_SAMPLES
    small = replace(request, current_works=request.current_works[:3], candidate_works=request.candidate_works[:3])
    assert recommender.recommend(small).refusal is RecommendationRefusal.INSUFFICIENT_SAMPLES
    other_class = replace(request, task_class="billing")
    assert recommender.recommend(other_class).refusal is RecommendationRefusal.UNMATCHED_SAMPLES


def test_direct_change_is_refused() -> None:
    store = InMemorySignalStore()
    request = replace(_request(store), authority=AdaptiveAuthorityLevel.AUTO_WITH_HUMAN_GATE)
    assert _recommender(store).recommend(request).refusal is RecommendationRefusal.DIRECT_CHANGE
