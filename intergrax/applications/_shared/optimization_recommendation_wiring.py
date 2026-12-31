# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""
Recommend a model/tool strategy change from verified outcomes (IIS-W7-04).

The result is an AHI proposal package and nothing more: nothing here records it as issued, stores a
profile version, applies, promotes or activates anything.

Quality of a strategy is the share of its attempted work items that ended in a verified outcome, so a
failed work item counts against it. Cost is the mean full cost per attempted work item. An unknown
cost or quality refuses the comparison; it is never read as zero.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from typing import Protocol

from intergrax.runtime.adaptive.adaptation_models import (
    AdaptationEngineContext,
    AdaptationProposalCandidate,
    AdaptationProposalPackage,
)
from intergrax.runtime.adaptive.contracts import (
    HarnessOutcomeSignal,
    ProfileArtifactType,
    ProfileVersionDraft,
)
from intergrax.runtime.adaptive.proposal_builder import ProposalBuilder
from intergrax.runtime.adaptive.signal_store import SignalStore
from intergrax.runtime.architecture.adaptive_governance import (
    AdaptiveAuthorityLevel,
    AdaptiveLoopEnvelope,
    AdaptiveLoopKind,
    AdaptiveLoopProposal,
)
from intergrax.runtime.execution.verified_outcome_feed import VERIFIED_SIGNAL_ID_PREFIX

SOURCE_ENGINE = "optimization_recommendation"
# SQLiteSignalStore returns the oldest rows up to the limit, so a full page means "not all seen".
_SIGNAL_SCAN_LIMIT = 100_000


class RecommendationRefusal(StrEnum):
    DIRECT_CHANGE = "direct_change"
    NO_CHANGE = "no_change"
    UNKNOWN_STRATEGY = "unknown_strategy"
    UNQUALIFIED_STRATEGY = "unqualified_strategy"
    UNMATCHED_SAMPLES = "unmatched_samples"
    INSUFFICIENT_SAMPLES = "insufficient_samples"
    UNKNOWN_COST = "unknown_cost"
    UNKNOWN_QUALITY = "unknown_quality"
    UNVERIFIED_SIGNAL = "unverified_signal"
    SIGNAL_SCAN_INCOMPLETE = "signal_scan_incomplete"
    COST_ONLY_GAIN = "cost_only_gain"
    QUALITY_LOSS = "quality_loss"
    COST_INCREASE = "cost_increase"
    NO_BENEFIT = "no_benefit"


class QualificationVerdict(StrEnum):
    QUALIFIED = "qualified"
    UNQUALIFIED = "unqualified"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ModelToolStrategy:
    provider: str
    model: str
    tool_ids: tuple[str, ...] = ()


class StrategyQualification(Protocol):
    """The host's view of its existing provider, model and tool admission."""

    def verdict(self, *, tenant_id: str, strategy: ModelToolStrategy) -> QualificationVerdict: ...


@dataclass(frozen=True, slots=True)
class WorkCost:
    """Full cost of one work item in one currency unit. ``None`` is unknown, ``0.0`` is recorded zero."""

    model: float | None
    retries: float | None
    failed_attempts: float | None
    tools: float | None
    verification: float | None

    def total(self) -> float | None:
        parts = (self.model, self.retries, self.failed_attempts, self.tools, self.verification)
        known = [part for part in parts if part is not None and math.isfinite(part) and part >= 0.0]
        return sum(known) if len(known) == len(parts) else None


@dataclass(frozen=True, slots=True)
class AttemptedWork:
    """
    One attempted work item of one strategy.

    ``work_key`` names comparable work and pairs the two strategies. A verified item cites its
    signal; an item that ended without success sets ``failed``. Neither means unknown.
    """

    work_key: str
    cost: WorkCost
    signal_id: str | None = None
    failed: bool = False


@dataclass(frozen=True, slots=True)
class RecommendationThresholds:
    """Caller-supplied limits; there are no defaults (U-07)."""

    min_matched_works: int
    max_quality_loss: float
    min_quality_gain: float
    max_cost_increase: float
    min_cost_saving: float
    max_delta_percent: float

    def __post_init__(self) -> None:
        if self.min_matched_works < 1:
            raise ValueError("min_matched_works must be at least 1")
        if not 0.0 <= self.max_quality_loss <= 1.0:
            raise ValueError("max_quality_loss must be within [0, 1]")
        if not 0.0 < self.min_quality_gain <= 1.0:
            raise ValueError("min_quality_gain must be within (0, 1]")
        if not (math.isfinite(self.max_cost_increase) and self.max_cost_increase >= 0.0):
            raise ValueError("max_cost_increase must be a finite non-negative fraction")
        if not 0.0 < self.min_cost_saving <= 1.0:
            raise ValueError("min_cost_saving must be within (0, 1]")
        if not 0.0 <= self.max_delta_percent <= 100.0:
            raise ValueError("max_delta_percent must be within [0, 100]")


@dataclass(frozen=True, slots=True)
class RecommendationRequest:
    tenant_id: str
    task_class: str
    current: ModelToolStrategy
    candidate: ModelToolStrategy
    current_works: Sequence[AttemptedWork]
    candidate_works: Sequence[AttemptedWork]
    thresholds: RecommendationThresholds
    human_approver_id: str
    authority: AdaptiveAuthorityLevel = AdaptiveAuthorityLevel.RECOMMEND


@dataclass(frozen=True, slots=True)
class StrategyMeasurement:
    attempted: int
    failed: int
    quality: float
    mean_cost: float
    signal_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StrategyComparison:
    current: StrategyMeasurement
    candidate: StrategyMeasurement
    work_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RecommendationResult:
    """``package`` is set when a proposal was built, ``refusal`` otherwise."""

    package: AdaptationProposalPackage | None = None
    refusal: RecommendationRefusal | None = None
    comparison: StrategyComparison | None = None


class OptimizationRecommender:
    """Compare two strategies on matched verified outcomes and propose, never apply."""

    def __init__(
        self,
        *,
        signal_store: SignalStore,
        qualification: StrategyQualification,
        proposal_builder: ProposalBuilder,
    ) -> None:
        self._signal_store = signal_store
        self._qualification = qualification
        self._proposal_builder = proposal_builder

    def recommend(self, request: RecommendationRequest) -> RecommendationResult:
        refusal = self._refuse_request(request)
        if refusal is not None:
            return RecommendationResult(refusal=refusal)

        refusal = _refuse_samples(request)
        if refusal is not None:
            return RecommendationResult(refusal=refusal)

        stored = self._signal_store.list_signals(tenant_id=request.tenant_id, limit=_SIGNAL_SCAN_LIMIT)
        verified = {item.signal_id: item for item in stored if item.signal_id.startswith(VERIFIED_SIGNAL_ID_PREFIX)}
        cited = [work.signal_id for work in (*request.current_works, *request.candidate_works) if work.signal_id]
        if any(signal_id not in verified for signal_id in cited):
            if len(stored) >= _SIGNAL_SCAN_LIMIT:
                return RecommendationResult(refusal=RecommendationRefusal.SIGNAL_SCAN_INCOMPLETE)
            return RecommendationResult(refusal=RecommendationRefusal.UNVERIFIED_SIGNAL)

        signals = [verified[signal_id] for signal_id in cited]
        refusal = _refuse_signals(request, verified)
        if refusal is not None:
            return RecommendationResult(refusal=refusal)

        comparison = StrategyComparison(
            current=_measure(request.current_works, verified),
            candidate=_measure(request.candidate_works, verified),
            work_keys=tuple(sorted(work.work_key for work in request.current_works)),
        )
        refusal = _judge(comparison, request.thresholds)
        if refusal is not None:
            return RecommendationResult(refusal=refusal, comparison=comparison)

        context = AdaptationEngineContext(
            tenant_id=request.tenant_id,
            task_class=request.task_class,
            signals=signals,
            default_human_approver_id=request.human_approver_id,
        )
        package = self._proposal_builder.build_package(_candidate(request, comparison), context=context)
        return RecommendationResult(package=package, comparison=comparison)

    def _refuse_request(self, request: RecommendationRequest) -> RecommendationRefusal | None:
        if request.authority is not AdaptiveAuthorityLevel.RECOMMEND:
            return RecommendationRefusal.DIRECT_CHANGE
        for strategy in (request.current, request.candidate):
            if not all(part.strip() for part in (strategy.provider, strategy.model, *strategy.tool_ids)):
                return RecommendationRefusal.UNKNOWN_STRATEGY
        if _identity(request.current) == _identity(request.candidate):
            return RecommendationRefusal.NO_CHANGE
        verdict = self._qualification.verdict(tenant_id=request.tenant_id, strategy=request.candidate)
        if verdict is QualificationVerdict.UNKNOWN:
            return RecommendationRefusal.UNKNOWN_STRATEGY
        if verdict is not QualificationVerdict.QUALIFIED:
            return RecommendationRefusal.UNQUALIFIED_STRATEGY
        return None


def _identity(strategy: ModelToolStrategy) -> tuple[str, str, tuple[str, ...]]:
    return strategy.provider, strategy.model, tuple(sorted(set(strategy.tool_ids)))


def _refuse_samples(request: RecommendationRequest) -> RecommendationRefusal | None:
    current_keys = [work.work_key for work in request.current_works]
    candidate_keys = [work.work_key for work in request.candidate_works]
    if (
        len(set(current_keys)) != len(current_keys)
        or len(set(candidate_keys)) != len(candidate_keys)
        or set(current_keys) != set(candidate_keys)
    ):
        return RecommendationRefusal.UNMATCHED_SAMPLES
    if len(current_keys) < request.thresholds.min_matched_works:
        return RecommendationRefusal.INSUFFICIENT_SAMPLES
    works = (*request.current_works, *request.candidate_works)
    if any(work.cost.total() is None for work in works):
        return RecommendationRefusal.UNKNOWN_COST
    # Exactly one of a cited signal and a declared failure says how a work item ended.
    if any((work.signal_id is None) != work.failed for work in works):
        return RecommendationRefusal.UNKNOWN_QUALITY
    cited = [work.signal_id for work in works if work.signal_id is not None]
    if len(set(cited)) != len(cited):
        return RecommendationRefusal.UNMATCHED_SAMPLES
    for side in (request.current_works, request.candidate_works):
        if all(work.failed for work in side):
            return RecommendationRefusal.UNKNOWN_QUALITY
    return None


def _refuse_signals(
    request: RecommendationRequest,
    verified: dict[str, HarnessOutcomeSignal],
) -> RecommendationRefusal | None:
    applications: set[str] = set()
    sides = ((request.current, request.current_works), (request.candidate, request.candidate_works))
    for strategy, works in sides:
        for work in works:
            if work.signal_id is None:
                continue
            signal = verified[work.signal_id]
            applications.add(signal.application_id)
            if signal.tenant_id != request.tenant_id or signal.task_class != request.task_class:
                return RecommendationRefusal.UNMATCHED_SAMPLES
            if not signal.validation_passed:
                return RecommendationRefusal.UNVERIFIED_SIGNAL
            # A signal that names its model or provider must name the declared one.
            if signal.last_llm_model not in (None, strategy.model):
                return RecommendationRefusal.UNMATCHED_SAMPLES
            if signal.last_llm_provider not in (None, strategy.provider):
                return RecommendationRefusal.UNMATCHED_SAMPLES
    return RecommendationRefusal.UNMATCHED_SAMPLES if len(applications) > 1 else None


def _measure(
    works: Sequence[AttemptedWork],
    verified: dict[str, HarnessOutcomeSignal],
) -> StrategyMeasurement:
    signal_ids = tuple(sorted(work.signal_id for work in works if work.signal_id is not None))
    costs = [total for work in works if (total := work.cost.total()) is not None]
    return StrategyMeasurement(
        attempted=len(works),
        failed=len(works) - len(signal_ids),
        quality=sum(verified[signal_id].quality_score for signal_id in signal_ids) / len(works),
        mean_cost=sum(costs) / len(works),
        signal_ids=signal_ids,
    )


def _judge(comparison: StrategyComparison, limits: RecommendationThresholds) -> RecommendationRefusal | None:
    quality_delta = comparison.candidate.quality - comparison.current.quality
    before = comparison.current.mean_cost
    after = comparison.candidate.mean_cost
    if before > 0.0:
        cost_delta = (after - before) / before
    else:
        cost_delta = math.inf if after > 0.0 else 0.0

    cheaper = -cost_delta >= limits.min_cost_saving
    if -quality_delta > limits.max_quality_loss:
        return RecommendationRefusal.COST_ONLY_GAIN if cheaper else RecommendationRefusal.QUALITY_LOSS
    if cost_delta > limits.max_cost_increase:
        return RecommendationRefusal.COST_INCREASE
    if not cheaper and quality_delta < limits.min_quality_gain:
        return RecommendationRefusal.NO_BENEFIT
    return None


def _candidate(request: RecommendationRequest, comparison: StrategyComparison) -> AdaptationProposalCandidate:
    current, candidate = request.current, request.candidate
    model_changes = (current.provider, current.model) != (candidate.provider, candidate.model)
    payload = {
        "current": _strategy_payload(current),
        "candidate": _strategy_payload(candidate),
        "evidence": {
            "work_keys": list(comparison.work_keys),
            "current_signal_ids": list(comparison.current.signal_ids),
            "candidate_signal_ids": list(comparison.candidate.signal_ids),
            "current": [comparison.current.quality, comparison.current.mean_cost, comparison.current.failed],
            "candidate": [comparison.candidate.quality, comparison.candidate.mean_cost, comparison.candidate.failed],
        },
    }
    digest = sha256(
        json.dumps([request.tenant_id, request.task_class, payload], sort_keys=True).encode("utf-8")
    ).hexdigest()
    envelope = AdaptiveLoopEnvelope(
        loop_id=f"optimization-{request.task_class}",
        kind=AdaptiveLoopKind.ROUTING_TUNING,
        max_iterations=1,
        max_delta_percent=request.thresholds.max_delta_percent,
        authority=AdaptiveAuthorityLevel.RECOMMEND,
        requires_human_approval=True,
    )
    proposal = AdaptiveLoopProposal(
        envelope=envelope,
        proposed_change_summary=(
            f"Recommend {candidate.provider}/{candidate.model} over {current.provider}/{current.model} "
            f"for task_class '{request.task_class}': quality {comparison.current.quality:.3f} -> "
            f"{comparison.candidate.quality:.3f}, mean full cost {comparison.current.mean_cost:.6g} -> "
            f"{comparison.candidate.mean_cost:.6g} on {len(comparison.work_keys)} matched works"
        ),
        human_approver_id=request.human_approver_id,
        evaluation_signal_id=comparison.candidate.signal_ids[-1],
    )
    return AdaptationProposalCandidate(
        loop_id=envelope.loop_id,
        source_engine=SOURCE_ENGINE,
        proposal=proposal,
        profile_draft=ProfileVersionDraft(
            version_id=f"draft-optimization-{digest}",
            artifact_type=ProfileArtifactType.LLM_ROUTING if model_changes else ProfileArtifactType.ORCHESTRATION,
            artifact_payload=payload,
            created_by=SOURCE_ENGINE,
        ),
        rank_score=max(0.0, comparison.candidate.quality - comparison.current.quality),
        cooldown_seconds=envelope.cooldown_seconds,
    )


def _strategy_payload(strategy: ModelToolStrategy) -> dict[str, object]:
    provider, model, tool_ids = _identity(strategy)
    return {"provider": provider, "model": model, "tool_ids": list(tool_ids)}
