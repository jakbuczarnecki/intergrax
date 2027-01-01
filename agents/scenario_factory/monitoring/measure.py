# © Artur Czarnecki. All rights reserved.

"""One pass over the sources: what is within its declared limit and what is not, or is not known."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta

from pydantic import ValidationError

from ..deployment.contracts import DeploymentRecord
from .contracts import (
    AlertCause,
    DeclaredIndicator,
    IndicatorResult,
    SampleEvaluationResult,
    SampleJudgement,
    SamplingPlan,
)
from .ports import IndicatorSource, SampleEvaluator, SampleSource, SourceUnreadable

#: What a port raises when it cannot answer; anything else is a defect and is not swallowed.
UNREADABLE = (SourceUnreadable, OSError, ValueError)
Measured = tuple[IndicatorResult, datetime | None]


def _result(indicator: DeclaredIndicator, status: str, **measured: object) -> IndicatorResult:
    fields: dict[str, object] = {"value": None, "measured_at": None, "evidence_digest": None, **measured}
    declared = indicator.model_dump(include={"indicator_id", "kind", "bound", "limit"})
    return IndicatorResult.model_validate({**declared, "status": status, **fields})


def measure_indicator(
    source: IndicatorSource, deployment: DeploymentRecord, indicator: DeclaredIndicator, now: datetime
) -> Measured:
    """The result and, where a measurement says so, when the bad condition began."""
    try:
        reading = source.read(deployment, indicator.indicator_id)
        if reading is None:
            return _result(indicator, "INDICATOR_MISSING"), None
        if reading.measured_at.tzinfo is None or reading.measured_at > now:
            return _result(indicator, "INDICATOR_UNREADABLE"), None
        age_limit = reading.measured_at + timedelta(seconds=indicator.max_age_seconds)
        stale = now > age_limit
        broken = reading.value > indicator.limit if indicator.bound == "AT_MOST" else reading.value < indicator.limit
        status = "INDICATOR_STALE" if stale else "LIMIT_BREACHED" if broken else "WITHIN"
        result = _result(
            indicator,
            status,
            value=reading.value,
            measured_at=reading.measured_at,
            evidence_digest=reading.evidence_digest,
        )
    except (*UNREADABLE, TypeError, ValidationError):
        return _result(indicator, "INDICATOR_UNREADABLE"), None
    return result, age_limit if stale else reading.measured_at if broken else None


def draw(population: tuple[str, ...], sampling: SamplingPlan) -> tuple[str, ...]:
    """The same population and seed give the same samples, in any order of listing."""
    ranked = sorted(set(population), key=lambda item: hashlib.sha256(f"{sampling.seed}|{item}".encode()).digest())
    return tuple(sorted(ranked[: sampling.size]))


def _judge(evaluator: SampleEvaluator, deployment: DeploymentRecord, sample_id: str) -> SampleJudgement:
    try:
        judgement = evaluator.judge(deployment, sample_id)
        if judgement is not None:
            verdict = "PASS" if judgement.passed is True else "FAIL"
            return SampleJudgement(sample_id=sample_id, verdict=verdict, evidence_digest=judgement.evidence_digest)
    except (*UNREADABLE, ValidationError):
        pass
    return SampleJudgement(sample_id=sample_id, verdict="NOT_JUDGED", evidence_digest=None)


def evaluate_samples(
    samples: SampleSource, evaluator: SampleEvaluator, deployment: DeploymentRecord, sampling: SamplingPlan
) -> SampleEvaluationResult:
    cause: AlertCause | None = None
    population: tuple[str, ...] = ()
    judgements: tuple[SampleJudgement, ...] = ()
    try:
        population = tuple(sorted(set(samples.population(deployment))))
        judgements = tuple(_judge(evaluator, deployment, item) for item in draw(population, sampling))
    except (*UNREADABLE, ValidationError):
        cause = "INDICATOR_UNREADABLE"
    rate = None
    if judgements and all(item.verdict != "NOT_JUDGED" for item in judgements):
        rate = sum(item.verdict == "PASS" for item in judgements) * 10000 // len(judgements)
    if rate is not None:
        status = "LIMIT_BREACHED" if rate < sampling.min_pass else "WITHIN"
    else:
        status = cause or "INDICATOR_MISSING"
    return SampleEvaluationResult(
        evaluator=evaluator.identity,
        seed=sampling.seed,
        declared_size=sampling.size,
        population_size=len(population),
        sample_size=len(judgements),
        judgements=judgements,
        pass_rate=rate,
        min_pass=sampling.min_pass,
        status=status,
    )
