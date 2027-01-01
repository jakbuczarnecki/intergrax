# © Artur Czarnecki. All rights reserved.

"""SFP-S11-04: degradation and missing indicators raise alerts; the evaluator is not the author."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest

from agents.scenario_factory.monitoring import (
    EvaluatorIdentity,
    IndicatorReading,
    MonitoringRefused,
    SamplingPlan,
)
from agents.scenario_factory.tests.monitoring.support import (
    AUTHORING,
    INDICATORS,
    SCHEDULER,
    Monitored,
    digest,
)
from agents.scenario_factory.tests.register.support import AUTHOR, SCOPE

pytestmark = pytest.mark.unit

TICK = 60


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[Monitored]:
    built = Monitored(tmp_path)
    built.plan()
    yield built
    built.close()


def test_a_healthy_version_is_recorded_as_laboratory_without_alerts(bench: Monitored) -> None:
    record = bench.run()

    assert record.alert_refs == ()
    assert [item.status for item in record.indicators] == ["WITHIN", "WITHIN"]
    assert {item.kind for item in record.indicators} == {"TECHNICAL", "BUSINESS"}
    assert (record.environment_class, record.data_origin, record.production_proof) == ("LAB", "SYNTHETIC", "NONE")
    assert (record.sample.sample_size, record.sample.declared_size, record.sample.population_size) == (5, 5, 40)
    assert record.sample.pass_rate == 10000


@pytest.mark.parametrize(("indicator_id", "value"), [("error-rate", 21), ("matched-invoices", 899)])
def test_a_seeded_degradation_raises_an_alert_within_the_declared_time(
    bench: Monitored, indicator_id: str, value: int
) -> None:
    bench.run()
    degraded_at = bench.clock.now + timedelta(seconds=10)
    bench.indicators.values[indicator_id] = value
    bench.indicators.frozen[indicator_id] = degraded_at
    bench.clock.tick(TICK)

    (alert,) = bench.alerts(bench.run())

    assert (alert.subject, alert.cause) == (indicator_id, "LIMIT_BREACHED")
    assert (alert.detection_seconds, alert.detect_within_seconds, alert.within_declared_time) == (50, 120, True)
    assert alert.evidence_digests == (digest("c"),)


def test_a_late_detection_says_it_was_late(bench: Monitored) -> None:
    bench.indicators.values["error-rate"] = 50
    bench.indicators.frozen["error-rate"] = bench.clock.now
    bench.clock.tick(500)

    (alert,) = bench.alerts(bench.run())

    assert (alert.detection_seconds, alert.within_declared_time) == (500, False)


def test_the_limit_itself_is_within(bench: Monitored) -> None:
    bench.indicators.values.update({"error-rate": 20, "matched-invoices": 900})

    assert bench.run().alert_refs == ()


@pytest.mark.parametrize(
    ("damage", "cause"),
    [("missing", "INDICATOR_MISSING"), ("unreadable", "INDICATOR_UNREADABLE")],
)
def test_a_missing_or_unreadable_indicator_raises_an_alert(bench: Monitored, damage: str, cause: str) -> None:
    source = bench.indicators.missing if damage == "missing" else bench.indicators.unreadable
    source.add("error-rate")

    record = bench.run()

    (alert,) = bench.alerts(record)
    assert (alert.subject, alert.cause) == ("error-rate", cause)
    assert (alert.detection_seconds, alert.within_declared_time, alert.evidence_digests) == (None, None, ())
    assert record.indicators[0].value is None


def test_a_stale_indicator_raises_an_alert(bench: Monitored) -> None:
    bench.indicators.frozen["error-rate"] = bench.clock.now
    bench.clock.tick(601)

    (alert,) = bench.alerts(bench.run())

    assert (alert.cause, alert.detection_seconds, alert.within_declared_time) == ("INDICATOR_STALE", 1, True)


@pytest.mark.parametrize(
    "reading",
    [
        lambda bench: IndicatorReading(1, bench.clock.now + timedelta(seconds=1), digest("c")),
        lambda bench: IndicatorReading(1, bench.clock.now.replace(tzinfo=None), digest("c")),
        lambda bench: IndicatorReading(1, bench.clock.now, "not-a-digest"),
        lambda bench: IndicatorReading("1", bench.clock.now, digest("c")),  # type: ignore[arg-type]
    ],
)
def test_a_malformed_reading_is_unreadable_never_within(bench: Monitored, reading: object) -> None:
    bench.indicators.read = lambda deployment, indicator_id: reading(bench)  # type: ignore[method-assign, operator]

    record = bench.run()

    assert {item.status for item in record.indicators} == {"INDICATOR_UNREADABLE"}
    assert len(record.alert_refs) == 2


def test_the_same_cause_is_one_alert_until_it_recovers(bench: Monitored) -> None:
    bench.indicators.values["error-rate"] = 50
    first = bench.run()
    bench.clock.tick(TICK)
    second = bench.run()
    assert second.alert_refs == first.alert_refs

    bench.indicators.values["error-rate"] = 5
    bench.clock.tick(TICK)
    assert bench.run().alert_refs == ()
    bench.indicators.values["error-rate"] = 50
    bench.clock.tick(TICK)
    again = bench.run()

    assert (again.alert_refs[0].artifact_id, again.alert_refs[0].version) == (first.alert_refs[0].artifact_id, 2)


def test_another_cause_in_between_does_not_raise_the_first_one_twice(bench: Monitored) -> None:
    bench.indicators.values["error-rate"] = 50
    first = bench.run()
    bench.indicators.missing.add("error-rate")
    bench.clock.tick(TICK)
    assert bench.run().alert_refs != first.alert_refs
    bench.indicators.missing.clear()
    bench.clock.tick(TICK)

    assert bench.run().alert_refs == first.alert_refs


def test_the_sample_is_declared_reproducible_and_its_size_shown(bench: Monitored) -> None:
    first = bench.run()
    bench.samples.runs = tuple(reversed(bench.samples.runs))
    second = bench.run()

    assert first.sample.judgements == second.sample.judgements
    bench.plan(sampling=SamplingPlan(size=50, seed="seed-1", min_pass=9000))
    whole = bench.run().sample
    assert (whole.declared_size, whole.sample_size, whole.population_size) == (50, 40, 40)
    bench.plan(sampling=SamplingPlan(size=5, seed="seed-2", min_pass=9000))
    assert bench.run().sample.judgements != first.sample.judgements


def test_failing_samples_raise_an_alert_with_their_evidence(bench: Monitored) -> None:
    bench.evaluator.failing = set(bench.samples.runs)

    record = bench.run()

    (alert,) = bench.alerts(record)
    assert (alert.subject, alert.cause, record.sample.pass_rate) == ("sample-evaluation", "LIMIT_BREACHED", 0)
    assert alert.evidence_digests == (digest("d"),)


@pytest.mark.parametrize(
    ("damage", "cause"),
    [("silent", "INDICATOR_MISSING"), ("empty", "INDICATOR_MISSING"), ("broken", "INDICATOR_UNREADABLE")],
)
def test_an_evaluation_that_did_not_happen_is_not_a_pass(bench: Monitored, damage: str, cause: str) -> None:
    if damage == "silent":
        bench.evaluator.silent = True
    elif damage == "empty":
        bench.samples.runs = ()
    else:
        bench.samples.broken = True

    record = bench.run()

    assert (record.sample.status, record.sample.pass_rate) == (cause, None)
    assert [item.cause for item in bench.alerts(record)] == [cause]


def _refused(bench: Monitored) -> str:
    with pytest.raises(MonitoringRefused) as refused:
        bench.run()
    return refused.value.code


def test_the_author_does_not_evaluate_the_scenario(bench: Monitored) -> None:
    bench.evaluator.identity = EvaluatorIdentity(principal=AUTHOR, model=None)

    assert _refused(bench) == "sfx.monitoring.evaluator_is_author"
    assert bench.evaluator.judged == []


def test_the_writing_model_with_its_instruction_does_not_judge(bench: Monitored) -> None:
    agent = AUTHOR.model_copy(update={"principal_id": "agent-judge", "actor_kind": "AGENT"})
    bench.evaluator.identity = EvaluatorIdentity(principal=agent, model=AUTHORING)
    assert _refused(bench) == "sfx.monitoring.evaluator_is_author"

    other = AUTHORING.model_copy(update={"instruction_digest": digest("b")})
    bench.evaluator.identity = EvaluatorIdentity(principal=agent, model=other)
    assert bench.run().sample.evaluator.model == other

    bench.plan(authoring_models=())
    assert _refused(bench) == "sfx.monitoring.authors_unknown"


def test_unknown_authors_are_a_refusal(tmp_path: Path) -> None:
    bench = Monitored(tmp_path)
    try:
        bench.world.deployed(SCOPE, "beta")
        bench.world.state(SCOPE, "beta")
        bench.plan(scenario_id="beta")
        with pytest.raises(MonitoringRefused) as refused:
            bench.monitor().evaluate(SCOPE, "beta", "dep-1", actor=SCHEDULER)
        assert refused.value.code == "sfx.monitoring.authors_unknown"
    finally:
        bench.close()


def test_without_declared_limits_or_deployment_there_is_no_evaluation(tmp_path: Path) -> None:
    bench = Monitored(tmp_path)
    try:
        assert _refused(bench) == "sfx.monitoring.no_plan"
        with pytest.raises(MonitoringRefused) as refused:
            bench.plan(deployment_id="dep-9")
        assert refused.value.code == "sfx.monitoring.no_deployment"
        with pytest.raises(MonitoringRefused) as refused:
            bench.plan(indicators=INDICATORS[:1])
        assert refused.value.code == "sfx.monitoring.invalid_plan"
        assert bench.records.scenario_artifact_ids(SCOPE, "alpha").count("sfx:alpha:indicator-plan:dep-1") == 0
    finally:
        bench.close()
