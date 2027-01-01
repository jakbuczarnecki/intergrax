# © Artur Czarnecki. All rights reserved.

"""Synthetic deployed scenario with a scripted indicator source and evaluator (tests only)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from agents.scenario_factory import contracts as c
from agents.scenario_factory.deployment.contracts import DeploymentRecord
from agents.scenario_factory.monitoring import (
    DeclaredIndicator,
    EvaluatorIdentity,
    IndicatorReading,
    Judgement,
    ModelInstruction,
    PlanOrder,
    ProductionAlert,
    ProductionEvaluationRecord,
    ProductionMonitor,
    SamplingPlan,
    SourceUnreadable,
    declare_plan,
)
from agents.scenario_factory.tests.register.support import AT, AUTHOR, SCOPE, WORK_ITEM
from agents.scenario_factory.tests.register.support import World as RegisterWorld

SCHEDULER = c.PrincipalRef(principal_id="schedule", actor_kind="SYSTEM")
REVIEWER = c.PrincipalRef(principal_id="user-reviewer", actor_kind="HUMAN")
AUTHORING = ModelInstruction(model_id="writer-model", instruction_digest="sha256:" + "a" * 64)


def digest(letter: str) -> str:
    return "sha256:" + letter * 64


class Clock:
    def __init__(self) -> None:
        self.now = AT + timedelta(hours=1)

    def __call__(self) -> datetime:
        return self.now

    def tick(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


class Indicators:
    """Healthy and fresh unless a test says otherwise."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.values = {"error-rate": 5, "matched-invoices": 950}
        self.frozen: dict[str, datetime] = {}
        self.missing: set[str] = set()
        self.unreadable: set[str] = set()

    def read(self, deployment: DeploymentRecord, indicator_id: str) -> IndicatorReading | None:
        if indicator_id in self.unreadable:
            raise SourceUnreadable(indicator_id)
        if indicator_id in self.missing:
            return None
        measured = self.frozen.get(indicator_id, self.clock.now)
        return IndicatorReading(self.values[indicator_id], measured, digest("c"))


class Samples:
    def __init__(self) -> None:
        self.runs: tuple[str, ...] = tuple(f"run-{number:03}" for number in range(40))
        self.broken = False

    def population(self, deployment: DeploymentRecord) -> tuple[str, ...]:
        if self.broken:
            raise SourceUnreadable("runs")
        return self.runs


class Evaluator:
    def __init__(self, identity: EvaluatorIdentity) -> None:
        self.identity = identity
        self.failing: set[str] = set()
        self.silent = False
        self.judged: list[str] = []

    def judge(self, deployment: DeploymentRecord, sample_id: str) -> Judgement | None:
        self.judged.append(sample_id)
        return None if self.silent else Judgement(sample_id not in self.failing, digest("d"))


INDICATORS = (
    DeclaredIndicator(
        indicator_id="error-rate", kind="TECHNICAL", bound="AT_MOST", limit=20, unit="per-1000", max_age_seconds=600
    ),
    DeclaredIndicator(
        indicator_id="matched-invoices",
        kind="BUSINESS",
        bound="AT_LEAST",
        limit=900,
        unit="per-1000",
        max_age_seconds=600,
    ),
)


class Monitored:
    def __init__(self, root: Path, kind: str = "sqlite") -> None:
        self.world = RegisterWorld(root, kind)
        self.records = self.world.records
        self.world.scenario(SCOPE, "alpha")
        self.world.deployed(SCOPE, "alpha")
        self.clock = Clock()
        self.indicators = Indicators(self.clock)
        self.samples = Samples()
        self.evaluator = Evaluator(EvaluatorIdentity(principal=REVIEWER, model=None))

    def plan(self, **changes: object) -> None:
        fields: dict[str, object] = {
            "scenario_id": "alpha",
            "work_item_id": WORK_ITEM,
            "deployment_id": "dep-1",
            "indicators": INDICATORS,
            "detect_within_seconds": 120,
            "sampling": SamplingPlan(size=5, seed="seed-1", min_pass=9000),
            "authoring_models": (AUTHORING,),
        }
        declare_plan(self.records, SCOPE, PlanOrder(**{**fields, **changes}), actor=AUTHOR, at=AT)  # type: ignore[arg-type]

    def monitor(self) -> ProductionMonitor:
        return ProductionMonitor(
            records=self.records,
            indicators=self.indicators,
            samples=self.samples,
            evaluator=self.evaluator,
            clock=self.clock,
        )

    def run(self) -> ProductionEvaluationRecord:
        return self.monitor().evaluate(SCOPE, "alpha", "dep-1", actor=SCHEDULER)

    def alerts(self, record: ProductionEvaluationRecord) -> list[ProductionAlert]:
        found = []
        for ref in record.alert_refs:
            alert = self.records.get(SCOPE, ref.artifact_id, ref.version, ProductionAlert)
            assert alert is not None
            found.append(alert)
        return found

    def close(self) -> None:
        self.world.close()
