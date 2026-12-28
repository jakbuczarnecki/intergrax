# © Artur Czarnecki. All rights reserved.

"""One scenario, one distribution per group, and the REF to GEN comparison."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .autonomy import measure_autonomy
from .generalization import measure_generalization
from .performance import measure_performance
from .records import ScenarioRecords
from .values import (
    INSUFFICIENT_EVIDENCE,
    MeasurementRefused,
    Metric,
    RunContext,
    composite,
    distribution,
    missing,
)

_RATES = ("G-3a", "G-3b", "G-3c", "G-3d")


@dataclass(frozen=True)
class ScenarioMeasurement:
    context: RunContext
    metrics: tuple[Metric, ...]

    def metric(self, metric_id: str) -> Metric:
        return next(m for m in self.metrics if m.metric_id == metric_id)

    def as_dict(self) -> dict[str, Any]:
        context = self.context
        return {
            "run_id": context.run_id,
            "scenario_id": context.scenario_id,
            "set": context.set_id,
            "engineering_mode": context.engineering_mode,
            "measurement_sha": context.measurement_sha,
            "purpose": context.purpose,
            "environment": dict(context.environment),
            "artifact_path": context.artifact_path,
            "metrics": [m.as_dict() for m in self.metrics],
        }


def measure_scenario(records: ScenarioRecords, context: RunContext) -> ScenarioMeasurement:
    records.require_scenario(context.scenario_id)
    metrics = (
        *measure_generalization(records),
        *measure_performance(records, context),
        *measure_autonomy(records, context),
    )
    return ScenarioMeasurement(context, metrics)


def aggregate(measurements: Sequence[ScenarioMeasurement]) -> dict[str, Any]:
    """Distributions over one SHA, set, mode and environment; scenarios without a value are named."""
    if not measurements:
        raise MeasurementRefused("nothing to aggregate")
    if len({m.context.group for m in measurements}) != 1:
        raise MeasurementRefused("MS-4/MS-7: values of different SHAs, sets, modes or environments are not mixed")
    if len({m.context.scenario_id for m in measurements}) != len(measurements):
        raise MeasurementRefused("a scenario is counted once")
    ids = sorted({metric.metric_id for m in measurements for metric in m.metrics})
    result: dict[str, Any] = {}
    for metric_id in ids:
        samples: list[int | float] = []
        without: dict[str, str] = {}
        bindings = [0, 0]
        parts: dict[str, Any] = {}
        for item in measurements:
            found = next((m for m in item.metrics if m.metric_id == metric_id), None)
            if found is None or found.reason is not None:
                reason = found.reason if found else "not produced for this scenario"
                without[item.context.scenario_id] = reason or ""
                continue
            samples.extend(found.samples)
            if not found.samples:
                parts[item.context.scenario_id] = found.value
            if metric_id == "M-3":
                bindings[0] += found.value["reused"]
                bindings[1] += found.value["bindings"]
        entry: dict[str, Any] = {"without_value": without}
        if metric_id == "M-3" and bindings[1]:
            entry["population_reuse_bp"] = bindings[0] * 10000 // bindings[1]
        elif samples:
            entry["distribution"] = distribution(samples)
            if metric_id in _RATES:
                entry["rate_bp"] = int(sum(samples) // len(samples))
                entry["reached"] = len(samples)
        elif parts:
            entry["per_scenario"] = parts  # values with several parts are not pooled
        else:
            entry["status"] = INSUFFICIENT_EVIDENCE
        result[metric_id] = entry
    sha, set_id, mode, purpose, environment = measurements[0].context.group
    return {
        "measurement_sha": sha,
        "set": set_id,
        "engineering_mode": mode,
        "purpose": purpose,
        "environment": dict(environment),
        "scenarios": sorted(m.context.scenario_id for m in measurements),
        "metrics": result,
    }


def auto10(ref: Sequence[ScenarioMeasurement], gen: Sequence[ScenarioMeasurement]) -> Metric:
    """Mean independent AUTO-05 pass rate, GEN against REF, at one SHA and mode."""
    if not ref or not gen:
        return missing("AUTO-10", "basis_points", "no GEN or no REF result; GEN stays sealed until SFS-W5-04")
    keys = {(m.context.measurement_sha, m.context.engineering_mode) for m in (*ref, *gen)}
    if len(keys) != 1 or {m.context.set_id for m in ref} != {"REF"} or {m.context.set_id for m in gen} != {"GEN"}:
        raise MeasurementRefused("MS-4/MS-7: AUTO-10 compares REF and GEN of one SHA and mode")
    means: list[int] = []
    for group in (ref, gen):
        found = [m.metric("AUTO-05") for m in group]
        if any(metric.reason is not None for metric in found):
            return missing("AUTO-10", "basis_points", "a scenario of a set has no independent score")
        means.append(sum(metric.value["pass_rate_bp"] for metric in found) // len(found))
    return composite(
        "AUTO-10", "basis_points", {"ref_bp": means[0], "gen_bp": means[1], "delta_bp": means[1] - means[0]}
    )
