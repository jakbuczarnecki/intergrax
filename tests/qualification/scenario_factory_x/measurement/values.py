# © Artur Czarnecki. All rights reserved.

"""Metric values, run context and the measurement rules MS-1, MS-2, MS-3, MS-4, MS-7, MS-8."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
INSUFFICIENT_SAMPLES = "insufficient_samples"
MEASURED = "MEASURED"
MIN_PERCENTILE_SAMPLES = 20
ENGINEERING_MODES = ("DETERMINISTIC_SCAFFOLD", "AGENTIC_ENGINEERING")
SETS = ("REF", "GEN")
_SHA = re.compile(r"[0-9a-f]{40}")

Number = int | float


class MeasurementRefused(ValueError):
    """An input breaks a measurement rule; nothing is computed from it."""


@dataclass(frozen=True)
class Metric:
    """One value of one metric. ``samples`` are the numbers an aggregate is built from."""

    metric_id: str
    unit: str
    value: Any = None
    reason: str | None = None
    samples: tuple[Number, ...] = ()
    sources: tuple[str, ...] = ()

    @property
    def status(self) -> str:
        return MEASURED if self.reason is None else INSUFFICIENT_EVIDENCE

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "unit": self.unit,
            "status": self.status,
            "value": self.value,
            "reason": self.reason,
            "sources": list(self.sources),
        }


def measured(metric_id: str, unit: str, value: Number, *sources: str) -> Metric:
    return Metric(metric_id, unit, value=value, samples=(value,), sources=sources)


def composite(metric_id: str, unit: str, value: Any, *sources: str) -> Metric:
    """A value with several parts; it takes no part in a numeric distribution."""
    return Metric(metric_id, unit, value=value, sources=sources)


def sampled(metric_id: str, unit: str, samples: Sequence[Number], *sources: str) -> Metric:
    if not samples:
        return missing(metric_id, unit, "no sample was observed")
    return Metric(metric_id, unit, value=distribution(samples), samples=tuple(samples), sources=sources)


def missing(metric_id: str, unit: str, reason: str) -> Metric:
    return Metric(metric_id, unit, reason=reason)


def nearest_rank(ordered: Sequence[Number], percent: int) -> Number:
    """Nearest-rank percentile of an ascending, non-empty sequence."""
    rank = max(1, math.ceil(percent * len(ordered) / 100))
    return ordered[rank - 1]


def percentile(samples: Sequence[Number], percent: int) -> Number | str:
    if len(samples) < MIN_PERCENTILE_SAMPLES:
        return INSUFFICIENT_SAMPLES
    return nearest_rank(sorted(samples), percent)


def distribution(samples: Sequence[Number]) -> dict[str, Any]:
    """MS-8 report of a non-empty sample set."""
    if not samples:
        raise MeasurementRefused("a distribution needs at least one sample")
    return {
        "n": len(samples),
        "median": percentile(samples, 50),
        "p10": percentile(samples, 10),
        "p90": percentile(samples, 90),
        "min": min(samples),
        "max": max(samples),
    }


@dataclass(frozen=True)
class RunContext:
    """What every value is bound to (MS-1, MS-2, MS-3, MS-7)."""

    run_id: str
    measurement_sha: str
    clean_tree: bool
    environment: Mapping[str, str]
    engineering_mode: str
    set_id: str
    scenario_id: str
    purpose: str = "DEVELOPMENT_CHECK"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", self.run_id):
            raise MeasurementRefused("run_id is not a valid path segment")
        if not _SHA.fullmatch(self.measurement_sha):
            raise MeasurementRefused("MS-1: measurement_sha must be a 40-hex commit")
        if self.clean_tree is not True:
            raise MeasurementRefused("MS-1: a run from a dirty tree is invalid")
        if not self.environment.get("os") or not self.environment.get("profile"):
            raise MeasurementRefused("MS-2: the environment needs os and profile")
        if self.engineering_mode not in ENGINEERING_MODES:
            raise MeasurementRefused("MS-7: unknown engineering mode")
        if self.set_id not in SETS:
            raise MeasurementRefused("MS-7: the set is REF or GEN")
        if not self.scenario_id:
            raise MeasurementRefused("scenario_id is required")

    @property
    def artifact_path(self) -> str:
        return f".tmp/proof/sfx/{self.run_id}/"

    @property
    def group(self) -> tuple[str, str, str, str, tuple[tuple[str, str], ...]]:
        """Values are aggregated only inside one group (MS-4, MS-7)."""
        environment = tuple(sorted(self.environment.items()))
        return (self.measurement_sha, self.set_id, self.engineering_mode, self.purpose, environment)
