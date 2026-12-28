# © Artur Czarnecki. All rights reserved.

"""Measured values of REF-2 and REF-3 (reported, never judged here)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# design/SFX_METRICS.md measurement rules: nearest rank, no percentile below 20 samples.
MIN_SAMPLES = 20


@dataclass(frozen=True)
class Measured:
    """``value`` is ``None`` when unobserved; ``reason`` then says why."""

    name: str
    value: float | None
    samples: int
    reason: str = ""


def p95(name: str, samples: Sequence[float]) -> Measured:
    if len(samples) < MIN_SAMPLES:
        return Measured(name, None, len(samples), "insufficient_samples")
    ordered = sorted(samples)
    return Measured(name, ordered[math.ceil(0.95 * len(ordered)) - 1], len(ordered))


def rate(name: str, count: int, seconds: float | None) -> Measured:
    if count < 1 or seconds is None or seconds <= 0:
        return Measured(name, None, max(count, 0), "not_observed")
    return Measured(name, count / seconds, count)
