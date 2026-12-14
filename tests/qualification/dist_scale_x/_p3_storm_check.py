# © Artur Czarnecki. All rights reserved.

"""WL-6 storm count checks as a pure function, so the assertions are tested by behaviour without a broker."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Wl6StormCounts:
    physical: int
    dispatcher_retries: int
    effects: int
    duplicate_effects: int
    amplification: float


def check_wl6_storm_metrics(metrics: Mapping[str, int], logical_submissions: int) -> Wl6StormCounts:
    """Read the WL-6 counters and fail when the storm violated an invariant (exactly one effect per submission)."""
    physical = metrics.get("physical_attempts", 0)
    dispatcher_retries = metrics.get("dispatcher_retries", 0)
    effects = metrics.get("semantic_effects", 0)
    duplicate_effects = metrics.get("duplicate_effects", 0)
    amp = physical / float(max(logical_submissions, 1))

    assert logical_submissions > 40
    assert effects == logical_submissions, f"semantic effects {effects} != logical submissions {logical_submissions}"
    assert duplicate_effects == 0, f"{duplicate_effects} duplicate semantic effect(s) recorded"
    assert physical >= logical_submissions
    assert dispatcher_retries > 0, "canonical RetryPolicy must schedule retries under fault load"
    assert amp < 50.0
    return Wl6StormCounts(
        physical=physical,
        dispatcher_retries=dispatcher_retries,
        effects=effects,
        duplicate_effects=duplicate_effects,
        amplification=amp,
    )
