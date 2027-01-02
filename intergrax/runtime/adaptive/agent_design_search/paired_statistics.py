# © Artur Czarnecki. All rights reserved.

"""The one 95 percent Student t interval of a mean paired difference (AHS-W4-04, AHS-W5-05)."""

from __future__ import annotations

import math
from collections.abc import Sequence

# Two-sided 95 percent Student t critical values for 1..30 degrees of freedom; beyond, the last
# value is kept, which only widens the interval.
_T = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip


def paired_t_interval(differences: Sequence[float]) -> tuple[float, float, float] | None:
    """``(mean, lower, upper)`` of the paired differences; None with fewer than two samples."""
    count = len(differences)
    if count < 2:
        return None
    mean = math.fsum(differences) / count
    variance = math.fsum((value - mean) ** 2 for value in differences) / (count - 1)
    half = _T[min(count - 1, len(_T)) - 1] * math.sqrt(variance / count)
    return mean, mean - half, mean + half
