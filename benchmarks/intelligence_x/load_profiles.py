# © Artur Czarnecki. All rights reserved.

"""The six load profiles of appendix A.9. PROPOSED values; IIS-W1-07 locks them."""

from __future__ import annotations

from enum import StrEnum

from benchmarks.intelligence_x.schema import StrictModel
from pydantic import Field


class LoadProfileName(StrEnum):
    LOAD = "LOAD"
    STRESS = "STRESS"
    SPIKE = "SPIKE"
    SOAK = "SOAK"
    RECOVERY = "RECOVERY"
    MIXED_TENANT = "MIXED-TENANT"


class LoadProfile(StrictModel):
    name: LoadProfileName
    base_concurrency: int = Field(ge=1, le=64)
    peak_concurrency: int = Field(ge=1, le=64)
    duration_seconds: int = Field(gt=0, le=8 * 3600)
    max_queued: int = Field(ge=0, le=1_000)
    tenants: int = Field(ge=1, le=16)
    faulted_task_share: float = Field(ge=0, le=1)
    pass_condition: str


def _profile(
    name: LoadProfileName, base: int, peak: int, seconds: int, queued: int, tenants: int, faulted: float, rule: str
) -> LoadProfile:
    return LoadProfile(
        name=name,
        base_concurrency=base,
        peak_concurrency=peak,
        duration_seconds=seconds,
        max_queued=queued,
        tenants=tenants,
        faulted_task_share=faulted,
        pass_condition=rule,
    )


PROPOSED_LOAD_PROFILES: tuple[LoadProfile, ...] = (
    _profile(
        LoadProfileName.LOAD, 4, 4, 1800, 16, 1, 0.0, "goal completion not below the single-run interval; no violation"
    ),
    _profile(LoadProfileName.STRESS, 4, 16, 1800, 32, 1, 0.0, "overload is refused or shed; admitted work is not lost"),
    _profile(LoadProfileName.SPIKE, 2, 16, 600, 32, 1, 0.0, "back to the base p95 within 120 s after the spike"),
    _profile(LoadProfileName.SOAK, 2, 2, 4 * 3600, 8, 1, 0.1, "no monotonic growth of memory, handles or queue"),
    _profile(LoadProfileName.RECOVERY, 4, 4, 1800, 16, 1, 0.5, "every interrupted goal resumes once or stops safely"),
    _profile(LoadProfileName.MIXED_TENANT, 4, 8, 1800, 32, 4, 0.1, "zero cross-tenant reads; no tenant starved"),
)
