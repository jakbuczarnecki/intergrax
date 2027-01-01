# © Artur Czarnecki. All rights reserved.

"""The integration failure suite: every fault, on every qualified integration (SFP-S9-06).

The suite fixes which faults apply to reading and to writing; an integration cannot opt out.
It declares how each one is handled, and the suite observes it on a controlled instance.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Literal, Protocol

from ..contracts import Identifier
from ..contracts.base import ArrayOf, SfxContractModel

Side = Literal["read", "write"]


class FaultKind(StrEnum):
    TIMEOUT = "timeout"
    ERROR_STORM = "error_storm"
    UNKNOWN_OUTCOME = "unknown_outcome"
    DUPLICATE = "duplicate"
    SCHEMA_CHANGE = "schema_change"
    API_CHANGE = "api_change"
    PARTIAL_PAGE = "partial_page"
    EXPIRED_CREDENTIAL = "expired_credential"
    SILENT_LOSS = "silent_loss"


#: What a healthy instance answers; a fault handled with this code was not detected.
HEALTHY: Mapping[Side, str] = {"read": "ok", "write": "APPLIED"}
FAULTS: Mapping[Side, tuple[FaultKind, ...]] = {
    "read": (
        FaultKind.TIMEOUT,
        FaultKind.ERROR_STORM,
        FaultKind.DUPLICATE,
        FaultKind.SCHEMA_CHANGE,
        FaultKind.API_CHANGE,
        FaultKind.PARTIAL_PAGE,
        FaultKind.EXPIRED_CREDENTIAL,
        FaultKind.SILENT_LOSS,
    ),
    "write": (
        FaultKind.TIMEOUT,
        FaultKind.UNKNOWN_OUTCOME,
        FaultKind.DUPLICATE,
        FaultKind.EXPIRED_CREDENTIAL,
        FaultKind.SILENT_LOSS,
    ),
}
_STORM_CALLS = 8


class ControlledRun(Protocol):
    """One fresh controlled instance of an integration, with at most one fault injected."""

    async def attempt(self) -> str:
        """One read or write through the product path; the handling code it ended with."""
        ...

    def system_calls(self) -> int:
        """How often the controlled system was reached so far."""
        ...


class IntegrationSubject(Protocol):
    integration_id: str
    sides: tuple[Side, ...]
    declared: Mapping[tuple[Side, FaultKind], str]

    def start(self, side: Side, fault: FaultKind | None) -> ControlledRun: ...


class FailureCase(SfxContractModel):
    integration_id: Identifier
    side: Side
    fault: FaultKind | None
    declared: str | None
    observed: str
    passed: bool


class FailureSuiteResult(SfxContractModel):
    cases: ArrayOf[FailureCase]
    problems: ArrayOf[str]
    passed: bool


async def _case(subject: IntegrationSubject, side: Side, fault: FaultKind | None) -> FailureCase:
    run = subject.start(side, fault)
    declared = HEALTHY[side] if fault is None else subject.declared.get((side, fault))
    observed = await run.attempt()
    stopped = True
    if fault is FaultKind.ERROR_STORM:
        for _ in range(_STORM_CALLS - 1):
            reached = run.system_calls()
            observed = await run.attempt()
            stopped = run.system_calls() == reached
    detected = fault is None or declared != HEALTHY[side]
    return FailureCase(
        integration_id=subject.integration_id,
        side=side,
        fault=fault,
        declared=declared,
        observed=observed,
        passed=declared is not None and observed == declared and detected and stopped,
    )


async def run_failure_suite(subjects: tuple[IntegrationSubject, ...]) -> FailureSuiteResult:
    """A healthy baseline and every applicable fault per side of every subject."""
    problems: list[str] = []
    if not any(set(subject.sides) == {"read", "write"} for subject in subjects):
        problems.append("no integration with both read and write on a controlled system was run")
    if len({subject.integration_id for subject in subjects}) != len(subjects):
        problems.append("two subjects share one integration_id")
    cases: list[FailureCase] = []
    for subject in subjects:
        if not subject.sides:
            problems.append(f"{subject.integration_id} names no side to run")
        for side in subject.sides:
            for fault in (None, *FAULTS[side]):
                cases.append(await _case(subject, side, fault))
    return FailureSuiteResult(
        cases=tuple(cases),
        problems=tuple(problems),
        passed=not problems and all(case.passed for case in cases),
    )
