# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Recorded progress facts and the typed non-progress verdict (IIS-W3-06).

An observation holds only facts that already exist: the accepted plan and revision, the
criterion projection, node results, tool attempts and long operations still running. Unknown
stays ``None``. The history of observations travels with the accepted plan; this module
defines no store.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class ProgressAction(StrEnum):
    CONTINUE = "continue"
    ALTERNATIVE = "alternative"
    STOP = "stop"


class NonProgressKind(StrEnum):
    REPEATED_PLAN = "repeated_plan"
    IDENTICAL_TOOL_RETRY = "identical_tool_retry"
    REVISIONS_WITHOUT_PROGRESS = "revisions_without_progress"


@dataclass(frozen=True, slots=True)
class ToolAttemptFact:
    """One tool attempt. ``evidence_digest`` is ``None`` when it recorded no result."""

    operation: str
    arguments_digest: str
    evidence_digest: str | None = None
    # IIS-W5-03 verdict of the result; a rejected result is not evidence.
    verdict: str | None = None

    @property
    def accepted_evidence(self) -> str | None:
        return None if self.verdict == "rejected" else self.evidence_digest


@dataclass(frozen=True, slots=True)
class ProgressObservation:
    """Facts recorded at one point of a run."""

    plan_id: str
    plan_revision: int
    plan_signature: str
    # True when this observation is the admission of a plan or of a plan revision.
    admitted: bool = False
    # ``None`` means no criterion projection exists, which is not "nothing satisfied".
    satisfied_criteria: tuple[str, ...] | None = None
    unmet_criteria: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    tool_attempts: tuple[ToolAttemptFact, ...] = ()
    running_operations: tuple[str, ...] = ()
    # Repeated element the run was asked to avoid when this alternative was taken.
    alternative_for: str | None = None
    planning_attempts: int | None = None
    planning_latency_ms: float | None = None

    def to_wire(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> ProgressObservation:
        satisfied = value.get("satisfied_criteria")
        return cls(
            plan_id=str(value["plan_id"]),
            plan_revision=int(value["plan_revision"]),
            plan_signature=str(value["plan_signature"]),
            admitted=bool(value.get("admitted")),
            satisfied_criteria=None if satisfied is None else tuple(satisfied),
            unmet_criteria=tuple(value.get("unmet_criteria") or ()),
            evidence=tuple(value.get("evidence") or ()),
            tool_attempts=tuple(ToolAttemptFact(**item) for item in value.get("tool_attempts") or ()),
            running_operations=tuple(value.get("running_operations") or ()),
            alternative_for=value.get("alternative_for"),
            planning_attempts=value.get("planning_attempts"),
            planning_latency_ms=value.get("planning_latency_ms"),
        )


@dataclass(frozen=True, slots=True)
class PlanningOverhead:
    """What planning has consumed so far. ``None`` means not recorded."""

    planning_attempts: int | None
    revisions: int
    planning_latency_ms: float | None
    total_tokens: int | None = None
    cost: float | None = None


@dataclass(frozen=True, slots=True)
class ProgressVerdict:
    action: ProgressAction
    planning: PlanningOverhead
    kind: NonProgressKind | None = None
    repeated_element: str | None = None
    unmet_criteria: tuple[str, ...] = ()
    reason: str = ""

    def to_metadata(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "kind": None if self.kind is None else self.kind.value,
            "repeated_element": self.repeated_element,
            "unmet_criteria": list(self.unmet_criteria),
            "reason": self.reason,
            "planning": asdict(self.planning),
        }
