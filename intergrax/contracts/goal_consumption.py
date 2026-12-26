# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""One consumer request and result for goal-bound work, shared by all applications (IIS-W2-06).

The result is read from the facts one run left on its result metadata. It stores nothing and
verifies nothing: criterion verdicts come from the goal completion projection. A fact the run
did not record is ``None``, never zero, and a goal without its mandatory evidence is
``INCOMPLETE``, never a success.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from intergrax.contracts.accepted_goal import AcceptedGoal, GoalRevisionRef

GOAL_COMPLETION_KEY = "goal_completion.v1"
GOAL_REFUSAL_KEY = "goal_refusal.v1"
GOAL_OUTCOME_KEY = "goal_outcome.v1"
_PROGRESS_VERDICT_KEY = "progress_verdict.v1"
# Written by root Execution admission, before any run exists.
_ADMISSION_REFUSAL_KEY = "goal_admission_refusal"
_VERIFIED_VERDICT = "verified_complete"
_SATISFIED = "satisfied"


class GoalConsumptionStatus(StrEnum):
    """What a consumer may conclude from one run."""

    VERIFIED = "verified"
    INCOMPLETE = "incomplete"
    REFUSED = "refused"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class GoalConsumptionRequest:
    """One accepted goal revision and the input of the work that pursues it."""

    goal: AcceptedGoal
    message: str
    user_id: str
    workspace_id: str

    def __post_init__(self) -> None:
        for name in ("message", "user_id", "workspace_id"):
            if not getattr(self, name).strip():
                raise ValueError(f"GoalConsumptionRequest.{name} must be non-empty")

    @property
    def tenant_id(self) -> str:
        return self.goal.tenant_id

    @property
    def goal_ref(self) -> GoalRevisionRef:
        return self.goal.revision_ref


@dataclass(frozen=True, slots=True)
class GoalCostFacts:
    """Cost and overhead of the run; ``None`` means the run did not record the fact."""

    cost_micros: int | None = None
    total_tokens: int | None = None
    model_calls: int | None = None
    planning_latency_ms: float | None = None


@dataclass(frozen=True, slots=True)
class GoalConsumptionResult:
    goal_ref: GoalRevisionRef
    status: GoalConsumptionStatus
    verified_criteria: tuple[str, ...]
    unmet_criteria: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    plan_id: str | None
    plan_revision: int | None
    cost: GoalCostFacts
    refusal_reason: str | None = None
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        if self.status is GoalConsumptionStatus.VERIFIED and self.unmet_criteria:
            raise ValueError("a verified goal result cannot carry unmet criteria")


def goal_consumption_result(
    goal: AcceptedGoal,
    metadata: Mapping[str, object],
    *,
    plan_id: str | None = None,
    plan_revision: int | None = None,
    cost: GoalCostFacts | None = None,
) -> GoalConsumptionResult:
    """Project the metadata of one finished run onto the shared consumer result."""
    completion = metadata.get(GOAL_COMPLETION_KEY)
    if not isinstance(completion, Mapping) or completion.get("goal_digest") != goal.digest:
        completion = {}
    criteria = [item for item in completion.get("criteria", ()) if isinstance(item, Mapping)]
    verified = tuple(str(item["criterion_id"]) for item in criteria if item.get("status") == _SATISFIED)
    unmet = tuple(
        str(item.criterion_id)
        for item in goal.success_criteria
        if item.mandatory and str(item.criterion_id) not in verified
    )
    evidence = tuple(str(ref) for item in criteria for ref in item.get("evidence_refs", ()))
    refusal = _text(metadata.get(GOAL_REFUSAL_KEY)) or _text(metadata.get(_ADMISSION_REFUSAL_KEY))
    verdict = metadata.get(_PROGRESS_VERDICT_KEY)
    stopped = isinstance(verdict, Mapping) and verdict.get("action") == "stop"
    stop = _text(verdict.get("kind")) if stopped else None
    if refusal is not None:
        status = GoalConsumptionStatus.REFUSED
    elif completion.get("verdict") == _VERIFIED_VERDICT and not unmet:
        status = GoalConsumptionStatus.VERIFIED
    elif stop is not None:
        status = GoalConsumptionStatus.STOPPED
    else:
        status = GoalConsumptionStatus.INCOMPLETE
    return GoalConsumptionResult(
        goal_ref=goal.revision_ref,
        status=status,
        verified_criteria=verified,
        unmet_criteria=unmet,
        evidence_refs=evidence,
        plan_id=plan_id,
        plan_revision=plan_revision,
        cost=cost or GoalCostFacts(),
        refusal_reason=refusal,
        stop_reason=stop,
    )


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


__all__ = [
    "GOAL_COMPLETION_KEY",
    "GOAL_OUTCOME_KEY",
    "GOAL_REFUSAL_KEY",
    "GoalConsumptionRequest",
    "GoalConsumptionResult",
    "GoalConsumptionStatus",
    "GoalCostFacts",
    "goal_consumption_result",
]
