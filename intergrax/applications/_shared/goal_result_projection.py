# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Project the metadata of one finished run onto the shared consumer result (IIS-W2-06).

It stores nothing and verifies nothing: criterion verdicts come from the goal completion
projection.
"""

from __future__ import annotations

from collections.abc import Mapping

from intergrax.contracts.accepted_goal import AcceptedGoal
from intergrax.contracts.goal_consumption import (
    GOAL_COMPLETION_KEY,
    GOAL_REFUSAL_KEY,
    GoalConsumptionResult,
    GoalConsumptionStatus,
    GoalCostFacts,
)

_PROGRESS_VERDICT_KEY = "progress_verdict.v1"
# Written by root Execution admission, before any run exists.
_ADMISSION_REFUSAL_KEY = "goal_admission_refusal"
_VERIFIED_VERDICT = "verified_complete"
_SATISFIED = "satisfied"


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
    stop = _text(verdict.get("kind")) if isinstance(verdict, Mapping) and verdict.get("action") == "stop" else None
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


__all__ = ["goal_consumption_result"]
