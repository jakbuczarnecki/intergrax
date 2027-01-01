# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""One consumer request and result for goal-bound work, shared by all applications (IIS-W2-06).

A fact the run did not record is ``None``, never zero, and a goal without its mandatory evidence
is ``INCOMPLETE``, never a success. The result is projected from run metadata by the consumer
(``applications/_shared/goal_result_projection.py``).

The request has a versioned wire form (IIS-W8-07). Each revision has one exact field set;
anything else is refused, never read as another revision. Revision 1 is the IIS-W2-06 field
set and carries no revision key.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalError,
    GoalRevisionRef,
    accepted_goal_from_wire,
)
from intergrax.contracts.structured_json_value import JsonValue, StructuredJsonObject

GOAL_COMPLETION_KEY = "goal_completion.v1"
GOAL_REFUSAL_KEY = "goal_refusal.v1"
GOAL_OUTCOME_KEY = "goal_outcome.v1"

GOAL_CONSUMER_CONTRACT_REVISION = 2
_REVISION_KEY = "contract_revision"
_REVISION_1_FIELDS = frozenset({"goal", "message", "user_id", "workspace_id"})
_REVISION_2_FIELDS = _REVISION_1_FIELDS | {_REVISION_KEY, "human_submission_ref"}


class GoalConsumptionStatus(StrEnum):
    """What a consumer may conclude from one run."""

    VERIFIED = "verified"
    INCOMPLETE = "incomplete"
    REFUSED = "refused"
    STOPPED = "stopped"


class GoalSubmissionRefusalReason(StrEnum):
    """Why a submission was refused at the consumer boundary, before any run."""

    HUMAN_SUBMISSION_REQUIRED = "human_submission_required"
    AUTOMATED_SUBMISSION = "automated_submission"
    ACTOR_MISMATCH = "actor_mismatch"
    TENANT_MISMATCH = "tenant_mismatch"
    UNKNOWN_CONTRACT_REVISION = "unknown_contract_revision"
    INCOMPATIBLE_PAYLOAD = "incompatible_payload"


class GoalSubmissionRefusedError(ValueError):
    """A refused submission; ``reason`` is the stable part, the text is not."""

    def __init__(self, reason: GoalSubmissionRefusalReason, detail: str) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason


@dataclass(frozen=True, slots=True)
class GoalConsumptionRequest:
    """One accepted goal revision and the input of the work that pursues it."""

    goal: AcceptedGoal
    message: str
    user_id: str
    workspace_id: str
    # Points at the record of the human act that submitted the intent; not proof by itself.
    human_submission_ref: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("message", self.message),
            ("user_id", self.user_id),
            ("workspace_id", self.workspace_id),
        ):
            if not value.strip():
                raise ValueError(f"GoalConsumptionRequest.{name} must be non-empty")
        if self.human_submission_ref is not None and not self.human_submission_ref.strip():
            raise ValueError("GoalConsumptionRequest.human_submission_ref must be non-empty")

    @property
    def tenant_id(self) -> str:
        return self.goal.tenant_id

    @property
    def goal_ref(self) -> GoalRevisionRef:
        return self.goal.revision_ref

    def to_wire(self) -> StructuredJsonObject:
        """The request in the current contract revision."""
        return {
            _REVISION_KEY: GOAL_CONSUMER_CONTRACT_REVISION,
            "goal": self.goal.to_wire(),
            "message": self.message,
            "user_id": self.user_id,
            "workspace_id": self.workspace_id,
            "human_submission_ref": self.human_submission_ref,
        }


def goal_consumption_request_from_wire(payload: Mapping[str, JsonValue]) -> GoalConsumptionRequest:
    """Decode a request of the current or the previous revision, strictly."""
    if _REVISION_KEY in payload:
        revision = payload[_REVISION_KEY]
        if type(revision) is not int or revision != GOAL_CONSUMER_CONTRACT_REVISION:
            raise GoalSubmissionRefusedError(
                GoalSubmissionRefusalReason.UNKNOWN_CONTRACT_REVISION,
                f"contract_revision {revision!r}",
            )
        expected = _REVISION_2_FIELDS
    else:
        expected = _REVISION_1_FIELDS
    if set(payload) != expected:
        raise _incompatible(f"fields {sorted(payload)!r}, expected {sorted(expected)!r}")
    goal = payload.get("goal")
    message, user_id, workspace_id = (payload.get(name) for name in ("message", "user_id", "workspace_id"))
    submission = payload.get("human_submission_ref")
    if not isinstance(goal, Mapping):
        raise _incompatible("goal must be a mapping")
    if not (isinstance(message, str) and isinstance(user_id, str) and isinstance(workspace_id, str)):
        raise _incompatible("message, user_id and workspace_id must be text")
    if submission is not None and not isinstance(submission, str):
        raise _incompatible("human_submission_ref must be text or null")
    try:
        return GoalConsumptionRequest(
            goal=accepted_goal_from_wire(goal),
            message=message,
            user_id=user_id,
            workspace_id=workspace_id,
            human_submission_ref=submission,
        )
    except (AcceptedGoalError, ValueError) as exc:
        raise _incompatible(str(exc)) from exc


def _incompatible(detail: str) -> GoalSubmissionRefusedError:
    return GoalSubmissionRefusedError(GoalSubmissionRefusalReason.INCOMPATIBLE_PAYLOAD, detail)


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


__all__ = [
    "GOAL_COMPLETION_KEY",
    "GOAL_CONSUMER_CONTRACT_REVISION",
    "GOAL_OUTCOME_KEY",
    "GOAL_REFUSAL_KEY",
    "GoalConsumptionRequest",
    "GoalConsumptionResult",
    "GoalConsumptionStatus",
    "GoalCostFacts",
    "GoalSubmissionRefusalReason",
    "GoalSubmissionRefusedError",
    "goal_consumption_request_from_wire",
]
