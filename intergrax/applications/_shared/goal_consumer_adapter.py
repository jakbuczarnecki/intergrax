# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Neutral consumer boundary for goal-bound work (IIS-W8-07).

A consumer brings its own accepted goal and criteria; this adapter adds no domain rule,
no verification and no run path of its own. It decides only who may submit, then calls
``consume_goal`` on the host execution. Admission, progress and outcome are read from the
shared ``GoalConsumptionResult``; a boundary refusal raises ``GoalSubmissionRefusedError``.

A host that owns accepted goals passes its recorder: the admitted human submission is the
acceptance, recorded before the run so admission reads it from the durable owner.

``actor`` is the identity the host authenticated. It is never taken from the payload, so a
payload cannot declare itself human.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from intergrax.applications._shared.harness_host_runtime import GoalExecutionPort, consume_goal
from intergrax.contracts.accepted_goal import AcceptedGoal, GoalRevisionRef
from intergrax.contracts.actor_identity import ActorIdentity, ActorKind
from intergrax.contracts.goal_consumption import (
    GoalConsumptionRequest,
    GoalConsumptionResult,
    GoalSubmissionRefusalReason,
    GoalSubmissionRefusedError,
    goal_consumption_request_from_wire,
)


class AcceptedGoalRecorder(Protocol):
    def accept(
        self,
        goal: AcceptedGoal,
        *,
        actor: ActorIdentity,
        human_submission_ref: str | None,
    ) -> GoalRevisionRef: ...


@dataclass(frozen=True, slots=True)
class GoalConsumer:
    """One consumer as the host registers it; the consumer does not choose this per request."""

    consumer_id: str
    # Fail closed: a host must state that no human-only submission rule binds this consumer.
    requires_human_submission: bool = True

    def __post_init__(self) -> None:
        if not self.consumer_id.strip():
            raise ValueError("GoalConsumer.consumer_id must be non-empty")


@dataclass(frozen=True, slots=True)
class GoalConsumerAdapter:
    consumer: GoalConsumer
    execution: GoalExecutionPort
    recorder: AcceptedGoalRecorder | None = None

    async def submit(
        self,
        request: GoalConsumptionRequest,
        *,
        actor: ActorIdentity,
    ) -> GoalConsumptionResult:
        self._admit_submitter(request, actor)
        if self.recorder is not None:
            self.recorder.accept(request.goal, actor=actor, human_submission_ref=request.human_submission_ref)
        return await consume_goal(self.execution, request)

    async def submit_payload(
        self,
        payload: Mapping[str, object],
        *,
        actor: ActorIdentity,
    ) -> GoalConsumptionResult:
        return await self.submit(goal_consumption_request_from_wire(payload), actor=actor)

    def _admit_submitter(self, request: GoalConsumptionRequest, actor: ActorIdentity) -> None:
        if actor.tenant_id != request.tenant_id:
            raise self._refused(GoalSubmissionRefusalReason.TENANT_MISMATCH, "actor belongs to another tenant")
        if not self.consumer.requires_human_submission:
            return
        if actor.kind is not ActorKind.USER:
            raise self._refused(GoalSubmissionRefusalReason.AUTOMATED_SUBMISSION, f"actor kind {actor.kind.value}")
        if request.human_submission_ref is None:
            raise self._refused(GoalSubmissionRefusalReason.HUMAN_SUBMISSION_REQUIRED, "no submission reference")
        if actor.actor_id != request.user_id:
            raise self._refused(GoalSubmissionRefusalReason.ACTOR_MISMATCH, "user_id is not the submitting actor")

    def _refused(self, reason: GoalSubmissionRefusalReason, detail: str) -> GoalSubmissionRefusedError:
        return GoalSubmissionRefusedError(reason, f"consumer {self.consumer.consumer_id}: {detail}")


__all__ = [
    "AcceptedGoalRecorder",
    "GoalConsumer",
    "GoalConsumerAdapter",
]
