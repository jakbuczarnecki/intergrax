# © Artur Czarnecki. All rights reserved.

"""LKW as a consumer of the shared goal boundary (IIS-W8-07 adapter on the LKW host).

The submitting actor is the principal the HTTP authentication of this request verified. A
payload, a header and the operator-declared local principal cannot supply it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from intergrax.applications._shared.goal_consumer_adapter import GoalConsumer, GoalConsumerAdapter
from intergrax.contracts.actor_identity import ActorIdentity, ActorKind
from intergrax.contracts.goal_consumption import (
    GoalConsumptionResult,
    GoalSubmissionRefusalReason,
    GoalSubmissionRefusedError,
)
from intergrax.contracts.structured_json_value import JsonValue
from intergrax.fastapi_core.context import get_request_context
from starlette.requests import Request

# Human-only: no LKW decision permits an automated producer to submit a goal (HO-2 posture).
LKW_GOAL_CONSUMER = GoalConsumer("local_workspace_application", requires_human_submission=True)


@dataclass(frozen=True, slots=True)
class LkwGoalSubmission:
    adapter: GoalConsumerAdapter

    async def submit(self, request: Request, payload: Mapping[str, JsonValue]) -> GoalConsumptionResult:
        return await self.adapter.submit_payload(payload, actor=_authenticated_actor(request))


def _authenticated_actor(request: Request) -> ActorIdentity:
    context = get_request_context(request)
    if context.auth is None or not context.auth.is_authenticated or not context.user_id or not context.tenant_id:
        raise GoalSubmissionRefusedError(
            GoalSubmissionRefusalReason.HUMAN_SUBMISSION_REQUIRED,
            "the request carries no authenticated user",
        )
    return ActorIdentity(kind=ActorKind.USER, actor_id=context.user_id, tenant_id=context.tenant_id)


__all__ = [
    "LKW_GOAL_CONSUMER",
    "LkwGoalSubmission",
]
