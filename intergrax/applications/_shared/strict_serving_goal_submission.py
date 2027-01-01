# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Goal submission of a strict serving session, behind the HTTP caller authority of that session.

The submitting actor is the principal the authentication of this request verified, authorized
against the serving tenant binding. The actor tenant is the binding tenant: nothing in the
payload or in the request body can supply it, so a goal of another tenant is refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from starlette.requests import Request

from intergrax.applications._shared.goal_consumer_adapter import GoalConsumerAdapter
from intergrax.applications._shared.strict_production_serving_execution_tenant_authority import (
    StrictProductionServingExecutionTenantBinding,
)
from intergrax.applications._shared.strict_production_serving_http_caller_authorization import (
    authorize_strict_production_serving_http_caller,
    request_identity_from_strict_production_http_auth,
)
from intergrax.applications._shared.strict_production_serving_http_execution_principal import (
    bind_strict_serving_http_caller_principal,
)
from intergrax.contracts.actor_identity import ActorIdentity, ActorKind
from intergrax.contracts.goal_consumption import (
    GoalConsumptionResult,
    GoalSubmissionRefusalReason,
    GoalSubmissionRefusedError,
)
from intergrax.contracts.structured_json_value import JsonValue
from intergrax.fastapi_core.context import get_request_context


@dataclass(frozen=True, slots=True)
class StrictServingGoalSubmission:
    adapter: GoalConsumerAdapter
    binding: StrictProductionServingExecutionTenantBinding

    async def submit(self, request: Request, payload: Mapping[str, JsonValue]) -> GoalConsumptionResult:
        auth = get_request_context(request).auth
        if auth is None or not auth.is_authenticated:
            raise GoalSubmissionRefusedError(
                GoalSubmissionRefusalReason.HUMAN_SUBMISSION_REQUIRED,
                "the request carries no authenticated user",
            )
        authorize_strict_production_serving_http_caller(auth, binding=self.binding)
        principal = request_identity_from_strict_production_http_auth(auth)
        if principal.user_id is None:
            raise GoalSubmissionRefusedError(
                GoalSubmissionRefusalReason.HUMAN_SUBMISSION_REQUIRED,
                "the request carries no authenticated user",
            )
        actor = ActorIdentity(
            kind=ActorKind.USER,
            actor_id=principal.user_id,
            tenant_id=self.binding.authoritative_execution_tenant_id,
        )
        with bind_strict_serving_http_caller_principal(principal):
            return await self.adapter.submit_payload(payload, actor=actor)


__all__ = [
    "StrictServingGoalSubmission",
]
