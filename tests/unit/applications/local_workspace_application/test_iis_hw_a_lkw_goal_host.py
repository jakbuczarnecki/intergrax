# © Artur Czarnecki. All rights reserved.

"""IIS-HW-A: the LKW host submits goals only through the shared consumer boundary."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared.goal_consumer_adapter import GoalConsumerAdapter
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalId,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.contracts.goal_consumption import (
    GoalConsumptionRequest,
    GoalConsumptionStatus,
    GoalSubmissionRefusalReason,
    GoalSubmissionRefusedError,
)
from intergrax.fastapi_core.auth.api_key import ApiKeyIdentity
from intergrax.fastapi_core.auth.context import AuthContext
from intergrax.fastapi_core.context import RequestContext
from starlette.requests import Request

from local_workspace_application.host.factory import create_local_workspace_backend_app
from local_workspace_application.host.goal_submission import LKW_GOAL_CONSUMER, LkwGoalSubmission
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (
    LKW_TEST_HOST_TENANT_ID,
    lkw_strict_host,  # noqa: F401
    lkw_test_settings,
)

pytestmark = [pytest.mark.unit]

_USER = "user-1"


def _goal() -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=LKW_TEST_HOST_TENANT_ID,
        revision=1,
        parent=None,
        objective="find the note",
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=GoalCriterionId("note-found"),
                statement="the note is found",
                mandatory=True,
                verification_stage_kind=VerificationStageKind("receipt"),
                verification_ref="check:note",
                evidence_expectation="cited receipt",
            ),
        ),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:1",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id=_USER,
        accepted_at=datetime(2026, 12, 26, tzinfo=UTC),
    )


def _payload(goal: AcceptedGoal, *, submission: str | None = "submission:1") -> dict:
    return GoalConsumptionRequest(
        goal=goal,
        message="find the note",
        user_id=_USER,
        workspace_id="ws-1",
        human_submission_ref=submission,
    ).to_wire()


def _http_request(user_id: str | None = _USER) -> Request:
    request = Request({"type": "http", "headers": [], "state": {}})
    request.state.context = RequestContext(
        request_id="request-1",
        path="/goal",
        method="POST",
        tenant_id=LKW_TEST_HOST_TENANT_ID if user_id else None,
        user_id=user_id,
        auth=AuthContext(True, LKW_TEST_HOST_TENANT_ID, user_id, ()) if user_id else None,
    )
    return request


class _UnreachableExecution:
    async def execute(self, task):
        raise AssertionError("a refused submission must not run")


@pytest.mark.parametrize(
    ("user_id", "submission", "reason"),
    [
        (None, "submission:1", GoalSubmissionRefusalReason.HUMAN_SUBMISSION_REQUIRED),
        (_USER, None, GoalSubmissionRefusalReason.HUMAN_SUBMISSION_REQUIRED),
        ("user-2", "submission:1", GoalSubmissionRefusalReason.ACTOR_MISMATCH),
    ],
)
def test_lkw_refuses_a_submission_the_host_did_not_authenticate(
    user_id: str | None,
    submission: str | None,
    reason: GoalSubmissionRefusalReason,
) -> None:
    boundary = LkwGoalSubmission(GoalConsumerAdapter(LKW_GOAL_CONSUMER, _UnreachableExecution()))

    with pytest.raises(GoalSubmissionRefusedError) as refused:
        asyncio.run(boundary.submit(_http_request(user_id), _payload(_goal(), submission=submission)))

    assert refused.value.reason is reason


class _Goals:
    def __init__(self, goal: AcceptedGoal) -> None:
        self.goal = goal
        self.asked: list[AcceptedGoalId] = []

    def load_current_accepted_goal(self, *, tenant_id: str, goal_id: AcceptedGoalId) -> AcceptedGoal | None:
        self.asked.append(goal_id)
        if tenant_id != self.goal.tenant_id or goal_id != self.goal.goal_id:
            return None
        return self.goal


def _app(*, accepted_goals_enabled: bool = False, **composition):
    settings = lkw_test_settings(
        accepted_goals_enabled=accepted_goals_enabled,
        include_mcp=False,
        include_scheduler=False,
        api_keys_map={"key-1": ApiKeyIdentity(tenant_id=LKW_TEST_HOST_TENANT_ID, user_id=_USER, scopes=())},
    )
    return create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(settings),
        settings=settings,
        **composition,
    )


@pytest.mark.usefixtures("lkw_strict_host")
def test_lkw_without_a_goal_source_refuses_the_goal_at_admission() -> None:
    goal = _goal()
    app = _app()

    with TestClient(app):
        result = asyncio.run(app.state.submit_goal(_http_request(), _payload(goal)))

    assert result.status is GoalConsumptionStatus.REFUSED
    assert result.refusal_reason == "accepted_goal_unavailable"


@pytest.mark.usefixtures("lkw_strict_host")
def test_lkw_goal_without_a_receipt_owner_is_never_verified() -> None:
    goal = _goal()
    goals = _Goals(goal)
    app = _app(accepted_goal_source=goals)

    with TestClient(app):
        result = asyncio.run(app.state.submit_goal(_http_request(), _payload(goal)))

    assert goals.asked
    assert result.status is GoalConsumptionStatus.INCOMPLETE
    assert result.unmet_criteria == ("note-found",)


def test_lkw_accepted_goals_are_off_unless_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOCAL_WORKSPACE_ACCEPTED_GOALS_ENABLED", raising=False)
    assert LocalWorkspaceBackendSettings.from_env().accepted_goals_enabled is False

    monkeypatch.setenv("LOCAL_WORKSPACE_ACCEPTED_GOALS_ENABLED", "true")
    assert LocalWorkspaceBackendSettings.from_env().accepted_goals_enabled is True


@pytest.mark.usefixtures("lkw_strict_host")
def test_lkw_strict_host_with_accepted_goals_refuses_to_start_without_the_serving_binding() -> None:
    with pytest.raises(ValueError, match="strict serving tenant binding"):
        _app(accepted_goals_enabled=True)
