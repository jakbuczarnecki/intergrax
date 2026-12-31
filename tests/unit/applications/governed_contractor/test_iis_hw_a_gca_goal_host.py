# © Artur Czarnecki. All rights reserved.

"""IIS-HW-A: the shipped strict GCA host runs accepted goals under its serving tenant binding."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi import HTTPException
from intergrax.applications._shared import harness_host_runtime
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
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
from intergrax.fastapi_core.auth.context import AuthContext
from intergrax.fastapi_core.context import RequestContext
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.runtime.execution.budget.run_budget_ledger_selection import (
    ENV_RUN_BUDGET_LEDGER_DB,
    DurableRunBudgetLedgerFactory,
)
from intergrax.runtime.execution.continuation.persistence import (
    ExecutionContinuationDurableBacking,
    execution_continuation_state_store_from_durable_export,
    export_durable_continuation_state,
)
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from starlette.requests import Request
from testing_support.host_fixture_wiring import install_diagnostic_cursor_secret
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as support
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import _QUAL_USER

from governed_contractor_application.host import factory as gca_factory
from governed_contractor_application.host.factory import create_governed_contractor_backend_app
from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.tests.governed_contractor_ac3_projection import (
    build_governed_contractor_test_registry_projection,
)

pytestmark = [pytest.mark.unit]

_AGENT_ID = "external_contractor_adapter"
_ENABLED = "GOVERNED_CONTRACTOR_ACCEPTED_GOALS_ENABLED"


@pytest.fixture(autouse=True)
def _close_strict_sessions() -> Iterator[None]:
    support.assert_no_leaked_owned_strict_http_invocation_sessions()
    yield
    support.close_registered_owned_strict_http_invocation_sessions()


def _strict_host(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    revision_id: str,
) -> support.StrictHttpInvocationQualFixture:
    return support.build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id=revision_id,
        default_agent_id=_AGENT_ID,
        permissive_decision_policy=False,
    )


def _goal(tenant_id: str) -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=tenant_id,
        revision=1,
        parent=None,
        objective="adapt the contractor work",
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=GoalCriterionId("work-adapted"),
                statement="the work is adapted",
                mandatory=True,
                verification_stage_kind=VerificationStageKind("receipt"),
                verification_ref="check:work",
                evidence_expectation="cited receipt",
            ),
        ),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:1",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id=_QUAL_USER,
        accepted_at=datetime(2026, 12, 31, 8, 0, tzinfo=UTC),
    )


def _payload(goal: AcceptedGoal, *, workspace_id: str) -> dict[str, object]:
    return GoalConsumptionRequest(
        goal=goal,
        user_id=_QUAL_USER,
        workspace_id=workspace_id,
        message="adapt",
        human_submission_ref="submission:1",
    ).to_wire()


def _serving_workspace(fx: support.StrictHttpInvocationQualFixture) -> str:
    # The admitted governance identity of the serving session names the workspace.
    handoff = fx.session.serving_runtime_handoff
    assert handoff is not None
    return f"strict-serving:{handoff.identity.application_id}:{handoff.identity.application_environment_id}"


def _request(tenant_id: str, *, authenticated: bool = True) -> Request:
    auth = (
        AuthContext(is_authenticated=True, tenant_id=tenant_id, user_id=_QUAL_USER, scopes=("*",))
        if authenticated
        else None
    )
    context = RequestContext(
        request_id="request-1",
        path="/goals",
        method="POST",
        tenant_id=tenant_id if authenticated else None,
        user_id=_QUAL_USER if authenticated else None,
        auth=auth,
    )
    return Request({"type": "http", "state": {"context": context}, "headers": []})


def test_gca_accepted_goal_is_recorded_run_and_reported_without_a_receipt_owner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(_ENABLED, "true")
    fx = _strict_host(monkeypatch, tmp_path, revision_id="rev-hw-a-goal-run")
    goal = _goal(fx.tenant_id)

    payload = _payload(goal, workspace_id=_serving_workspace(fx))
    finished: list[tuple[object, list[str]]] = []
    finish_task = NexusLoop._finish_task

    async def spy_finish(self: NexusLoop, task: object, trace_emitter: object, **kwargs: object) -> object:
        finished.append((kwargs["goal_completion"], [execution.agent_id for execution in kwargs["executions"]]))
        return await finish_task(self, task, trace_emitter, **kwargs)

    monkeypatch.setattr(NexusLoop, "_finish_task", spy_finish)

    with support.strict_http_qualification_asgi_lifespan(fx):
        result = asyncio.run(fx.app.state.submit_goal(_request(fx.tenant_id), payload))

    assert (result.goal_ref.goal_id, result.goal_ref.revision, result.goal_ref.digest) == (goal.goal_id, 1, goal.digest)
    # No receipt owner is composed for this criterion: the run is reported, never verified.
    assert result.status is GoalConsumptionStatus.INCOMPLETE, result
    assert result.unmet_criteria == ("work-adapted",)
    # The agent ran and the criterion was judged: its evidence is refused for lack of an owner.
    ((completion, agents),) = finished
    assert agents == [_AGENT_ID]
    assert [refused.reason.value for criterion in completion.criteria for refused in criterion.refused] == [
        "no_verifier"
    ]


def test_gca_goal_host_refuses_a_foreign_tenant_and_an_anonymous_caller(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(_ENABLED, "true")
    fx = _strict_host(monkeypatch, tmp_path, revision_id="rev-hw-a-goal-refusal")
    foreign = f"{fx.tenant_id}-other"
    own_goal = _payload(_goal(fx.tenant_id), workspace_id=_serving_workspace(fx))

    with support.strict_http_qualification_asgi_lifespan(fx):
        submit = fx.app.state.submit_goal
        with pytest.raises(HTTPException) as caller:
            asyncio.run(submit(_request(foreign), own_goal))
        with pytest.raises(GoalSubmissionRefusedError) as goal:
            asyncio.run(submit(_request(fx.tenant_id), _payload(_goal(foreign), workspace_id=_serving_workspace(fx))))
        with pytest.raises(GoalSubmissionRefusedError) as anonymous:
            asyncio.run(submit(_request(fx.tenant_id, authenticated=False), own_goal))

    assert caller.value.status_code == 403
    assert goal.value.reason is GoalSubmissionRefusalReason.TENANT_MISMATCH
    assert anonymous.value.reason is GoalSubmissionRefusalReason.HUMAN_SUBMISSION_REQUIRED


def test_gca_host_passes_the_durable_budget_ledger_and_recovery_settings_only_when_supplied(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    factories: list[object] = []
    supplied: list[object] = []
    build_spec = harness_host_runtime.build_host_orchestration_loop_init_spec_from_environment
    build_runtime = gca_factory.build_harness_host_runtime

    def spy_spec(*args: object, **kwargs: object) -> object:
        factories.append(kwargs["execution_budget_ledger_factory"])
        return build_spec(*args, **kwargs)

    def spy_runtime(*args: object, **kwargs: object) -> object:
        supplied.append((kwargs["goal_criterion_recipes"], kwargs["recovery_settings"]))
        return build_runtime(*args, **kwargs)

    monkeypatch.setattr(harness_host_runtime, "build_host_orchestration_loop_init_spec_from_environment", spy_spec)
    monkeypatch.setattr(gca_factory, "build_harness_host_runtime", spy_runtime)
    monkeypatch.delenv(ENV_RUN_BUDGET_LEDGER_DB, raising=False)
    _strict_host(monkeypatch, tmp_path / "default", revision_id="rev-hw-a-budget-default")
    support.close_registered_owned_strict_http_invocation_sessions()
    monkeypatch.setenv(ENV_RUN_BUDGET_LEDGER_DB, str(tmp_path / "budget.db"))
    _strict_host(monkeypatch, tmp_path / "durable", revision_id="rev-hw-a-budget-durable")

    assert factories[0] is None
    assert isinstance(factories[-1], DurableRunBudgetLedgerFactory)
    assert set(supplied) == {((), None)}


def test_gca_accepted_goals_are_off_unless_set(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(_ENABLED, raising=False)
    fx = _strict_host(monkeypatch, tmp_path, revision_id="rev-hw-a-goal-off")

    with support.strict_http_qualification_asgi_lifespan(fx):
        assert not hasattr(fx.app.state, "submit_goal")


def test_gca_accepted_goals_without_the_serving_binding_refuse_to_start(monkeypatch: pytest.MonkeyPatch) -> None:
    install_diagnostic_cursor_secret(monkeypatch)
    durable_continuation = execution_continuation_state_store_from_durable_export(
        export_durable_continuation_state(ExecutionContinuationDurableBacking()),
    )

    with pytest.raises(ValueError, match="require_strict_serving_tenant_binding"):
        create_governed_contractor_backend_app(
            registry_projection=build_governed_contractor_test_registry_projection(),
            document_store=InMemoryDocumentStore(),
            execution_continuation_state_store=durable_continuation,
            settings=GovernedContractorBackendSettings(accepted_goals_enabled=True),
        )
