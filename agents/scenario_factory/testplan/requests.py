# © Artur Czarnecki. All rights reserved.

"""``RuntimeRequestFactory`` of a tenant: one platform request per planned test case."""

from __future__ import annotations

from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest

from agents.scenario_factory.contracts import ScenarioTestPlan, TestCase
from agents.scenario_factory.discovery.errors import ScopeMismatchError

from .errors import PlanningInputError
from .inputs import CaseInput, admitted_message_tokens, case_message, message_tokens


class TenantRuntimeRequests:
    """Requests of one tenant for the given agent and user; anything outside the plan is refused.

    A case without ``fixture_ref`` sends its description; a case with one sends the description
    and the resolved source content, and is refused without it, or when the message is larger
    than the context budget of the sandbox holds. Nothing is shortened.
    """

    def __init__(self, *, tenant_id: str, agent_id: str, user_id: str) -> None:
        if not tenant_id or not agent_id or not user_id:
            raise ValueError("tenant_id, agent_id and user_id are required")
        self._tenant_id = tenant_id
        self._agent_id = agent_id
        self._user_id = user_id

    def build(self, plan: ScenarioTestPlan, case: TestCase, case_input: CaseInput | None = None) -> RuntimeRequest:
        if plan.tenant_id != self._tenant_id:
            raise ScopeMismatchError("the test plan belongs to another tenant")
        if case not in plan.test_cases:
            raise ScopeMismatchError("the test case is not part of the plan")
        received = None if case_input is None else case_input.ref.fixture_ref
        if received != case.fixture_ref:
            raise PlanningInputError("sfx.testplan.input_missing", "the case input is not the one the case names")
        message = case.description
        if case_input is not None:
            message = case_message(case.description, case_input)
            tokens, admitted = message_tokens(message), admitted_message_tokens()
            if tokens > admitted:
                raise PlanningInputError(
                    "sfx.testplan.input_too_large",
                    f"case {case.test_id}: input of {len(case_input.content)} bytes makes a message of "
                    f"{tokens} estimated tokens; the context budget admits {admitted}",
                )
        return RuntimeRequest(
            agent_id=self._agent_id,
            user_id=self._user_id,
            session_id=f"sandbox:{plan.artifact_ref().artifact_id}:{case.test_id}",
            message=message,
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            tenant_id=plan.tenant_id,
            workspace_id=plan.workspace_id,
        )
