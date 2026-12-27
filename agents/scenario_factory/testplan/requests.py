# © Artur Czarnecki. All rights reserved.

"""``RuntimeRequestFactory`` of a tenant: one platform request per planned test case."""

from __future__ import annotations

from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest

from agents.scenario_factory.contracts import ScenarioTestPlan, TestCase
from agents.scenario_factory.discovery.errors import ScopeMismatchError


class TenantRuntimeRequests:
    """Requests of one tenant for the given agent and user; anything outside the plan is refused.

    The case fixture is named in the message by its reference; no fixture content is resolved.
    """

    def __init__(self, *, tenant_id: str, agent_id: str, user_id: str) -> None:
        if not tenant_id or not agent_id or not user_id:
            raise ValueError("tenant_id, agent_id and user_id are required")
        self._tenant_id = tenant_id
        self._agent_id = agent_id
        self._user_id = user_id

    def build(self, plan: ScenarioTestPlan, case: TestCase) -> RuntimeRequest:
        if plan.tenant_id != self._tenant_id:
            raise ScopeMismatchError("the test plan belongs to another tenant")
        if case not in plan.test_cases:
            raise ScopeMismatchError("the test case is not part of the plan")
        fixture = "" if case.fixture_ref is None else f"\nfixture: {case.fixture_ref}"
        return RuntimeRequest(
            agent_id=self._agent_id,
            user_id=self._user_id,
            session_id=f"sandbox:{plan.artifact_ref().artifact_id}:{case.test_id}",
            message=f"{case.description}{fixture}",
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            tenant_id=plan.tenant_id,
            workspace_id=plan.workspace_id,
        )
