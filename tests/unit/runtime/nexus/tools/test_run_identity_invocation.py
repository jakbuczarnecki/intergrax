# © Artur Czarnecki. All rights reserved.

"""The runtime invoker hands the run's canonical identity to tools of a startup-built registry."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.runtime.human.persistence_contract import InMemoryHumanDecisionPersistence
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.hitl.bundle import register_hitl_tools
from intergrax.tools.providers.hitl.contracts import HitlSubmitResponseInput
from intergrax.tools.providers.memory.bundle import register_memory_tools
from intergrax.tools.providers.memory.contracts import MemorySemanticSearchInput
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _policy_allowing_submit() -> RuntimePolicyBundle:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="run.identity")
    env.policy_rules = PolicyRulesProfile(
        inline_rules=[
            {
                "rule_id": "allow.hitl.submit",
                "handler_id": "deny_tool",
                "resource_kind": "tool",
                "resource_id": "hitl.submit_response",
                "action": "allow",
            }
        ],
        policy_enforcement_mode="enforce",
    )
    return wire_policy_bundle(env)


class _Host:
    """One registry built at startup: no identity in the wiring context."""

    def __init__(self) -> None:
        self.store = InMemoryHumanDecisionPersistence()
        self.session_manager = MagicMock()
        self.session_manager.search_session_semantic_recall = AsyncMock(return_value=[])
        ctx = ToolWiringContext(
            human_decision_store=self.store,
            extras={"session_manager": self.session_manager},
        )
        registry = ToolRegistry()
        register_hitl_tools(registry, ctx)
        register_memory_tools(registry, ctx)
        self._invoker = RuntimeToolInvoker(registry=registry, executor=RegistryToolExecutor(registry))

    def invoke(
        self,
        seed: str,
        tool_id: str,
        params: BaseModel,
        *,
        user_id: str | None,
        forged: RequestIdentity | None = None,
    ) -> object:
        state: RuntimeState = build_runtime_state_for_tests(run_id=seed)
        state.context.config.policy_bundle = _policy_allowing_submit()
        if user_id is not None:
            state.request.canonical_identity = RequestIdentity(tenant_id=state.tenant_id, user_id=user_id)
        request = ToolExecutionRequest(
            run_id=str(state.run_id),
            step_id="step/1",
            tool_id=tool_id,
            input=params,
            run_identity=forged,
        )
        with canonical_governed_execution_scope(
            seed, governance_tenant_id=state.tenant_id, governance_principal_id=user_id or "principal"
        ):
            return self._invoker.invoke(state=state, agent_id="agent", request=request)

    def submit(self, seed: str, *, user_id: str | None, forged: RequestIdentity | None = None) -> object:
        params = HitlSubmitResponseInput(tenant_id=_tenant(seed), task_id=f"task-{seed}", verdict="approve")
        return self.invoke(seed, "hitl.submit_response", params, user_id=user_id, forged=forged)

    def approvers(self, seed: str) -> list[str]:
        return [item.approver.user_id for item in self.store.list_for_task(f"task-{seed}", _tenant(seed))]

    def search(self, seed: str, *, user_id: str | None, forged: RequestIdentity | None = None) -> object:
        params = MemorySemanticSearchInput(
            user_id=user_id or "user-1", query="q", session_id="session-1", include_ltm=False
        )
        return self.invoke(seed, "memory.semantic_search", params, user_id=user_id, forged=forged)

    def searched_users(self) -> list[str]:
        calls = self.session_manager.search_session_semantic_recall.await_args_list
        return [call.kwargs["user_id"] for call in calls]


def _tenant(seed: str) -> str:
    return build_runtime_state_for_tests(run_id=seed).tenant_id


def _forged() -> RequestIdentity:
    return RequestIdentity(tenant_id=_tenant("forged"), user_id="intruder")


def test_run_identity_reaches_hitl_and_episodic_search() -> None:
    host = _Host()

    assert host.submit("identity-ok", user_id="user-1").success is True
    assert host.search("identity-search", user_id="user-1").success is True

    assert host.approvers("identity-ok") == ["user-1"]
    assert host.searched_users() == ["user-1"]


def test_caller_supplied_run_identity_is_overwritten() -> None:
    host = _Host()

    host.submit("forged", user_id="user-1", forged=_forged())
    host.search("forged", user_id="user-1", forged=_forged())

    assert host.approvers("forged") == ["user-1"]
    assert host.searched_users() == ["user-1"]


@pytest.mark.parametrize("forged", [False, True], ids=["no-identity", "forged-identity"])
def test_a_run_without_canonical_identity_is_refused(forged: bool) -> None:
    host = _Host()

    submitted = host.submit("forged", user_id=None, forged=_forged() if forged else None)
    searched = host.search("forged", user_id=None, forged=_forged() if forged else None)

    assert "approver_identity_required" in repr(submitted)
    assert searched.success is False
    assert host.approvers("forged") == []
    assert host.searched_users() == []


def test_two_runs_on_one_registry_keep_their_own_identity() -> None:
    host = _Host()

    for seed, user_id in (("run-a", "user-a"), ("run-b", "user-b"), ("run-c", None)):
        host.submit(seed, user_id=user_id)
        host.search(seed, user_id=user_id)

    assert [host.approvers(seed) for seed in ("run-a", "run-b", "run-c")] == [["user-a"], ["user-b"], []]
    assert host.searched_users() == ["user-a", "user-b"]
