# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Child admission of a running goal: resolution binding, bypass and permission re-check (IIS-W2-02/03)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import pytest
from intergrax.contracts.accepted_goal import AcceptedGoalId, GoalRevisionRef
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_identity,
    reset_active_execution_identity,
)
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.authority.goal_binding import peek_active_goal_ref
from intergrax.runtime.execution.authority.policy import (
    ChildAuthorityContext,
    ChildAuthorityResolution,
    DefaultStrictAuthorityPolicy,
)
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.child import ChildExecutionRunner
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionOptions,
    resolve_root_execution_context,
)
from intergrax.runtime.governance.active_execution_authority import (
    peek_active_effective_delegation,
    require_active_execution_authority,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolScopeViolationError
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.tools.execution_models import ToolExecutionRequest
from tests.unit.runtime.nexus.tools.conftest import FakeRegistry
from tests.unit.runtime.nexus.tools.test_tool_life_x_batch_b_real_governance_authorization import (
    DummyState,
    RevocableScopePolicy,
    ValueInput,
    ValueOutput,
    _enforce_allow_bundle,
    _side_effect_contract,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_GOAL = GoalRevisionRef(goal_id=AcceptedGoalId("goal_" + "a" * 32), revision=1, digest="sha256:" + "a" * 64)


class _Delegate:
    def __init__(self, work: Callable[[], Awaitable[None]] | None = None) -> None:
        self._work = work
        self.calls = 0

    async def execute(self, request: str) -> str:
        self.calls += 1
        if self._work is not None:
            await self._work()
        return request


class _RecordingPolicy:
    """The platform policy, keeping the very resolutions it returned."""

    def __init__(self) -> None:
        self.resolutions: list[ChildAuthorityResolution] = []

    def resolve_child_authority(self, context: ChildAuthorityContext) -> ChildAuthorityResolution:
        resolution = DefaultStrictAuthorityPolicy().resolve_child_authority(context)
        self.resolutions.append(resolution)
        return resolution


async def _run_goal_root(work: Callable[[], Awaitable[None]]) -> None:
    runtime = ExecutionRuntime[str, str](_Delegate(work), run_budget=RunBudget(), goal_ref=_GOAL)
    await runtime.execute(
        "root",
        resolve_root_execution_context(
            RootExecutionOptions(authority=ParentExecutionAuthority.scoped(("read", "write"))),
        ),
    )


@pytest.mark.asyncio
async def test_admitted_child_carries_the_very_resolution() -> None:
    policy = _RecordingPolicy()
    carried: list[object] = []

    async def child() -> None:
        carried.append(require_active_execution_authority())
        carried.append(peek_active_effective_delegation())

    async def root() -> None:
        await ChildExecutionRunner[str, str](authority_policy=policy).execute(
            request="child",
            delegate=_Delegate(child),
            requested_permission_scopes=("read",),
        )

    await _run_goal_root(root)

    (resolution,) = policy.resolutions
    assert resolution.effective_delegation is not None
    assert carried[0] is resolution.authority
    assert carried[1] is resolution.effective_delegation


@pytest.mark.asyncio
async def test_child_of_an_execution_that_skipped_authority_admission_is_refused() -> None:
    delegate = _Delegate()
    policy = _RecordingPolicy()
    execution_id = mint_execution_id()
    ledger = create_execution_budget_ledger(RunBudget(max_tool_calls=1))
    identity = bind_active_execution_identity(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=execution_id,
    )
    budget = bind_root_execution_budget(execution_id=execution_id, ledger=ledger)
    attempt_id = mint_attempt_id()
    try:
        before = ledger.export_snapshot(attempt_id)
        with pytest.raises(RuntimeError, match="active execution authority required"):
            await ChildExecutionRunner[str, str](authority_policy=policy).execute(
                request="child",
                delegate=delegate,
                requested_budget=RunBudget(max_tool_calls=1),
            )
        assert ledger.export_snapshot(attempt_id) == before
    finally:
        reset_active_execution_budget(budget)
        reset_active_execution_identity(identity)

    assert delegate.calls == 0
    assert policy.resolutions == []


@pytest.mark.asyncio
async def test_permission_is_checked_again_before_each_tool_effect_of_a_running_goal() -> None:
    effects: list[int] = []

    class _Executor:
        def execute(self, request: ToolExecutionRequest[ValueInput]) -> ValueOutput:
            effects.append(request.input.value)
            return ValueOutput(result=1)

    contract = _side_effect_contract("iis_w2_03.mutate")
    permission = RevocableScopePolicy()
    invoker = RuntimeToolInvoker(registry=FakeRegistry(contract), executor=_Executor(), scope_policy=permission)

    async def child() -> None:
        assert peek_active_goal_ref() == _GOAL
        assert peek_active_execution_budget() is not None
        run_id, _ = require_active_execution_identity()
        state = DummyState(policy_bundle=_enforce_allow_bundle())
        state.run_id = run_id
        governance = bind_active_execution_governance_identity(
            ActiveExecutionGovernanceIdentity(tenant_id="tenant_test", workspace_id="ws", principal_id="user-1")
        )
        try:

            def _invoke(step: str) -> None:
                invoker.invoke(
                    state=state,
                    agent_id="agent-1",
                    request=ToolExecutionRequest(
                        run_id=run_id,
                        step_id=step,
                        tool_id=contract.tool_id,
                        input=ValueInput(value=1),
                    ),
                )

            _invoke("step-1")
            assert effects == [1]
            permission.revoke()
            with pytest.raises(ToolScopeViolationError):
                _invoke("step-2")
        finally:
            reset_active_execution_governance_identity(governance)

    async def root() -> None:
        await ChildExecutionRunner[str, str]().execute(request="child", delegate=_Delegate(child))

    await _run_goal_root(root)

    assert effects == [1]
