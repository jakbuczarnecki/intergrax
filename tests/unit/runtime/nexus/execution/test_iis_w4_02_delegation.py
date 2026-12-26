# © Artur Czarnecki. All rights reserved.

"""IIS-W4-02 — delegation under canonical child admission: policy, parent, budget, identity."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest
from intergrax.contracts.delegation import DelegationSpec, delegation_topology_error
from intergrax.contracts.delegation_authority import (
    DelegationAuthorityError,
    EffectiveDelegationAuthority,
    ParentExecutionAuthority,
)
from intergrax.contracts.execution_identity import require_active_execution_id
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.authority.policy import (
    ChildAuthorityContext,
    ChildAuthorityResolution,
    DefaultStrictAuthorityPolicy,
)
from intergrax.runtime.execution.authority.registry import (
    ExecutionAuthorityPolicyConfigurationError,
    resolve_execution_authority_policy,
)
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetReservationError
from intergrax.runtime.execution.budget.models import (
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
)
from intergrax.runtime.execution.child import ChildExecutionRunner, mint_child_execution_id
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionOptions,
    resolve_root_execution_context,
)
from intergrax.runtime.governance.active_execution_authority import (
    require_active_execution_authority,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _Delegate:
    def __init__(self, work: Callable[[], Awaitable[None]]) -> None:
        self._work = work

    async def execute(self, request: str) -> str:
        await self._work()
        return "done"


class _FixedPolicy:
    """Returns one prepared resolution whatever it is asked: a stale or foreign answer."""

    def __init__(self, resolution: ChildAuthorityResolution) -> None:
        self._resolution = resolution

    def resolve_child_authority(self, context: ChildAuthorityContext) -> ChildAuthorityResolution:
        return self._resolution


def _resolution_for(parent: tuple[str, ...], requested: tuple[str, ...]) -> ChildAuthorityResolution:
    return DefaultStrictAuthorityPolicy().resolve_child_authority(
        ChildAuthorityContext(
            parent_authority=ParentExecutionAuthority.scoped(parent),
            requested_permission_scopes=requested,
        )
    )


async def _run_root(work: Callable[[], Awaitable[None]], *scopes: str) -> None:
    runtime = ExecutionRuntime[str, str](_Delegate(work), run_budget=RunBudget(max_llm_calls=10))
    await runtime.execute(
        "root",
        resolve_root_execution_context(
            RootExecutionOptions(authority=ParentExecutionAuthority.scoped(scopes or ("read", "write"))),
        ),
    )


async def _child(
    work: Callable[[], Awaitable[None]],
    *,
    requested: tuple[str, ...] | None = None,
    runner: ChildExecutionRunner[str, str] | None = None,
) -> None:
    await (runner or ChildExecutionRunner[str, str]()).execute(
        request="child",
        delegate=_Delegate(work),
        requested_permission_scopes=requested,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("requested", "expected"), [(None, ("read", "write")), ((), ()), (("read",), ("read",))])
async def test_not_stated_inherits_and_empty_grants_nothing(
    requested: tuple[str, ...] | None, expected: tuple[str, ...]
) -> None:
    seen: list[tuple[str, ...]] = []

    async def child() -> None:
        seen.append(require_active_execution_authority().permission_scopes)

    async def work() -> None:
        await _child(child, requested=requested)

    await _run_root(work)
    assert seen == [expected]


@pytest.mark.asyncio
async def test_grandchild_is_bounded_by_its_immediate_parent() -> None:
    async def never() -> None:
        raise AssertionError("must not run")

    async def child() -> None:
        with pytest.raises(DelegationAuthorityError):
            await _child(never, requested=("write",))

    async def work() -> None:
        await _child(child, requested=("read",))

    await _run_root(work)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolution",
    [
        # minted for another request
        _resolution_for(("read", "write"), ("write",)),
        # minted under another parent
        _resolution_for(("read",), ("read",)),
        # authority without evidence of the requested delegation
        ChildAuthorityResolution(authority=ParentExecutionAuthority.scoped(("read",)), effective_delegation=None),
        # forged evidence
        ChildAuthorityResolution(
            authority=ParentExecutionAuthority.scoped(("admin",)),
            effective_delegation=EffectiveDelegationAuthority(
                requested_permission_scopes=("read",),
                parent_effective_scopes=("read", "write"),
                effective_permission_scopes=("admin",),
            ),
        ),
    ],
)
async def test_resolution_not_of_this_request_is_refused(resolution: ChildAuthorityResolution) -> None:
    ran: list[bool] = []

    async def child() -> None:
        ran.append(True)

    async def work() -> None:
        runner = ChildExecutionRunner[str, str](authority_policy=_FixedPolicy(resolution))
        with pytest.raises(DelegationAuthorityError):
            await _child(child, requested=("read",), runner=runner)

    await _run_root(work)
    assert ran == []


def test_unusable_configured_policy_fails_closed() -> None:
    with pytest.raises(ExecutionAuthorityPolicyConfigurationError):
        ChildExecutionRunner[str, str](authority_policy=object())  # type: ignore[arg-type]
    with pytest.raises(ExecutionAuthorityPolicyConfigurationError):
        resolve_execution_authority_policy(entry_point_policy_id="iis-w4-02-absent")
    assert isinstance(resolve_execution_authority_policy(), DefaultStrictAuthorityPolicy)


@pytest.mark.asyncio
async def test_child_without_an_active_parent_is_refused() -> None:
    async def never() -> None:
        raise AssertionError("must not run")

    with pytest.raises(RuntimeError):
        await _child(never)


@pytest.mark.asyncio
async def test_cancelled_child_is_closed_and_released() -> None:
    async def cancelled() -> None:
        raise asyncio.CancelledError

    seen: list[str] = []

    async def child() -> None:
        seen.append(require_active_execution_id())
        await cancelled()

    async def work() -> None:
        state = peek_active_execution_budget()
        assert state is not None
        with pytest.raises(asyncio.CancelledError):
            await _child(child)
        with pytest.raises(ExecutionBudgetReservationError, match="closed"):
            state.ledger.grant_child_budget(
                execution_id=mint_child_execution_id(),
                parent_execution_id=seen[0],
                decision=ChildBudgetAllocationDecision(mode=ExecutionBudgetAllocationMode.SHARED),
            )
        with pytest.raises(ExecutionBudgetReservationError, match="already released"):
            state.ledger.release_child_budget(seen[0])

    await _run_root(work)


def test_delegation_budget_carries_cost() -> None:
    assert DelegationSpec(child_agent_id="reader").requested_budget() is None
    budget = DelegationSpec(child_agent_id="reader", max_cost_micros=5).requested_budget()
    assert budget is not None and budget.max_cost_micros == 5


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({}, None),
        ({"parent_node_id": "other"}, "delegation_forged_parent_node"),
        ({"parent_node_id": "n2"}, "delegation_forged_parent_node"),
        ({"parent_run_id": "run_other"}, "delegation_foreign_parent_run"),
        ({"child_agent_id": "intruder"}, "delegation_foreign_child_agent"),
    ],
)
def test_delegation_must_fit_the_accepted_topology(changes: dict[str, str], code: str | None) -> None:
    fields = {"child_agent_id": "reader", "parent_node_id": "n1", "parent_run_id": "run_1", **changes}

    error = delegation_topology_error(
        DelegationSpec(**fields), node_id="n2", node_agent_id="reader", depends_on=("n1",), run_id="run_1"
    )

    assert (error is None) if code is None else (error is not None and error.startswith(code))
