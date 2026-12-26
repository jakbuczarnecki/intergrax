# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Goal-to-Execution binding (IIS-W2-02)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalId,
    GoalCriterionId,
    GoalRevisionRef,
    GoalSuccessCriterion,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.contracts.delegation_authority import (
    DelegationAuthorityError,
    ParentExecutionAuthority,
)
from intergrax.contracts.execution_identity import (
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.runtime.execution.authority.goal_binding import (
    GOAL_ADMISSION_REFUSAL_KEY,
    ActiveGoalBinding,
    GoalAdmissionRefusal,
    GoalAdmissionRefusedError,
    accepted_goal_refusal,
    bind_child_goal_binding,
    peek_active_goal_binding,
    peek_active_goal_ref,
    reset_goal_binding,
)
from intergrax.runtime.execution.child import ChildExecutionRunner
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionOptions,
    resolve_root_execution_context,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import TaskState

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_GOAL = AcceptedGoal(
    goal_id=AcceptedGoalId("goal_" + "a" * 32),
    tenant_id="tenant-a",
    revision=1,
    parent=None,
    objective="Reconcile December invoices",
    success_criteria=(
        GoalSuccessCriterion(
            criterion_id=GoalCriterionId("c-report"),
            statement="Report lists every open invoice",
            mandatory=True,
            verification_stage_kind=VerificationStageKind("deterministic.domain_oracle"),
            verification_ref="oracle:invoices@1",
            evidence_expectation="Artifact reference with digest",
        ),
    ),
    constraints=(),
    scope_refs=(),
    input_refs=(),
    budget_ref="budget:grant-1",
    policy_refs=(),
    accepted_by_kind=ActorKind.HUMAN,
    accepted_by_actor_id="user-1",
    accepted_at=datetime(2026, 12, 26, 12, 0, tzinfo=UTC),
)
_REF = _GOAL.revision_ref


class _Delegate:
    def __init__(self, work: Callable[[], Awaitable[None]]) -> None:
        self._work = work

    async def execute(self, request: str) -> str:
        await self._work()
        return request


async def _run_root(
    work: Callable[[], Awaitable[None]],
    *,
    goal_ref: GoalRevisionRef | None,
    authority: ParentExecutionAuthority | None = None,
) -> None:
    runtime = ExecutionRuntime[str, str](
        _Delegate(work),
        run_budget=RunBudget(),
        goal_ref=goal_ref,
    )
    await runtime.execute(
        "root",
        resolve_root_execution_context(
            RootExecutionOptions(authority=authority or ParentExecutionAuthority.scoped(("read", "write"))),
        ),
    )


async def _run_child(
    work: Callable[[], Awaitable[None]],
    *,
    requested_permission_scopes: tuple[str, ...] | None = None,
) -> None:
    runner = ChildExecutionRunner[str, str]()
    await runner.execute(
        request="child",
        delegate=_Delegate(work),
        requested_permission_scopes=requested_permission_scopes,
    )


@pytest.mark.parametrize(
    ("ref", "tenant_id", "goal", "expected"),
    [
        (_REF, "tenant-a", _GOAL, None),
        (_REF, "tenant-a", None, GoalAdmissionRefusal.ACCEPTED_GOAL_UNAVAILABLE),
        (_REF, "tenant-b", _GOAL, GoalAdmissionRefusal.TENANT_MISMATCH),
        (
            replace(_REF, goal_id=AcceptedGoalId("goal_" + "b" * 32)),
            "tenant-a",
            _GOAL,
            GoalAdmissionRefusal.GOAL_IDENTITY_MISMATCH,
        ),
        (replace(_REF, revision=2), "tenant-a", _GOAL, GoalAdmissionRefusal.UNKNOWN_REVISION),
        (replace(_REF, digest="sha256:" + "0" * 64), "tenant-a", _GOAL, GoalAdmissionRefusal.DIGEST_MISMATCH),
    ],
)
def test_reference_is_checked_against_supplied_goal(
    ref: GoalRevisionRef,
    tenant_id: str,
    goal: AcceptedGoal | None,
    expected: GoalAdmissionRefusal | None,
) -> None:
    assert accepted_goal_refusal(ref, tenant_id=tenant_id, goal=goal) is expected


@pytest.mark.asyncio
async def test_child_and_grandchild_inherit_the_root_reference_and_lineage() -> None:
    seen: list[ActiveGoalBinding | None] = []

    async def grandchild() -> None:
        seen.append(peek_active_goal_binding())

    async def child() -> None:
        seen.append(peek_active_goal_binding())
        await _run_child(grandchild)

    async def root() -> None:
        seen.append(peek_active_goal_binding())
        await _run_child(child)
        assert peek_active_goal_binding() == seen[0]

    await _run_root(root, goal_ref=_REF)

    root_binding, child_binding, grandchild_binding = seen
    assert root_binding is not None and child_binding is not None and grandchild_binding is not None
    assert {root_binding.goal_ref, child_binding.goal_ref, grandchild_binding.goal_ref} == {_REF}
    assert root_binding.parent_execution_id is None
    assert child_binding.parent_execution_id == root_binding.execution_id
    assert grandchild_binding.parent_execution_id == child_binding.execution_id
    assert peek_active_goal_binding() is None


@pytest.mark.asyncio
async def test_work_without_goal_binds_nothing() -> None:
    seen: list[GoalRevisionRef | None] = []

    async def child() -> None:
        seen.append(peek_active_goal_ref())

    async def root() -> None:
        seen.append(peek_active_goal_ref())
        await _run_child(child)

    await _run_root(root, goal_ref=None)

    assert seen == [None, None]


@pytest.mark.asyncio
async def test_child_under_another_parent_identity_is_refused() -> None:
    async def never() -> None:
        raise AssertionError("refused child must not execute")

    async def mismatched() -> None:
        stale = bind_child_goal_binding(
            _REF,
            execution_id=mint_execution_id(),
            parent_execution_id=require_active_execution_id(),
        )
        try:
            with pytest.raises(GoalAdmissionRefusedError) as refused:
                await _run_child(never)
            assert refused.value.reason is GoalAdmissionRefusal.PARENT_IDENTITY_MISMATCH
        finally:
            reset_goal_binding(stale)

    await _run_root(mismatched, goal_ref=_REF)


@pytest.mark.parametrize(
    ("nested_ref", "expected"),
    [
        (_REF, GoalAdmissionRefusal.COMPETING_EXECUTION_IDENTITY),
        (replace(_REF, revision=2), GoalAdmissionRefusal.GOAL_REFERENCE_MISMATCH),
    ],
)
@pytest.mark.asyncio
async def test_second_goal_bearing_root_is_refused(
    nested_ref: GoalRevisionRef,
    expected: GoalAdmissionRefusal,
) -> None:
    async def never() -> None:
        raise AssertionError("refused root must not execute")

    async def root() -> None:
        with pytest.raises(GoalAdmissionRefusedError) as refused:
            await _run_root(never, goal_ref=nested_ref)
        assert refused.value.reason is expected

    await _run_root(root, goal_ref=_REF)


@pytest.mark.asyncio
async def test_nested_root_without_goal_does_not_inherit_it() -> None:
    seen: list[GoalRevisionRef | None] = []

    async def nested() -> None:
        seen.append(peek_active_goal_ref())

    async def root() -> None:
        await _run_root(nested, goal_ref=None)
        seen.append(peek_active_goal_ref())

    await _run_root(root, goal_ref=_REF)

    assert seen == [None, _REF]


@pytest.mark.asyncio
async def test_default_policy_none_inherits_and_empty_scopes_narrow_under_goal() -> None:
    from intergrax.runtime.governance.active_execution_authority import (
        require_active_execution_authority,
    )

    seen: list[tuple[str, ...]] = []

    async def child() -> None:
        seen.append(require_active_execution_authority().permission_scopes)

    async def narrowed() -> None:
        with pytest.raises(DelegationAuthorityError):
            await _run_child(child, requested_permission_scopes=("read",))

    async def root() -> None:
        await _run_child(child)
        await _run_child(child, requested_permission_scopes=())
        await _run_child(narrowed, requested_permission_scopes=())

    await _run_root(root, goal_ref=_REF)

    assert seen == [("read", "write"), ()]


def test_task_keeps_reference_across_serialization() -> None:
    task = Task(tenant_id="tenant-a", user_id="user-1", accepted_goal_ref=_REF)

    restored = Task.model_validate(task.model_dump(mode="json"))

    assert restored.accepted_goal_ref == _REF
    assert Task(tenant_id="tenant-a", user_id="user-1").accepted_goal_ref is None


def _host(goal_source: object) -> HostTaskExecution:
    return HostTaskExecution(
        _agent_engine=MagicMock(),
        _agent_router=MagicMock(),
        _orchestration_executor=MagicMock(),
        _orchestration_triggers=frozenset(),
        _pipeline_capability_suffix=".pipeline",
        _ledger_factory=None,
        _run_budget=None,
        _root_authority_admission=MagicMock(),
        _admit_root_governance_identity=MagicMock(),
        _accepted_goal_source=goal_source,
    )


@pytest.mark.asyncio
async def test_host_refuses_stale_revision_before_admission() -> None:
    source = MagicMock()
    source.load_current_accepted_goal.return_value = replace(
        _GOAL,
        revision=2,
        parent=_REF,
        objective="Reconcile December and January invoices",
    )
    host = _host(source)

    result = await host.execute(
        Task(tenant_id="tenant-a", user_id="user-1", accepted_goal_ref=_REF),
        run_id=mint_run_id(),
    )

    assert result.state is TaskState.FAILED
    assert result.metadata[GOAL_ADMISSION_REFUSAL_KEY] == GoalAdmissionRefusal.STALE_REVISION.value
    host._admit_root_governance_identity.assert_not_called()  # noqa: SLF001


@pytest.mark.asyncio
async def test_host_without_goal_source_refuses_goal_bound_task() -> None:
    result = await _host(None).execute(
        Task(tenant_id="tenant-a", user_id="user-1", accepted_goal_ref=_REF),
    )

    assert result.metadata[GOAL_ADMISSION_REFUSAL_KEY] == GoalAdmissionRefusal.ACCEPTED_GOAL_UNAVAILABLE.value
