# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Goal authorization and budget at admission (IIS-W2-03)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoalId,
    GoalRevisionRef,
)
from intergrax.contracts.admitted_root_governance_identity import AdmittedRootGovernanceIdentity
from intergrax.contracts.delegation_authority import (
    DelegationAuthorityError,
    EffectiveDelegationAuthority,
    ParentExecutionAuthority,
)
from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    RunId,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
)
from intergrax.contracts.runtime_execution_admission import (
    RootExecutionAuthorityAdmissionDisposition,
    RootExecutionAuthorityAdmissionResult,
)
from intergrax.runtime.execution import child as child_module
from intergrax.runtime.execution import host_task as host_task_module
from intergrax.runtime.execution.authority.goal_admission import (
    require_goal_workspace_admission,
    root_goal_admission_refusal,
)
from intergrax.runtime.execution.authority.goal_binding import (
    GOAL_ADMISSION_REFUSAL_KEY,
    GoalAdmissionRefusal,
)
from intergrax.runtime.execution.authority.narrowing import require_narrowing_resolution
from intergrax.runtime.execution.authority.policy import (
    ChildAuthorityContext,
    ChildAuthorityResolution,
    DefaultStrictAuthorityPolicy,
)
from intergrax.runtime.execution.child import ChildExecutionRunner
from intergrax.runtime.execution.execution_work_port import child_execution_work_port
from intergrax.runtime.execution.host_root_launch_evidence import (
    ROOT_AUTHORITY_REFUSAL_KEY,
    RootAuthorityRefusal,
    RootAuthorityRefusedError,
    bounded_root_authority,
    root_authority_ceiling,
)
from intergrax.runtime.execution.host_task import HostTaskExecution, _ReleaseOncePermit
from intergrax.runtime.execution.orchestration import execute_root_task
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionOptions,
    resolve_root_execution_context,
    resolve_root_task_identity,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_state import TaskState

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REF = GoalRevisionRef(
    goal_id=AcceptedGoalId("goal_" + "a" * 32),
    revision=1,
    digest="sha256:" + "0" * 64,
)


class _Delegate:
    def __init__(self, work: Callable[[], Awaitable[None]]) -> None:
        self._work = work

    async def execute(self, request: object) -> str:
        await self._work()
        return "done"


class _WideningPolicy:
    def resolve_child_authority(self, context: ChildAuthorityContext) -> ChildAuthorityResolution:
        _ = context
        return ChildAuthorityResolution(
            authority=ParentExecutionAuthority.scoped(("admin",)),
            effective_delegation=None,
        )


async def _run_root(work: Callable[[], Awaitable[None]]) -> None:
    runtime = ExecutionRuntime[str, str](_Delegate(work), run_budget=RunBudget())
    await runtime.execute(
        "root",
        resolve_root_execution_context(
            RootExecutionOptions(authority=ParentExecutionAuthority.scoped(("read",))),
        ),
    )


async def _noop() -> None:
    return None


def _task(*, goal: bool, workspace_id: str | None = None) -> Task:
    return Task(
        tenant_id="tenant-a",
        user_id="user-1",
        message="reconcile",
        metadata={} if workspace_id is None else {"workspace_id": workspace_id},
        accepted_goal_ref=_REF if goal else None,
    )


def test_narrower_resolution_is_admitted() -> None:
    parent = ParentExecutionAuthority.scoped(("read", "write"))
    resolution = DefaultStrictAuthorityPolicy().resolve_child_authority(
        ChildAuthorityContext(parent_authority=parent, requested_permission_scopes=("read",)),
    )
    require_narrowing_resolution(parent, resolution)


@pytest.mark.parametrize(
    "authority",
    [
        ParentExecutionAuthority.scoped(("read", "admin")),
        ParentExecutionAuthority.unrestricted_root(),
    ],
)
def test_wider_resolution_is_refused(authority: ParentExecutionAuthority) -> None:
    with pytest.raises(DelegationAuthorityError):
        require_narrowing_resolution(
            ParentExecutionAuthority.scoped(("read",)),
            ChildAuthorityResolution(authority=authority, effective_delegation=None),
        )


@pytest.mark.parametrize(
    "evidence",
    [
        EffectiveDelegationAuthority(parent_unrestricted=True),
        EffectiveDelegationAuthority(parent_effective_scopes=("admin",)),
        EffectiveDelegationAuthority(effective_permission_scopes=("write",)),
    ],
)
def test_forged_delegation_evidence_is_refused(evidence: EffectiveDelegationAuthority) -> None:
    with pytest.raises(DelegationAuthorityError):
        require_narrowing_resolution(
            ParentExecutionAuthority.scoped(("read", "write")),
            ChildAuthorityResolution(
                authority=ParentExecutionAuthority.scoped(("read",)),
                effective_delegation=evidence,
            ),
        )


def test_missing_resolution_is_refused() -> None:
    with pytest.raises(DelegationAuthorityError):
        require_narrowing_resolution(ParentExecutionAuthority.scoped(("read",)), None)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_widening_policy_is_refused_before_the_child_runs() -> None:
    ran: list[bool] = []

    async def child() -> None:
        ran.append(True)

    async def work() -> None:
        runner = ChildExecutionRunner[str, str](authority_policy=_WideningPolicy())
        with pytest.raises(DelegationAuthorityError):
            await runner.execute(request="child", delegate=_Delegate(child))

    await _run_root(work)
    assert ran == []


@pytest.mark.asyncio
async def test_configured_policy_reaches_the_work_port() -> None:
    async def work() -> None:
        port = child_execution_work_port(_Delegate(_noop), authority_policy=_WideningPolicy())
        with pytest.raises(DelegationAuthorityError):
            await port.execute(ExecutionRequest(input="child"))

    await _run_root(work)


@pytest.mark.asyncio
async def test_failure_between_grant_and_boundary_releases_the_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released: list[object] = []

    def _fail(state: object) -> object:
        raise LookupError("bind failed")

    async def work() -> None:
        ledger = MagicMock()
        ledger.release_child_budget.side_effect = released.append
        runner = ChildExecutionRunner[str, str](ledger=ledger)
        monkeypatch.setattr(child_module, "bind_active_execution_budget", _fail)
        try:
            with pytest.raises(LookupError):
                await runner.execute(request="child", delegate=_Delegate(_noop))
        finally:
            monkeypatch.undo()

    await _run_root(work)
    assert len(released) == 1


@pytest.mark.asyncio
async def test_release_failure_does_not_hide_the_original_error() -> None:
    async def child() -> None:
        raise LookupError("child failed")

    async def work() -> None:
        ledger = MagicMock()
        ledger.release_child_budget.side_effect = RuntimeError("release failed")
        runner = ChildExecutionRunner[str, str](ledger=ledger)
        with pytest.raises(LookupError) as raised:
            await runner.execute(request="child", delegate=_Delegate(child))
        assert any("release failed" in note for note in raised.value.__notes__)

    await _run_root(work)


def test_goal_task_without_workspace_is_refused_at_identity_admission() -> None:
    admit = require_goal_workspace_admission(lambda task: MagicMock(spec=AdmittedRootGovernanceIdentity))
    with pytest.raises(ValueError, match="workspace_unavailable"):
        admit(_task(goal=True))
    assert admit(_task(goal=True, workspace_id="ws-1")) is not None
    assert admit(_task(goal=False)) is not None


def test_goal_task_without_source_is_refused() -> None:
    assert (
        root_goal_admission_refusal(_task(goal=True), source=None, resume_checkpoint=None)
        is GoalAdmissionRefusal.ACCEPTED_GOAL_UNAVAILABLE
    )
    assert root_goal_admission_refusal(_task(goal=False), source=None, resume_checkpoint=None) is None


@pytest.mark.asyncio
async def test_orchestration_root_refuses_goal_task_without_source() -> None:
    task = _task(goal=True, workspace_id="ws-1")
    result = await execute_root_task(task, nexus_loop=MagicMock(), identity=resolve_root_task_identity())
    assert result.state is TaskState.FAILED
    assert result.metadata[GOAL_ADMISSION_REFUSAL_KEY] == GoalAdmissionRefusal.ACCEPTED_GOAL_UNAVAILABLE.value


async def _restore_with_admission(admission: MagicMock) -> TaskResult:
    return await _restore(admission, Task(tenant_id="tenant-a", user_id="user-1", message="restore"))


async def _restore(
    admission: MagicMock,
    task: Task,
    *,
    resume_checkpoint: TaskCheckpoint | None = None,
    capacity: MagicMock | None = None,
    ids: tuple[RunId, AttemptId, ExecutionId] | None = None,
) -> TaskResult:
    run_id, attempt_id, execution_id = ids or (mint_run_id(), mint_attempt_id(), mint_execution_id())
    identity = MagicMock()
    identity.return_value = AdmittedRootGovernanceIdentity(
        tenant_id="tenant-a",
        workspace_id="workspace-a",
        principal_id="user-1",
    )
    host = HostTaskExecution(
        _agent_engine=MagicMock(),
        _agent_router=MagicMock(),
        _orchestration_executor=MagicMock(),
        _orchestration_triggers=frozenset(),
        _pipeline_capability_suffix=".pipeline",
        _ledger_factory=None,
        _run_budget=None,
        _root_authority_admission=admission,
        _admit_root_governance_identity=identity,
        _execution_capacity_admission=capacity,
    )
    return await host.execute(
        task,
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
        resume_checkpoint=resume_checkpoint,
        restore_existing_execution=True,
    )


@pytest.mark.asyncio
async def test_restored_root_is_refused_when_admission_no_longer_grants_authority() -> None:
    admission = MagicMock()
    admission.authorize.return_value = RootExecutionAuthorityAdmissionResult(
        disposition=RootExecutionAuthorityAdmissionDisposition.DENIED,
    )

    result = await _restore_with_admission(admission)

    request = admission.authorize.call_args.args[0]
    assert request.tenant_id == "tenant-a"
    assert request.execution_id is not None
    assert request.goal_ref is None
    assert result.state is TaskState.FAILED
    assert result.answer == "root execution admission DENIED"


@pytest.mark.asyncio
async def test_held_capacity_is_released_once() -> None:
    permit = MagicMock()
    permit.release = AsyncMock()
    held = _ReleaseOncePermit(permit)

    await held.release()
    await held.release()

    permit.release.assert_awaited_once_with()


_READ = ParentExecutionAuthority.scoped(("read",))
_WRITE = ParentExecutionAuthority.scoped(("write",))


def _authority_task(authority: ParentExecutionAuthority | None) -> Task:
    return Task(tenant_id="tenant-a", user_id="user-1", message="resume", execution_authority=authority)


def _checkpoint(task: Task, historical: ParentExecutionAuthority | None) -> TaskCheckpoint:
    snapshot = task.model_copy(update={"execution_authority": historical}).model_dump(mode="json")
    return TaskCheckpoint(
        task_id=task.task_id,
        tenant_id=task.tenant_id,
        resume_token="resume-token",
        task_state=task.state,
        task_snapshot=snapshot,
    )


@pytest.mark.parametrize(
    ("current", "historical"),
    [
        (_READ, _WRITE),
        (ParentExecutionAuthority.unknown(), _READ),
        (_READ, ParentExecutionAuthority.unknown()),
    ],
)
def test_resume_with_nothing_left_of_the_record_is_refused(
    current: ParentExecutionAuthority,
    historical: ParentExecutionAuthority,
) -> None:
    task = _authority_task(current)

    with pytest.raises(RootAuthorityRefusedError) as refused:
        root_authority_ceiling(
            task,
            resume_checkpoint=_checkpoint(task, historical),
            restore_existing_execution=False,
        )

    assert refused.value.reason is RootAuthorityRefusal.RECORDED_AUTHORITY_EMPTY


def test_admission_result_is_capped_by_the_record() -> None:
    wider = ParentExecutionAuthority.scoped(("read", "write"))

    assert bounded_root_authority(wider, _READ) == _READ
    assert bounded_root_authority(ParentExecutionAuthority.unrestricted_root(), _READ) == _READ
    with pytest.raises(RootAuthorityRefusedError):
        bounded_root_authority(_WRITE, _READ)


def test_unrestricted_record_adds_nothing_to_admission() -> None:
    unrestricted = ParentExecutionAuthority.unrestricted_root()
    task = _authority_task(unrestricted)

    ceiling = root_authority_ceiling(task, resume_checkpoint=None, restore_existing_execution=True)

    assert bounded_root_authority(_READ, ceiling) == _READ


def test_missing_record_keeps_what_each_resume_path_had() -> None:
    task = _authority_task(None)
    checkpoint = _checkpoint(task, None)

    resumed = root_authority_ceiling(task, resume_checkpoint=checkpoint, restore_existing_execution=False)
    restored = root_authority_ceiling(task, resume_checkpoint=checkpoint, restore_existing_execution=True)

    assert bounded_root_authority(_READ, resumed) == _READ
    assert bounded_root_authority(_READ, restored) == ParentExecutionAuthority.unknown()


@pytest.mark.asyncio
async def test_refused_resume_releases_the_held_permit_once(monkeypatch: pytest.MonkeyPatch) -> None:
    permit = MagicMock()
    permit.release = AsyncMock()
    monkeypatch.setattr(host_task_module, "assert_root_execution_resume_checkpoint_admitted", MagicMock())
    monkeypatch.setattr(host_task_module, "handoff_task_resume_recovery_start", AsyncMock(return_value=permit))
    admission = MagicMock()
    task = _authority_task(_READ)

    result = await _restore(
        admission,
        task,
        resume_checkpoint=_checkpoint(task, _WRITE),
        capacity=MagicMock(),
    )

    assert result.state is TaskState.FAILED
    assert result.metadata[ROOT_AUTHORITY_REFUSAL_KEY] == RootAuthorityRefusal.RECORDED_AUTHORITY_EMPTY.value
    admission.authorize.assert_not_called()
    permit.release.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_restored_root_keeps_recorded_ids_and_segment_predecessor() -> None:
    admission = MagicMock()
    admission.authorize.return_value = RootExecutionAuthorityAdmissionResult(
        disposition=RootExecutionAuthorityAdmissionDisposition.ALLOWED,
        trusted_parent_execution_authority=ParentExecutionAuthority.scoped(("read", "write")),
    )
    dispatch = AsyncMock(side_effect=RootAuthorityRefusedError(RootAuthorityRefusal.RECORDED_AUTHORITY_EMPTY))
    ids = (mint_run_id(), mint_attempt_id(), mint_execution_id())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(host_task_module.HostFacadeRootExecutionIntake, "dispatch", dispatch)
        await _restore(admission, _authority_task(_READ), ids=ids)

    request = dispatch.await_args.args[-1]
    assert (request.run_id, request.attempt_id, request.execution_id) == ids
    assert request.segment_predecessor_root_execution_id is None
    assert request.payload.authority_ceiling == _READ
    assert admission.authorize.call_args.args[0].collaborative_authority_scopes == ("read",)
