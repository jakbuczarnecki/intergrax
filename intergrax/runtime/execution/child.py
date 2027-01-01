# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Canonical child execution lineage (UE-7A)."""

from __future__ import annotations

import asyncio
from typing import Generic, TypeVar

from intergrax.contracts.child_execution_context_inheritance import (
    ChildExecutionContextInheritancePort,
)
from intergrax.contracts.delegation_authority import DelegationAuthorityError, ParentExecutionAuthority
from intergrax.contracts.execution_continuation_state_store import ExecutionContinuationStateStore
from intergrax.contracts.execution_deadline.admission import (
    ExecutionProtectedWorkAdmissionResult,
)
from intergrax.contracts.execution_deadline.clock import MonotonicClockPort, UtcClockPort
from intergrax.contracts.execution_deadline.projection import ExecutionDeadlineProjection
from intergrax.contracts.execution_identity import (
    ExecutionId,
    TaskId,
    peek_active_execution_task_id,
    require_active_execution_id,
    require_active_execution_identity,
)
from intergrax.runtime.execution.active_execution_budget import (
    ActiveExecutionBudgetState,
    bind_active_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.authority.goal_binding import (
    bind_child_goal_binding,
    inherited_goal_ref,
    reset_goal_binding,
)
from intergrax.runtime.execution.authority.narrowing import require_narrowing_resolution
from intergrax.runtime.execution.authority.policy import (
    ChildAuthorityContext,
    ChildAuthorityResolution,
    DefaultStrictAuthorityPolicy,
    ExecutionAuthorityPolicy,
)
from intergrax.runtime.execution.authority.registry import (
    ExecutionAuthorityPolicyConfigurationError,
)
from intergrax.runtime.execution.boundary import (
    ExecutionAdmissionHook,
    ExecutionBoundary,
    ExecutionDelegate,
    ExecutionIdentityBinding,
)
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedger
from intergrax.runtime.execution.budget.models import (
    ChildBudgetAllocationContext,
    ExecutionBudgetAllocationMode,
)
from intergrax.runtime.execution.budget.policy import (
    DefaultSharedPoolBudgetPolicy,
    ExecutionBudgetAllocationPolicy,
)
from intergrax.runtime.execution.child_context_inheritance_admission import (
    build_child_context_inheritance_admission_hook,
)
from intergrax.runtime.execution.deadline_authority.projection import (
    narrow_child_deadline_for_budget,
    project_deadline_at_utc,
)
from intergrax.runtime.execution.deadline_authority.system_clocks import (
    SystemMonotonicClock,
    SystemUtcClock,
)
from intergrax.runtime.execution.deadline_scope import (
    bind_active_execution_deadline_scope,
    peek_active_execution_deadline_projection,
    peek_active_execution_protected_work_admission,
    reset_active_execution_deadline_scope,
)
from intergrax.runtime.execution.failure_evidence.recording_delegate import (
    wrap_execution_delegate_for_failure_evidence,
)
from intergrax.runtime.execution.identity_authority import (
    default_execution_identity_authority,
)
from intergrax.runtime.execution.lineage.active_lineage import (
    peek_active_execution_lineage,
)
from intergrax.runtime.execution.lineage.admission import (
    build_child_lineage_admission_hook,
)
from intergrax.runtime.execution.protected_work_admission import (
    ExecutionProtectedWorkAdmissionDeniedError,
    narrow_protected_work_admission_for_child,
)
from intergrax.runtime.governance.active_execution_authority import (
    require_active_execution_authority,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

RequestT = TypeVar("RequestT")
ResultT = TypeVar("ResultT")


def mint_child_execution_id() -> ExecutionId:
    """Mint child ExecutionId via canonical authority (test hooks may patch this symbol)."""
    return default_execution_identity_authority.mint_child_execution_identity()


def _require_resolution_of_this_request(
    parent: ParentExecutionAuthority,
    requested: tuple[str, ...] | None,
    resolution: ChildAuthorityResolution,
) -> None:
    """Refuse a stale or foreign resolution: its evidence must be of this request under this parent."""
    effective = resolution.effective_delegation
    if requested is None:
        if effective is not None:
            raise DelegationAuthorityError("delegation evidence for a delegation that was not requested")
        return
    if effective is None:
        raise DelegationAuthorityError("requested delegation was resolved without delegation evidence")
    if effective.requested_permission_scopes != tuple(requested):
        raise DelegationAuthorityError("delegation evidence describes a different request")
    if set(effective.parent_effective_scopes) != set(parent.permission_scopes):
        raise DelegationAuthorityError("delegation evidence describes a different parent")
    widened = tuple(scope for scope in effective.effective_permission_scopes if scope not in requested)
    if widened:
        raise DelegationAuthorityError(f"child authority exceeds the requested scopes: {widened!r}")


class ChildExecutionRunner(Generic[RequestT, ResultT]):  # noqa: UP046
    """
    Mint a child ExecutionId under the active parent Execution and route work
    through :class:`ExecutionBoundary`.
    """

    __slots__ = (
        "_authority_policy",
        "_budget_policy",
        "_ledger",
        "_fallback_ledger",
        "_continuation_state_store",
        "_child_context_inheritance",
        "_utc_clock",
        "_monotonic_clock",
    )

    def __init__(
        self,
        authority_policy: ExecutionAuthorityPolicy | None = None,
        budget_policy: ExecutionBudgetAllocationPolicy | None = None,
        ledger: ExecutionBudgetLedger | None = None,
        continuation_state_store: ExecutionContinuationStateStore | None = None,
        *,
        child_context_inheritance: ChildExecutionContextInheritancePort | None = None,
        utc_clock: UtcClockPort | None = None,
        monotonic_clock: MonotonicClockPort | None = None,
        fallback_ledger: ExecutionBudgetLedger | None = None,
    ) -> None:
        if authority_policy is not None and not isinstance(authority_policy, ExecutionAuthorityPolicy):
            # A configured policy that cannot be used never falls back to the default.
            raise ExecutionAuthorityPolicyConfigurationError(
                f"configured execution authority policy is not usable: {type(authority_policy).__name__}"
            )
        self._authority_policy = authority_policy if authority_policy is not None else DefaultStrictAuthorityPolicy()
        self._budget_policy = budget_policy if budget_policy is not None else DefaultSharedPoolBudgetPolicy()
        self._ledger = ledger
        # Used only for a call without an active parent budget.
        self._fallback_ledger = fallback_ledger
        self._continuation_state_store = continuation_state_store
        self._child_context_inheritance = child_context_inheritance
        self._utc_clock = utc_clock if utc_clock is not None else SystemUtcClock()
        self._monotonic_clock = monotonic_clock if monotonic_clock is not None else SystemMonotonicClock()

    async def execute(
        self,
        *,
        request: RequestT,
        delegate: ExecutionDelegate[RequestT, ResultT],
        admission_hooks: tuple[ExecutionAdmissionHook[RequestT], ...] = (),
        requested_permission_scopes: tuple[str, ...] | None = None,
        requested_budget: RunBudget | None = None,
    ) -> ResultT:
        parent_run_id, parent_attempt_id = require_active_execution_identity()
        parent_execution_id = require_active_execution_id()
        lineage_state = peek_active_execution_lineage()
        parent_authority = require_active_execution_authority()
        # Refused before any grant: the goal comes from the parent, never from the caller.
        goal_ref = inherited_goal_ref(parent_execution_id)

        resolution = self._authority_policy.resolve_child_authority(
            ChildAuthorityContext(
                parent_authority=parent_authority,
                requested_permission_scopes=requested_permission_scopes,
            )
        )
        require_narrowing_resolution(parent_authority, resolution)
        _require_resolution_of_this_request(parent_authority, requested_permission_scopes, resolution)
        child_authority = resolution.authority
        effective = resolution.effective_delegation

        parent_budget_state = peek_active_execution_budget()
        if parent_budget_state is None:
            parent_mode = ExecutionBudgetAllocationMode.SHARED
            parent_remaining = None
        else:
            parent_mode = parent_budget_state.mode
            parent_remaining = None
            if parent_mode is ExecutionBudgetAllocationMode.RESERVED:
                parent_remaining = parent_budget_state.ledger.snapshot_reservation_remaining(
                    parent_execution_id,
                )

        budget_decision = self._budget_policy.resolve_child_budget(
            ChildBudgetAllocationContext(
                parent_execution_id=parent_execution_id,
                parent_allocation_mode=parent_mode,
                parent_reservation_remaining=parent_remaining,
                requested_budget=requested_budget,
            )
        )

        admission = peek_active_execution_protected_work_admission()
        if admission is not None:
            admission_result = admission.assert_can_start_protected_work()
            if admission_result is not ExecutionProtectedWorkAdmissionResult.AVAILABLE:
                raise ExecutionProtectedWorkAdmissionDeniedError(admission_result)

        child_execution_id = mint_child_execution_id()
        ledger = self._resolve_ledger(parent_budget_state)

        grant = ledger.grant_child_budget(
            execution_id=child_execution_id,
            parent_execution_id=parent_execution_id,
            decision=budget_decision,
        )
        # Everything after the grant runs under one guard: no reservation may outlive a failure.
        budget_token = None
        deadline_scope_tokens = None
        goal_token = None
        try:
            parent_projection = peek_active_execution_deadline_projection()
            child_projection: ExecutionDeadlineProjection | None = None
            if parent_projection is not None:
                utc_clock = self._utc_clock
                monotonic_clock = self._monotonic_clock
                effective_deadline_at_utc = narrow_child_deadline_for_budget(
                    parent_projection.deadline_at_utc,
                    requested_budget=requested_budget,
                    utc_clock=utc_clock,
                )
                if effective_deadline_at_utc is not None:
                    child_projection = project_deadline_at_utc(
                        effective_deadline_at_utc,
                        utc_clock=utc_clock,
                        monotonic_clock=monotonic_clock,
                    )
                else:
                    child_projection = ExecutionDeadlineProjection(
                        deadline_at_utc=None,
                        remaining_seconds=float("inf"),
                        is_expired=False,
                        global_deadline_monotonic=parent_projection.global_deadline_monotonic,
                    )
                inherited_deadline = child_projection.global_deadline_monotonic
            else:
                inherited_deadline = (
                    parent_budget_state.global_deadline_monotonic if parent_budget_state is not None else None
                )
            active_budget = ActiveExecutionBudgetState(
                execution_id=child_execution_id,
                mode=grant.mode,
                ledger=ledger,
                reservation_allowance=grant.reservation_allowance,
                global_deadline_monotonic=inherited_deadline,
            )

            task_id: TaskId | None = peek_active_execution_task_id()
            identity = ExecutionIdentityBinding(
                run_id=parent_run_id,
                attempt_id=parent_attempt_id,
                execution_id=child_execution_id,
                parent_execution_id=parent_execution_id,
                task_id=task_id,
            )
            resolved_hooks = admission_hooks
            if lineage_state is not None:
                lineage_hook = build_child_lineage_admission_hook(
                    persistence=lineage_state.persistence,
                    scope=lineage_state.scope,
                    segment_root_execution_id=lineage_state.segment_root_execution_id,
                    execution_id=child_execution_id,
                    parent_execution_id=parent_execution_id,
                )
                resolved_hooks = (lineage_hook, *admission_hooks)
            if self._child_context_inheritance is not None:
                context_hook = build_child_context_inheritance_admission_hook(
                    self._child_context_inheritance,
                    parent_execution_id=parent_execution_id,
                    child_execution_id=child_execution_id,
                )
                resolved_hooks = (*resolved_hooks, context_hook)
            boundary = ExecutionBoundary[RequestT, ResultT](
                wrap_execution_delegate_for_failure_evidence(delegate),
                admission_hooks=resolved_hooks,
                identity=identity,
                authority=child_authority,
                effective_delegation=effective,
                continuation_state_store=self._continuation_state_store,
            )
            budget_token = bind_active_execution_budget(active_budget)
            if child_projection is not None:
                child_admission = narrow_protected_work_admission_for_child(
                    child_projection,
                    admission,
                    monotonic_clock=monotonic_clock,
                )
                deadline_scope_tokens = bind_active_execution_deadline_scope(
                    projection=child_projection,
                    admission=child_admission,
                    monotonic_clock=monotonic_clock,
                )
            if goal_ref is not None:
                goal_token = bind_child_goal_binding(
                    goal_ref,
                    execution_id=child_execution_id,
                    parent_execution_id=parent_execution_id,
                )
            result = await boundary.execute(request)
        except BaseException as error:
            try:
                if isinstance(error, asyncio.CancelledError):
                    # Nothing left running under a cancelled child may reserve or start work.
                    ledger.close_execution(child_execution_id)
                ledger.release_child_budget(child_execution_id)
            except Exception as release_error:
                # The original failure stays the raised one.
                error.add_note(f"child budget release also failed: {release_error!r}")
            raise
        else:
            ledger.release_child_budget(child_execution_id)
            return result
        finally:
            if goal_token is not None:
                reset_goal_binding(goal_token)
            if deadline_scope_tokens is not None:
                reset_active_execution_deadline_scope(*deadline_scope_tokens)
            if budget_token is not None:
                reset_active_execution_budget(budget_token)

    def _resolve_ledger(
        self,
        parent_budget_state: ActiveExecutionBudgetState | None,
    ) -> ExecutionBudgetLedger:
        if self._ledger is not None:
            return self._ledger
        if parent_budget_state is not None:
            return parent_budget_state.ledger
        if self._fallback_ledger is not None:
            return self._fallback_ledger
        raise RuntimeError("execution budget ledger required for child execution")
