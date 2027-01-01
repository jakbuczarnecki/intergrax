# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Worker execution dispatch service (AW-5A).

Orchestrates worker eligibility, AW-3B collaborative authority admission,
Runtime/Governance trusted root authority admission, and canonical execution
intake. Does not own Run/Attempt/Execution lifecycle or mint trusted authority.

``DISPATCHED`` means canonical execution invocation completed successfully — not
asynchronous acceptance. AW-local correlation is not durable source of truth;
canonical runtime IDs/events are the durable execution evidence. Same ``RunId``
is correlation only — not idempotent when ExecutionRuntime mints a new
``ExecutionId`` per invocation.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Final

from intergrax.autonomous_work.execution_authority_admission import (
    WorkerExecutionAdmissionService,
    WorkerExecutionAuthorityDenied,
)
from intergrax.autonomous_work.repository import (
    ResponsibilityRepository,
    WorkerGoalRepository,
    WorkerInstanceRepository,
)
from intergrax.autonomous_work.worker_budget_admission import WorkerBudgetAdmissionService
from intergrax.autonomous_work.worker_budget_ports import WorkerBudgetProfileResolutionError
from intergrax.autonomous_work.worker_execution_accounting import (
    WorkerExecutionAccountingService,
)
from intergrax.contracts.admitted_root_governance_identity import AdmittedRootGovernanceIdentity
from intergrax.contracts.autonomous_work.execution_authority import (
    WorkerExecutionAuthorityRequest,
)
from intergrax.contracts.autonomous_work.execution_dispatch import (
    WorkerExecutionCorrelation,
    WorkerExecutionDispatchDisposition,
    WorkerExecutionDispatchRejectionReason,
    WorkerExecutionDispatchRequest,
    WorkerExecutionDispatchResult,
)
from intergrax.contracts.autonomous_work.goal import WorkerGoalStatus
from intergrax.contracts.autonomous_work.lifecycle import WorkerLifecycleState
from intergrax.contracts.autonomous_work.responsibility import ResponsibilityStatus
from intergrax.contracts.autonomous_work.worker_budget_accounting import (
    WorkerBudgetAdmissionDisposition,
    WorkerExecutionReservationState,
)
from intergrax.contracts.execution_identity import ExecutionId
from intergrax.contracts.execution_intake import CanonicalExecutionInvocationFailed
from intergrax.contracts.execution_request import ExecutionRequest
from intergrax.contracts.root_execution_launch import (
    RootExecutionLaunchDisposition,
    RootExecutionLaunchPort,
    RootExecutionLaunchRequest,
)
from intergrax.contracts.root_execution_operation import RootExecutionOperation

_INELIGIBLE_WORKER_LIFECYCLE_STATES: Final[frozenset[WorkerLifecycleState]] = frozenset(
    {
        WorkerLifecycleState.PAUSED,
        WorkerLifecycleState.QUARANTINED,
        WorkerLifecycleState.STOPPED,
        WorkerLifecycleState.PROVISIONING,
    }
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class WorkerExecutionDispatchService[InputT, OutputT]:
    """Canonical Worker → Execution dispatch with fail-closed admission gates."""

    def __init__(
        self,
        *,
        worker_instance_repository: WorkerInstanceRepository,
        responsibility_repository: ResponsibilityRepository,
        worker_goal_repository: WorkerGoalRepository,
        admission_service: WorkerExecutionAdmissionService,
        root_execution_launcher: RootExecutionLaunchPort[ExecutionRequest[InputT, OutputT], OutputT],
        budget_admission_service: WorkerBudgetAdmissionService | None = None,
        execution_accounting_service: WorkerExecutionAccountingService | None = None,
        clock: Callable[[], datetime] | None = None,
        required_tenant_id: str | None = None,
        required_workspace_id: str | None = None,
        reject_replayed_dispatch: bool = False,
    ) -> None:
        self._required_tenant_id = required_tenant_id
        self._required_workspace_id = required_workspace_id
        self._reject_replayed_dispatch = reject_replayed_dispatch
        self._worker_instance_repository = worker_instance_repository
        self._responsibility_repository = responsibility_repository
        self._worker_goal_repository = worker_goal_repository
        self._admission_service = admission_service
        self._root_execution_launcher = root_execution_launcher
        self._budget_admission_service = budget_admission_service
        self._execution_accounting_service = execution_accounting_service
        self._clock = clock or _utc_now

    async def dispatch(
        self,
        request: WorkerExecutionDispatchRequest[InputT, OutputT],
    ) -> WorkerExecutionDispatchResult[OutputT]:
        if type(request) is not WorkerExecutionDispatchRequest:
            raise TypeError("request must be WorkerExecutionDispatchRequest")

        base_correlation = WorkerExecutionCorrelation(
            worker_instance_id=request.worker_instance_id,
            source=request.source,
            run_id=None,
            attempt_id=None,
            execution_id=None,
            goal_id=request.goal_id,
            responsibility_id=request.responsibility_id,
            wake_up_id=request.wake_up_id,
            collaborative_work_ref=request.collaborative_work_ref,
            created_at=self._clock(),
        )

        worker = self._worker_instance_repository.get(
            worker_instance_id=request.worker_instance_id,
        )
        if worker is None:
            return self._rejected(
                correlation=base_correlation,
                reason=WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH,
            )
        if worker.revision != request.worker_revision:
            return self._rejected(
                correlation=base_correlation,
                reason=WorkerExecutionDispatchRejectionReason.STALE_SOURCE,
            )
        if worker.lifecycle_state in _INELIGIBLE_WORKER_LIFECYCLE_STATES:
            return self._rejected(
                correlation=base_correlation,
                reason=WorkerExecutionDispatchRejectionReason.WORKER_NOT_ELIGIBLE,
            )

        if request.goal_id is not None:
            rejection = self._validate_goal_driven_source(request=request)
            if rejection is not None:
                return self._rejected(
                    correlation=base_correlation,
                    reason=rejection,
                )

        budget_reserved = False
        if self._budget_admission_service is not None:
            try:
                budget_result = self._budget_admission_service.admit_dispatch(
                    worker=worker,
                    request=request,
                )
            except WorkerBudgetProfileResolutionError:
                return self._rejected(
                    correlation=base_correlation,
                    reason=WorkerExecutionDispatchRejectionReason.BUDGET_DENIED,
                )
            if budget_result.disposition is WorkerBudgetAdmissionDisposition.UNAVAILABLE:
                return self._unavailable(
                    correlation=base_correlation,
                    rejection_reason=WorkerExecutionDispatchRejectionReason.BUDGET_UNAVAILABLE,
                )
            if budget_result.disposition is WorkerBudgetAdmissionDisposition.CONFLICT:
                return self._rejected(
                    correlation=base_correlation,
                    reason=WorkerExecutionDispatchRejectionReason.BUDGET_CONFLICT,
                )
            if budget_result.disposition is WorkerBudgetAdmissionDisposition.DENIED:
                return self._rejected(
                    correlation=base_correlation,
                    reason=WorkerExecutionDispatchRejectionReason.BUDGET_DENIED,
                )
            reservation = budget_result.reservation
            if (
                self._reject_replayed_dispatch
                and reservation is not None
                and reservation.state is WorkerExecutionReservationState.BOUND_TO_EXECUTION
            ):
                return self._rejected(
                    correlation=base_correlation,
                    reason=WorkerExecutionDispatchRejectionReason.BUDGET_CONFLICT,
                )
            # A reservation left unbound (crash, unexplained failure) has no execution id, so
            # nothing durable says whether the effect ran: an operator has to release it.
            if self._reject_replayed_dispatch and budget_result.replayed:
                return self._rejected(
                    correlation=base_correlation,
                    reason=WorkerExecutionDispatchRejectionReason.RESERVATION_UNRESOLVED,
                )
            budget_reserved = True

        try:
            authority_context = self._admission_service.prepare(
                WorkerExecutionAuthorityRequest(
                    worker_instance_id=request.worker_instance_id,
                    requested_authority_scopes=request.requested_scopes,
                )
            )
        except WorkerExecutionAuthorityDenied:
            if budget_reserved:
                self._release_budget_reservation(request)
            return self._rejected(
                correlation=base_correlation,
                reason=WorkerExecutionDispatchRejectionReason.COLLABORATIVE_AUTHORITY_DENIED,
            )

        principal = authority_context.resolved_principal
        if (self._required_tenant_id is not None and principal.tenant_id != self._required_tenant_id) or (
            self._required_workspace_id is not None and principal.workspace_id != self._required_workspace_id
        ):
            if budget_reserved:
                self._release_budget_reservation(request)
            return self._rejected(
                correlation=base_correlation,
                reason=WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH,
            )
        admitted_identity = AdmittedRootGovernanceIdentity(
            tenant_id=principal.tenant_id,
            workspace_id=principal.workspace_id,
            principal_id=principal.principal_id,
        )
        try:
            launch_result = await self._root_execution_launcher.launch(
                RootExecutionLaunchRequest(
                    admitted_governance_identity=admitted_identity,
                    root_execution_operation=RootExecutionOperation.ROOT_WORKER_DISPATCH,
                    collaborative_authority_scopes=authority_context.collaborative_authority_scopes,
                    effective_authority_decision=authority_context.effective_authority_decision,
                    payload=request.runtime_request,
                    run_id=request.run_id,
                    attempt_id=request.attempt_id,
                )
            )
        except CanonicalExecutionInvocationFailed as exc:
            if exc.execution_id is not None:
                self._bind_budget_execution(request, execution_id=exc.execution_id)
            elif budget_reserved:
                self._release_budget_reservation(request)
            return WorkerExecutionDispatchResult(
                disposition=WorkerExecutionDispatchDisposition.FAILED,
                correlation=WorkerExecutionCorrelation(
                    worker_instance_id=request.worker_instance_id,
                    source=request.source,
                    run_id=exc.run_id,
                    attempt_id=exc.attempt_id,
                    execution_id=exc.execution_id,
                    goal_id=request.goal_id,
                    responsibility_id=request.responsibility_id,
                    wake_up_id=request.wake_up_id,
                    collaborative_work_ref=request.collaborative_work_ref,
                    created_at=base_correlation.created_at,
                ),
                failure_reason=str(exc.cause or exc),
            )

        if launch_result.disposition is RootExecutionLaunchDisposition.UNAVAILABLE:
            if budget_reserved:
                self._release_budget_reservation(request)
            return self._unavailable(correlation=base_correlation)
        if launch_result.disposition is not RootExecutionLaunchDisposition.LAUNCHED:
            if budget_reserved:
                self._release_budget_reservation(request)
            return self._rejected(
                correlation=base_correlation,
                reason=WorkerExecutionDispatchRejectionReason.RUNTIME_AUTHORITY_DENIED,
            )
        assert launch_result.intake_result is not None
        intake_result = launch_result.intake_result

        self._bind_budget_execution(
            request,
            execution_id=intake_result.execution_id,
        )

        return WorkerExecutionDispatchResult(
            disposition=WorkerExecutionDispatchDisposition.DISPATCHED,
            correlation=WorkerExecutionCorrelation(
                worker_instance_id=request.worker_instance_id,
                source=request.source,
                run_id=intake_result.run_id,
                attempt_id=intake_result.attempt_id,
                execution_id=intake_result.execution_id,
                goal_id=request.goal_id,
                responsibility_id=request.responsibility_id,
                wake_up_id=request.wake_up_id,
                collaborative_work_ref=request.collaborative_work_ref,
                created_at=base_correlation.created_at,
            ),
            runtime_result=intake_result.result,
        )

    def _validate_goal_driven_source(
        self,
        *,
        request: WorkerExecutionDispatchRequest[InputT, OutputT],
    ) -> WorkerExecutionDispatchRejectionReason | None:
        assert request.goal_id is not None
        assert request.goal_revision is not None
        goal = self._worker_goal_repository.get(goal_id=request.goal_id)
        if goal is None:
            return WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH
        if goal.status is not WorkerGoalStatus.ACTIVE:
            return WorkerExecutionDispatchRejectionReason.STALE_SOURCE
        if goal.revision != request.goal_revision:
            return WorkerExecutionDispatchRejectionReason.STALE_SOURCE
        if request.responsibility_id is not None:
            responsibility = self._responsibility_repository.get(
                responsibility_id=request.responsibility_id,
            )
            if responsibility is None:
                return WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH
            if responsibility.worker_instance_id != request.worker_instance_id:
                return WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH
            if responsibility.status is not ResponsibilityStatus.ACTIVE:
                return WorkerExecutionDispatchRejectionReason.STALE_SOURCE
            if goal.responsibility_id != request.responsibility_id:
                return WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH
        return None

    def _release_budget_reservation(
        self,
        request: WorkerExecutionDispatchRequest[InputT, OutputT],
    ) -> None:
        if self._execution_accounting_service is None:
            return
        self._execution_accounting_service.release_reservation(request=request)

    def _bind_budget_execution(
        self,
        request: WorkerExecutionDispatchRequest[InputT, OutputT],
        *,
        execution_id: ExecutionId,
    ) -> None:
        if self._execution_accounting_service is None:
            return
        self._execution_accounting_service.bind_execution(
            request=request,
            execution_id=execution_id,
        )

    @staticmethod
    def _rejected(
        *,
        correlation: WorkerExecutionCorrelation,
        reason: WorkerExecutionDispatchRejectionReason,
    ) -> WorkerExecutionDispatchResult[OutputT]:
        return WorkerExecutionDispatchResult(
            disposition=WorkerExecutionDispatchDisposition.REJECTED,
            correlation=correlation,
            rejection_reason=reason,
        )

    @staticmethod
    def _unavailable(
        *,
        correlation: WorkerExecutionCorrelation,
        rejection_reason: WorkerExecutionDispatchRejectionReason = (
            WorkerExecutionDispatchRejectionReason.RUNTIME_UNAVAILABLE
        ),
    ) -> WorkerExecutionDispatchResult[OutputT]:
        return WorkerExecutionDispatchResult(
            disposition=WorkerExecutionDispatchDisposition.UNAVAILABLE,
            correlation=correlation,
            rejection_reason=rejection_reason,
        )
