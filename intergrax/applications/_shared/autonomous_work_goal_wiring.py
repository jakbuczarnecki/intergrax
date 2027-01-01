# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Compose the Autonomous Work services for persistent goals of one tenant workspace.

The goal stays in the Autonomous Work goal repository; wake-up, evaluation, dispatch and
recovery are the existing services. Nothing here schedules, retries or stores on its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime

from intergrax.autonomous_work.execution_authority_admission import (
    CollaborativeWorkAuthorityResolverPort,
    WorkerExecutionAdmissionService,
)
from intergrax.autonomous_work.goal_evaluation_ports import (
    GoalEvaluationCadenceResolver,
    GoalProgressProjectionResolver,
    WorkerGoalEvaluator,
)
from intergrax.autonomous_work.goal_evaluation_service import WorkerGoalEvaluationService
from intergrax.autonomous_work.lifecycle import WorkerLifecycleService
from intergrax.autonomous_work.persistence import AutonomousWorkRepositories
from intergrax.autonomous_work.principal_binding_resolver import WorkerPrincipalBindingResolver
from intergrax.autonomous_work.recovery_orchestration_ports import (
    CanonicalExecutionOutcomeReader,
    HumanDecisionRequestPort,
    WorkerEscalationPort,
    WorkerRecoveryReplanPort,
)
from intergrax.autonomous_work.repository import GoalEvaluationCadenceStateRepository
from intergrax.autonomous_work.wake_up_service import WorkerWakeUpService
from intergrax.autonomous_work.worker_budget_admission import WorkerBudgetAdmissionService
from intergrax.autonomous_work.worker_budget_ports import (
    ExecutionUsageProvider,
    WorkerBudgetProfileResolver,
)
from intergrax.autonomous_work.worker_execution_accounting import WorkerExecutionAccountingService
from intergrax.autonomous_work.worker_execution_dispatch import WorkerExecutionDispatchService
from intergrax.autonomous_work.worker_recovery_orchestration_service import (
    WorkerRecoveryOrchestrationService,
)
from intergrax.contracts.autonomous_work.execution_dispatch import (
    WorkerExecutionCorrelation,
    WorkerExecutionDispatchDisposition,
    WorkerExecutionDispatchRejectionReason,
    WorkerExecutionDispatchRequest,
    WorkerExecutionDispatchResult,
    WorkerExecutionSource,
    WorkerExecutionSourceKind,
)
from intergrax.contracts.autonomous_work.goal_evaluation import (
    GoalEvaluationBatchResult,
    GoalEvaluationDecision,
    GoalEvaluationDisposition,
)
from intergrax.contracts.autonomous_work.ids import WorkerGoalId, WorkerInstanceId
from intergrax.contracts.autonomous_work.recovery_orchestration import (
    WorkerRecoveryEpisode,
    WorkerRecoveryOrchestrationRequest,
    WorkerRecoveryOrchestrationResult,
    WorkerRecoveryResumeTarget,
)
from intergrax.contracts.autonomous_work.wake_up import (
    WorkerWakeUpDisposition,
    WorkerWakeUpResult,
    WorkerWakeUpSignal,
)
from intergrax.contracts.autonomous_work.worker import WorkerInstance
from intergrax.contracts.autonomous_work.worker_budget_accounting import (
    WorkerBudgetAdmissionDisposition,
)
from intergrax.contracts.execution_request import ExecutionRequest
from intergrax.contracts.execution_retry import ExecutionRecoverySelection
from intergrax.contracts.root_execution_launch import RootExecutionLaunchPort
from intergrax.integrations.contracts.base import IntegrationConfigurationError


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _require_single_goal_store(
    repositories: AutonomousWorkRepositories,
    *,
    production_mode: bool,
) -> None:
    """Every goal record comes from one backend; production posture needs a durable one."""
    capabilities = (
        repositories.worker_instance.capabilities,
        repositories.responsibility.capabilities,
        repositories.worker_goal.capabilities,
        repositories.work_continuity_state.capabilities,
        repositories.goal_evaluation_cadence_state.capabilities,
        repositories.worker_principal_binding.capabilities,
        repositories.worker_wake_up_receipt.capabilities,
        repositories.worker_recovery_episode.capabilities,
        repositories.worker_accounting.capabilities,
    )
    backends = {item.backend_id.rsplit(".", 1)[-1] for item in capabilities}
    if len(backends) != 1:
        raise IntegrationConfigurationError(f"Autonomous Work repositories span several stores: {sorted(backends)}")
    if production_mode and any(not item.durable or item.reference_only for item in capabilities):
        raise IntegrationConfigurationError("production Autonomous Work goals require durable repositories")


class _CadenceState:
    """The evaluation service's cadence port over the authoritative cadence repository."""

    def __init__(self, repository: GoalEvaluationCadenceStateRepository) -> None:
        self._repository = repository

    def last_evaluated_at(self, *, goal_id: WorkerGoalId) -> datetime | None:
        state = self._repository.get(goal_id=goal_id)
        return None if state is None else state.last_evaluated_at

    def record_evaluated(self, *, goal_id: WorkerGoalId, evaluated_at: datetime) -> None:
        self._repository.record_evaluated(goal_id=goal_id, evaluated_at=evaluated_at)


def _refused[InputT, OutputT](
    request: WorkerExecutionDispatchRequest[InputT, OutputT],
    reason: WorkerExecutionDispatchRejectionReason,
) -> WorkerExecutionDispatchResult[OutputT]:
    return WorkerExecutionDispatchResult(
        disposition=WorkerExecutionDispatchDisposition.REJECTED,
        correlation=WorkerExecutionCorrelation(
            worker_instance_id=request.worker_instance_id,
            source=request.source,
            run_id=None,
            attempt_id=None,
            execution_id=None,
            goal_id=request.goal_id,
            responsibility_id=request.responsibility_id,
            wake_up_id=request.wake_up_id,
            collaborative_work_ref=request.collaborative_work_ref,
        ),
        rejection_reason=reason,
    )


class _GuardedDispatch[InputT, OutputT]:
    """One logical dispatch at a time; the recovery dispatch port over the same service."""

    def __init__(self, service: WorkerExecutionDispatchService[InputT, OutputT]) -> None:
        self._service = service
        self._in_flight: set[tuple[WorkerInstanceId, WorkerExecutionSource]] = set()

    async def dispatch(
        self,
        request: WorkerExecutionDispatchRequest[InputT, OutputT],
    ) -> WorkerExecutionDispatchResult[OutputT]:
        key = (request.worker_instance_id, request.source)
        if key in self._in_flight:
            return _refused(request, WorkerExecutionDispatchRejectionReason.BUDGET_CONFLICT)
        self._in_flight.add(key)
        try:
            return await self._service.dispatch(request)
        finally:
            self._in_flight.discard(key)

    async def dispatch_recovery(
        self,
        *,
        episode: WorkerRecoveryEpisode,
        worker: WorkerInstance,
        resume_target: WorkerRecoveryResumeTarget,
        attempt_number: int,
        request: WorkerExecutionDispatchRequest[InputT, OutputT],
    ) -> WorkerExecutionDispatchResult[OutputT]:
        original = episode.resume_target
        if (
            request.worker_instance_id != episode.worker_instance_id
            or worker.worker_instance_id != episode.worker_instance_id
            or resume_target.goal_id != original.goal_id
            or resume_target.responsibility_id != original.responsibility_id
            or request.goal_id != resume_target.goal_id
            or request.responsibility_id != resume_target.responsibility_id
        ):
            return _refused(request, WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH)
        if request.goal_revision != resume_target.goal_revision:
            return _refused(request, WorkerExecutionDispatchRejectionReason.STALE_SOURCE)
        if original.requested_scopes and not set(request.requested_scopes) <= set(original.requested_scopes):
            return _refused(
                request,
                WorkerExecutionDispatchRejectionReason.COLLABORATIVE_AUTHORITY_DENIED,
            )
        # The episode moved the worker to RECOVERING, and each attempt is one logical dispatch.
        return await self.dispatch(
            replace(
                request,
                worker_revision=worker.revision,
                source=WorkerExecutionSource(
                    source_kind=WorkerExecutionSourceKind.RECOVERY,
                    source_ref=f"{episode.recovery_episode_id}:{attempt_number}",
                ),
            )
        )


class _AutonomousWorkGoals[InputT, OutputT]:
    """Wake-up, evaluation, dispatch and recovery of persistent goals for one host."""

    def __init__(
        self,
        *,
        binding_resolver: WorkerPrincipalBindingResolver,
        tenant_id: str,
        workspace_id: str,
        wake_up_service: WorkerWakeUpService,
        budget_admission: WorkerBudgetAdmissionService,
        evaluation_service: WorkerGoalEvaluationService,
        dispatch: _GuardedDispatch[InputT, OutputT],
        recovery: WorkerRecoveryOrchestrationService[InputT, OutputT],
        unbound_recovery_ports: tuple[str, ...],
    ) -> None:
        self._binding_resolver = binding_resolver
        self._tenant_id = tenant_id
        self._workspace_id = workspace_id
        self._wake_up_service = wake_up_service
        self._budget_admission = budget_admission
        self._evaluation_service = evaluation_service
        self._dispatch = dispatch
        self._recovery = recovery
        self.unbound_recovery_ports = unbound_recovery_ports

    def _require_scope(self, worker_instance_id: WorkerInstanceId) -> None:
        principal = self._binding_resolver.resolve(worker_instance_id=worker_instance_id)
        if (principal.tenant_id, principal.workspace_id) != (self._tenant_id, self._workspace_id):
            raise ValueError("worker belongs to another tenant or workspace")

    def wake_up(
        self,
        signal: WorkerWakeUpSignal,
        *,
        max_goals: int,
    ) -> tuple[WorkerWakeUpResult, GoalEvaluationBatchResult | None]:
        """Admit one wake-up and evaluate goals; ``None`` means nothing was evaluated."""
        self._require_scope(signal.worker_instance_id)
        result = self._wake_up_service.accept(signal)
        if result.disposition is not WorkerWakeUpDisposition.ACCEPTED or result.context is None:
            return result, None
        budget = self._budget_admission.record_proactive_evaluation(
            worker=result.context.worker_instance,
            evaluation_ref=str(signal.wake_up_id),
            evaluated_at=result.context.accepted_at,
        )
        if budget.disposition is not WorkerBudgetAdmissionDisposition.ALLOWED:
            return result, None
        return result, self._evaluation_service.evaluate_from_wake_up_result(
            result,
            max_goals=max_goals,
        )

    async def dispatch_goal_work(
        self,
        *,
        wake_up: WorkerWakeUpResult,
        decision: GoalEvaluationDecision,
        request: WorkerExecutionDispatchRequest[InputT, OutputT],
    ) -> WorkerExecutionDispatchResult[OutputT]:
        """Dispatch only work that an accepted wake-up and its evaluation asked for."""
        context = wake_up.context
        if (
            wake_up.disposition is not WorkerWakeUpDisposition.ACCEPTED
            or context is None
            or decision.disposition is not GoalEvaluationDisposition.ACTION_REQUIRED
            or request.source.source_kind is not WorkerExecutionSourceKind.GOAL_DECISION
        ):
            return _refused(request, WorkerExecutionDispatchRejectionReason.STALE_SOURCE)
        wake_up_id = context.wake_up_signal.wake_up_id
        if (
            request.worker_instance_id != context.worker_instance.worker_instance_id
            or request.goal_id != decision.goal_id
        ):
            return _refused(request, WorkerExecutionDispatchRejectionReason.OWNERSHIP_MISMATCH)
        if (
            request.goal_revision != decision.goal_revision
            or request.wake_up_id != wake_up_id
            or decision.wake_up_id != wake_up_id
        ):
            return _refused(request, WorkerExecutionDispatchRejectionReason.STALE_SOURCE)
        return await self._dispatch.dispatch(
            replace(
                request,
                source=WorkerExecutionSource(
                    source_kind=WorkerExecutionSourceKind.GOAL_DECISION,
                    source_ref=f"{wake_up_id}:{decision.goal_id}",
                ),
            )
        )

    async def recover(
        self,
        request: WorkerRecoveryOrchestrationRequest,
        *,
        dispatch_request: WorkerExecutionDispatchRequest[InputT, OutputT] | None = None,
        execution_selection: ExecutionRecoverySelection | None = None,
    ) -> WorkerRecoveryOrchestrationResult:
        """Run one recovery step; a strategy that Execution refused is not run here."""
        self._require_scope(request.original_source.worker_instance_id)
        if execution_selection is not None and any(
            strategy is request.decision.strategy for strategy, _ in execution_selection.refused
        ):
            raise ValueError(f"Execution refused recovery strategy {request.decision.strategy.value}")
        return await self._recovery.orchestrate(request, dispatch_request=dispatch_request)


def compose_autonomous_work_goals[InputT, OutputT](
    *,
    tenant_id: str,
    workspace_id: str,
    repositories: AutonomousWorkRepositories,
    authority_resolver: CollaborativeWorkAuthorityResolverPort,
    budget_profile_resolver: WorkerBudgetProfileResolver,
    root_execution_launcher: RootExecutionLaunchPort[ExecutionRequest[InputT, OutputT], OutputT],
    cadence_resolver: GoalEvaluationCadenceResolver,
    progress_projection_resolver: GoalProgressProjectionResolver,
    goal_evaluator: WorkerGoalEvaluator,
    production_mode: bool = True,
    usage_provider: ExecutionUsageProvider | None = None,
    replan_port: WorkerRecoveryReplanPort | None = None,
    human_decision_port: HumanDecisionRequestPort | None = None,
    escalation_port: WorkerEscalationPort | None = None,
    execution_outcome_reader: CanonicalExecutionOutcomeReader | None = None,
    clock: Callable[[], datetime] | None = None,
) -> _AutonomousWorkGoals[InputT, OutputT]:
    """Compose the existing services from explicit host inputs.

    A host that does not call this keeps goals off. No repository, authority, budget or
    launcher is created by default. Recovery ports that the host leaves out stay unbound:
    the orchestration reports them as unavailable.
    """
    if not tenant_id.strip() or not workspace_id.strip():
        raise IntegrationConfigurationError("Autonomous Work goals require a tenant and workspace")
    required = {
        "repositories": repositories,
        "authority_resolver": authority_resolver,
        "budget_profile_resolver": budget_profile_resolver,
        "root_execution_launcher": root_execution_launcher,
        "cadence_resolver": cadence_resolver,
        "progress_projection_resolver": progress_projection_resolver,
        "goal_evaluator": goal_evaluator,
    }
    missing = sorted(name for name, value in required.items() if value is None)
    if missing:
        raise IntegrationConfigurationError(f"Autonomous Work goals are missing {missing}")
    _require_single_goal_store(repositories, production_mode=production_mode)

    now = clock or _utc_now
    binding_resolver = WorkerPrincipalBindingResolver(repositories.worker_principal_binding)
    budget_admission = WorkerBudgetAdmissionService(
        worker_definition_repository=repositories.worker_definition,
        profile_resolver=budget_profile_resolver,
        accounting_repository=repositories.worker_accounting,
        clock=now,
    )
    dispatch = _GuardedDispatch(
        WorkerExecutionDispatchService(
            worker_instance_repository=repositories.worker_instance,
            responsibility_repository=repositories.responsibility,
            worker_goal_repository=repositories.worker_goal,
            admission_service=WorkerExecutionAdmissionService(
                binding_resolver=binding_resolver,
                authority_resolver=authority_resolver,
                clock=now,
            ),
            root_execution_launcher=root_execution_launcher,
            budget_admission_service=budget_admission,
            execution_accounting_service=WorkerExecutionAccountingService(
                accounting_repository=repositories.worker_accounting,
                usage_provider=usage_provider,
                clock=now,
            ),
            clock=now,
            required_tenant_id=tenant_id,
            required_workspace_id=workspace_id,
            reject_replayed_dispatch=True,
        )
    )
    ports = {
        "replan": replan_port,
        "human_decision": human_decision_port,
        "escalation": escalation_port,
        "execution_outcome": execution_outcome_reader,
    }
    return _AutonomousWorkGoals(
        binding_resolver=binding_resolver,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        wake_up_service=WorkerWakeUpService(
            worker_instance_repository=repositories.worker_instance,
            continuity_state_repository=repositories.work_continuity_state,
            wake_up_receipt_repository=repositories.worker_wake_up_receipt,
            clock=now,
        ),
        budget_admission=budget_admission,
        evaluation_service=WorkerGoalEvaluationService(
            responsibility_repository=repositories.responsibility,
            worker_goal_repository=repositories.worker_goal,
            cadence_resolver=cadence_resolver,
            progress_projection_resolver=progress_projection_resolver,
            goal_evaluator=goal_evaluator,
            cadence_state=_CadenceState(repositories.goal_evaluation_cadence_state),
        ),
        dispatch=dispatch,
        recovery=WorkerRecoveryOrchestrationService(
            episode_repository=repositories.worker_recovery_episode,
            worker_instance_repository=repositories.worker_instance,
            worker_goal_repository=repositories.worker_goal,
            continuity_repository=repositories.work_continuity_state,
            lifecycle_service=WorkerLifecycleService(
                repository=repositories.worker_instance,
                clock=now,
            ),
            dispatch_port=dispatch,
            replan_port=replan_port,
            human_decision_port=human_decision_port,
            escalation_port=escalation_port,
            execution_outcome_reader=execution_outcome_reader,
            require_recorded_success=True,
            clock=now,
        ),
        # Capability acquisition and fulfillment are not composed here at all.
        unbound_recovery_ports=(
            *(name for name, port in ports.items() if port is None),
            "capability_acquisition",
            "capability_fulfillment",
        ),
    )
