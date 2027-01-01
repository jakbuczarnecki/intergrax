# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Canonical host task root execution (UE-11G-P1)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol, cast

from intergrax.agents.persistence.skill_host_wiring import (
    HostSkillCatalogWiring,
    inject_acp_skill_host_wiring_metadata,
)
from intergrax.agents.persistence.tool_invoker_wiring import (
    inject_acp_tool_invoker_metadata,
)
from intergrax.contracts.accepted_goal import GoalRevisionRef
from intergrax.contracts.admitted_root_governance_identity import (
    AdmittedRootGovernanceIdentity,
)
from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.contracts.agent_run_enums import AgentRunStatus
from intergrax.contracts.delegation_authority import (
    resolve_root_parent_execution_authority,
)
from intergrax.contracts.executed_step_collector import bind_step_collector
from intergrax.contracts.execution.execution_terminal_outcome_by_execution_id import (
    ExecutionTerminalOutcomeByExecutionIdDisposition,
    ExecutionTerminalOutcomeByExecutionIdStore,
)
from intergrax.contracts.execution_bound_declarative_tool_invocation import (
    ExecutionBoundDeclarativeToolInvoker,
)
from intergrax.contracts.execution_capacity_admission import (
    ExecutionCapacityAdmissionPort,
    ExecutionCapacityPermit,
)
from intergrax.contracts.execution_continuation_state_store import (
    ExecutionContinuationStateStore,
)
from intergrax.contracts.execution_failure_evidence import (
    ExecutionFailureEvidenceRecorder,
)
from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    RunId,
    require_active_execution_id,
    require_active_execution_identity,
)
from intergrax.contracts.execution_intake import CanonicalExecutionInvocationFailed
from intergrax.contracts.execution_lineage import ExecutionLineagePersistence
from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
from intergrax.contracts.recovery_admission import RecoveryAdmissionPort
from intergrax.contracts.root_execution_child_work_ingress import (
    RootExecutionChildWorkIngressPort,
)
from intergrax.contracts.root_execution_launch import (
    RootExecutionLaunchDisposition,
    RootExecutionLaunchRequest,
    RootExecutionLaunchResult,
)
from intergrax.contracts.run_trace_store import RunTraceWriter
from intergrax.contracts.runtime_cost import aggregate_execution_metrics
from intergrax.contracts.runtime_execution_admission import (
    RootExecutionAuthorityAdmissionPort,
)
from intergrax.contracts.task_metadata_keys import TaskResultMetadataKey
from intergrax.runtime.execution.active_execution_resume import (
    ActiveExecutionResumePlan,
    bind_active_execution_resume_plan,
    reset_active_execution_resume_plan,
)
from intergrax.runtime.execution.agentic import AgentEnginePort
from intergrax.runtime.execution.authority.goal_admission import (
    attach_goal_admission_evidence,
    goal_refused_task_result,
    root_goal_admission_refusal,
)
from intergrax.runtime.execution.authority.goal_binding import (
    AcceptedGoalSource,
    GoalAdmissionRefusal,
)
from intergrax.runtime.execution.boundary import ExecutionDelegate
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedgerFactory
from intergrax.runtime.execution.budget.persistence import RunBudgetPersistence
from intergrax.runtime.execution.deadline_authority import (
    ExecutionDeadlineAuthorityResolver,
)
from intergrax.runtime.execution.decision_finalization_persistence import (
    DecisionFinalizationPersistence,
)
from intergrax.runtime.execution.decision_lifecycle_host import (
    CanonicalDecisionLifecycleHost,
)
from intergrax.runtime.execution.effective_profile_revision_admission import (
    EffectiveProfileRevisionAdmissionPort,
)
from intergrax.runtime.execution.execution_terminal.persistence import (
    terminal_outcome_from_task_state,
)
from intergrax.runtime.execution.host_root_catalog_child_ingress_draining_delegate import (
    HostRootCatalogChildIngressDrainingDelegate,
)
from intergrax.runtime.execution.host_root_execution_intake import (
    HostFacadeRootExecutionIntake,
    HostRootExecutionIntakePayload,
)
from intergrax.runtime.execution.host_root_launch_evidence import (
    ROOT_AUTHORITY_REFUSAL_KEY,
    RootAuthorityRefusedError,
    host_upstream_collaborative_scopes,
    host_upstream_effective_authority_decision,
    root_authority_ceiling,
)
from intergrax.runtime.execution.host_task_terminal_publisher import (
    HostTaskTerminalPublisher,
)
from intergrax.runtime.execution.orchestration import (
    OrchestrationExecutor,
    TaskBoundOrchestrationDelegate,
    assert_root_execution_resume_checkpoint_admitted,
)
from intergrax.runtime.execution.protected_work_admission import (
    TaskMetadataCancellationView,
)
from intergrax.runtime.execution.request import ExecutionCapability, ExecutionRequest
from intergrax.runtime.execution.root_execution_operation_mapping import (
    root_execution_operation_from_request,
)
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionOptions,
    resolve_root_execution_context,
)
from intergrax.runtime.execution.strategy_router import (
    AgenticRouterDelegate,
    OrchestrationRouterDelegate,
    StrategyExecutionRouter,
)
from intergrax.runtime.execution.task_adapter import (
    TaskExecutionInput,
    execution_request_from_task,
)
from intergrax.runtime.governance.default_root_execution_launcher import (
    DefaultRootExecutionLauncher,
)
from intergrax.runtime.governance.governance_evidence_recorder import (
    GovernanceEvidenceRecorder,
)
from intergrax.runtime.governance.post_run_governance_binding import (
    PostRunGovernanceBinding,
    is_resumed_invocation,
    refused_follow_on_task_result,
    withhold_task_result_output,
)
from intergrax.runtime.human.declarative_hitl_grant import (
    DeclarativeHitlGrantCoordinator,
)
from intergrax.runtime.human.pause import HumanApprovalResolutionError
from intergrax.runtime.long_running.checkpoint_builder import (
    apply_runtime_checkpoint_to_task,
    build_task_checkpoint_resume_plan,
    prepare_task_for_checkpoint_resume,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.resume_planner import (
    execution_identity_from_checkpoint,
)
from intergrax.runtime.nexus.agent_router import AgentRouter
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.orchestration.application_run_summary_builder import (
    build_application_run_summary,
)
from intergrax.runtime.nexus.orchestration_capabilities import (
    is_orchestration_capability,
)
from intergrax.runtime.resilience.task_resume_recovery_handoff import (
    handoff_task_resume_recovery_start,
)
from intergrax.runtime.task.active_task_registry import ActiveTaskRegistry
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.task_trace import PersistingTaskTraceEmitter
from intergrax.skills.execution_binding import SkillExecutionPinningStore

_logger = logging.getLogger(__name__)


def resolve_task_execution_capabilities(
    task: Task,
    *,
    orchestration_triggers: frozenset[str],
    pipeline_capability_suffix: str = ".pipeline",
) -> frozenset[ExecutionCapability]:
    capability = (task.context.capability or "").strip()
    if is_orchestration_capability(
        capability,
        trigger_capabilities=orchestration_triggers,
        pipeline_capability_suffix=pipeline_capability_suffix,
    ):
        return frozenset({ExecutionCapability.ORCHESTRATION})
    return frozenset({ExecutionCapability.AGENT})


def _answers_a_human_pause(task: Task) -> bool:
    governance = task.runtime.governance
    if governance.pause_record is not None and governance.hitl_resolution is None:
        # Whatever the answer carries: only orchestration may accept or refuse it.
        return True
    if task.options.human.verdict is None:
        return False
    return task.runtime.governance.pause_record is not None or task.options.long_running.resume_token is not None


def task_result_from_agent_execution(
    task: Task,
    *,
    run_id: RunId,
    execution_result: AgentExecutionResult,
) -> TaskResult:
    state = TaskState.COMPLETED if execution_result.status is AgentExecutionStatus.COMPLETED else TaskState.FAILED
    if state is TaskState.COMPLETED:
        terminal_status = AgentRunStatus.SUCCEEDED
    elif execution_result.status is AgentExecutionStatus.NEEDS_INPUT:
        terminal_status = AgentRunStatus.PAUSED
    else:
        terminal_status = AgentRunStatus.FAILED
    # The direct agent path has no orchestration graph, hence the empty graph_id.
    app_summary = build_application_run_summary(
        task_id=task.task_id,
        graph_id="",
        executions=[execution_result],
        terminal_status=terminal_status,
    )
    return TaskResult(
        task_id=task.task_id,
        run_id=run_id,
        state=state,
        answer=execution_result.summary,
        agent_id=execution_result.agent_id,
        execution_result=execution_result,
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        metadata={TaskResultMetadataKey.APPLICATION_RUN_SUMMARY: app_summary.model_dump(mode="json")},
    )


class TaskBoundAgenticDelegate:
    """Routes canonical agentic task requests through the governed agent engine."""

    __slots__ = (
        "_task",
        "_agent_engine",
        "_agent_router",
        "_declarative_tool_invoker",
        "_skill_host_wiring",
        "_post_run_governance",
        "_governance_evidence_recorder",
        "_trace_store",
    )

    def __init__(
        self,
        task: Task,
        *,
        agent_engine: AgentEnginePort,
        agent_router: AgentRouter,
        declarative_tool_invoker: ExecutionBoundDeclarativeToolInvoker | None = None,
        skill_host_wiring: HostSkillCatalogWiring | None = None,
        post_run_governance: PostRunGovernanceBinding | None = None,
        governance_evidence_recorder: GovernanceEvidenceRecorder | None = None,
        trace_store: RunTraceWriter | None = None,
    ) -> None:
        self._task = task
        self._trace_store = trace_store
        self._post_run_governance = post_run_governance
        self._governance_evidence_recorder = governance_evidence_recorder
        self._agent_engine = agent_engine
        self._agent_router = agent_router
        self._declarative_tool_invoker = declarative_tool_invoker
        self._skill_host_wiring = skill_host_wiring

    async def execute(
        self,
        request: ExecutionRequest[TaskExecutionInput, TaskResult],
    ) -> TaskResult:
        del request
        run_id, attempt_id = require_active_execution_identity()
        task = self._task
        if not task.agent_id:
            agent = self._agent_router.route(task, run_id=run_id)
            task = task.model_copy(update={"agent_id": agent.get_contract().id})
        if self._post_run_governance is not None:
            refusal = self._post_run_governance.follow_on_refusal(task, run_id=run_id)
            if refusal is not None:
                return refused_follow_on_task_result(task, run_id=run_id, refusal=refusal)
        runtime_request = task.to_runtime_request(run_id=run_id)
        runtime_request = DeclarativeHitlGrantCoordinator.transfer_persisted_grant_for_resume(
            task,
            runtime_request,
        )
        metadata = dict(runtime_request.metadata or {})
        inject_acp_tool_invoker_metadata(
            metadata,
            self._declarative_tool_invoker,
            task_id=task.task_id,
            run_id=run_id,
            agent_id=task.agent_id or "",
            tenant_id=task.tenant_id,
        )
        inject_acp_skill_host_wiring_metadata(metadata, self._skill_host_wiring)
        runtime_request = replace(runtime_request, metadata=metadata)
        started_at = time.time()
        with bind_step_collector(resumed=is_resumed_invocation(task)):
            execution_result = await self._agent_engine.run_with_result(runtime_request)
            result = task_result_from_agent_execution(
                task,
                run_id=run_id,
                execution_result=execution_result,
            )
            return self._apply_post_run_governance(
                task,
                result,
                run_id=run_id,
                attempt_id=attempt_id,
                started_at=started_at,
            )

    def _apply_post_run_governance(
        self,
        task: Task,
        result: TaskResult,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
        started_at: float,
    ) -> TaskResult:
        """Terminal point of the direct agent path; orchestrated runs use the Nexus loop."""
        execution_result = result.execution_result
        if execution_result is None or execution_result.status not in (
            AgentExecutionStatus.COMPLETED,
            AgentExecutionStatus.FAILED,
        ):
            return result
        if self._post_run_governance is None:
            self._record_run_trace_without_governance(task, result, run_id=run_id, attempt_id=attempt_id)
            return result
        failure = self._post_run_governance.failure_reason(
            tenant_id=task.tenant_id,
            run_id=run_id,
            agent_id=task.agent_id or "",
            started_at=started_at,
            status=result.state.value,
            final_answer=result.answer,
            governance_evidence_recorder=self._governance_evidence_recorder,
            record_run_trace=self._run_trace_recorder(task, result, run_id=run_id, attempt_id=attempt_id),
        )
        if failure is None:
            return result
        return withhold_task_result_output(result, failure)

    def _record_run_trace_without_governance(
        self,
        task: Task,
        result: TaskResult,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
    ) -> None:
        """Record the finished direct run for the debug trace routes when no binding records it.

        Best effort: the task result never depends on this write; a failure is logged, not swallowed.
        """
        record = self._run_trace_recorder(task, result, run_id=run_id, attempt_id=attempt_id)
        if record is None:
            return
        try:
            record()
        except Exception as exc:
            _logger.error(
                "direct run trace write failed run_id=%s error_type=%s",
                run_id,
                type(exc).__name__,
            )

    def _run_trace_recorder(
        self,
        task: Task,
        result: TaskResult,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
    ) -> Callable[[], int] | None:
        """Persist the run the evaluation reads; without a trace store evaluation fails closed."""
        trace_store = self._trace_store
        if trace_store is None:
            return None

        def _record() -> int:
            emitter = PersistingTaskTraceEmitter(
                run_id=run_id,
                attempt_id=attempt_id,
                trace_store=trace_store,
                tenant_id=task.tenant_id,
                user_id=task.user_id,
                session_id=task.session_id or "",
            )
            # The run needs an event of its own: finalize() skips an empty trace.
            emitter.emit(task, message=f"direct agent run {result.state.value}")
            recorded_steps = emitter.record_executed_steps(task)
            execution = result.execution_result
            metrics = aggregate_execution_metrics([execution] if execution is not None else [])
            emitter.finalize(duration_ms=metrics.duration_ms, llm_usage=metrics.as_llm_usage())
            return recorded_steps

        return _record


def build_host_task_strategy_router(
    task: Task,
    *,
    agent_engine: AgentEnginePort,
    agent_router: AgentRouter,
    orchestration_executor: OrchestrationExecutor,
    declarative_tool_invoker: ExecutionBoundDeclarativeToolInvoker | None = None,
    skill_host_wiring: HostSkillCatalogWiring | None = None,
    post_run_governance: PostRunGovernanceBinding | None = None,
    governance_evidence_recorder: GovernanceEvidenceRecorder | None = None,
    trace_store: RunTraceWriter | None = None,
) -> StrategyExecutionRouter[TaskExecutionInput, TaskResult, TaskResult]:
    return StrategyExecutionRouter[
        TaskExecutionInput,
        TaskResult,
        TaskResult,
    ](
        agent_executor=cast(
            AgenticRouterDelegate,
            TaskBoundAgenticDelegate(
                task,
                agent_engine=agent_engine,
                agent_router=agent_router,
                declarative_tool_invoker=declarative_tool_invoker,
                skill_host_wiring=skill_host_wiring,
                post_run_governance=post_run_governance,
                governance_evidence_recorder=governance_evidence_recorder,
                trace_store=trace_store,
            ),
        ),
        orchestration_executor=cast(
            OrchestrationRouterDelegate,
            TaskBoundOrchestrationDelegate(
                task,
                orchestration_executor,
            ),
        ),
    )


class _HostTaskTerminalPublishingDelegate:
    """Record and publish the terminal ending while active execution identity remains bound."""

    __slots__ = ("_inner", "_terminal_publisher", "_task", "_outcome_store")

    def __init__(
        self,
        inner: ExecutionDelegate[ExecutionRequest[TaskExecutionInput, TaskResult], TaskResult],
        *,
        terminal_publisher: HostTaskTerminalPublisher | None,
        task: Task,
        outcome_store: ExecutionTerminalOutcomeByExecutionIdStore | None = None,
    ) -> None:
        self._inner = inner
        self._terminal_publisher = terminal_publisher
        self._task = task
        self._outcome_store = outcome_store

    def _record_terminal_outcome(self, state: TaskState) -> None:
        """Keep how this execution ended; a waiting state is not an ending.

        CANCELLED and EXPIRED are FAILED: the work was not produced, and an unrecorded execution would
        read as still running. A failed write never changes the run's own result: it is
        logged, and readers keep seeing no ending.
        """
        store = self._outcome_store
        if store is None:
            return
        outcome = terminal_outcome_from_task_state(state)
        # EXPIRED has no published terminal outcome but is a final state of a task.
        if outcome is None and state is not TaskState.EXPIRED:
            return
        disposition = (
            ExecutionTerminalOutcomeByExecutionIdDisposition.SUCCEEDED
            if outcome is ExecutionTerminalOutcome.COMPLETED
            else ExecutionTerminalOutcomeByExecutionIdDisposition.FAILED
        )
        execution_id = require_active_execution_id()
        try:
            store.record_terminal_disposition(execution_id, disposition)
        except Exception as exc:
            _logger.error(
                "execution terminal outcome write failed execution_id=%s disposition=%s error_type=%s",
                execution_id,
                disposition.value,
                type(exc).__name__,
            )

    async def _publish_terminal_for_state(self, state: TaskState, *, agent_id: str | None) -> None:
        if self._terminal_publisher is None:
            return
        if terminal_outcome_from_task_state(state) is None:
            return
        run_id, attempt_id = require_active_execution_identity()
        execution_id = require_active_execution_id()
        terminal_task = self._task.model_copy(
            update={
                "state": state,
                "agent_id": agent_id or self._task.agent_id,
            },
        )
        await self._terminal_publisher.publish_terminal(
            terminal_task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
        )

    async def execute(
        self,
        request: ExecutionRequest[TaskExecutionInput, TaskResult],
    ) -> TaskResult:
        try:
            result = await self._inner.execute(request)
        except HumanApprovalResolutionError:
            raise  # A refused answer ends nothing: the task still waits for a human.
        except Exception:
            self._record_terminal_outcome(TaskState.FAILED)
            await self._publish_terminal_for_state(TaskState.FAILED, agent_id=self._task.agent_id)
            raise
        # Recorded first: a subscriber of the terminal event can already read the ending.
        self._record_terminal_outcome(result.state)
        await self._publish_terminal_for_state(
            result.state,
            agent_id=result.agent_id,
        )
        return result


class _ReleaseOncePermit:
    """Held root capacity shared by the runtime and the refusal paths of this entry."""

    __slots__ = ("_permit", "_released")

    def __init__(self, permit: ExecutionCapacityPermit) -> None:
        self._permit = permit
        self._released = False

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        await self._permit.release()


class HostTaskExecutionPort(Protocol):
    async def execute(
        self,
        task: Task,
        *,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
        execution_id: ExecutionId | None = None,
        resume_checkpoint: TaskCheckpoint | None = None,
        restore_existing_execution: bool = False,
    ) -> TaskResult: ...


@dataclass(frozen=True, slots=True)
class HostTaskExecution:
    """Composition-root host task execution through canonical :class:`Execution`."""

    _agent_engine: AgentEnginePort
    _agent_router: AgentRouter
    _orchestration_executor: OrchestrationExecutor
    _orchestration_triggers: frozenset[str]
    _pipeline_capability_suffix: str
    _ledger_factory: ExecutionBudgetLedgerFactory | None
    _run_budget: RunBudget | None
    _root_authority_admission: RootExecutionAuthorityAdmissionPort
    _admit_root_governance_identity: Callable[[Task], AdmittedRootGovernanceIdentity]
    _terminal_publisher: HostTaskTerminalPublisher | None = None
    _revision_admission: EffectiveProfileRevisionAdmissionPort | None = None
    _execution_lineage_persistence: ExecutionLineagePersistence | None = None
    _failure_evidence_recorder: ExecutionFailureEvidenceRecorder | None = None
    _recovery_admission: RecoveryAdmissionPort | None = None
    _execution_capacity_admission: ExecutionCapacityAdmissionPort | None = None
    _continuation_state_store: ExecutionContinuationStateStore | None = None
    _declarative_tool_invoker: ExecutionBoundDeclarativeToolInvoker | None = None
    _skill_host_wiring: HostSkillCatalogWiring | None = None
    _run_budget_persistence: RunBudgetPersistence | None = None
    _deadline_authority_resolver: ExecutionDeadlineAuthorityResolver | None = None
    _root_child_work_ingress: RootExecutionChildWorkIngressPort | None = None
    _post_run_governance: PostRunGovernanceBinding | None = None
    _governance_evidence_recorder: GovernanceEvidenceRecorder | None = None
    _trace_store: RunTraceWriter | None = None
    _decision_finalization_persistence: DecisionFinalizationPersistence | None = None
    _accepted_goal_source: AcceptedGoalSource | None = None
    _terminal_outcome_store: ExecutionTerminalOutcomeByExecutionIdStore | None = None

    @property
    def terminal_outcome_store(self) -> ExecutionTerminalOutcomeByExecutionIdStore | None:
        """Where this execution records how each root execution ended."""
        return self._terminal_outcome_store

    def with_skill_pinning_store(self, pinning_store: SkillExecutionPinningStore) -> HostTaskExecution:
        """Return this execution bound to ``pinning_store`` for skill-bound runs.

        A worker process resumes against the pins its own durable store holds, so the store the
        worker composes replaces the one the host composed. Without skill wiring there is nothing
        to pin and the execution is returned unchanged.
        """
        wiring = self._skill_host_wiring
        if wiring is None:
            return self
        return replace(
            self,
            _skill_host_wiring=replace(wiring, skill_pinning_store=pinning_store),
        )

    def _launcher_for_task(
        self,
        task: Task,
        *,
        execution_capacity_admission: ExecutionCapacityAdmissionPort | None,
        goal_ref: GoalRevisionRef | None = None,
    ) -> DefaultRootExecutionLauncher[
        HostRootExecutionIntakePayload[ExecutionRequest[TaskExecutionInput, TaskResult]],
        TaskResult,
    ]:
        intake = HostFacadeRootExecutionIntake(
            self._execution_runtime_for_task(
                task,
                execution_capacity_admission=execution_capacity_admission,
                goal_ref=goal_ref,
            ),
        )
        return DefaultRootExecutionLauncher(
            root_authority_admission=self._root_authority_admission,
            execution_intake=intake,
            goal_ref=goal_ref,
        )

    async def launch_root_execution(
        self,
        task: Task,
        launch: RootExecutionLaunchRequest[ExecutionRequest[TaskExecutionInput, TaskResult]],
    ) -> RootExecutionLaunchResult[TaskResult]:
        """Launch a new root for ``task`` with the caller's admitted identity and authority.

        The launcher and runtime are the ones :meth:`execute` builds. It creates new roots
        only: checkpoint resume and recovery handoff stay with :meth:`execute`.
        """
        if launch.segment_predecessor_root_execution_id is not None:
            raise ValueError("launch_root_execution starts new roots only")
        if launch.task_id not in (None, task.task_id):
            raise ValueError("launch names another task")
        if launch.admitted_governance_identity.tenant_id != task.tenant_id:
            return RootExecutionLaunchResult(disposition=RootExecutionLaunchDisposition.DENIED)
        goal_ref = task.accepted_goal_ref
        if root_goal_admission_refusal(task, source=self._accepted_goal_source, resume_checkpoint=None) is not None:
            return RootExecutionLaunchResult(disposition=RootExecutionLaunchDisposition.DENIED)
        identity = resolve_root_execution_context(
            RootExecutionOptions(
                authority=resolve_root_parent_execution_authority(task.execution_authority),
                tenant_id=task.tenant_id,
                task_id=task.task_id,
                run_id=launch.run_id,
                attempt_id=launch.attempt_id,
                execution_id=launch.execution_id,
            ),
        )
        if self._revision_admission is not None:
            task = self._revision_admission.admit_root_execution(
                tenant_id=task.tenant_id,
                execution_id=identity.execution_id,
                task=task,
                resume_checkpoint=None,
                restore_existing_execution=False,
            )
        await ActiveTaskRegistry.register(task, identity.run_id)
        if self._root_child_work_ingress is not None:
            self._root_child_work_ingress.bind_supervised_task(task.task_id)
        try:
            launcher = self._launcher_for_task(
                task,
                execution_capacity_admission=self._execution_capacity_admission,
                goal_ref=goal_ref,
            )
            return await launcher.launch(
                RootExecutionLaunchRequest(
                    admitted_governance_identity=launch.admitted_governance_identity,
                    root_execution_operation=launch.root_execution_operation,
                    collaborative_authority_scopes=launch.collaborative_authority_scopes,
                    effective_authority_decision=launch.effective_authority_decision,
                    segment_predecessor_root_execution_id=launch.segment_predecessor_root_execution_id,
                    payload=HostRootExecutionIntakePayload(
                        execution_request=launch.payload,
                        authority_ceiling=root_authority_ceiling(
                            task,
                            resume_checkpoint=None,
                            restore_existing_execution=False,
                        ),
                    ),
                    run_id=identity.run_id,
                    attempt_id=identity.attempt_id,
                    execution_id=identity.execution_id,
                    task_id=task.task_id,
                ),
            )
        except RootAuthorityRefusedError:
            return RootExecutionLaunchResult(disposition=RootExecutionLaunchDisposition.DENIED)
        except CanonicalExecutionInvocationFailed:
            raise
        except Exception as exc:
            raise CanonicalExecutionInvocationFailed(
                run_id=identity.run_id,
                attempt_id=identity.attempt_id,
                execution_id=identity.execution_id,
                cause=exc,
            ) from exc
        finally:
            if self._root_child_work_ingress is not None:
                self._root_child_work_ingress.unbind_supervised_task(task.task_id)
            await ActiveTaskRegistry.unregister(task.task_id, identity.run_id)

    def _execution_runtime_for_task(
        self,
        task: Task,
        *,
        execution_capacity_admission: ExecutionCapacityAdmissionPort | None,
        goal_ref: GoalRevisionRef | None = None,
    ) -> ExecutionRuntime[
        ExecutionRequest[TaskExecutionInput, TaskResult],
        TaskResult,
    ]:
        router = build_host_task_strategy_router(
            task,
            agent_engine=self._agent_engine,
            agent_router=self._agent_router,
            orchestration_executor=self._orchestration_executor,
            declarative_tool_invoker=self._declarative_tool_invoker,
            skill_host_wiring=self._skill_host_wiring,
            post_run_governance=self._post_run_governance,
            governance_evidence_recorder=self._governance_evidence_recorder,
            trace_store=self._trace_store,
        )
        draining_router = HostRootCatalogChildIngressDrainingDelegate(
            router,
            ingress=self._root_child_work_ingress,
        )
        delegate = _HostTaskTerminalPublishingDelegate(
            draining_router,
            terminal_publisher=self._terminal_publisher,
            task=task,
            outcome_store=self._terminal_outcome_store,
        )
        return ExecutionRuntime[
            ExecutionRequest[TaskExecutionInput, TaskResult],
            TaskResult,
        ](
            delegate,
            ledger_factory=self._ledger_factory,
            run_budget=self._run_budget,
            decision_lifecycle_host=CanonicalDecisionLifecycleHost(),
            decision_finalization_persistence=self._decision_finalization_persistence,
            execution_lineage_persistence=self._execution_lineage_persistence,
            failure_evidence_recorder=self._failure_evidence_recorder,
            execution_capacity_admission=execution_capacity_admission,
            continuation_state_store=self._continuation_state_store,
            run_budget_persistence=self._run_budget_persistence,
            deadline_authority_resolver=self._deadline_authority_resolver,
            root_cancellation_view=TaskMetadataCancellationView(
                metadata_source=lambda: task.metadata or {},
            ),
            goal_ref=goal_ref,
        )

    async def execute(
        self,
        task: Task,
        *,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
        execution_id: ExecutionId | None = None,
        resume_checkpoint: TaskCheckpoint | None = None,
        restore_existing_execution: bool = False,
    ) -> TaskResult:
        capabilities = resolve_task_execution_capabilities(
            task,
            orchestration_triggers=self._orchestration_triggers,
            pipeline_capability_suffix=self._pipeline_capability_suffix,
        )
        if _answers_a_human_pause(task) or task.accepted_goal_ref is not None:
            # Only orchestration intake resolves an answer canonically, deadline included,
            # and only orchestration plans for a goal and verifies its criteria.
            capabilities = frozenset({ExecutionCapability.ORCHESTRATION})
        request = execution_request_from_task(
            task,
            capabilities=capabilities,
            output_type=TaskResult,
        )
        parent_authority = resolve_root_parent_execution_authority(
            task.execution_authority,
        )
        resolved_root = resolve_root_execution_context(
            RootExecutionOptions(
                authority=parent_authority,
                tenant_id=task.tenant_id,
                task_id=task.task_id,
                run_id=run_id,
                attempt_id=attempt_id,
                execution_id=execution_id,
                resume_checkpoint=resume_checkpoint,
            ),
        )
        identity = resolved_root
        goal_ref = task.accepted_goal_ref
        goal_refusal = root_goal_admission_refusal(
            task,
            source=self._accepted_goal_source,
            resume_checkpoint=resume_checkpoint,
        )
        if goal_refusal is not None:
            return goal_refused_task_result(task, identity.run_id, goal_refusal)
        segment_predecessor_root_execution_id = None
        resume_plan_token = None
        if resume_checkpoint is not None:
            assert_root_execution_resume_checkpoint_admitted(
                task,
                resume_checkpoint,
                target_run_id=identity.run_id,
            )
        if resume_checkpoint is not None and resume_checkpoint.runtime is not None:
            _checkpoint_run_id, checkpoint_attempt_id = execution_identity_from_checkpoint(
                resume_checkpoint,
            )
            resume_checkpoint.runtime.validate_canonical()
            checkpoint_tree = resume_checkpoint.runtime.execution_tree
            checkpoint_root_execution_id = next(
                entry.execution_id for entry in checkpoint_tree.entries if entry.parent_execution_id is None
            )
            if identity.attempt_id != checkpoint_attempt_id or identity.execution_id != checkpoint_root_execution_id:
                if identity.execution_id != checkpoint_root_execution_id:
                    segment_predecessor_root_execution_id = checkpoint_root_execution_id
                resume_plan = build_task_checkpoint_resume_plan(
                    task,
                    resume_checkpoint,
                    active_attempt_id=identity.attempt_id,
                    active_root_execution_id=identity.execution_id,
                )
                prepare_task_for_checkpoint_resume(
                    task,
                    resume_checkpoint,
                    active_attempt_id=identity.attempt_id,
                    active_root_execution_id=identity.execution_id,
                    resume_plan=resume_plan,
                )
                resume_plan_token = bind_active_execution_resume_plan(
                    ActiveExecutionResumePlan(plan=resume_plan),
                )
            elif task.runtime.orchestration.runtime_checkpoint is None:
                apply_runtime_checkpoint_to_task(task, resume_checkpoint.runtime)
        if self._revision_admission is not None:
            preview_options = RootExecutionOptions(
                authority=resolve_root_parent_execution_authority(task.execution_authority),
                tenant_id=task.tenant_id,
                run_id=identity.run_id,
                attempt_id=identity.attempt_id,
                execution_id=identity.execution_id,
                task_id=task.task_id,
                segment_predecessor_root_execution_id=segment_predecessor_root_execution_id,
            )
            root_context = resolve_root_execution_context(preview_options)
            task = self._revision_admission.admit_root_execution(
                tenant_id=task.tenant_id,
                execution_id=root_context.execution_id,
                task=task,
                resume_checkpoint=resume_checkpoint,
                restore_existing_execution=restore_existing_execution,
            )
        held_root_capacity = None
        if resume_checkpoint is not None and (
            self._recovery_admission is not None or self._execution_capacity_admission is not None
        ):
            held_root_capacity = await handoff_task_resume_recovery_start(
                tenant_id=task.tenant_id,
                task_id=task.task_id,
                run_id=identity.run_id,
                attempt_id=identity.attempt_id,
                execution_id=identity.execution_id,
                recovery_admission=self._recovery_admission,
                execution_capacity_admission=self._execution_capacity_admission,
            )
        runtime_capacity = self._execution_capacity_admission
        if held_root_capacity is not None:
            runtime_capacity = None
            # Refusal paths never reach the runtime, so this method releases too (exactly once).
            held_root_capacity = _ReleaseOncePermit(held_root_capacity)
        await ActiveTaskRegistry.register(task, identity.run_id)
        if self._root_child_work_ingress is not None:
            self._root_child_work_ingress.bind_supervised_task(task.task_id)
        try:
            try:
                admitted_identity = self._admit_root_governance_identity(task)
            except ValueError as exc:
                return TaskResult(
                    task_id=task.task_id,
                    run_id=identity.run_id,
                    state=TaskState.FAILED,
                    answer=f"root governance identity admission failed: {exc}",
                    authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
                )
            if goal_ref is not None and admitted_identity.tenant_id != task.tenant_id:
                return goal_refused_task_result(task, identity.run_id, GoalAdmissionRefusal.TENANT_MISMATCH)
            launcher = self._launcher_for_task(
                task,
                execution_capacity_admission=runtime_capacity,
                goal_ref=goal_ref,
            )
            authority_ceiling = root_authority_ceiling(
                task,
                resume_checkpoint=resume_checkpoint,
                restore_existing_execution=restore_existing_execution,
            )
            # Admission is asked for the recorded scopes, so a resume requests no more than it holds.
            evidence_task = (
                task
                if authority_ceiling is None or authority_ceiling.is_unknown
                else task.with_trusted_execution_authority(authority_ceiling)
            )
            launch_result = await launcher.launch(
                RootExecutionLaunchRequest(
                    admitted_governance_identity=admitted_identity,
                    root_execution_operation=root_execution_operation_from_request(
                        cast(ExecutionRequest[object, object], request)
                    ),
                    collaborative_authority_scopes=host_upstream_collaborative_scopes(evidence_task),
                    effective_authority_decision=host_upstream_effective_authority_decision(),
                    payload=HostRootExecutionIntakePayload(
                        execution_request=request,
                        held_root_capacity_permit=held_root_capacity,
                        authority_ceiling=authority_ceiling,
                    ),
                    run_id=identity.run_id,
                    attempt_id=identity.attempt_id,
                    execution_id=identity.execution_id,
                    task_id=task.task_id,
                    segment_predecessor_root_execution_id=segment_predecessor_root_execution_id,
                ),
            )
            if launch_result.disposition is not RootExecutionLaunchDisposition.LAUNCHED:
                return TaskResult(
                    task_id=task.task_id,
                    run_id=identity.run_id,
                    state=TaskState.FAILED,
                    answer=f"root execution admission {launch_result.disposition.value}",
                    authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
                )
            assert launch_result.intake_result is not None
            return attach_goal_admission_evidence(launch_result.intake_result.result, goal_ref, identity.execution_id)
        except RootAuthorityRefusedError as exc:
            return TaskResult(
                task_id=task.task_id,
                run_id=identity.run_id,
                state=TaskState.FAILED,
                answer=f"root execution admission DENIED: authority {exc.reason.value}",
                authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
                metadata={ROOT_AUTHORITY_REFUSAL_KEY: exc.reason.value},
            )
        finally:
            if held_root_capacity is not None:
                await held_root_capacity.release()
            if self._root_child_work_ingress is not None:
                self._root_child_work_ingress.unbind_supervised_task(task.task_id)
            if resume_plan_token is not None:
                reset_active_execution_resume_plan(resume_plan_token)
            await ActiveTaskRegistry.unregister(task.task_id, identity.run_id)
