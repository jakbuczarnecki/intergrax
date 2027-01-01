# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

import hashlib
import time
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from intergrax.agents.persistence.checkpoint_store import AgentCheckpointStore
from intergrax.agents.persistence.compensation_queue_store import CompensationQueueStore
from intergrax.contracts.accepted_goal import AcceptedGoal, GoalRevisionRef
from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.contracts.agent_execution_validation_engine import (
    AgentExecutionValidationEnginePort,
)
from intergrax.contracts.child_execution_context_inheritance import (
    ChildExecutionContextInheritancePort,
)
from intergrax.contracts.decision_authoritative_exposure import (
    AuthoritativeDecisionExposure,
)
from intergrax.contracts.decision_exposure_selection import (
    DecisionExposureSelectionHostBinding,
)
from intergrax.contracts.decision_finalization import decision_finalization_key
from intergrax.contracts.decision_identity import (
    DecisionIdentity,
    DecisionScope,
    initial_decision_version,
    validate_decision_id,
)
from intergrax.contracts.decision_record import AuthoritativeAcceptedDecision, candidate_decision
from intergrax.contracts.decision_resolution import AuthoritativeResolutionRecord, DecisionResolution
from intergrax.contracts.diagnostics.terminal_execution_diagnostic_port import (
    TerminalExecutionDiagnosticPort,
    TerminalExecutionDiagnosticRequest,
)
from intergrax.contracts.executed_step_collector import bind_step_collector
from intergrax.contracts.execution_bound_declarative_tool_invocation import (
    ExecutionBoundDeclarativeToolInvoker,
)
from intergrax.contracts.execution_continuation import ExecutionContinuationPort
from intergrax.contracts.execution_continuation_state_store import (
    ExecutionContinuationStateStore,
)
from intergrax.contracts.execution_evidence.persistence_port import EvidencePersistencePort
from intergrax.contracts.execution_identity import (
    ActiveExecutionIdentity,
    AttemptId,
    ExecutionId,
    RunId,
    require_active_execution_id,
    require_active_execution_identity,
    validate_attempt_id,
    validate_run_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.execution_terminal import (
    ExecutionTerminalConflictError,
    ExecutionTerminalError,
)
from intergrax.contracts.goal_consumption import GOAL_OUTCOME_KEY, GOAL_REFUSAL_KEY
from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.runtime_cost import aggregate_execution_metrics
from intergrax.contracts.runtime_event_metric import RuntimeEventMetricScope
from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.adaptive.signal_collector import SignalCollector
from intergrax.runtime.adaptive.signal_emission import record_task_outcome_signal
from intergrax.runtime.architecture.online_evaluation_models import (
    OnlineEvaluationMode,
    OnlineEvaluationObservation,
)
from intergrax.runtime.architecture.online_evaluation_registry import (
    OnlineEvaluationRegistry,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
from intergrax.runtime.events.runtime_event import RuntimeEvent
from intergrax.runtime.events.runtime_event_metric_scope import RuntimeEventMetricScopeActiveError
from intergrax.runtime.events.store import resolve_runtime_event_persistence
from intergrax.runtime.execution.active_execution_budget import (
    require_active_execution_budget,
)
from intergrax.runtime.execution.attempt_lifecycle import (
    AttemptLifecycleService,
    InMemoryAttemptLifecycleStore,
)
from intergrax.runtime.execution.attempt_lifecycle.durability_policy import (
    validate_durable_attempt_lifecycle_for_composition,
)
from intergrax.runtime.execution.budget import create_execution_budget_ledger_factory
from intergrax.runtime.execution.continuation.composition import (
    wire_execution_engine_continuation_dependencies,
)
from intergrax.runtime.execution.continuation.durability_policy import (
    validate_execution_continuation_for_composition,
)
from intergrax.runtime.execution.continuation.lifecycle_driver import (
    ExecutionContinuationLifecycleDriver,
)
from intergrax.runtime.execution.continuation.service import (
    ExecutionContinuationService,
)
from intergrax.runtime.execution.decision_finalization_composition import GOAL_OUTCOME_ARTIFACT_KIND
from intergrax.runtime.execution.decision_finalization_persistence import DecisionFinalizationPersistence
from intergrax.runtime.execution.execution_terminal import (
    ExecutionTerminalService,
    wire_execution_terminal_store,
)
from intergrax.runtime.execution.execution_terminal.durability_policy import (
    validate_durable_execution_terminal_for_composition,
)
from intergrax.runtime.execution.execution_terminal.persistence import (
    TerminalCommitResolution,
    reconcile_task_state_with_terminal_outcome,
    terminal_outcome_from_task_state,
    terminal_reason_for_task_state,
    validate_terminal_run_id_consistency,
)
from intergrax.runtime.execution.suspended_operation.claim_lifecycle_wiring import (
    claim_lifecycle_from_hitl_continuation,
)
from intergrax.runtime.execution.suspended_operation.resume_authority_transport import (
    ExecutionSuspendedWorkResumeAuthorityTransport,
    ProductionSuspendedWorkAuthorityTelemetry,
)
from intergrax.runtime.governance.active_execution_authority import (
    require_active_execution_authority,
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
from intergrax.runtime.governance.service import GovernanceService
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.hooks.nexus_lifecycle_hooks import (
    NexusLifecycleHookCoordinator,
    NexusLifecycleHookError,
    publish_nexus_lifecycle_hook_failure,
)
from intergrax.runtime.human.escalation import EscalationRouter
from intergrax.runtime.human.hitl_hooks import (
    HumanApprovalHookCoordinator,
)
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.pause import (
    CONTROLLED_STOP_REASON_KEY,
    ClaimedHumanAnswer,
    HumanApprovalResolutionError,
    HumanPauseCoordinator,
)
from intergrax.runtime.human.persistence_contract import (
    HumanDecisionPersistence,
    InMemoryHumanDecisionPersistence,
)
from intergrax.runtime.human.persistence_errors import HumanDecisionPersistenceNotConfiguredError
from intergrax.runtime.interrupts.handler import ExecutionInterruptHandler
from intergrax.runtime.long_running.checkpoint_resume_validation import CheckpointResumeValidationError
from intergrax.runtime.long_running.goal_checkpoint import (
    AcceptedGoalReader,
    CriterionResultRecord,
    GoalCheckpointRefusal,
    GoalCheckpointRefusedError,
    read_goal_checkpoint,
    record_goal_once,
    record_goal_progress,
    resolve_run_goal,
)
from intergrax.runtime.long_running.notification import NotificationAdapter
from intergrax.runtime.long_running.persistence_contract import (
    TaskCheckpointPersistence,
)
from intergrax.runtime.long_running.resume_planner import (
    RESUME_CHECKPOINT_MISSING,
    RESUME_CHECKPOINT_UNREADABLE,
)
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.middleware.trace_middleware import TraceEmittingMiddleware
from intergrax.runtime.nexus.agent_router import AgentRouter
from intergrax.runtime.nexus.agents.agent_engine import AgentEngine
from intergrax.runtime.nexus.artifacts.store_base import ArtifactStore
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph
from intergrax.runtime.nexus.execution.graph_builder import plan_to_execution_graph
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.orchestration.goal_completion import (
    GOAL_COMPLETION_METADATA_KEY,
    GOAL_END_REASON_METADATA_KEY,
    GoalCompletionProjection,
    GoalCriterionVerifierResolver,
)
from intergrax.runtime.nexus.orchestration.graph_runner import (
    GoalRunBinding,
    GraphCouncil,
    NexusGraphRunner,
    project_unverified_goal,
)
from intergrax.runtime.nexus.orchestration.hitl_runner import NexusHitlRunner
from intergrax.runtime.nexus.orchestration.human_response import persist_human_decision
from intergrax.runtime.nexus.orchestration.intake_runner import NexusIntakeRunner
from intergrax.runtime.nexus.orchestration.internal_continuation_orchestration import (
    InternalOrchestrationContinuation,
)
from intergrax.runtime.nexus.orchestration.lifecycle_bridge import (
    finalize_persisting_trace,
    resolve_nexus_lifecycle,
)
from intergrax.runtime.nexus.orchestration.long_running_bridge import (
    maybe_checkpoint_long_running,
    maybe_restore_long_running,
)
from intergrax.runtime.nexus.orchestration.non_progress import PROGRESS_VERDICT_METADATA_KEY
from intergrax.runtime.nexus.orchestration.planning_runner import NexusPlanningRunner
from intergrax.runtime.nexus.orchestration.task_events import NexusRuntimeEventPublisher
from intergrax.runtime.nexus.orchestration.task_finisher import (
    apply_runtime_events_metric_to_task_result,
    build_nexus_task_result,
)
from intergrax.runtime.nexus.planning.nexus_planner_protocol import (
    NexusTaskPlannerProtocol,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, TaskPlanner
from intergrax.runtime.nexus.posture_contract import require_production_collaborator
from intergrax.runtime.nexus.response.final_response_composer import (
    FinalResponseComposer,
)
from intergrax.runtime.nexus.retry.retry_engine import (
    RetryEngine,
    RetryPolicy,
    RetryRecord,
)
from intergrax.runtime.nexus.task_classifier import ClassifyingTaskClassifier
from intergrax.runtime.nexus.task_classifier_protocol import NexusTaskClassifierProtocol
from intergrax.runtime.nexus.tracing.persistence_models import (
    RunTraceReader,
    RunTraceWriter,
)
from intergrax.runtime.nexus.uaep import UAEPExecutor
from intergrax.runtime.nexus.validation.validation_engine import NexusValidationEngine
from intergrax.runtime.policy.policy_engine import PolicyEngine, coerce_policy_engine
from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.sandbox.unconfigured_manager import UnconfiguredSandboxSessionManager
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_lifecycle import TaskLifecycle
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.task_state import TaskState
from intergrax.runtime.task.task_trace import (
    PersistingTaskTraceEmitter,
    TaskTraceEmitter,
)
from intergrax.runtime.task_memory.persistence_contract import TaskMemoryPersistence
from intergrax.runtime.task_memory.store import resolve_task_memory_persistence
from intergrax.runtime.workspace.manager import ShadowWorkspaceManager

if TYPE_CHECKING:
    from intergrax.contracts.agent_execution_result import AgentExecutionResult
    from intergrax.contracts.execution_lineage import ExecutionLineagePersistence
    from intergrax.runtime.decision_flow import DecisionFlowGate
    from intergrax.runtime.execution.authority.policy import ExecutionAuthorityPolicy
    from intergrax.runtime.execution.budget.ledger import (
        ExecutionBudgetLedgerFactory,
    )
    from intergrax.runtime.execution.budget.policy import (
        ExecutionBudgetAllocationPolicy,
    )
    from intergrax.runtime.nexus.orchestration.nexus_decision_exposure import (
        NexusDecisionExposureRunSession,
    )


class ProductionContextCompositionError(RuntimeError):
    """A production_mode NexusLoop was composed without a context engine or an LLM adapter."""


# Wall-clock start of the task being handled, scoped to its async context.
_RUN_STARTED_AT: ContextVar[float | None] = ContextVar("nexus_run_started_at", default=None)


class _NoGoalVerifiers:
    """A host that composed no verifier leaves every criterion unverified."""

    def resolve(self, verification_ref: str) -> None:
        return None


class NexusLoop:
    """
    Global Nexus loop (§9.1, §41).

    Task → classify → plan → execution graph → validate → compose response.
    """

    def __init__(
        self,
        registry: AgentRegistryRead,
        *,
        classifier: NexusTaskClassifierProtocol | None = None,
        planner: NexusTaskPlannerProtocol | None = None,
        max_parallel_nodes: int | None = None,
        max_inflight_nodes: int | None = None,
        max_delegation_depth: int | None = None,
        max_run_retries: int = 0,
        merge_strategy: MergeStrategy = MergeStrategy.CONCAT,
        validation_engine: AgentExecutionValidationEnginePort | None = None,
        retry_engine: RetryEngine | None = None,
        graph_executor: GraphExecutor | None = None,
        artifact_store: ArtifactStore | None = None,
        context_manager: ContextManager | None = None,
        lifecycle: TaskLifecycle | None = None,
        trace_emitter: TaskTraceEmitter | None = None,
        trace_store: RunTraceWriter | None = None,
        event_bus: RuntimeEventBus | None = None,
        retry_policy: RetryPolicy | None = None,
        policy_engine: PolicyEngine | None = None,
        runtime_policy_bundle: ImmutableRuntimePolicyBundle | None = None,
        interrupt_handler: ExecutionInterruptHandler | None = None,
        shadow_manager: ShadowWorkspaceManager | None = None,
        sandbox_manager: SandboxSessionManager | None = None,
        human_decision_store: HumanDecisionPersistence | None = None,
        escalation_router: EscalationRouter | None = None,
        checkpoint_store: TaskCheckpointPersistence | None = None,
        agent_checkpoint_store: AgentCheckpointStore | None = None,
        compensation_queue_store: CompensationQueueStore | None = None,
        idempotency_store: IdempotencyStore | None = None,
        declarative_tool_invoker: ExecutionBoundDeclarativeToolInvoker | None = None,
        notification_adapter: NotificationAdapter | None = None,
        middleware: MiddlewarePipeline | None = None,
        production_mode: bool,
        lab_first_routable_fallback: bool = False,
        runtime_event_store: EvidencePersistencePort | RuntimeEventPersistence | None = None,
        runtime_events_db_path: Path | None = None,
        task_memory_store: TaskMemoryPersistence | None = None,
        task_memory_db_path: Path | None = None,
        memory_retention_days: int | None = None,
        signal_collector: SignalCollector | None = None,
        evaluation_registry: OnlineEvaluationRegistry | None = None,
        run_budget: RunBudget | None = None,
        decision_flow_gate: DecisionFlowGate[AgentExecutionResult] | None = None,
        emit_coordination_advisory: bool = False,
        allow_dynamic_replan: bool = False,
        denied_planner_model_ids: tuple[str, ...] = (),
        planner_model_id: str | None = None,
        governance_service: GovernanceService | None = None,
        post_run_governance: PostRunGovernanceBinding | None = None,
        governance_evidence_recorder: GovernanceEvidenceRecorder | None = None,
        terminal_diagnostic_trigger: TerminalExecutionDiagnosticPort | None = None,
        authority_policy: ExecutionAuthorityPolicy | None = None,
        budget_allocation_policy: ExecutionBudgetAllocationPolicy | None = None,
        execution_budget_ledger_factory: ExecutionBudgetLedgerFactory | None = None,
        attempt_lifecycle: AttemptLifecycleService | None = None,
        execution_terminal: ExecutionTerminalService | None = None,
        execution_lineage_persistence: ExecutionLineagePersistence | None = None,
        execution_continuation: ExecutionContinuationPort | None = None,
        continuation_lifecycle_driver: ExecutionContinuationLifecycleDriver | None = None,
        execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
        disable_execution_continuation: bool = False,
        disable_human_decision_persistence: bool = False,
        disable_task_memory_persistence: bool = False,
        disable_runtime_event_persistence: bool = False,
        child_context_inheritance: ChildExecutionContextInheritancePort | None = None,
    ) -> None:
        self._registry = registry
        bus_persists = event_bus is not None and event_bus.persistence is not None
        self._runtime_event_store = resolve_runtime_event_persistence(
            db_path=runtime_events_db_path,
            implementation=runtime_event_store,
            production_mode=production_mode,
            disabled=disable_runtime_event_persistence or bus_persists,
        )
        self._task_memory_store = resolve_task_memory_persistence(
            db_path=task_memory_db_path,
            implementation=task_memory_store,
            production_mode=production_mode,
            disabled=disable_task_memory_persistence,
        )
        self._event_bus = event_bus or RuntimeEventBus(persistence=self._runtime_event_store)
        if event_bus is not None and self._runtime_event_store is not None:
            event_bus.attach_persistence(self._runtime_event_store)
        self._middleware = middleware or MiddlewarePipeline(
            middleware=[TraceEmittingMiddleware(self._event_bus)],
            event_bus=self._event_bus,
        )
        if middleware is not None and isinstance(middleware, MiddlewarePipeline):
            middleware.configure_hook_runtime(
                hook_timeout_seconds=middleware.hook_timeout_seconds,
                event_bus=self._event_bus,
            )
        self._human_hooks = HumanApprovalHookCoordinator(self._middleware)
        self._lifecycle_hooks = NexusLifecycleHookCoordinator(self._middleware)
        if policy_engine is not None and runtime_policy_bundle is not None:
            raise ValueError("configure policy_engine or runtime_policy_bundle, not both")
        self._policy_engine = coerce_policy_engine(
            policy_engine
            if runtime_policy_bundle is None
            else RuntimePolicyEngine(admitted_policy_bundle=runtime_policy_bundle),
        )
        if governance_service is not None and post_run_governance is not None:
            raise ValueError("configure governance_service or post_run_governance, not both")
        self._governance_service = governance_service
        self._post_run_governance = post_run_governance
        self._goal_source: AcceptedGoalReader | None = None
        self._goal_verifiers: GoalCriterionVerifierResolver = _NoGoalVerifiers()
        self._goal_finalization: DecisionFinalizationPersistence | None = None
        self._governance_evidence_recorder = governance_evidence_recorder
        self._terminal_diagnostic_trigger = terminal_diagnostic_trigger
        self._interrupt_handler = interrupt_handler or ExecutionInterruptHandler(
            policy_engine=self._policy_engine,
            allow_dynamic_replan=allow_dynamic_replan,
            governance_evidence_recorder=governance_evidence_recorder,
        )
        self._shadow_manager = shadow_manager or ShadowWorkspaceManager()
        if sandbox_manager is None and not production_mode:
            import logging

            logging.getLogger(__name__).warning(
                "laboratory posture: no sandbox manager supplied; using the default SandboxSessionManager",
            )
        self._sandbox_manager = sandbox_manager or (
            UnconfiguredSandboxSessionManager() if production_mode else SandboxSessionManager()
        )
        if production_mode:
            if human_decision_store is None:
                if not disable_human_decision_persistence:
                    raise HumanDecisionPersistenceNotConfiguredError(
                        "production_mode requires a durable human_decision_store or the explicit "
                        "disable_human_decision_persistence acknowledgement.",
                    )
            elif isinstance(human_decision_store, InMemoryHumanDecisionPersistence):
                raise HumanDecisionPersistenceNotConfiguredError(
                    "production_mode refuses an in-memory human decision store.",
                )
        self._human_store = human_decision_store
        self._escalation_router = escalation_router or EscalationRouter()
        self._checkpoint_store = checkpoint_store
        self._agent_checkpoint_store = agent_checkpoint_store
        self._compensation_queue_store = compensation_queue_store
        self._idempotency_store = idempotency_store
        self._declarative_tool_invoker = declarative_tool_invoker
        self._notification_adapter = notification_adapter
        self._execution_identity = ActiveExecutionIdentity()
        if context_manager is None:
            self._context_manager = ContextManager(
                event_bus=self._event_bus,
                execution_identity=self._execution_identity,
            )
        else:
            self._context_manager = context_manager
            self._context_manager.use_execution_identity(self._execution_identity)
        if production_mode and (
            self._context_manager.context_engine is None or self._context_manager.llm_adapter is None
        ):
            raise ProductionContextCompositionError(
                "production_mode requires a context manager with a context engine and an LLM adapter.",
            )
        self._engine = AgentEngine(
            registry,
            artifact_store=artifact_store,
            production_mode=production_mode,
            agent_checkpoint_store=agent_checkpoint_store,
            event_bus=self._event_bus,
            policy_engine=self._policy_engine,
            uaep_executor=UAEPExecutor(
                event_bus=self._event_bus,
                policy_engine=self._policy_engine,
                # One owner of decision governance: replan switch and evidence recorder included.
                interrupt_handler=self._interrupt_handler,
                governance_service=governance_service,
                shadow_manager=self._shadow_manager,
                sandbox_manager=self._sandbox_manager,
                middleware=self._middleware,
                task_memory_store=self._task_memory_store,
                memory_retention_days=memory_retention_days,
                context_engine=self._context_manager.context_engine,
                llm_adapter=self._context_manager.llm_adapter,
                production_mode=production_mode,
            ),
        )
        if production_mode:
            for role, supplied in (
                ("classifier", classifier),
                ("planner", planner),
                ("retry engine", retry_engine),
                ("graph executor", graph_executor),
            ):
                if supplied is not None:
                    require_production_collaborator("NexusLoop", role, supplied)
        self._classifier = classifier or ClassifyingTaskClassifier(
            registry,
            production_mode=production_mode,
        )
        self._planner = planner or TaskPlanner(production_mode=production_mode)
        self._validation_engine = validation_engine or NexusValidationEngine()
        resolved_retry_policy = retry_policy or RetryPolicy()
        self._retry_engine = retry_engine or RetryEngine(
            registry,
            policy=resolved_retry_policy,
            middleware=self._middleware,
            production_mode=production_mode,
        )
        self._router = AgentRouter(
            registry,
            production_mode=production_mode,
            event_bus=self._event_bus,
            lab_first_routable_fallback=lab_first_routable_fallback,
        )
        self._context_manager.bind_middleware(self._middleware)
        self._graph_executor = graph_executor or GraphExecutor(
            registry,
            engine=self._engine,
            router=self._router,
            validation_engine=self._validation_engine,
            retry_engine=self._retry_engine,
            context_manager=self._context_manager,
            event_bus=self._event_bus,
            middleware=self._middleware,
            max_parallel_nodes=max_parallel_nodes,
            max_inflight_nodes=max_inflight_nodes,
            max_delegation_depth=max_delegation_depth,
            decision_flow_gate=decision_flow_gate,
            agent_checkpoint_store=agent_checkpoint_store,
            compensation_queue_store=compensation_queue_store,
            idempotency_store=idempotency_store,
            declarative_tool_invoker=declarative_tool_invoker,
            artifact_store=artifact_store,
            execution_identity=self._execution_identity,
            authority_policy=authority_policy,
            budget_allocation_policy=budget_allocation_policy,
            child_context_inheritance=child_context_inheritance,
        )
        self._composer = FinalResponseComposer(merge_strategy=merge_strategy)
        self._lifecycle = lifecycle
        self._trace_emitter = trace_emitter
        self._trace_store = trace_store
        self._current_task: Task | None = None
        self._signal_collector = signal_collector
        self._evaluation_registry = evaluation_registry
        self._run_budget = run_budget
        self._execution_budget_ledger_factory = (
            execution_budget_ledger_factory or create_execution_budget_ledger_factory(run_budget)
        )
        self._attempt_lifecycle = attempt_lifecycle or AttemptLifecycleService(
            InMemoryAttemptLifecycleStore(),
        )
        from intergrax.runtime.execution.execution_terminal.persistence import (
            terminal_capability_from_task_checkpoint_store,
        )

        terminal_checkpoint_capability = terminal_capability_from_task_checkpoint_store(
            self._checkpoint_store,
        )
        self._execution_terminal = execution_terminal or ExecutionTerminalService(
            wire_execution_terminal_store(
                checkpoint_store=terminal_checkpoint_capability,
            ),
        )
        validate_durable_attempt_lifecycle_for_composition(
            production_mode=production_mode,
            store=self._attempt_lifecycle.store,
            agent_retry_max=resolved_retry_policy.max_retries,
            run_retry_max=max_run_retries,
        )
        validate_durable_execution_terminal_for_composition(
            production_mode=production_mode,
            checkpoint_store=self._checkpoint_store,
            store=self._execution_terminal.store,
        )
        self._production_mode = production_mode
        self._execution_lineage_persistence = execution_lineage_persistence
        trace_reader = trace_store if isinstance(trace_store, RunTraceReader) else None
        self._events = NexusRuntimeEventPublisher(
            self._event_bus,
            current_task=lambda: self._current_task,
            execution_identity=self._execution_identity,
            trace_reader=trace_reader,
            runtime_event_store=self._runtime_event_store,
        )
        if disable_execution_continuation:
            self._hitl_continuation: InternalOrchestrationContinuation | None = None
            self._execution_continuation_state_store: ExecutionContinuationStateStore | None = None
        elif execution_continuation is not None and continuation_lifecycle_driver is not None:
            self._hitl_continuation = InternalOrchestrationContinuation(
                port=execution_continuation,
                lifecycle_driver=continuation_lifecycle_driver,
            )
            resolved_store = execution_continuation_state_store
            if resolved_store is None and isinstance(
                execution_continuation,
                ExecutionContinuationService,
            ):
                resolved_store = execution_continuation.store
            self._execution_continuation_state_store = resolved_store
        elif execution_continuation is not None or continuation_lifecycle_driver is not None:
            raise ValueError(
                "execution_continuation and continuation_lifecycle_driver must be wired together",
            )
        else:
            validate_execution_continuation_for_composition(
                production_mode=production_mode,
                state_store=execution_continuation_state_store,
                continuation_explicitly_wired=False,
                continuation_disabled=False,
            )
            _continuation_deps = wire_execution_engine_continuation_dependencies(
                state_store=execution_continuation_state_store,
            )
            self._hitl_continuation = InternalOrchestrationContinuation(
                port=_continuation_deps.continuation,
                lifecycle_driver=_continuation_deps.lifecycle_driver,
            )
            self._execution_continuation_state_store = _continuation_deps.continuation_service.store
        if not disable_execution_continuation and (
            execution_continuation is not None and continuation_lifecycle_driver is not None
        ):
            validate_execution_continuation_for_composition(
                production_mode=production_mode,
                state_store=self._execution_continuation_state_store,
                continuation_explicitly_wired=True,
                continuation_disabled=False,
            )
        self._hitl = NexusHitlRunner(
            publish=self._publish_runtime_event,
            human_hooks=self._human_hooks,
            lifecycle_hooks=self._lifecycle_hooks,
            escalation_router=self._escalation_router,
            notification_adapter=self._notification_adapter,
            finish_task=self._finish_task,
            finalize_trace=self._finalize_persisting_trace,
            maybe_checkpoint=self._maybe_checkpoint_long_running,
            persist_human_decision=self._persist_human_decision,
            execution_identity=self._execution_identity,
        )
        self._graph_runner = NexusGraphRunner(
            registry=self._registry,
            graph_executor=self._graph_executor,
            validation_engine=self._validation_engine,
            composer=self._composer,
            hitl=self._hitl,
            events=self._events,
            finish_task=self._finish_task,
            finalize_trace=self._finalize_persisting_trace,
            maybe_checkpoint=self._maybe_checkpoint_long_running,
            attempt_lifecycle=self._attempt_lifecycle,
            execution_terminal=self._execution_terminal,
            execution_lineage_persistence=self._execution_lineage_persistence,
            max_run_retries=max_run_retries,
            production_mode=production_mode,
            decision_flow_gate=decision_flow_gate,
            hitl_continuation=self._hitl_continuation,
        )
        self._suspended_work_resume_authority_transport = ExecutionSuspendedWorkResumeAuthorityTransport()
        self._suspended_work_authority_telemetry = ProductionSuspendedWorkAuthorityTelemetry()
        self._intake_runner = NexusIntakeRunner(
            hitl=self._hitl,
            human_hooks=self._human_hooks,
            publish=self._publish_runtime_event,
            restore_long_running=self._maybe_restore_long_running,
            execution_identity=self._execution_identity,
            hitl_continuation=self._hitl_continuation,
            task_checkpoint_store=self._checkpoint_store,
            suspended_work_claim_lifecycle=claim_lifecycle_from_hitl_continuation(
                self._hitl_continuation,
            ),
            suspended_work_resume_authority_transport=(self._suspended_work_resume_authority_transport),
            suspended_work_authority_telemetry=self._suspended_work_authority_telemetry,
        )
        self._planning_runner = NexusPlanningRunner(
            classifier=self._classifier,
            planner=self._planner,
            registry=self._registry,
            hitl=self._hitl,
            publish=self._publish_runtime_event,
            finish_task=self._finish_task,
            maybe_checkpoint=self._maybe_checkpoint_long_running,
            policy_engine=self._policy_engine,
            emit_coordination_advisory=emit_coordination_advisory,
            denied_planner_model_ids=denied_planner_model_ids,
            planner_model_id=planner_model_id,
            execution_identity=self._execution_identity,
            hitl_continuation=self._hitl_continuation,
            governance_evidence_recorder=self._governance_evidence_recorder,
            production_mode=production_mode,
        )
        self._hold_persisted_trace_finalize = False
        self._pending_deferred_persisted_trace_finalize = None
        self._decision_exposure_selection = None
        self._decision_flow_verify_graph_final = False
        self._decision_exposure_session: NexusDecisionExposureRunSession | None = None

    def set_hold_persisted_trace_finalize(self, hold: bool) -> None:
        """When True, graph success defers persisted trace finalize for scenario observability."""
        self._hold_persisted_trace_finalize = hold

    def take_deferred_persisted_trace_finalize(self):
        pending = self._pending_deferred_persisted_trace_finalize
        self._pending_deferred_persisted_trace_finalize = None
        return pending

    async def finalize_deferred_persisted_trace(
        self,
        session,
    ) -> None:
        from intergrax.runtime.observability.qualification_runtime_trace import (
            DeferredPersistedTraceFinalize,
        )

        if not isinstance(session, DeferredPersistedTraceFinalize):
            raise TypeError("session must be DeferredPersistedTraceFinalize")
        await self._finalize_persisting_trace(
            session.trace_emitter,
            list(session.executions),
            task_id=session.task.task_id,
        )

    @property
    def registry(self) -> AgentRegistryRead:
        return self._registry

    @property
    def post_run_governance(self) -> PostRunGovernanceBinding | None:
        return self._post_run_governance

    @property
    def governance_evidence_recorder(self) -> GovernanceEvidenceRecorder | None:
        return self._governance_evidence_recorder

    @property
    def agent_engine(self) -> AgentEngine:
        return self._engine

    @property
    def agent_router(self) -> AgentRouter:
        """The single routing authority of this loop (host task execution reuses it)."""
        return self._router

    @property
    def production_mode(self) -> bool:
        return self._production_mode

    @property
    def declarative_tool_invoker(self) -> ExecutionBoundDeclarativeToolInvoker | None:
        """Host-wired catalog tool invoker shared by graph and agentic execution paths."""
        return self._declarative_tool_invoker

    @property
    def execution_continuation_state_store(
        self,
    ) -> ExecutionContinuationStateStore | None:
        """Canonical continuation store shared with HostTaskExecution / Runtime binding."""
        return self._execution_continuation_state_store

    @property
    def hitl_continuation(self) -> InternalOrchestrationContinuation | None:
        """Execution Engine continuation capability for internal HITL orchestration."""
        return self._hitl_continuation

    @property
    def graph_executor(self) -> GraphExecutor:
        """Canonical graph scheduler owned by this Nexus host."""
        return self._graph_executor

    @property
    def final_response_merge_strategy(self) -> MergeStrategy:
        """Read-only: the merge strategy the final response composer of this host applies."""
        return self._composer.merge_strategy

    def apply_validation_engine(
        self,
        validation_engine: AgentExecutionValidationEnginePort | None,
    ) -> None:
        """Replace the active validation engine across Nexus execution surfaces."""
        if validation_engine is None:
            return
        if not isinstance(validation_engine, AgentExecutionValidationEnginePort):
            raise TypeError(
                "validation_engine must implement AgentExecutionValidationEnginePort",
            )
        self._validation_engine = validation_engine
        self._graph_executor.apply_validation_engine(validation_engine)
        self._graph_runner.validation_engine = validation_engine

    def apply_decision_flow_gate(
        self,
        gate: DecisionFlowGate[AgentExecutionResult] | None,
        *,
        verify_uaep_step: bool = False,
        verify_graph_final: bool = True,
    ) -> None:
        """Attach Decision flow authority to graph and UAEP execution surfaces."""
        self._graph_executor.apply_decision_flow_gate(gate)
        self._graph_runner.decision_flow_gate = gate
        self._decision_flow_verify_graph_final = verify_graph_final
        self._engine.uaep_executor.set_decision_flow_gate(
            gate,
            verify_uaep_step=verify_uaep_step,
        )

    def apply_graph_council(self, council: GraphCouncil) -> None:
        """Declare the Council that settles conflicting alternative plan steps (IIS-W4-05)."""
        self._graph_runner.council = council

    def apply_goal_runtime(
        self,
        *,
        source: AcceptedGoalReader,
        verifiers: GoalCriterionVerifierResolver | None = None,
        finalization: DecisionFinalizationPersistence | None = None,
    ) -> None:
        """Compose the goal parts used by goal-bound tasks; without a source nothing changes."""
        self._goal_source = source
        self._goal_finalization = finalization
        self._goal_verifiers = _NoGoalVerifiers() if verifiers is None else verifiers

    def _current_goal_ref(self, task: Task, goal: AcceptedGoal) -> GoalRevisionRef | None:
        """Newest known revision: the checkpoint record when there is one, else the source."""
        store = self._checkpoint_store
        latest = None if store is None else store.get_latest(task.task_id, task.tenant_id)
        if latest is not None:
            stored = read_goal_checkpoint(latest, tenant_id=task.tenant_id, task_id=task.task_id)
            if stored is not None and stored.goal.goal_id == goal.goal_id:
                return stored.goal.revision_ref
        source = self._goal_source
        if source is None:
            return None
        current = source.load_current_accepted_goal(tenant_id=task.tenant_id, goal_id=goal.goal_id)
        return None if current is None else current.revision_ref

    def _commit_goal_outcome(
        self,
        task: Task,
        projection: GoalCompletionProjection,
    ) -> str | None:
        """
        Commit the one authoritative outcome of a goal-bound run and return its resolution.

        Only a settled run is committed; a run that already has an outcome keeps it.
        """
        store = self._goal_finalization
        if store is None or terminal_outcome_from_task_state(task.state) is None:
            return None
        run_id = projection.execution.run_id
        goal_id = projection.goal_ref.goal_id
        digest = hashlib.sha256(f"{task.tenant_id}/{run_id}/{goal_id}".encode()).hexdigest()
        identity = DecisionIdentity(
            decision_id=validate_decision_id(f"decision_{digest[:32]}"),
            version=initial_decision_version(),
            scope=DecisionScope(namespace="goal_outcome", subject=f"{goal_id}/{run_id}"),
            tenant_id=task.tenant_id,
            execution=projection.execution,
        )
        key = decision_finalization_key(identity)
        guard = store.load_guard_state(key=key)
        outcome = None if guard is None else guard.authoritative_outcome
        if outcome is None:
            if task.state is TaskState.COMPLETED and projection.verified:
                candidate = candidate_decision(
                    identity=identity,
                    artifact_kind=GOAL_OUTCOME_ARTIFACT_KIND,
                    payload=projection.to_metadata(),
                )
                requested = AuthoritativeAcceptedDecision(
                    identity=identity,
                    artifact=candidate.artifact,
                    lineage=candidate.lineage,
                )
            else:
                requested = AuthoritativeResolutionRecord(identity, DecisionResolution.UNRESOLVED)
            outcome = store.commit_authoritative_outcome(
                key=key,
                requested_outcome=requested,
            ).guard_state.authoritative_outcome
        if isinstance(outcome, AuthoritativeResolutionRecord):
            return outcome.resolution.value
        return DecisionResolution.ACCEPTED.value

    def _record_goal_progress(
        self,
        task: Task,
        projection: GoalCompletionProjection,
        goal: AcceptedGoal,
        plan: NexusPlan,
    ) -> None:
        store = self._checkpoint_store
        if store is None:
            return
        latest = store.get_latest(task.task_id, task.tenant_id)
        if latest is None or latest.runtime is None or latest.runtime.goal_state is None:
            return
        references = {item.criterion_id: item.verification_ref for item in goal.success_criteria}
        record_goal_progress(
            store,
            tenant_id=task.tenant_id,
            task_id=task.task_id,
            goal_ref=projection.goal_ref,
            results=[
                CriterionResultRecord(
                    criterion_id=item.criterion_id,
                    verification_ref=references[item.criterion_id],
                    status=item.status.value,
                    evidence_refs=item.evidence_refs,
                )
                for item in projection.criteria
            ],
            plan_id=plan.plan_id,
            plan_revision=plan.revision,
        )

    def _report_goal_end(
        self,
        task: Task,
        result: TaskResult,
        *,
        goal: AcceptedGoal | None,
        settle: bool,
    ) -> TaskResult:
        """
        Report the goal of a goal-bound run that ended before its verification.

        Nothing was verified, so every criterion is unmet. ``settle`` commits the run outcome;
        a refused invocation does not settle the outcome of the run it names.
        """
        goal_ref = task.accepted_goal_ref
        if goal_ref is None or GOAL_COMPLETION_METADATA_KEY in result.metadata:
            return result
        refusal = result.metadata.get(GOAL_REFUSAL_KEY) or result.metadata.get("resume_refusal")
        verdict = task.metadata.get(PROGRESS_VERDICT_METADATA_KEY)
        stalled = verdict.get("reason") if isinstance(verdict, dict) and verdict.get("action") == "stop" else None
        result.metadata[GOAL_END_REASON_METADATA_KEY] = str(
            refusal or task.metadata.get(CONTROLLED_STOP_REASON_KEY) or stalled or f"task_{result.state.value}"
        )
        if goal is None and self._goal_source is not None:
            goal = self._goal_source.load_current_accepted_goal(tenant_id=task.tenant_id, goal_id=goal_ref.goal_id)
        if goal is None or goal.tenant_id != task.tenant_id or goal.revision_ref != goal_ref:
            return result
        projection = project_unverified_goal(task, goal, goal_ref, result.state)
        result.metadata[GOAL_COMPLETION_METADATA_KEY] = projection.to_metadata()
        if settle:
            resolution = self._commit_goal_outcome(task, projection)
            if resolution is not None:
                result.metadata[GOAL_OUTCOME_KEY] = resolution
        return result

    async def _refused_goal_result(
        self,
        task: Task,
        trace_emitter: TaskTraceEmitter,
        lifecycle: TaskLifecycle,
        reason: str,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> TaskResult:
        task.metadata[GOAL_REFUSAL_KEY] = reason
        task.sync_metadata()
        lifecycle.transition(task, TaskState.FAILED)
        result = await self._finish_task(
            task,
            trace_emitter,
            answer="",
            executions=[],
            validation=ValidationResult(valid=False, errors=[f"goal_refused:{reason}"]),
            plan=None,
            retry_records=[],
            graph_id="",
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        result.metadata[GOAL_REFUSAL_KEY] = reason
        return result

    def _refused_resume_result(self, task: Task, lifecycle: TaskLifecycle, reason: str) -> TaskResult:
        """Typed failed result of a resume that names no usable checkpoint; nothing starts afresh."""
        run_id, _ = require_active_execution_identity()
        lifecycle.transition(task, TaskState.FAILED)
        return self._with_authoritative_decision_exposure(
            task,
            TaskResult(
                task_id=task.task_id,
                run_id=run_id,
                state=TaskState.FAILED,
                answer=f"resume refused: {reason}",
                authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
                metadata={"resume_refusal": reason},
            ),
        )

    def _record_goal_after_checkpoint(self, task: Task) -> None:
        source, store, goal_ref = self._goal_source, self._checkpoint_store, task.accepted_goal_ref
        if source is None or store is None or goal_ref is None:
            return
        goal = source.load_current_accepted_goal(tenant_id=task.tenant_id, goal_id=goal_ref.goal_id)
        if goal is None or goal.revision_ref != goal_ref or goal.revision != 1:
            return
        record_goal_once(store, goal=goal, task_id=task.task_id)

    def apply_decision_exposure_selection(
        self,
        selection: DecisionExposureSelectionHostBinding,
    ) -> None:
        if not isinstance(selection, DecisionExposureSelectionHostBinding):
            raise TypeError(
                "selection must implement DecisionExposureSelectionHostBinding",
            )
        self._decision_exposure_selection = selection

    def _begin_decision_exposure_session(self) -> None:
        from intergrax.runtime.decision_flow import DecisionFlowScope
        from intergrax.runtime.execution.decision_exposure_collector import (
            DecisionExposureCandidateCollector,
        )
        from intergrax.runtime.nexus.orchestration.nexus_decision_exposure import (
            NexusDecisionExposureRunSession,
        )

        gate = self._graph_runner.decision_flow_gate
        graph_final_gate_enabled = (
            gate is not None
            and self._decision_flow_verify_graph_final
            and gate.supports_scope(DecisionFlowScope.GRAPH_FINAL)
            and self._decision_exposure_selection is not None
        )
        if not graph_final_gate_enabled:
            self._decision_exposure_session = None
            self._graph_runner.decision_exposure_session = None
            return
        selection = self._decision_exposure_selection
        assert selection is not None
        session = NexusDecisionExposureRunSession(
            collector=DecisionExposureCandidateCollector(),
            selection=selection,
            graph_final_gate_enabled=True,
        )
        self._decision_exposure_session = session
        self._graph_runner.decision_exposure_session = session

    def _clear_decision_exposure_session(self) -> None:
        self._decision_exposure_session = None
        self._graph_runner.decision_exposure_session = None

    def _resolve_authoritative_decision_exposure(
        self,
        task: Task,
    ) -> AuthoritativeDecisionExposure[AgentExecutionResult] | None:
        from intergrax.runtime.nexus.orchestration.nexus_decision_exposure import (
            resolve_authoritative_decision_exposure_for_task,
        )

        run_id, _ = require_active_execution_identity()
        return resolve_authoritative_decision_exposure_for_task(
            task_state=task.state,
            tenant_id=task.tenant_id,
            run_id=run_id,
            attempt_lifecycle=self._attempt_lifecycle,
            session=self._decision_exposure_session,
        )

    def _with_authoritative_decision_exposure(
        self,
        task: Task,
        result: TaskResult,
    ) -> TaskResult:
        if result.authoritative_decision_exposure is not None:
            return result
        exposure = self._resolve_authoritative_decision_exposure(task)
        if exposure is None:
            return result
        return result.model_copy(
            update={
                "authoritative_decision_exposure": exposure,
                "state": task.state,
            },
        )

    def peek_decision_flow_gate(
        self,
    ) -> DecisionFlowGate[AgentExecutionResult] | None:
        """Return wired Decision flow gate when application decision wiring is active."""
        return self._graph_executor.peek_decision_flow_gate()

    @property
    def trace_emitter(self) -> TaskTraceEmitter | None:
        return self._trace_emitter

    @property
    def trace_store(self) -> RunTraceWriter | None:
        return self._trace_store

    @property
    def event_bus(self) -> RuntimeEventBus:
        return self._event_bus

    @property
    def runtime_event_store(
        self,
    ) -> EvidencePersistencePort | RuntimeEventPersistence | None:
        return self._runtime_event_store

    @property
    def task_memory_store(self) -> TaskMemoryPersistence | None:
        return self._task_memory_store

    @property
    def interrupt_handler(self) -> ExecutionInterruptHandler:
        return self._interrupt_handler

    @property
    def shadow_manager(self) -> ShadowWorkspaceManager:
        return self._shadow_manager

    @property
    def sandbox_manager(self) -> SandboxSessionManager:
        return self._sandbox_manager

    @property
    def middleware(self) -> MiddlewarePipeline:
        return self._middleware

    @property
    def policy_engine(self) -> PolicyEngine:
        return self._policy_engine

    @property
    def run_budget(self) -> RunBudget | None:
        return self._run_budget

    @property
    def execution_budget_ledger_factory(self) -> ExecutionBudgetLedgerFactory:
        return self._execution_budget_ledger_factory

    @property
    def execution_terminal(self) -> ExecutionTerminalService:
        return self._execution_terminal

    @property
    def execution_lineage_persistence(self) -> ExecutionLineagePersistence | None:
        return self._execution_lineage_persistence

    async def handle_task(
        self,
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId | None = None,
    ) -> TaskResult:
        resolved_run_id = validate_run_id(run_id)
        active_execution_id = require_active_execution_id()
        active_run_id, active_attempt_id = require_active_execution_identity()
        resolved_attempt_id = validate_attempt_id(attempt_id) if attempt_id is not None else active_attempt_id
        if resolved_run_id != active_run_id:
            raise RuntimeError(
                "active execution identity run_id mismatch with Nexus handle_task",
            )
        if resolved_attempt_id != active_attempt_id:
            raise RuntimeError(
                "active execution identity attempt_id mismatch with Nexus handle_task",
            )
        require_active_execution_authority()
        active_budget = require_active_execution_budget()
        if active_budget.execution_id != active_execution_id:
            raise RuntimeError(
                "active execution budget execution_id mismatch with Nexus handle_task",
            )
        self._current_task = task
        try:
            metric_scope = self._event_bus.open_runtime_event_metric_scope(
                task.task_id,
                resolved_run_id,
            )
        except RuntimeEventMetricScopeActiveError as exc:
            if HumanPauseCoordinator.verdict_from_task(task) is None:
                raise
            # A concurrent answer to the same pause holds the run; this one is refused.
            raise HumanApprovalResolutionError("human approval already being resolved") from exc
        try:
            refusal = (
                None
                if self._post_run_governance is None
                else self._post_run_governance.follow_on_refusal(task, run_id=resolved_run_id)
            )
            if refusal is not None:
                result = refused_follow_on_task_result(task, run_id=resolved_run_id, refusal=refusal)
            else:
                with bind_step_collector(resumed=is_resumed_invocation(task)):
                    result = await self._handle_task_impl(
                        task,
                        runtime_event_metric_scope=metric_scope,
                    )
            return apply_runtime_events_metric_to_task_result(
                result,
                metric_scope.count(),
            )
        finally:
            metric_scope.close()
            self._current_task = None

    async def _handle_task_impl(
        self,
        task: Task,
        *,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> TaskResult:
        lifecycle, trace_emitter = self._resolve_lifecycle(task)
        self._trace_emitter = trace_emitter
        self._begin_decision_exposure_session()
        started_token = _RUN_STARTED_AT.set(time.time())
        try:
            return await self._handle_task_impl_with_exposure_session(
                task,
                lifecycle=lifecycle,
                trace_emitter=trace_emitter,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )
        finally:
            _RUN_STARTED_AT.reset(started_token)
            self._clear_decision_exposure_session()

    async def _handle_task_impl_with_exposure_session(
        self,
        task: Task,
        *,
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> TaskResult:
        try:
            intake = await self._intake_runner.run(
                task,
                lifecycle=lifecycle,
                trace_emitter=trace_emitter,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )
        except CheckpointResumeValidationError as exc:
            if exc.result.reason not in (RESUME_CHECKPOINT_MISSING, RESUME_CHECKPOINT_UNREADABLE):
                raise
            return self._report_goal_end(
                task, self._refused_resume_result(task, lifecycle, str(exc.result.reason)), goal=None, settle=False
            )
        if intake.early_result is not None:
            return self._report_goal_end(
                task,
                self._with_authoritative_decision_exposure(task, intake.early_result),
                goal=None,
                settle=False,
            )

        goal: AcceptedGoal | None = None
        if self._goal_source is not None and task.accepted_goal_ref is not None:
            try:
                goal = resolve_run_goal(
                    self._goal_source,
                    self._checkpoint_store,
                    tenant_id=task.tenant_id,
                    task_id=task.task_id,
                    goal_ref=task.accepted_goal_ref,
                    resumed=task.runtime.orchestration.checkpoint_id is not None,
                )
                if (
                    goal.revision != 1
                    and task.options.long_running.enabled
                    and task.runtime.orchestration.checkpoint_id is None
                ):
                    # Only a first revision can be recorded, so such a run could not resume.
                    raise GoalCheckpointRefusedError(GoalCheckpointRefusal.NOT_INITIAL_REVISION)
            except GoalCheckpointRefusedError as exc:
                refused = await self._refused_goal_result(
                    task, trace_emitter, lifecycle, exc.reason.value, runtime_event_metric_scope
                )
                return self._report_goal_end(task, refused, goal=goal, settle=False)

        planning = await self._planning_runner.run(
            task,
            lifecycle=lifecycle,
            trace_emitter=trace_emitter,
            runtime_event_metric_scope=runtime_event_metric_scope,
            accepted_goal=goal,
        )
        if planning.early_result is not None:
            return self._report_goal_end(
                task,
                self._with_authoritative_decision_exposure(task, planning.early_result),
                goal=goal,
                settle=True,
            )
        plan = planning.plan
        if plan is None:
            raise RuntimeError("planning phase completed without plan or early result")

        graph = plan_to_execution_graph(plan)
        task.runtime.orchestration.graph_id = graph.graph_id
        task.sync_metadata()

        phase = await self._graph_runner.run(
            task,
            plan=plan,
            graph=graph,
            lifecycle=lifecycle,
            trace_emitter=trace_emitter,
            hold_persisted_trace_finalize=self._hold_persisted_trace_finalize,
            runtime_event_metric_scope=runtime_event_metric_scope,
            goal_binding=None
            if goal is None
            else GoalRunBinding(
                goal=goal,
                goal_ref=goal.revision_ref,
                verifiers=self._goal_verifiers,
                current_goal_ref=partial(self._current_goal_ref, task, goal),
            ),
        )
        if phase.deferred_persisted_trace_finalize is not None:
            self._pending_deferred_persisted_trace_finalize = phase.deferred_persisted_trace_finalize
        if phase.early_result is not None:
            return self._report_goal_end(
                task,
                self._with_authoritative_decision_exposure(task, phase.early_result),
                goal=goal,
                settle=True,
            )
        assert phase.executions is not None
        assert phase.retry_records is not None
        assert phase.graph is not None
        assert phase.plan is not None
        assert phase.final_validation is not None
        if phase.goal_completion is not None and goal is not None:
            self._record_goal_progress(task, phase.goal_completion, goal, phase.plan)

        result = await self._finish_task(
            task,
            trace_emitter,
            answer=self._composer.compose_summary(phase.executions),
            executions=phase.executions,
            validation=phase.final_validation,
            plan=phase.plan,
            retry_records=phase.retry_records,
            graph_id=phase.graph.graph_id,
            runtime_event_metric_scope=runtime_event_metric_scope,
            goal_completion=phase.goal_completion,
        )
        if phase.goal_completion is not None and goal is not None:
            resolution = self._commit_goal_outcome(task, phase.goal_completion)
            if resolution is not None:
                result.metadata[GOAL_OUTCOME_KEY] = resolution
        return result

    async def _finish_task(
        self,
        task: Task,
        trace_emitter: TaskTraceEmitter,
        *,
        answer: str,
        executions: list[AgentExecutionResult],
        validation: ValidationResult,
        plan: NexusPlan | None,
        retry_records: list[RetryRecord],
        graph_id: str,
        runtime_event_metric_scope: RuntimeEventMetricScope,
        goal_completion: GoalCompletionProjection | None = None,
    ) -> TaskResult:
        try:
            await self._lifecycle_hooks.before(
                HookPoint.BEFORE_FINALIZATION,
                task,
                phase=ExecutionPhase.COMPLETION,
                extra=_finalization_hook_extra(task, answer=answer),
            )
        except NexusLifecycleHookError as exc:
            await publish_nexus_lifecycle_hook_failure(
                self._publish_runtime_event,
                task=task,
                point=HookPoint.BEFORE_FINALIZATION,
                phase=ExecutionPhase.COMPLETION,
                error=exc,
            )
            refusal = self._apply_post_run_governance(
                task, answer=answer, trace_emitter=trace_emitter, executions=executions
            )
            if refusal is not None:
                answer = ""
            resolution = self._commit_durable_terminal_authority(task)
            if resolution.should_publish_terminal_event:
                await self._publish_terminal_runtime_event(task)
            blocked = self._build_result(
                task,
                trace_emitter,
                answer=answer,
                executions=executions,
                validation=ValidationResult(valid=False, errors=[str(exc)]),
                plan=plan,
                retry_records=retry_records,
                graph_id=graph_id,
                runtime_event_metric_scope=runtime_event_metric_scope,
                goal_completion=goal_completion,
            )
            return blocked if refusal is None else withhold_task_result_output(blocked, refusal)

        from intergrax.runtime.policy.pre_output_policy_bridge import (
            apply_pre_output_policy,
        )

        answer, _pre_output_decision = apply_pre_output_policy(
            self._policy_engine,
            task,
            answer=answer,
            governance_evidence_recorder=self._governance_evidence_recorder,
        )

        failure = self._apply_post_run_governance(
            task, answer=answer, trace_emitter=trace_emitter, executions=executions
        )
        if failure is not None:
            validation = ValidationResult(valid=False, errors=[failure])
            answer = ""
        resolution = self._commit_durable_terminal_authority(task)
        if resolution.should_publish_terminal_event:
            await self._publish_terminal_runtime_event(task)
        result = self._build_result(
            task,
            trace_emitter,
            answer=answer,
            executions=executions,
            validation=validation,
            plan=plan,
            retry_records=retry_records,
            graph_id=graph_id,
            runtime_event_metric_scope=runtime_event_metric_scope,
            goal_completion=goal_completion,
        )
        if failure is not None:
            result = withhold_task_result_output(result, failure)
        try:
            await self._lifecycle_hooks.after(
                HookPoint.AFTER_FINALIZATION,
                task,
                phase=ExecutionPhase.COMPLETION,
                extra=_finalization_hook_extra(task, answer=answer),
            )
        except NexusLifecycleHookError as exc:
            await publish_nexus_lifecycle_hook_failure(
                self._publish_runtime_event,
                task=task,
                point=HookPoint.AFTER_FINALIZATION,
                phase=ExecutionPhase.COMPLETION,
                error=exc,
                non_critical=True,
            )
        self._maybe_record_adaptive_outcome_signal(task, result)
        self._maybe_record_multi_agent_evaluation(executions, task_id=task.task_id)
        from intergrax.runtime.governance.post_run_governance_bridge import (
            invoke_post_run_governance,
        )

        active_run_id, _ = require_active_execution_identity()
        invoke_post_run_governance(
            self._governance_service,
            tenant_id=task.tenant_id,
            run_id=active_run_id,
            agent_id=task.agent_id or "",
            governance_evidence_recorder=self._governance_evidence_recorder,
        )
        return result

    def _apply_post_run_governance(
        self,
        task: Task,
        *,
        answer: str | None,
        trace_emitter: TaskTraceEmitter,
        executions: list[AgentExecutionResult],
    ) -> str | None:
        """Fail a terminal task before it is committed when the bound verdict is not a pass."""
        if self._post_run_governance is None or terminal_outcome_from_task_state(task.state) is None:
            return None
        run_id, _ = require_active_execution_identity()

        def _record_run_trace() -> int:
            if not isinstance(trace_emitter, PersistingTaskTraceEmitter):
                return 0
            recorded_steps = trace_emitter.record_executed_steps(task)
            # Evaluation reads the finalized run; the later trace finalize replaces this row.
            metrics = aggregate_execution_metrics(executions)
            trace_emitter.finalize(duration_ms=metrics.duration_ms, llm_usage=metrics.as_llm_usage())
            return recorded_steps

        failure = self._post_run_governance.failure_reason(
            record_run_trace=_record_run_trace,
            tenant_id=task.tenant_id,
            run_id=run_id,
            agent_id=task.agent_id or "",
            started_at=_RUN_STARTED_AT.get() or time.time(),
            status=task.state.value,
            final_answer=answer,
            governance_evidence_recorder=self._governance_evidence_recorder,
        )
        if failure is not None:
            task.state = TaskState.FAILED
        return failure

    def _maybe_record_multi_agent_evaluation(
        self,
        executions: list[AgentExecutionResult],
        *,
        task_id: str,
    ) -> None:
        if self._evaluation_registry is None or len(executions) < 2:
            return
        active_run_id, _ = require_active_execution_identity()
        passed = all(item.status == AgentExecutionStatus.COMPLETED for item in executions)
        self._evaluation_registry.append(
            OnlineEvaluationObservation(
                observation_id=f"obs_{task_id}_multi_agent",
                run_id=active_run_id,
                agent_id=",".join(item.agent_id for item in executions if item.agent_id),
                mode=OnlineEvaluationMode.SHADOW,
                scenario_id="multi_agent_fan_in",
                passed=passed,
                score=1.0 if passed else 0.0,
            )
        )

    def _maybe_record_adaptive_outcome_signal(self, task: Task, result: TaskResult) -> None:
        if self._signal_collector is None:
            return
        record_task_outcome_signal(
            self._signal_collector,
            task=task,
            result=result,
            evaluation_registry=self._evaluation_registry,
            run_budget=self._run_budget,
        )

    def _resolve_authoritative_decision_exposure_for_build(
        self,
        task: Task,
    ) -> AuthoritativeDecisionExposure[AgentExecutionResult] | None:
        return self._resolve_authoritative_decision_exposure(task)

    def _build_result(
        self,
        task: Task,
        trace_emitter: TaskTraceEmitter,
        *,
        answer: str,
        executions: list[AgentExecutionResult],
        validation: ValidationResult,
        plan: NexusPlan | None,
        retry_records: list[RetryRecord],
        graph_id: str,
        runtime_event_metric_scope: RuntimeEventMetricScope,
        goal_completion: GoalCompletionProjection | None = None,
    ) -> TaskResult:
        exposure = self._resolve_authoritative_decision_exposure_for_build(task)
        result = build_nexus_task_result(
            task,
            trace_emitter,
            answer=answer,
            executions=executions,
            validation=validation,
            plan=plan,
            retry_records=retry_records,
            graph_id=graph_id,
            composer=self._composer,
            event_bus=self._event_bus,
            shadow_manager=self._shadow_manager,
            sandbox_manager=self._sandbox_manager,
            run_id=require_active_execution_identity()[0],
            authoritative_decision_exposure=exposure,
            runtime_events_count=runtime_event_metric_scope.count(),
            goal_completion=goal_completion,
        )
        return self._with_decision_revision_records(result)

    def _with_decision_revision_records(self, result: TaskResult) -> TaskResult:
        from intergrax.runtime.nexus.orchestration.nexus_decision_exposure import (
            DECISION_REVISION_RECORDS_METADATA_KEY,
            graph_final_decision_records,
        )

        session = self._decision_exposure_session
        if session is None or not session.graph_final_flow_results:
            return result
        metadata = {
            **result.metadata,
            DECISION_REVISION_RECORDS_METADATA_KEY: graph_final_decision_records(session),
        }
        return result.model_copy(update={"metadata": metadata})

    async def _maybe_restore_long_running(self, task: Task) -> ClaimedHumanAnswer | None:
        active_run_id, _ = require_active_execution_identity()
        return await maybe_restore_long_running(
            task,
            checkpoint_store=self._checkpoint_store,
            publish=self._publish_runtime_event,
            notification_adapter=self._notification_adapter,
            run_id=active_run_id,
            execution_terminal=self._execution_terminal,
            admit_answer=self._intake_runner.admit_human_answer,
        )

    async def _maybe_checkpoint_long_running(
        self,
        task: Task,
        *,
        progress_message: str,
        plan: NexusPlan | None = None,
        graph: ExecutionGraph | None = None,
        last_execution: AgentExecutionResult | None = None,
    ) -> None:
        run_id, attempt_id = self._execution_identity.require()
        await maybe_checkpoint_long_running(
            task,
            checkpoint_store=self._checkpoint_store,
            publish=self._publish_runtime_event,
            notification_adapter=self._notification_adapter,
            progress_message=progress_message,
            run_id=run_id,
            attempt_id=attempt_id,
            plan=plan,
            graph=graph,
            last_execution=last_execution,
            execution_lineage_persistence=self._execution_lineage_persistence,
        )
        self._record_goal_after_checkpoint(task)

    async def _publish_runtime_event(
        self,
        event: object,
        *,
        task: Task | None = None,
    ) -> None:
        from intergrax.runtime.events.runtime_event import RuntimeEvent

        if isinstance(event, RuntimeEvent):
            await self._events.publish(event, task=task)

    def attach_terminal_diagnostic_trigger(
        self,
        trigger: TerminalExecutionDiagnosticPort,
    ) -> None:
        """Attach terminal diagnostic integration port after host composition."""
        self._terminal_diagnostic_trigger = trigger

    def _seal_execution_lineage_after_terminal(
        self,
        task: Task,
        *,
        run_id: RunId,
        outcome: object,
    ) -> None:
        if self._execution_lineage_persistence is None:
            return
        from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
        from intergrax.runtime.execution.lineage.seal import (
            closure_kind_for_terminal_outcome,
            seal_lineage_attempt,
        )

        _, attempt_id = require_active_execution_identity()
        if not isinstance(outcome, ExecutionTerminalOutcome):
            return
        seal_lineage_attempt(
            self._execution_lineage_persistence,
            tenant_id=task.tenant_id,
            task_id=task.task_id,
            run_id=run_id,
            attempt_id=attempt_id,
            closure_kind=closure_kind_for_terminal_outcome(outcome),
        )

    def _commit_durable_terminal_authority(self, task: Task) -> TerminalCommitResolution:
        """Persist terminal outcome and return canonical durable authority."""
        outcome = terminal_outcome_from_task_state(task.state)
        if outcome is None:
            return TerminalCommitResolution(
                canonical_record=None,
                should_publish_terminal_event=True,
            )
        run_id, _ = require_active_execution_identity()
        try:
            record = self._execution_terminal.commit_terminal_outcome(
                tenant_id=task.tenant_id,
                task_id=task.task_id,
                run_id=run_id,
                outcome=outcome,
                reason=terminal_reason_for_task_state(task.state),
                production_mode=self._production_mode,
            )
            self._seal_execution_lineage_after_terminal(task, run_id=run_id, outcome=record.outcome)
            return TerminalCommitResolution(
                canonical_record=record,
                should_publish_terminal_event=True,
            )
        except ExecutionTerminalConflictError:
            canonical = self._execution_terminal.get_terminal_record(
                tenant_id=task.tenant_id,
                task_id=task.task_id,
            )
            if canonical is None:
                raise ExecutionTerminalError(
                    "execution terminal conflict without canonical record",
                ) from None
            validate_terminal_run_id_consistency(canonical, run_id)
            task.state = reconcile_task_state_with_terminal_outcome(
                task.state,
                canonical.outcome,
            )
            self._seal_execution_lineage_after_terminal(
                task,
                run_id=run_id,
                outcome=canonical.outcome,
            )
            return TerminalCommitResolution(
                canonical_record=canonical,
                should_publish_terminal_event=False,
            )

    async def _publish_terminal_runtime_event(self, task: Task) -> None:
        await self._publish_terminal_runtime_event_with_active_identity(task)

    async def publish_orchestration_root_terminal_runtime(self, task: Task) -> RuntimeEvent:
        """Publish terminal RuntimeEvent and diagnostics for root orchestration execution."""
        return await self._publish_terminal_runtime_event_with_active_identity(task)

    async def publish_host_task_terminal_runtime(
        self,
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
        execution_id: ExecutionId,
    ) -> RuntimeEvent:
        """Publish terminal RuntimeEvent truth for canonical host task execution."""
        from intergrax.runtime.events.trace_bridge import runtime_event_from_task_state

        operational_completed = runtime_event_from_task_state(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            message="task state -> completed",
        )
        await self._events.publish(operational_completed, task=task)
        return await self._publish_terminal_runtime_event_with_active_identity(task)

    async def _publish_terminal_runtime_event_with_active_identity(
        self,
        task: Task,
    ) -> RuntimeEvent:
        terminal_event = await self._events.publish_terminal(task)
        if self._terminal_diagnostic_trigger is not None:
            from intergrax.logging import IntergraxLogging

            diagnostic_logger = IntergraxLogging.get_logger(
                __name__,
                component="diagnostics",
            )
            try:
                self._terminal_diagnostic_trigger.dispatch_terminal_execution(
                    TerminalExecutionDiagnosticRequest(
                        tenant_id=task.tenant_id,
                        task_id=task.task_id,
                        run_id=terminal_event.run_id,
                        observed_at=terminal_event.timestamp,
                        attempt_id=terminal_event.attempt_id,
                        execution_id=terminal_event.execution_id,
                    ),
                )
            except Exception:
                diagnostic_logger.exception(
                    "Terminal execution diagnostic dispatch failed",
                    extra={
                        "tenant_id": task.tenant_id,
                        "task_id": str(task.task_id),
                        "run_id": str(terminal_event.run_id),
                    },
                )
        return terminal_event

    def _resolve_lifecycle(self, task: Task) -> tuple[TaskLifecycle, TaskTraceEmitter]:
        return resolve_nexus_lifecycle(
            task,
            execution_identity=self._execution_identity,
            lifecycle=self._lifecycle,
            trace_emitter=self._trace_emitter,
            trace_store=self._trace_store,
            event_bus=self._event_bus,
        )

    async def _finalize_persisting_trace(
        self,
        trace_emitter: PersistingTaskTraceEmitter,
        executions: list[AgentExecutionResult],
        *,
        task_id: str = "",
    ) -> None:
        await finalize_persisting_trace(
            trace_emitter,
            executions,
            task_id=task_id,
            middleware=self._middleware,
        )

    def _persist_human_decision(
        self,
        task: Task,
        verdict: HumanResponseVerdict,
        *,
        response_text: str = "",
    ) -> None:
        persist_human_decision(
            task,
            verdict,
            human_store=self._human_store,
            response_text=response_text,
        )


def _finalization_hook_extra(task: Task, *, answer: str) -> dict[str, str]:
    return {
        "task_state": task.state.value,
        "prompt": task.message,
        "llm_output": answer,
        "output": answer,
        "tenant_id": task.tenant_id,
    }
