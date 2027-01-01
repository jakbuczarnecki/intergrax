# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, TypeVar

from pydantic import ValidationError

from intergrax.agents.persistence.checkpoint_store import AgentCheckpointStore
from intergrax.agents.persistence.checkpoint_wiring import inject_acp_checkpoint_metadata
from intergrax.agents.persistence.compensation_queue_store import CompensationQueueStore
from intergrax.agents.persistence.compensation_queue_wiring import (
    inject_acp_compensation_queue_metadata,
)
from intergrax.agents.persistence.declarative_run_binding import DeclarativeToolInvokerWithRunBinding
from intergrax.agents.persistence.idempotency_store_wiring import (
    inject_acp_idempotency_store_metadata,
)
from intergrax.agents.persistence.tool_invoker_wiring import inject_acp_tool_invoker_metadata
from intergrax.contracts.accepted_goal import AcceptedGoal, GoalRevisionRef
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_execution_validation_engine import (
    AgentExecutionValidationEnginePort,
)
from intergrax.contracts.agent_handoff import AgentHandoff, resolve_handoff_from_execution
from intergrax.contracts.artifact_ref import DurableArtifactRef
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.child_execution_context_inheritance import (
    ChildExecutionContextInheritancePort,
)
from intergrax.contracts.declarative_tool_invoke_result import DeclarativeToolInvokeResult
from intergrax.contracts.delegation import delegation_topology_error
from intergrax.contracts.delegation_authority import (
    EFFECTIVE_DELEGATION_AUTHORITY_NODE_KEY,
    EFFECTIVE_PERMISSION_SCOPES_METADATA_KEY,
    REQUESTED_PERMISSION_SCOPES_METADATA_KEY,
    DelegationAuthorityError,
    EffectiveDelegationAuthority,
    ParentExecutionAuthority,
    validate_effective_delegation_metadata_assertions,
    validate_execution_authority_metadata_assertions,
)
from intergrax.contracts.execution_bound_declarative_tool_invocation import (
    ExecutionBoundDeclarativeToolInvoker,
)
from intergrax.contracts.execution_identity import (
    ActiveExecutionIdentity,
    AttemptId,
    RunId,
    peek_active_execution_identity,
    peek_active_parent_execution_id,
    require_active_execution_id,
    require_active_execution_identity,
    validate_task_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.idempotency_store import IdempotencyStore, InvocationUncertaintyError
from intergrax.contracts.orchestration_topology import (
    OrchestrationResult,
    OrchestrationSchedulingPolicy,
    OrchestrationSlotFailure,
    OrchestrationSlotId,
    OrchestrationSlotOutcome,
    OrchestrationSlotStatus,
    OrchestrationTopology,
    build_orchestration_result,
    resolve_effective_orchestration_concurrency,
    validate_orchestration_scheduling_policy,
    validate_orchestration_topology,
)
from intergrax.contracts.progress_verdict import (
    PlanningOverhead,
    ProgressAction,
    ProgressVerdict,
    ToolAttemptFact,
)
from intergrax.contracts.reasoning_failure import ReasoningFailureKind
from intergrax.contracts.resilience_policy import FailureClass, FailureResponse, ResiliencePolicy
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.contracts.validation import ValidationResult
from intergrax.knowledge.contracts.validation import JsonObject
from intergrax.runtime.architecture.multi_agent_coordination import CoordinationPattern
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.execution.active_execution_budget import (
    peek_active_remaining_run_budget,
)
from intergrax.runtime.execution.active_execution_resume import (
    peek_active_execution_resume_plan,
)
from intergrax.runtime.execution.agentic import AgentExecutor
from intergrax.runtime.execution.budget.consumption import consume_replan
from intergrax.runtime.execution.budget.models import ExecutionBudgetError, ExecutionBudgetReservationError
from intergrax.runtime.execution.child import ChildExecutionRunner
from intergrax.runtime.execution.request import ExecutionCapability, ExecutionRequest
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.governance.active_execution_authority import (
    peek_active_effective_delegation,
    require_active_execution_authority,
)
from intergrax.runtime.governance.active_governed_execution_task import (
    ActiveGovernedExecutionTask,
)
from intergrax.runtime.governance.orchestration_consequential_effect_reliability_boundary import (
    OrchestrationConsequentialEffectUncertaintyError,
)
from intergrax.runtime.hooks.hook_context import HookAction, HookContext
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.interrupts.handler import (
    GovernanceResolution,
    admitted_plan_revision,
    is_safe_stop,
    recorded_stop_reason,
)
from intergrax.runtime.long_running.checkpoint_builder import (
    apply_runtime_checkpoint_to_graph,
    record_graph_node_completion,
    resolve_task_runtime_checkpoint,
    should_skip_graph_node,
    sync_execution_tree_to_task,
)
from intergrax.runtime.long_running.execution_tree_checkpoint import (
    ExecutionCheckpointEntry,
    ExecutionCheckpointStatus,
    ExecutionTreeRecorder,
)
from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.nexus.agent_router import AgentRouter, AgentRoutingError
from intergrax.runtime.nexus.agents.agent_engine import AgentEngine
from intergrax.runtime.nexus.agents.catalog_declarative_invoker import (
    CatalogHostDeclarativeToolInvoker,
    CatalogHostPolicyBundleCarrier,
)
from intergrax.runtime.nexus.artifacts.citation import cited_reference, produced_by_attempt, read_artifact_store
from intergrax.runtime.nexus.artifacts.store_base import ArtifactStore
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetExceededError
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.context.context_distribution import ContextDistributionRefused
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.context.metadata_keys import HANDOFF_STRUCTURED_OUTPUT_PREFIX
from intergrax.runtime.nexus.context.shared_task_context import SharedArtifactRefusal, SharedArtifactRefused
from intergrax.runtime.nexus.execution.evaluator_loop_metadata import (
    current_evaluator_loop_iteration,
    evaluator_loop_spec_from_node,
    set_evaluator_loop_iteration,
)
from intergrax.runtime.nexus.execution.execution_graph import (
    GOVERNANCE_PAUSE_NODE_KEY,
    NODE_BLOCKED_METADATA_KEY,
    ExecutionGraph,
    ExecutionGraphCycleError,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_builder import plan_to_execution_graph
from intergrax.runtime.nexus.execution.orchestration_node_execution import (
    OrchestrationNodeExecutionPort,
)
from intergrax.runtime.nexus.handoff.agent_message_routing import (
    AGENT_MESSAGE_REFUSALS_NODE_KEY,
    AGENT_MESSAGES_STRUCTURED_KEY,
    route_proposed_messages,
)
from intergrax.runtime.nexus.handoff.coordinator import HandoffCoordinator
from intergrax.runtime.nexus.orchestration.non_progress import (
    PROGRESS_VERDICT_METADATA_KEY,
    observe_graph_progress,
    record_alternative,
)
from intergrax.runtime.nexus.orchestration.swarm_policy import (
    SwarmCoordinationError,
    validate_swarm_parallel_batch,
)
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    REFUSAL_STALE_REVISION,
    UNKNOWN_EFFECT_NODE_KEY,
    PlanRevisionContext,
    PlanRevisionRecord,
    apply_plan_revision,
)
from intergrax.runtime.nexus.planning.task_planner import PlanStep
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy, RetryRecord
from intergrax.runtime.nexus.validation.validation_engine import NexusValidationEngine
from intergrax.runtime.observability.qualification_runtime_trace import (
    RuntimeDiagnosticTracePort,
)
from intergrax.runtime.registry.agent_assembly_resolver import substitute_bound_errors
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.resilience.policy_resolver import resolve_failure_action
from intergrax.runtime.task.task import Task
from intergrax.runtime.task_memory.delegation_memory import TaskMemoryMetadataKey

if TYPE_CHECKING:
    from intergrax.runtime.decision_flow import DecisionFlowGate
    from intergrax.runtime.execution.authority.policy import ExecutionAuthorityPolicy
    from intergrax.runtime.execution.budget.policy import ExecutionBudgetAllocationPolicy
    from intergrax.runtime.nexus.config import RuntimeConfig

ExecuteFn = Callable[[Tier2Agent, Task, ExecutionNode], Awaitable[AgentExecutionResult]]
ValidateFn = Callable[[AgentExecutionResult, Tier2Agent, ExecutionNode], ValidationResult]
RetryCallback = Callable[[RetryRecord], Awaitable[None]]
HandoffExtra = tuple[str, AgentExecutionResult]

PayloadT = TypeVar("PayloadT")
ResultT = TypeVar("ResultT")


DECISION_REVISION_RERUN_NODE_KEY = "decision_revision_rerun"
"""Node metadata flag: host-requested re-run after a Decision revision (bypasses checkpoint skip)."""
# Task metadata: which agents each node and plan revision already used up, and who holds the role now.
ROLE_REPLACEMENT_METADATA_KEY = "role_replacement.v1"
# Node metadata: the typed reason a failed role was not handed to another agent.
ROLE_REPLACEMENT_REFUSAL_NODE_KEY = "role_replacement_refusal"
_ATTEMPT_TOOLS_NODE_KEY = "role_attempt_tools"
# Node metadata: digests of the declarative tool calls not yet read by non-progress detection.
TOOL_ATTEMPT_FACTS_NODE_KEY = "tool_attempt_facts"
# Errors of one node's own work. Independent nodes still run; the error leaves the pass afterwards.
# Every other error (governance, budget, tenant, admission, unknown) stops the pass at once.
_NODE_LOCAL_ERRORS = (
    AgentRoutingError,
    InvocationUncertaintyError,
    OrchestrationConsequentialEffectUncertaintyError,
    TimeoutError,
)


def _replaced_agents(role: dict[str, object]) -> list[str]:
    """Agents a role record names as already replaced."""
    replaced = role.get("replaced")
    return [item for item in replaced if isinstance(item, str)] if isinstance(replaced, list) else []


def _digest_or_none(payload: dict[str, object]) -> str | None:
    """Digest of a payload, or None: recording is diagnostics and never changes a call's outcome."""
    try:
        return stable_payload_hash(payload)
    except Exception:
        return None


def _take_unproductive_attempts(graph: ExecutionGraph) -> tuple[ToolAttemptFact, ...]:
    """
    Drain the recorded calls; keep those of failed nodes, each counted within its own node.

    A completed node's calls are not a loop (its result is node evidence), and a paused node is
    not charged for what it repeats after the resume.
    """
    attempts: list[ToolAttemptFact] = []
    for node in graph.nodes:
        recorded = node.metadata.pop(TOOL_ATTEMPT_FACTS_NODE_KEY, ())
        if node.status is ExecutionNodeStatus.FAILED:
            attempts.extend(
                ToolAttemptFact(**{**fact, "operation": f"{node.node_id}/{fact['operation']}"}) for fact in recorded
            )
    return tuple(attempts)


class _AttemptRecordingInvoker:
    """Declarative invoker of one node that keeps digests of each call, never its content."""

    def __init__(self, inner: ExecutionBoundDeclarativeToolInvoker, node: ExecutionNode) -> None:
        self._inner = inner
        self._node = node

    async def invoke(
        self,
        *,
        tenant_id: str,
        run_id: str,
        task_id: str,
        agent_id: str,
        tool_id: str,
        args: JsonObject,
        idempotency_key: str | None,
    ) -> DeclarativeToolInvokeResult:
        arguments_digest = _digest_or_none({"args": args})
        evidence_digest: str | None = None
        unknown = arguments_digest is None
        try:
            result = await self._inner.invoke(
                tenant_id=tenant_id,
                run_id=run_id,
                task_id=task_id,
                agent_id=agent_id,
                tool_id=tool_id,
                args=args,
                idempotency_key=idempotency_key,
            )
            # A failed or denied call, including a rejected tool review, yields no evidence.
            if result.status == "success":
                evidence_digest = _digest_or_none({"output": result.output})
                unknown = unknown or evidence_digest is None
            return result
        finally:
            # An undigestible call records nothing: unknown is not "no evidence".
            if not unknown:
                self._node.metadata.setdefault(TOOL_ATTEMPT_FACTS_NODE_KEY, []).append(
                    {"operation": tool_id, "arguments_digest": arguments_digest, "evidence_digest": evidence_digest},
                )


class _BindingAttemptRecordingInvoker(_AttemptRecordingInvoker):
    _inner: DeclarativeToolInvokerWithRunBinding

    def bind_run(
        self,
        *,
        run_id: str = "",
        task_id: str = "",
        agent_id: str = "",
        tenant_id: str = "",
        user_id: str = "",
    ) -> None:
        self._inner.bind_run(
            run_id=run_id,
            task_id=task_id,
            agent_id=agent_id,
            tenant_id=tenant_id,
            user_id=user_id,
        )


class _HostAttemptRecordingInvoker(_AttemptRecordingInvoker):
    """Keeps the host wiring that agent runtimes read from the invoker."""

    def __init__(self, inner: CatalogHostDeclarativeToolInvoker, node: ExecutionNode) -> None:
        super().__init__(inner, node)
        self.tool_invoker = inner.tool_invoker
        self.policy_bundle = inner.policy_bundle if isinstance(inner, CatalogHostPolicyBundleCarrier) else None


class _HostBindingAttemptRecordingInvoker(_HostAttemptRecordingInvoker, _BindingAttemptRecordingInvoker):
    pass


def _record_tool_attempts(
    invoker: ExecutionBoundDeclarativeToolInvoker | None,
    node: ExecutionNode,
) -> ExecutionBoundDeclarativeToolInvoker | None:
    if invoker is None:
        return None
    binds = isinstance(invoker, DeclarativeToolInvokerWithRunBinding)
    if isinstance(invoker, CatalogHostDeclarativeToolInvoker):
        return (_HostBindingAttemptRecordingInvoker if binds else _HostAttemptRecordingInvoker)(invoker, node)
    return (_BindingAttemptRecordingInvoker if binds else _AttemptRecordingInvoker)(invoker, node)


@dataclass(frozen=True, slots=True)
class _OrchestrationWorkChildRequest[PayloadT, ResultT]:
    node: ExecutionNode
    node_execution: OrchestrationNodeExecutionPort[PayloadT, ResultT]


@dataclass(frozen=True, slots=True)
class _OrchestrationWorkChildResult[ResultT]:
    outcome: OrchestrationSlotOutcome[ResultT]


class _OrchestrationWorkChildDelegate[PayloadT, ResultT]:
    __slots__ = ()

    async def execute(
        self,
        request: _OrchestrationWorkChildRequest[PayloadT, ResultT],
    ) -> _OrchestrationWorkChildResult[ResultT]:
        slot_id = request.node.orchestration_slot_id
        if slot_id is None:
            raise RuntimeError("orchestration work node missing orchestration_slot_id")
        outcome = await request.node_execution.execute_node(slot_id=slot_id)
        return _OrchestrationWorkChildResult(outcome=outcome)


@dataclass(frozen=True, slots=True)
class _GraphNodeChildRequest:
    graph: ExecutionGraph
    task: Task
    node: ExecutionNode
    prior_outputs: dict[str, AgentExecutionResult]
    runtime_ckpt: RuntimeCheckpoint | None
    plan_criteria: list[str] | None
    on_retry: RetryCallback | None
    on_node_complete: Callable[[ExecutionNode], None] | None
    root_execution_authority: ParentExecutionAuthority
    agent: Tier2Agent
    node_task: Task
    # A substitute runs the node once; it is never exchanged again inside the child.
    substitute: bool = False


@dataclass(frozen=True, slots=True)
class _GraphNodeChildResult:
    execution: AgentExecutionResult
    retries: list[RetryRecord]
    failed: bool
    cancelled: bool
    handoff_extras: list[HandoffExtra]


class _CurrentEngineAgentExecutor:
    """Agentic router delegate bound to the executor's current engine (one source for posture and execution)."""

    __slots__ = ("_owner",)

    def __init__(self, owner: GraphExecutor) -> None:
        self._owner = owner

    async def execute[InputT, OutputT, ExecutedT](
        self,
        request: ExecutionRequest[InputT, OutputT],
    ) -> ExecutedT:
        return await AgentExecutor(self._owner._engine).execute(request)  # noqa: SLF001


class _GraphNodeChildDelegate:
    __slots__ = ("_executor",)

    def __init__(self, executor: GraphExecutor) -> None:
        self._executor = executor

    async def execute(self, request: _GraphNodeChildRequest) -> _GraphNodeChildResult:
        return await self._executor._execute_node_in_child(request)


class GraphExecutor:
    """
    Executes an ExecutionGraph sequentially by batch, parallel within batch (§25, Phase C.2–C.3).
    """

    def __init__(
        self,
        registry: AgentRegistryRead,
        *,
        engine: AgentEngine | None = None,
        router: AgentRouter | None = None,
        validation_engine: AgentExecutionValidationEnginePort | None = None,
        retry_engine: RetryEngine | None = None,
        context_manager: ContextManager | None = None,
        handoff_coordinator: HandoffCoordinator | None = None,
        event_bus: RuntimeEventBus | None = None,
        middleware: MiddlewarePipeline | None = None,
        max_parallel_nodes: int | None = None,
        max_inflight_nodes: int | None = None,
        max_delegation_depth: int | None = None,
        decision_flow_gate: DecisionFlowGate[AgentExecutionResult] | None = None,
        agent_checkpoint_store: AgentCheckpointStore | None = None,
        compensation_queue_store: CompensationQueueStore | None = None,
        idempotency_store: IdempotencyStore | None = None,
        declarative_tool_invoker: ExecutionBoundDeclarativeToolInvoker | None = None,
        artifact_store: ArtifactStore | None = None,
        runtime_config: RuntimeConfig | None = None,
        execution_identity: ActiveExecutionIdentity | None = None,
        authority_policy: ExecutionAuthorityPolicy | None = None,
        budget_allocation_policy: ExecutionBudgetAllocationPolicy | None = None,
        child_context_inheritance: ChildExecutionContextInheritancePort | None = None,
    ) -> None:
        del execution_identity
        self._registry = registry
        self._agent_checkpoint_store = agent_checkpoint_store
        self._compensation_queue_store = compensation_queue_store
        self._idempotency_store = idempotency_store
        self._declarative_tool_invoker = declarative_tool_invoker
        self._runtime_config = runtime_config
        self._graph_routing_step = 0
        self._max_parallel_nodes = max_parallel_nodes
        self._max_inflight_nodes = max_inflight_nodes
        self._max_delegation_depth = max_delegation_depth
        self._inflight_semaphore: asyncio.Semaphore | None = None
        self._engine = engine or AgentEngine(
            registry,
            agent_checkpoint_store=agent_checkpoint_store,
            artifact_store=artifact_store,
        )
        self._router = router or AgentRouter(registry, production_mode=False, event_bus=event_bus)
        self._validation_engine = validation_engine or NexusValidationEngine()
        self._retry_engine = retry_engine or RetryEngine(
            registry,
            middleware=middleware,
            production_mode=self._router.production_mode,
        )
        self._context_manager = context_manager or ContextManager(event_bus=event_bus)
        self._handoff = handoff_coordinator or HandoffCoordinator(
            registry,
            production_mode=self._router.production_mode,
        )
        if self._router.production_mode:
            from intergrax.runtime.nexus.posture_contract import require_production_collaborator

            for role, supplied in (("retry engine", retry_engine), ("handoff coordinator", handoff_coordinator)):
                if supplied is not None:
                    require_production_collaborator("GraphExecutor", role, supplied)
        self._event_bus = event_bus
        self._artifact_store = artifact_store
        self._middleware = middleware or MiddlewarePipeline()
        self._decision_flow_gate = decision_flow_gate
        self._child_runner = ChildExecutionRunner[
            _GraphNodeChildRequest,
            _GraphNodeChildResult,
        ](
            authority_policy=authority_policy,
            budget_policy=budget_allocation_policy,
            child_context_inheritance=child_context_inheritance,
        )
        self.child_context_inheritance = child_context_inheritance
        self._execution_tree_recorder: ExecutionTreeRecorder | None = None
        self._graph_node_child_delegate = _GraphNodeChildDelegate(self)
        self._strategy_router = StrategyExecutionRouter(
            agent_executor=_CurrentEngineAgentExecutor(self),
        )
        self._runtime_diagnostic_trace_port: RuntimeDiagnosticTracePort | None = None
        # The goal revision of the last ``execute``, also used by a node revision rerun of that run.
        # Without one no agent message is admitted.
        self._current_goal_ref: Callable[[], GoalRevisionRef | None] | None = None

    @property
    def max_parallel_nodes(self) -> int | None:
        """Read-only: the parallel node limit this scheduler applies (None: engine default)."""
        return self._max_parallel_nodes

    @property
    def production_mode(self) -> bool:
        """Effective posture: true only when ``posture_gaps`` is empty (every role declares production)."""
        return not self.posture_gaps

    @property
    def posture_gaps(self) -> tuple[str, ...]:
        """Roles that keep this executor from reporting production (empty when it is production).

        Covers everything the executor executes with: router, retry engine, handoff, agent engine, the UAEP executor
        the engine uses, and the context manager.
        """
        from intergrax.runtime.nexus.posture_contract import posture_gaps, uaep_executor_of

        return posture_gaps(
            self._router,
            {
                "retry engine": self._retry_engine,
                "handoff coordinator": self._handoff,
                "agent engine": self._engine,
                "UAEP executor": uaep_executor_of(self._engine),
                "context manager": self._context_manager,
            },
        )

    @property
    def execution_identity(self) -> ActiveExecutionIdentity:
        return ActiveExecutionIdentity()

    @property
    def execution_attempt_id(self) -> AttemptId | None:
        bound = peek_active_execution_identity()
        return bound[1] if bound is not None else None

    def sync_execution_tree_into_task(self, task: Task) -> None:
        if self._execution_tree_recorder is not None:
            sync_execution_tree_to_task(task, self._execution_tree_recorder)

    def _require_run_id(self) -> RunId:
        run_id, _ = require_active_execution_identity()
        return run_id

    def _runtime_event_for_task(self, task: Task, **kwargs: object) -> RuntimeEvent:
        from intergrax.runtime.events.runtime_event_identity import (
            runtime_event_identity_kwargs,
        )

        return RuntimeEvent(
            tenant_id=task.tenant_id,
            correlation_id=task.task_id,
            **runtime_event_identity_kwargs(task_id=task.task_id),
            **kwargs,
        )

    def set_retry_policy(self, policy: RetryPolicy) -> None:
        from intergrax.runtime.nexus.posture_contract import declared_production_mode

        posture = declared_production_mode(self._retry_engine)
        if not isinstance(posture, bool):
            raise TypeError(
                f"set_retry_policy needs a retry engine that declares production_mode as a bool; "
                f"{type(self._retry_engine).__name__} declares {posture!r}. Use a RetryEngine.",
            )
        self._retry_engine = RetryEngine(
            self._registry,
            policy=policy,
            middleware=self._middleware,
            production_mode=posture,
        )

    def _resolve_historical_checkpoint_entry(
        self,
        graph_node_id: str,
        runtime_ckpt: RuntimeCheckpoint | None,
    ) -> ExecutionCheckpointEntry | None:
        resume_binding = peek_active_execution_resume_plan()
        if resume_binding is not None:
            historical_entry = resume_binding.plan.historical_by_graph_node_id.get(
                graph_node_id,
            )
            if historical_entry is not None:
                return historical_entry
        if runtime_ckpt is None:
            return None
        return runtime_ckpt.execution_tree.entry_by_graph_node_id(graph_node_id)

    def apply_validation_engine(
        self,
        validation_engine: AgentExecutionValidationEnginePort,
    ) -> None:
        """Replace the active graph validation engine."""
        self._validation_engine = validation_engine

    def apply_decision_flow_gate(
        self,
        gate: DecisionFlowGate[AgentExecutionResult] | None,
    ) -> None:
        """Attach or clear the reusable Decision flow authority gate."""
        self._decision_flow_gate = gate

    def peek_decision_flow_gate(
        self,
    ) -> DecisionFlowGate[AgentExecutionResult] | None:
        """Return wired Decision flow gate when application decision wiring is active."""
        return self._decision_flow_gate

    def _decision_authority_active(self) -> bool:
        return self._decision_flow_gate is not None

    async def execute(
        self,
        graph: ExecutionGraph,
        task: Task,
        *,
        plan_criteria: list[str] | None = None,
        on_retry: RetryCallback | None = None,
        on_node_start: Callable[[ExecutionNode], None] | None = None,
        on_node_complete: Callable[[ExecutionNode], None] | None = None,
        on_plan_revised: Callable[[ExecutionGraph], Awaitable[None]] | None = None,
        runtime_diagnostic_trace_port: RuntimeDiagnosticTracePort | None = None,
        current_goal_ref: Callable[[], GoalRevisionRef | None] | None = None,
    ) -> tuple[list[AgentExecutionResult], list[RetryRecord], ExecutionGraph, bool]:
        """
        Run ``graph``. Calling again with the same instance runs only what holds no result or pause.

        ``on_plan_revised`` is awaited right after a plan revision changed the graph, before any
        further node starts, so the caller can make the revision durable.
        """
        previous_port = self._runtime_diagnostic_trace_port
        self._runtime_diagnostic_trace_port = runtime_diagnostic_trace_port
        self._current_goal_ref = current_goal_ref
        try:
            return await self._execute_graph(
                graph,
                task,
                plan_criteria=plan_criteria,
                on_retry=on_retry,
                on_node_start=on_node_start,
                on_node_complete=on_node_complete,
                on_plan_revised=on_plan_revised,
            )
        finally:
            self._runtime_diagnostic_trace_port = previous_port

    async def execute_node_revision(
        self,
        graph: ExecutionGraph,
        task: Task,
        node: ExecutionNode,
        *,
        plan_criteria: list[str] | None = None,
        on_retry: RetryCallback | None = None,
        on_node_start: Callable[[ExecutionNode], None] | None = None,
        on_node_complete: Callable[[ExecutionNode], None] | None = None,
        runtime_diagnostic_trace_port: RuntimeDiagnosticTracePort | None = None,
    ) -> tuple[list[AgentExecutionResult], list[RetryRecord], ExecutionGraph, bool]:
        """Re-execute only ``node`` for a Decision revision.

        Upstream outputs are seeded from the graph's recorded node results and the
        active execution-tree recorder from the first pass is kept (no graph reset).
        """
        if self._execution_tree_recorder is None:
            raise RuntimeError("execution tree recorder required for node revision")
        previous_port = self._runtime_diagnostic_trace_port
        self._runtime_diagnostic_trace_port = runtime_diagnostic_trace_port
        try:
            prior_outputs: dict[str, AgentExecutionResult] = {
                other.node_id: other.execution_result
                for other in graph.nodes
                if other is not node and other.execution_result is not None
            }
            runtime_ckpt = resolve_task_runtime_checkpoint(task)
            root_execution_authority = require_active_execution_authority()
            node.metadata[DECISION_REVISION_RERUN_NODE_KEY] = True
            node.status = ExecutionNodeStatus.PENDING
            node.execution_result = None
            if CancellationCoordinator.is_requested(task.metadata):
                return [], [], graph, True
            execution, retries, failed, cancelled, handoff_extras = await self._execute_node(
                graph,
                task,
                node,
                prior_outputs,
                runtime_ckpt=runtime_ckpt,
                plan_criteria=plan_criteria,
                on_retry=on_retry,
                on_node_start=on_node_start,
                on_node_complete=on_node_complete,
                root_execution_authority=root_execution_authority,
            )
            if cancelled:
                CancellationCoordinator.mark_pending_graph_nodes_cancelled(graph)
                return [], list(retries), graph, True
            executions = [execution, *(extra for _node_id, extra in handoff_extras)]
            return executions, list(retries), graph, False
        finally:
            node.metadata.pop(DECISION_REVISION_RERUN_NODE_KEY, None)
            self._runtime_diagnostic_trace_port = previous_port

    async def _execute_graph(
        self,
        graph: ExecutionGraph,
        task: Task,
        *,
        plan_criteria: list[str] | None = None,
        on_retry: RetryCallback | None = None,
        on_node_start: Callable[[ExecutionNode], None] | None = None,
        on_node_complete: Callable[[ExecutionNode], None] | None = None,
        on_plan_revised: Callable[[ExecutionGraph], Awaitable[None]] | None = None,
    ) -> tuple[list[AgentExecutionResult], list[RetryRecord], ExecutionGraph, bool]:
        prior_outputs: dict[str, AgentExecutionResult] = {}
        all_executions: list[AgentExecutionResult] = []
        all_retries: list[RetryRecord] = []

        active_run_id, active_attempt_id = require_active_execution_identity()
        runtime_ckpt = resolve_task_runtime_checkpoint(task)
        # Taken before the checkpoint is applied: it rebuilds results from summaries and drops pauses.
        held = [
            (node, node.status, held_result)
            for node in graph.nodes
            if (held_result := node.execution_result) is not None and graph.holds(node)
        ]
        if runtime_ckpt is not None:
            runtime_ckpt.validate_canonical()
            restore_error = self._restore_checkpoint_topology(graph, task, runtime_ckpt)
            if restore_error is not None:
                refused = AgentExecutionResult(
                    agent_id="",
                    run_id=self._require_run_id(),
                    status=AgentExecutionStatus.FAILED,
                    summary="",
                    errors=[restore_error],
                )
                return [refused], [], graph, False
            apply_runtime_checkpoint_to_graph(
                graph,
                runtime_ckpt,
                prior_outputs,
                run_id=active_run_id,
            )
            resume_binding = peek_active_execution_resume_plan()
            if resume_binding is not None:
                for graph_node in graph.nodes:
                    if graph_node.node_id in resume_binding.plan.resume_graph_node_ids:
                        graph_node.status = ExecutionNodeStatus.PENDING
                        graph_node.execution_result = None
                        prior_outputs.pop(graph_node.node_id, None)
            for graph_node in graph.nodes:
                # An invalidated node runs again and links to its earlier execution.
                if graph_node.node_id in runtime_ckpt.invalidated_nodes and graph_node.execution_result is None:
                    graph_node.metadata[DECISION_REVISION_RERUN_NODE_KEY] = True
            self._execution_tree_recorder = ExecutionTreeRecorder.from_snapshot(runtime_ckpt.execution_tree)
        else:
            self._execution_tree_recorder = ExecutionTreeRecorder.start_root(
                task_id=validate_task_id(task.task_id),
                run_id=active_run_id,
                attempt_id=active_attempt_id,
                root_execution_id=require_active_execution_id(),
            )

        for node, status, result in held:
            node.status = status
            node.execution_result = result
            if node.has_current_result:
                prior_outputs[node.node_id] = result
            else:
                prior_outputs.pop(node.node_id, None)

        try:
            graph.batches()
        except ExecutionGraphCycleError as exc:
            failed = AgentExecutionResult(
                agent_id="",
                run_id=self._require_run_id(),
                status=AgentExecutionStatus.FAILED,
                summary="",
                errors=[str(exc)],
            )
            return [failed], [], graph, False

        require_active_execution_identity()
        require_active_execution_id()
        root_execution_authority = require_active_execution_authority()
        authority_assertion_error = validate_execution_authority_metadata_assertions(
            task.metadata,
            root_execution_authority,
        )
        if authority_assertion_error is not None:
            failed = AgentExecutionResult(
                agent_id="",
                run_id=self._require_run_id(),
                status=AgentExecutionStatus.FAILED,
                summary="",
                errors=[authority_assertion_error],
            )
            return [failed], [], graph, False

        return await self._execute_graph_batches(
            graph,
            task,
            prior_outputs=prior_outputs,
            all_executions=all_executions,
            all_retries=all_retries,
            runtime_ckpt=runtime_ckpt,
            plan_criteria=plan_criteria,
            on_retry=on_retry,
            on_node_start=on_node_start,
            on_node_complete=on_node_complete,
            on_plan_revised=on_plan_revised,
            root_execution_authority=root_execution_authority,
        )

    def _restore_checkpoint_topology(
        self,
        graph: ExecutionGraph,
        task: Task,
        runtime_ckpt: RuntimeCheckpoint,
    ) -> str | None:
        """
        Bring ``graph`` to the topology the checkpoint was written for; return why it cannot be.

        A later plan revision rebuilds the nodes from the accepted plan and restores the revision
        history. Handoff nodes added at run time come back from the snapshot, so they can run.
        A graph of another plan is left unchanged.
        """
        snapshot = runtime_ckpt.graph_snapshot
        if not snapshot or snapshot.get("graph_id") != graph.graph_id:
            return None
        stored = ExecutionGraph.model_validate(snapshot)
        revision = max(stored.plan_revision, runtime_ckpt.plan_revision or 0)
        if revision > graph.plan_revision:
            context = PlanRevisionContext.from_metadata(task.metadata.get(PLAN_REVISION_CONTEXT_METADATA_KEY))
            if context is None or context.plan.plan_id != graph.graph_id or context.plan.revision != revision:
                return f"accepted plan revision {revision} of the checkpoint cannot be rebuilt"
            graph.nodes = plan_to_execution_graph(context.plan).nodes
            graph.plan_revision = revision
        # Append-only history: every restore path keeps it, whichever revision wrote the snapshot.
        if len(stored.superseded_results) > len(graph.superseded_results):
            graph.superseded_results = stored.superseded_results
        if stored.plan_revision != graph.plan_revision:
            # Written before a later revision: a node it dropped must not come back.
            return None
        present = {node.node_id for node in graph.nodes}
        for node in stored.nodes:
            if (
                node.node_id not in present
                and "handoff_id" in node.metadata
                and all(dependency in present for dependency in node.depends_on)
            ):
                node.metadata.pop(GOVERNANCE_PAUSE_NODE_KEY, None)
                node.metadata.pop(TOOL_ATTEMPT_FACTS_NODE_KEY, None)
                node.status = ExecutionNodeStatus.PENDING
                node.execution_result = None
                graph.nodes.append(node)
                present.add(node.node_id)
        return None

    async def _execute_graph_batches(
        self,
        graph: ExecutionGraph,
        task: Task,
        *,
        prior_outputs: dict[str, AgentExecutionResult],
        all_executions: list[AgentExecutionResult],
        all_retries: list[RetryRecord],
        runtime_ckpt: RuntimeCheckpoint | None,
        plan_criteria: list[str] | None,
        on_retry: RetryCallback | None,
        on_node_start: Callable[[ExecutionNode], None] | None,
        on_node_complete: Callable[[ExecutionNode], None] | None,
        on_plan_revised: Callable[[ExecutionGraph], Awaitable[None]] | None,
        root_execution_authority: ParentExecutionAuthority,
    ) -> tuple[list[AgentExecutionResult], list[RetryRecord], ExecutionGraph, bool]:
        if graph.stopped_reason is not None:
            # A retry of a stopped run observes nothing again and runs nothing.
            all_executions.extend(
                result for node in graph.nodes if (result := node.execution_result) is not None and graph.holds(node)
            )
            self._stop_for_non_progress(graph, graph.stopped_reason, all_executions=all_executions)
            return all_executions, all_retries, graph, False
        self._reopen_after_stop(task)

        batches = graph.batches()
        position = 0
        # Nodes that paused in this pass stay paused; everything independent of them continues.
        paused: set[str] = set()
        pending_only = False
        # Node-local errors held back until no independent work is left to run.
        deferred: list[BaseException] = []
        while position < len(batches):
            batch = batches[position]
            position += 1
            if CancellationCoordinator.is_requested(task.metadata):
                CancellationCoordinator.mark_pending_graph_nodes_cancelled(graph)
                return all_executions, all_retries, graph, True

            # A node that already ran here is not run again; its result is reported once.
            for node in batch:
                result = node.execution_result
                if result is None or not graph.holds(node):
                    continue
                if node.has_current_result:
                    prior_outputs[node.node_id] = result
                else:
                    paused.add(node.node_id)
                if all(known is not result for known in all_executions):
                    all_executions.append(result)
            # Requests of these results were handled when they were produced; only new runs count.
            requests: list[AgentExecutionResult] = []

            # A node starts only when every dependency has a current result.
            ready = [
                node
                for node in batch
                if node.node_id not in paused
                and not graph.holds(node)
                and (not pending_only or node.status is ExecutionNodeStatus.PENDING)
                and not graph.mark_blocked(node)
            ]
            results: list[tuple[AgentExecutionResult, list[RetryRecord], bool, bool, list[HandoffExtra]]] = []
            if (
                ready
                and len(batch) > 1
                and task.metadata.get("coordination_pattern") == CoordinationPattern.SWARM.value
            ):
                try:
                    # The planned level is validated: blocked branches do not shrink the swarm plan.
                    validate_swarm_parallel_batch(len(batch))
                except SwarmCoordinationError as exc:
                    refused = AgentExecutionResult(
                        agent_id="",
                        run_id=self._require_run_id(),
                        status=AgentExecutionStatus.FAILED,
                        summary="",
                        errors=[str(exc)],
                    )
                    for node in ready:
                        node.status = ExecutionNodeStatus.FAILED
                        node.execution_result = refused
                    all_executions.append(refused)
                    continue

            if len(ready) == 1:
                try:
                    results = [
                        await self._execute_admitted_node(
                            graph,
                            task,
                            ready[0],
                            prior_outputs,
                            runtime_ckpt=runtime_ckpt,
                            plan_criteria=plan_criteria,
                            on_retry=on_retry,
                            on_node_start=on_node_start,
                            on_node_complete=on_node_complete,
                            root_execution_authority=root_execution_authority,
                        )
                    ]
                except _NODE_LOCAL_ERRORS as exc:
                    # A completed node whose follow-up failed keeps its result.
                    if ready[0].status is ExecutionNodeStatus.COMPLETED:
                        raise
                    results = [self._set_aside(ready[0], exc, deferred, on_node_complete)]
            elif ready:
                results = await self._execute_parallel_batch(
                    ready,
                    graph=graph,
                    task=task,
                    prior_outputs=prior_outputs,
                    runtime_ckpt=runtime_ckpt,
                    plan_criteria=plan_criteria,
                    on_retry=on_retry,
                    on_node_start=on_node_start,
                    on_node_complete=on_node_complete,
                    root_execution_authority=root_execution_authority,
                    deferred=deferred,
                )

            cancelled_batch = False
            reported = len(all_executions)
            for _execution, retries, _failed, cancelled, handoff_extras in results:
                all_retries.extend(retries)
                cancelled_batch = cancelled_batch or cancelled
                for node_id, extra_execution in handoff_extras:
                    all_executions.append(extra_execution)
                    requests.append(extra_execution)
                    graph.hold(node_id)
                    if extra_execution.status is AgentExecutionStatus.NEEDS_INPUT:
                        paused.add(node_id)
                    else:
                        prior_outputs[node_id] = extra_execution
            if cancelled_batch:
                CancellationCoordinator.mark_pending_graph_nodes_cancelled(graph)
                return all_executions, all_retries, graph, True
            # One result per node; only a current result feeds dependents.
            for node, (execution, *_rest) in zip(ready, results, strict=True):
                all_executions.append(execution)
                requests.append(execution)
                if node.has_current_result:
                    prior_outputs[node.node_id] = execution
                    graph.hold(node.node_id)
                elif execution.status is AgentExecutionStatus.NEEDS_INPUT:
                    paused.add(node.node_id)
                    graph.hold(node.node_id)

            # A sole node is reported before the follow-ups it handed off to.
            if len(batch) == 1 and results:
                own = results[0][0]
                all_executions[reported:] = sorted(all_executions[reported:], key=lambda item: item is not own)
                requests.sort(key=lambda item: item is not own)
                for node_id, _extra in results[0][4]:
                    if node_id in prior_outputs:
                        prior_outputs[node_id] = prior_outputs.pop(node_id)

            # The batch has settled, so no node of this run is active while a revision applies.
            revised = await self._apply_plan_revisions(
                graph,
                task,
                requests=requests,
                all_executions=all_executions,
                prior_outputs=prior_outputs,
            )
            stop_reason = self._observe_progress(graph, task, requests=requests)
            if revised and on_plan_revised is not None:
                await on_plan_revised(graph)
            if stop_reason is not None and self._stop_for_non_progress(
                graph, stop_reason, all_executions=all_executions
            ):
                if deferred:
                    raise deferred[0]
                return all_executions, all_retries, graph, False
            if revised:
                batches = graph.batches()
                position = 0
                pending_only = True

        if deferred:
            raise deferred[0]
        # The caller reads the last execution to detect a pause: independent work must not hide it.
        all_executions.sort(key=lambda result: result.status is AgentExecutionStatus.NEEDS_INPUT)
        return all_executions, all_retries, graph, False

    def _observe_progress(
        self,
        graph: ExecutionGraph,
        task: Task,
        *,
        requests: list[AgentExecutionResult],
    ) -> str | None:
        """
        Assess the facts of one settled batch once; return the reason when the run has to stop.

        A batch in which nothing ran, or everything only paused for a human, is no observation.
        The executor holds no criterion projection or operation states. Tool attempts are the
        digests of declarative calls made by nodes that failed since the previous observation.
        """
        # Drained before the early returns, so calls made before a pause are not carried over.
        tool_attempts = _take_unproductive_attempts(graph)
        if CancellationCoordinator.is_requested(task.metadata):
            return None
        if all(result.status is AgentExecutionStatus.NEEDS_INPUT for result in requests):
            return None
        verdict = observe_graph_progress(
            task.metadata,
            graph,
            goal_completion=None,
            tool_attempts=tool_attempts,
            running_operations=(),
        )
        if verdict is None:
            return None
        if verdict.action is ProgressAction.ALTERNATIVE:
            try:
                consume_replan()
            except (ExecutionBudgetError, BudgetExceededError):
                verdict = replace(
                    verdict,
                    action=ProgressAction.STOP,
                    reason=f"{verdict.reason}; stop=replan_budget_exhausted",
                )
                task.metadata[PROGRESS_VERDICT_METADATA_KEY] = verdict.to_metadata()
            else:
                record_alternative(task.metadata, verdict)
                for node in graph.nodes:
                    if node.status is ExecutionNodeStatus.PENDING and not graph.holds(node):
                        node.metadata["replan_feedback"] = [verdict.reason]
        task.sync_metadata()
        return verdict.reason if verdict.action is ProgressAction.STOP else None

    def _reopen_after_stop(self, task: Task) -> None:
        """
        A stored stop does not block a resume: the human input behind it is a new fact.

        The observation window restarts at the stop, so the same repetition stops the run again.
        """
        stored = task.metadata.get(PROGRESS_VERDICT_METADATA_KEY)
        if not isinstance(stored, dict) or stored.get("action") != ProgressAction.STOP.value:
            return
        record_alternative(
            task.metadata,
            ProgressVerdict(
                action=ProgressAction.STOP,
                planning=PlanningOverhead(planning_attempts=None, revisions=0, planning_latency_ms=None),
                repeated_element=stored.get("repeated_element"),
            ),
        )
        task.metadata.pop(PROGRESS_VERDICT_METADATA_KEY)
        task.sync_metadata()

    def _stop_for_non_progress(
        self,
        graph: ExecutionGraph,
        reason: str,
        *,
        all_executions: list[AgentExecutionResult],
    ) -> bool:
        """
        Fail the nodes that could start next; return whether there were any.

        Completed, paused and blocked nodes are never touched. With nothing left to start no node
        changes: the graph ends on its own facts (finished, failed or waiting for a human).
        """
        failed: list[ExecutionNode] = []
        for batch in graph.batches():
            for node in batch:
                if (
                    node.status is ExecutionNodeStatus.PENDING
                    and not graph.holds(node)
                    and not graph.mark_blocked(node)
                ):
                    node.status = ExecutionNodeStatus.FAILED
                    failed.append(node)
        if any(node.status is ExecutionNodeStatus.FAILED for node in graph.nodes):
            graph.stop(reason)
        if not failed:
            return False
        stopped = AgentExecutionResult(
            agent_id=failed[0].agent_id or "",
            run_id=self._require_run_id(),
            status=AgentExecutionStatus.FAILED,
            summary="",
            errors=[reason],
        )
        for node in failed:
            node.execution_result = stopped
            node.metadata["node_validation_errors"] = [reason]
        # Last, so that a pause earlier in the pass does not turn the stopped run into a waiting one.
        all_executions.append(stopped)
        return True

    async def _apply_plan_revisions(
        self,
        graph: ExecutionGraph,
        task: Task,
        *,
        requests: list[AgentExecutionResult],
        all_executions: list[AgentExecutionResult],
        prior_outputs: dict[str, AgentExecutionResult],
    ) -> bool:
        """
        Apply the plan revisions the settled executions requested; return whether the graph changed.

        The replan budget was charged once when the decision was admitted (UAEP executor); nothing
        is charged here. Requests apply in order, so a second one against the same parent is stale.
        """
        changed = False
        # Only nodes that completed in this pass: a restored result must not replay its request.
        completed = {
            id(node.execution_result): node
            for node in graph.nodes
            if node.status is ExecutionNodeStatus.COMPLETED and node.execution_result is not None
        }
        for execution in list(requests):
            node = completed.get(id(execution))
            delta = None if node is None else admitted_plan_revision(execution)
            if node is None or delta is None or CancellationCoordinator.is_requested(task.metadata):
                continue
            application, accepted = apply_plan_revision(
                graph,
                PlanRevisionContext.from_metadata(task.metadata.get(PLAN_REVISION_CONTEXT_METADATA_KEY)),
                delta,
                registry=self._registry,
                requested_by=execution.agent_id,
                remaining_budget=peek_active_remaining_run_budget(),
            )
            record = application.record
            if accepted is not None:
                changed = True
                task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = accepted.to_metadata()
                task.sync_metadata()
                superseded = {id(result) for result in application.superseded}
                all_executions[:] = [result for result in all_executions if id(result) not in superseded]
                for node_id in (*record.invalidated, *record.removed):
                    prior_outputs.pop(node_id, None)
                self._context_manager.withdraw_node_outputs(
                    task,
                    node_ids=(*record.invalidated, *record.removed),
                    reason="plan_revision",
                )
                for revised_node in graph.nodes:
                    if revised_node.node_id in record.invalidated:
                        # Same path as a Decision revision: run again and link to the earlier execution.
                        revised_node.metadata[DECISION_REVISION_RERUN_NODE_KEY] = True
            await self._emit_plan_revision_event(task, node.node_id, execution, record, len(graph.nodes))
        return changed

    async def _emit_plan_revision_event(
        self,
        task: Task,
        node_id: str,
        execution: AgentExecutionResult,
        record: PlanRevisionRecord,
        step_count: int,
    ) -> None:
        if self._event_bus is None:
            return
        payload: dict[str, object] = {
            **record.model_dump(mode="json"),
            "step_count": step_count,
            "message": "plan revision applied" if record.applied else "plan revision refused",
            "decision_type": execution.agent_decision.type.value if execution.agent_decision else "",
            "replans_charged": 1,
            "charged_at": "decision_admission",
            "cognition_feedback": execution.agent_decision.payload.get("cognition_feedback.v1")
            if execution.agent_decision
            else None,
        }
        if REFUSAL_STALE_REVISION in record.refusals:
            payload["reasoning_failure_kind"] = ReasoningFailureKind.PLANNER_STALE_REVISION.value
        await self._event_bus.publish(
            self._runtime_event_for_task(
                task,
                node_id=node_id,
                agent_id=execution.agent_id,
                event_type=RuntimeEventType.PLAN_UPDATED,
                phase=ExecutionPhase.PLANNING,
                payload=payload,
            )
        )

    async def _execute_parallel_batch(
        self,
        batch: list[ExecutionNode],
        *,
        graph: ExecutionGraph,
        task: Task,
        prior_outputs: dict[str, AgentExecutionResult],
        runtime_ckpt: RuntimeCheckpoint | None,
        plan_criteria: list[str] | None,
        on_retry: RetryCallback | None,
        on_node_start: Callable[[ExecutionNode], None] | None,
        on_node_complete: Callable[[ExecutionNode], None] | None,
        root_execution_authority: ParentExecutionAuthority,
        deferred: list[BaseException],
    ) -> list[
        tuple[
            AgentExecutionResult,
            list[RetryRecord],
            bool,
            bool,
            list[HandoffExtra],
        ]
    ]:
        limit = self._max_parallel_nodes
        # Nodes beyond the limit wait on the semaphore and start in batch order.
        semaphore = asyncio.Semaphore(len(batch) if limit is None else limit)

        async def _run_node(
            node: ExecutionNode,
        ) -> tuple[
            AgentExecutionResult,
            list[RetryRecord],
            bool,
            bool,
            list[HandoffExtra],
        ]:
            async with semaphore:
                return await self._execute_admitted_node(
                    graph,
                    task,
                    node,
                    prior_outputs,
                    runtime_ckpt=runtime_ckpt,
                    plan_criteria=plan_criteria,
                    on_retry=on_retry,
                    on_node_start=on_node_start,
                    on_node_complete=on_node_complete,
                    root_execution_authority=root_execution_authority,
                )

        # Every sibling settles (and releases its reservation) before an error leaves the batch.
        settled = await asyncio.gather(*[_run_node(node) for node in batch], return_exceptions=True)
        for node, outcome in zip(batch, settled, strict=True):
            if isinstance(outcome, BaseException) and (
                not isinstance(outcome, _NODE_LOCAL_ERRORS) or node.status is ExecutionNodeStatus.COMPLETED
            ):
                raise outcome
        return [
            self._set_aside(node, outcome, deferred, on_node_complete)
            if isinstance(outcome, BaseException)
            else outcome
            for node, outcome in zip(batch, settled, strict=True)
        ]

    def _set_aside(
        self,
        node: ExecutionNode,
        error: BaseException,
        deferred: list[BaseException],
        on_node_complete: Callable[[ExecutionNode], None] | None,
    ) -> tuple[AgentExecutionResult, list[RetryRecord], bool, bool, list[HandoffExtra]]:
        """Fail ``node`` for its own error, so its dependents block and the rest of the graph runs."""
        deferred.append(error)
        failed = AgentExecutionResult(
            agent_id=node.agent_id or "",
            run_id=self._require_run_id(),
            status=AgentExecutionStatus.FAILED,
            summary="",
            errors=[str(error)],
        )
        node.execution_result = failed
        node.status = ExecutionNodeStatus.FAILED
        node.metadata["node_validation_errors"] = [str(error)]
        # Routing fails before an agent runs; any other error may leave a tool effect open.
        if not isinstance(error, AgentRoutingError) or node.metadata.get(_ATTEMPT_TOOLS_NODE_KEY):
            node.metadata[UNKNOWN_EFFECT_NODE_KEY] = True
        if on_node_complete is not None:
            on_node_complete(node)
        return failed, [], True, False, []

    async def _execute_admitted_node(
        self,
        graph: ExecutionGraph,
        task: Task,
        node: ExecutionNode,
        prior_outputs: dict[str, AgentExecutionResult],
        *,
        runtime_ckpt: RuntimeCheckpoint | None,
        plan_criteria: list[str] | None,
        on_retry: RetryCallback | None,
        on_node_start: Callable[[ExecutionNode], None] | None,
        on_node_complete: Callable[[ExecutionNode], None] | None,
        root_execution_authority: ParentExecutionAuthority,
    ) -> tuple[AgentExecutionResult, list[RetryRecord], bool, bool, list[HandoffExtra]]:
        """Run one scheduled node under the engine-wide in-flight limit, when one is set."""
        if self._inflight_semaphore is None and self._max_inflight_nodes is not None:
            self._inflight_semaphore = asyncio.Semaphore(self._max_inflight_nodes)
        inflight = self._inflight_semaphore
        if inflight is None:
            return await self._execute_node(
                graph,
                task,
                node,
                prior_outputs,
                runtime_ckpt=runtime_ckpt,
                plan_criteria=plan_criteria,
                on_retry=on_retry,
                on_node_start=on_node_start,
                on_node_complete=on_node_complete,
                root_execution_authority=root_execution_authority,
            )
        if inflight.locked():
            await self._emit_backpressure(task, node.node_id)
        async with inflight:
            return await self._execute_node(
                graph,
                task,
                node,
                prior_outputs,
                runtime_ckpt=runtime_ckpt,
                plan_criteria=plan_criteria,
                on_retry=on_retry,
                on_node_start=on_node_start,
                on_node_complete=on_node_complete,
                root_execution_authority=root_execution_authority,
            )

    async def _execute_node(
        self,
        graph: ExecutionGraph,
        task: Task,
        node: ExecutionNode,
        prior_outputs: dict[str, AgentExecutionResult],
        *,
        runtime_ckpt: RuntimeCheckpoint | None = None,
        plan_criteria: list[str] | None,
        on_retry: RetryCallback | None,
        on_node_start: Callable[[ExecutionNode], None] | None,
        on_node_complete: Callable[[ExecutionNode], None] | None,
        root_execution_authority: ParentExecutionAuthority,
    ) -> tuple[AgentExecutionResult, list[RetryRecord], bool, bool, list[HandoffExtra]]:
        role = self._role_record(task, graph, node)
        restored = prior_outputs.get(node.node_id)
        if restored is not None and restored.agent_id in _replaced_agents(role):
            # A late result of a replaced agent is stale: it never completes the node.
            del prior_outputs[node.node_id]
            node.metadata["stale_result_refused"] = restored.agent_id
        if not node.metadata.get(DECISION_REVISION_RERUN_NODE_KEY) and should_skip_graph_node(
            node,
            checkpoint=runtime_ckpt,
            prior_outputs=prior_outputs,
        ):
            execution = prior_outputs[node.node_id]
            node.execution_result = execution
            node.status = ExecutionNodeStatus.SKIPPED
            if on_node_complete is not None:
                on_node_complete(node)
            return execution, [], False, False, []

        if CancellationCoordinator.is_requested(task.metadata):
            node.status = ExecutionNodeStatus.SKIPPED
            node.metadata["cancelled"] = True
            if on_node_complete is not None:
                on_node_complete(node)
            return (
                AgentExecutionResult(
                    agent_id=node.agent_id or "",
                    run_id=self._require_run_id(),
                    status=AgentExecutionStatus.FAILED,
                    summary="",
                    errors=["task_cancelled"],
                ),
                [],
                False,
                True,
                [],
            )

        node.status = ExecutionNodeStatus.RUNNING
        if on_node_start is not None:
            on_node_start(node)

        from intergrax.runtime.nexus.context.routing_snapshot_sync import sync_routing_for_graph_task

        sync_routing_for_graph_task(
            task,
            step_index=self._graph_routing_step,
            runtime_config=self._runtime_config,
        )
        self._graph_routing_step += 1

        delegation_error = self._validate_delegation_constraints(
            graph,
            node,
            root_execution_authority=root_execution_authority,
        )
        if delegation_error is not None:
            failed = AgentExecutionResult(
                agent_id=node.agent_id or "",
                run_id=self._require_run_id(),
                status=AgentExecutionStatus.FAILED,
                summary="",
                errors=[delegation_error],
            )
            node.execution_result = failed
            node.status = ExecutionNodeStatus.FAILED
            if on_node_complete is not None:
                on_node_complete(node)
            return failed, [], True, False, []

        accepted_goal, plan_step = self._context_plan_inputs(task, node)
        try:
            bundle = await self._context_manager.build_agent_context_async(
                task,
                node,
                prior_outputs,
                accepted_revision=task.accepted_goal_ref,
                accepted_goal=accepted_goal,
                plan_step=plan_step,
            )
        except ContextDistributionRefused as exc:
            failed = self._context_refused(node, exc)
            if on_node_complete is not None:
                on_node_complete(node)
            return failed, [], True, False, []
        node_task = self._context_manager.apply_to_task(task, bundle)
        holder = role.get("current")
        if holder or node.agent_id:
            node_task = node_task.model_copy(update={"agent_id": holder or node.agent_id})

        if node.capability:
            node_task = node_task.model_copy(
                update={
                    "context": node_task.context.model_copy(update={"capability": node.capability}),
                }
            )

        selection_ctx = HookContext(
            task_id=task.task_id,
            run_id=self._require_run_id(),
            node_id=node.node_id,
            agent_id=node.agent_id,
            phase=ExecutionPhase.AGENT_SELECTION,
            runtime_state={"capability": node.capability or task.context.capability},
        )
        before_selection = await self._middleware.run_before(
            HookPoint.BEFORE_AGENT_SELECTION,
            selection_ctx,
        )
        if before_selection.action != HookAction.ALLOW:
            failed = AgentExecutionResult(
                agent_id=node.agent_id or "",
                run_id=self._require_run_id(),
                status=AgentExecutionStatus.FAILED,
                summary="",
                errors=[before_selection.reason or "agent_selection_blocked_by_hook"],
            )
            node.execution_result = failed
            node.status = ExecutionNodeStatus.FAILED
            if on_node_complete is not None:
                on_node_complete(node)
            return failed, [], True, False, []

        active_run_id = self._require_run_id()
        substituted = bool(holder)
        try:
            # A planned assignment must declare the capability its own step names; an inherited
            # task capability and a role holder chosen by capability are not checked again.
            own_capability = node.capability or ""
            assigned = bool(node.agent_id) and node_task.agent_id == node.agent_id
            agent = self._router.route(
                node_task,
                run_id=active_run_id,
                node_id=node.node_id,
                required_capability=own_capability
                if assigned and own_capability != (task.context.capability or "")
                else "",
            )
        except AgentRoutingError as refusal:
            unavailable = node_task.agent_id
            if not unavailable or not self._registry.has(unavailable):
                raise
            substitute = self._substitute_role(
                task,
                graph,
                node,
                node_task,
                failed_agent_id=unavailable,
                tried=frozenset({unavailable}),
                cause=refusal.reason_code,
            )
            if substitute is None:
                if self._agent_named_by_request(task, node, unavailable):
                    raise
                failed = AgentExecutionResult(
                    agent_id=unavailable,
                    run_id=active_run_id,
                    status=AgentExecutionStatus.FAILED,
                    summary="",
                    errors=[str(refusal)],
                )
                node.execution_result = failed
                node.status = ExecutionNodeStatus.FAILED
                if on_node_complete is not None:
                    on_node_complete(node)
                return failed, [], True, False, []
            agent = substitute
            substituted = True
        contract = agent.get_contract()
        node_task = node_task.model_copy(update={"agent_id": contract.id})

        await self._middleware.run_after(
            HookPoint.AFTER_AGENT_SELECTION,
            selection_ctx.model_copy(update={"agent_id": contract.id}),
        )

        child_request = _GraphNodeChildRequest(
            graph=graph,
            task=task,
            node=node,
            prior_outputs=prior_outputs,
            runtime_ckpt=runtime_ckpt,
            plan_criteria=plan_criteria,
            on_retry=on_retry,
            on_node_complete=on_node_complete,
            root_execution_authority=root_execution_authority,
            agent=agent,
            node_task=node_task,
            substitute=substituted,
        )
        requested_permission_scopes: tuple[str, ...] | None = None
        requested_budget: RunBudget | None = None
        if node.delegation is not None:
            requested_permission_scopes = node.delegation.permission_scopes
            requested_budget = node.delegation.requested_budget()
        retries: list[RetryRecord] = []
        node.metadata.pop(ROLE_REPLACEMENT_REFUSAL_NODE_KEY, None)
        while True:
            try:
                child_result = await self._child_runner.execute(
                    request=child_request,
                    delegate=self._graph_node_child_delegate,
                    requested_permission_scopes=requested_permission_scopes,
                    requested_budget=requested_budget,
                )
            except (DelegationAuthorityError, ExecutionBudgetReservationError) as exc:
                # Refused before the child was admitted: nothing ran and nothing stays reserved.
                failed = AgentExecutionResult(
                    agent_id=node.agent_id or "",
                    run_id=self._require_run_id(),
                    status=AgentExecutionStatus.FAILED,
                    summary="",
                    errors=[str(exc)],
                )
                node.execution_result = failed
                node.status = ExecutionNodeStatus.FAILED
                if on_node_complete is not None:
                    on_node_complete(node)
                return failed, retries, True, False, []
            retries.extend(child_result.retries)
            if not self._role_failed(node, child_result):
                break
            # The child has ended: its reservation is released and nothing of it still runs.
            used = [child_request.agent.get_contract().id]
            for record in child_result.retries:
                used.extend(agent_id for agent_id in (record.agent_id, record.alternate_agent_id) if agent_id)
            failed_agent_id = child_result.execution.agent_id
            if failed_agent_id not in used:
                failed_agent_id = used[-1]
            substitute = self._substitute_role(
                task,
                graph,
                node,
                child_request.node_task,
                failed_agent_id=contract.id,
                tried=frozenset(used),
                cause=f"failed:{failed_agent_id}",
            )
            if substitute is None:
                break
            exchange = RetryRecord(
                attempt=len(retries) + 1,
                agent_id=failed_agent_id,
                reason="role_replacement",
                alternate_agent_id=substitute.get_contract().id,
            )
            retries.append(exchange)
            if on_retry is not None:
                await on_retry(exchange)
            node.status = ExecutionNodeStatus.RUNNING
            node.metadata.pop("node_validation_errors", None)
            node.metadata[DECISION_REVISION_RERUN_NODE_KEY] = True
            child_request = replace(
                child_request,
                agent=substitute,
                node_task=child_request.node_task.model_copy(update={"agent_id": substitute.get_contract().id}),
                substitute=True,
            )
        return (
            child_result.execution,
            retries,
            child_result.failed,
            child_result.cancelled,
            child_result.handoff_extras,
        )

    def _role_record(self, task: Task, graph: ExecutionGraph, node: ExecutionNode) -> dict[str, object]:
        records = task.metadata.get(ROLE_REPLACEMENT_METADATA_KEY)
        if not isinstance(records, dict):
            return {}
        return records.get(f"{node.node_id}:{graph.plan_revision}") or {}

    def _role_failed(self, node: ExecutionNode, result: _GraphNodeChildResult) -> bool:
        """Whether the agent failed the node; a refused context or handoff is not its failure to redo."""
        return (
            result.failed
            and self._retry_engine.allows_exchange
            and not result.cancelled
            and node.status is ExecutionNodeStatus.FAILED
            and "handoff_validation_errors" not in node.metadata
            and "context_distribution_refusal" not in node.metadata
            and UNKNOWN_EFFECT_NODE_KEY not in node.metadata
            and not is_safe_stop(recorded_stop_reason(result.execution))
        )

    def _agent_named_by_request(self, task: Task, node: ExecutionNode, agent_id: str) -> bool:
        return node.delegation is not None or task.agent_id == agent_id

    def _substitute_role(
        self,
        task: Task,
        graph: ExecutionGraph,
        node: ExecutionNode,
        node_task: Task,
        *,
        failed_agent_id: str,
        tried: frozenset[str],
        cause: str,
    ) -> Tier2Agent | None:
        """
        Agent that takes over the role of ``failed_agent_id``, or ``None`` with a typed refusal.

        ``failed_agent_id`` names the agent the node was given; its contract bounds the substitute.
        An agent named by the request or a delegation is exchanged only for one the resilience
        policy names.
        """
        if CancellationCoordinator.is_requested(task.metadata):
            return None
        role = self._role_record(task, graph, node)
        replaced = _replaced_agents(role)
        tried = tried | frozenset(replaced) | {failed_agent_id}
        capability = node_task.context.capability or ""
        raw_policy = task.metadata.get("resilience_policy.v1")
        policy = ResiliencePolicy.model_validate(raw_policy) if isinstance(raw_policy, dict) else None
        named = set(policy.alternate_agent_ids) if policy is not None else set()

        if not capability:
            return self._refuse_replacement(task, node, failed_agent_id, "no_required_capability")
        if self._agent_named_by_request(task, node, failed_agent_id) and not named:
            return self._refuse_replacement(task, node, failed_agent_id, "explicit_agent_not_replaceable")
        if policy is not None:
            resolution = resolve_failure_action(FailureClass.QUALITY_ERROR, policy=policy, attempt=len(replaced))
            if resolution.response is not FailureResponse.RETRY_ALTERNATE:
                return self._refuse_replacement(task, node, failed_agent_id, f"policy_{resolution.response.value}")
        if self._effect_unsettled(task, node, tried):
            return self._refuse_replacement(task, node, failed_agent_id, "external_effect_uncertain")

        original = self._registry.get_contract(failed_agent_id)

        def refuse(candidate_id: str) -> tuple[str, ...]:
            if named and candidate_id not in named:
                return ("not_named_by_policy",)
            return substitute_bound_errors(
                original,
                self._registry.get_contract(candidate_id),
                capability=capability,
            )

        active_run_id = self._require_run_id()
        try:
            substitute = self._router.route_substitute(
                node_task,
                excluded_agent_ids=tried,
                refuse=refuse,
                run_id=active_run_id,
                node_id=node.node_id,
            )
        except AgentRoutingError as refusal:
            return self._refuse_replacement(task, node, failed_agent_id, refusal.reason_code)
        try:
            consume_replan()
        except (BudgetExceededError, ExecutionBudgetError):
            return self._refuse_replacement(task, node, failed_agent_id, "replan_budget_exhausted")

        new_agent_id = substitute.get_contract().id
        attempt = len(replaced) + 1
        records = dict(task.metadata.get(ROLE_REPLACEMENT_METADATA_KEY) or {})
        records[f"{node.node_id}:{graph.plan_revision}"] = {
            "replaced": sorted(tried - {new_agent_id}),
            "current": new_agent_id,
        }
        task.metadata[ROLE_REPLACEMENT_METADATA_KEY] = records
        self._router.emit_role_decision(
            task,
            decision_type="agent_replaced",
            reason=(
                f"old={failed_agent_id} new={new_agent_id} cause={cause} attempt={attempt} "
                f"capability={capability} scope=unchanged"
            ),
            agent_id=new_agent_id,
            run_id=active_run_id,
            node_id=node.node_id,
        )
        return substitute

    def _refuse_replacement(
        self,
        task: Task,
        node: ExecutionNode,
        failed_agent_id: str,
        reason_code: str,
    ) -> None:
        node.metadata[ROLE_REPLACEMENT_REFUSAL_NODE_KEY] = reason_code
        self._router.emit_role_decision(
            task,
            decision_type="agent_replacement_refused",
            reason=reason_code,
            agent_id=failed_agent_id,
            run_id=self._require_run_id(),
            node_id=node.node_id,
        )

    def has_unsettled_effect(self, task: Task, node: ExecutionNode) -> bool:
        """Whether running ``node`` again could repeat an external effect that may already have happened."""
        if UNKNOWN_EFFECT_NODE_KEY in node.metadata:
            return True
        agent_ids = {agent_id for agent_id, _ in node.metadata.get(_ATTEMPT_TOOLS_NODE_KEY, [])}
        if node.agent_id:
            agent_ids.add(node.agent_id)
        return self._effect_unsettled(task, node, frozenset(agent_ids))

    def _effect_unsettled(self, task: Task, node: ExecutionNode, agent_ids: frozenset[str]) -> bool:
        """
        Whether an external effect of an earlier attempt may still be open.

        A tool an attempt reported is settled only when its agent contract declares it free of side
        effects; an uncertain compensation job of the run keeps the effect open too.
        """
        for agent_id, tool_id in node.metadata.get(_ATTEMPT_TOOLS_NODE_KEY, []):
            contract = self._registry.get_contract(agent_id)
            if not any(tool.tool_id == tool_id and not tool.side_effects for tool in contract.extra_tools):
                return True
        if self._compensation_queue_store is None:
            return False
        run_id = self._require_run_id()
        return any(
            job.run_id == run_id and job.agent_id in agent_ids
            for job in self._compensation_queue_store.list_uncertain(task.tenant_id)
        )

    async def _execute_node_in_child(
        self,
        child_request: _GraphNodeChildRequest,
    ) -> _GraphNodeChildResult:
        graph = child_request.graph
        task = child_request.task
        node = child_request.node
        prior_outputs = child_request.prior_outputs
        runtime_ckpt = child_request.runtime_ckpt
        plan_criteria = child_request.plan_criteria
        on_retry = child_request.on_retry
        on_node_complete = child_request.on_node_complete
        root_execution_authority = child_request.root_execution_authority
        agent = child_request.agent
        node_task = child_request.node_task
        active_node_task = node_task
        loop_spec = evaluator_loop_spec_from_node(node)
        accumulated_retries: list[RetryRecord] = []
        child_execution_id = require_active_execution_id()
        parent_execution_id = peek_active_parent_execution_id()
        historical_entry = self._resolve_historical_checkpoint_entry(
            node.node_id,
            runtime_ckpt,
        )
        decision_revision_rerun = bool(node.metadata.get(DECISION_REVISION_RERUN_NODE_KEY))
        if parent_execution_id is not None and self._execution_tree_recorder is not None:
            if decision_revision_rerun:
                prior_entry = self._execution_tree_recorder.snapshot.entry_by_graph_node_id(node.node_id)
                self._execution_tree_recorder.record_child_started(
                    execution_id=child_execution_id,
                    parent_execution_id=parent_execution_id,
                    graph_node_id=node.node_id,
                    resumed_from_execution_id=(
                        prior_entry.execution_id
                        if prior_entry is not None
                        else (historical_entry.execution_id if historical_entry is not None else None)
                    ),
                )
            elif historical_entry is None:
                self._execution_tree_recorder.record_child_started(
                    execution_id=child_execution_id,
                    parent_execution_id=parent_execution_id,
                    graph_node_id=node.node_id,
                )
            elif historical_entry.status is not ExecutionCheckpointStatus.COMPLETED:
                self._execution_tree_recorder.record_child_started(
                    execution_id=child_execution_id,
                    parent_execution_id=parent_execution_id,
                    graph_node_id=node.node_id,
                    resumed_from_execution_id=historical_entry.execution_id,
                )
                # Make the recorded resumption link visible to the effect gate before the node runs.
                sync_execution_tree_to_task(task, self._execution_tree_recorder)

        if node.delegation is not None:
            effective_authority = peek_active_effective_delegation()
            if effective_authority is None:
                raise RuntimeError("effective delegation evidence required for delegated node execution")
            node.metadata[EFFECTIVE_DELEGATION_AUTHORITY_NODE_KEY] = effective_authority
            parent_agent_id = task.agent_id or node.agent_id or agent.get_contract().id
            await self._emit_delegation_granted(
                task,
                node,
                parent_agent_id=parent_agent_id or "",
                child_agent_id=agent.get_contract().id,
            )

        def validate_fn(
            execution: AgentExecutionResult,
            current_agent: Tier2Agent,
        ) -> ValidationResult:
            contract = current_agent.get_contract()
            cap = node.capability or task.context.capability
            return self._validation_engine.validate(
                execution,
                contract=contract,
                capability=cap,
                plan_criteria=plan_criteria,
            )

        async def execute_fn(current_agent: Tier2Agent) -> AgentExecutionResult:
            nonlocal producer_agent_id
            active_run_id = self._require_run_id()
            selected_agent_id = current_agent.get_contract().id
            producer_agent_id = selected_agent_id
            request = active_node_task.model_copy(
                update={"agent_id": selected_agent_id},
            ).to_runtime_request(run_id=active_run_id)
            from intergrax.runtime.human.declarative_hitl_grant import (
                DeclarativeHitlGrantCoordinator,
            )

            request = DeclarativeHitlGrantCoordinator.transfer_persisted_grant_for_resume(task, request)
            inject_acp_checkpoint_metadata(
                request.metadata,
                store=self._agent_checkpoint_store,
                run_id=active_run_id,
                tenant_id=task.tenant_id,
            )
            inject_acp_tool_invoker_metadata(
                request.metadata,
                _record_tool_attempts(self._declarative_tool_invoker, node),
                task_id=task.task_id,
                run_id=active_run_id,
                agent_id=selected_agent_id,
                tenant_id=task.tenant_id,
            )
            inject_acp_compensation_queue_metadata(
                request.metadata,
                self._compensation_queue_store,
            )
            inject_acp_idempotency_store_metadata(
                request.metadata,
                self._idempotency_store,
            )
            from intergrax.runtime.workspace.exec_ctx_isolation import (
                RUNTIME_SANDBOX_MANAGER_METADATA_KEY,
                RUNTIME_SHADOW_MANAGER_METADATA_KEY,
            )

            request.metadata[RUNTIME_SHADOW_MANAGER_METADATA_KEY] = self._engine.shadow_manager
            request.metadata[RUNTIME_SANDBOX_MANAGER_METADATA_KEY] = self._engine.sandbox_manager
            resolved_contract = (
                self._registry.get_contract(selected_agent_id)
                if self._registry.has(selected_agent_id)
                else current_agent.get_contract()
            )
            request.metadata["allowed_tools"] = list(resolved_contract.allowed_tools)
            request.metadata["graph_node_id"] = node.node_id
            request.metadata["graph_id"] = graph.graph_id
            plan_id = task.runtime.orchestration.plan_id
            if plan_id:
                request.metadata["plan_id"] = plan_id
            request.runtime_checkpoint = runtime_ckpt
            critic_feedback = node.metadata.get("critic_feedback")
            if isinstance(critic_feedback, list) and critic_feedback:
                request.metadata["critic_feedback"] = list(critic_feedback)
            replan_feedback = node.metadata.get("replan_feedback")
            if isinstance(replan_feedback, list) and replan_feedback:
                request.metadata["replan_feedback"] = list(replan_feedback)
            if node.delegation is not None:
                delegation = node.delegation
                effective_authority = node.metadata.get(EFFECTIVE_DELEGATION_AUTHORITY_NODE_KEY)
                request.metadata[TaskMemoryMetadataKey.DELEGATION_MEMORY_NAMESPACE] = (
                    delegation.resolved_memory_namespace(
                        task_id=task.task_id,
                        node_id=node.node_id,
                    )
                )
                if isinstance(effective_authority, EffectiveDelegationAuthority):
                    request.effective_delegation_authority = effective_authority
                    request.metadata[EFFECTIVE_PERMISSION_SCOPES_METADATA_KEY] = list(
                        effective_authority.effective_permission_scopes
                    )
                    request.metadata[REQUESTED_PERMISSION_SCOPES_METADATA_KEY] = list(
                        effective_authority.requested_permission_scopes
                    )
                    metadata_conflict = validate_effective_delegation_metadata_assertions(
                        request.metadata,
                        effective_authority,
                    )
                    if metadata_conflict is not None:
                        return AgentExecutionResult(
                            agent_id=selected_agent_id,
                            run_id=active_run_id,
                            status=AgentExecutionStatus.FAILED,
                            summary="",
                            errors=[metadata_conflict],
                        )
                request.metadata["run_id"] = str(active_run_id)
                if delegation.parent_run_id:
                    request.metadata[TaskMemoryMetadataKey.PARENT_RUN_ID] = delegation.parent_run_id
                if delegation.parent_node_id:
                    request.metadata[TaskMemoryMetadataKey.PARENT_NODE_ID] = delegation.parent_node_id
                if delegation.explore is not None:
                    from intergrax.runtime.nexus.delegation.explore_integration import (
                        apply_explore_delegation_context,
                    )

                    apply_explore_delegation_context(
                        request,
                        delegation,
                        task_id=task.task_id,
                        node_id=node.node_id,
                    )
            CancellationCoordinator.propagate(task.metadata, request.metadata)
            replan_policy = task.metadata.get("replan_policy.v1")
            if isinstance(replan_policy, dict):
                request.metadata["replan_policy.v1"] = replan_policy
            engine_prompt_id = task.metadata.get("engine_planner_prompt_id")
            if isinstance(engine_prompt_id, str) and engine_prompt_id.strip():
                request.metadata["engine_planner_prompt_id"] = engine_prompt_id.strip()
            execution_request = ExecutionRequest(
                input=request,
                output_type=AgentExecutionResult,
                capabilities=frozenset({ExecutionCapability.AGENT}),
            )
            if loop_spec is not None:
                trace_port = self._runtime_diagnostic_trace_port
                if trace_port is not None:
                    trace_port.emit_evaluator_model_attempt(
                        run_id=active_run_id,
                        node_id=node.node_id,
                        attempt_index=current_evaluator_loop_iteration(node),
                        max_iterations=loop_spec.max_iterations,
                    )
            governed_task_binding = ActiveGovernedExecutionTask()
            token = governed_task_binding.bind(task)
            try:
                execution_result = await self._strategy_router.execute(execution_request)
            finally:
                governed_task_binding.reset(token)
            if request.runtime_checkpoint is not None:
                task.runtime.orchestration.runtime_checkpoint = request.runtime_checkpoint
            if execution_result.output.used_tools:
                node.metadata.setdefault(_ATTEMPT_TOOLS_NODE_KEY, []).extend(
                    (selected_agent_id, tool_id) for tool_id in execution_result.output.used_tools
                )
            return execution_result.output

        handoff_extras: list[HandoffExtra] = []
        producer_agent_id = ""
        failed = True
        execution: AgentExecutionResult
        validation = ValidationResult(valid=False, errors=["not executed"])
        # A node revised by its evaluator loop is corrected there, with feedback, not retried blind.
        loop_revises_node = loop_spec is not None and loop_spec.revise_node_id == node.node_id
        while True:
            try:
                if child_request.substitute or loop_revises_node:
                    execution, retries = await execute_fn(agent), []
                    validation = validate_fn(execution, agent)
                else:
                    execution, retries, validation = await self._retry_engine.execute_with_retry(
                        active_node_task,
                        agent,
                        execute_fn,
                        validate_fn=validate_fn,
                        on_retry=on_retry,
                        effect_unsettled=lambda result: self._effect_unsettled(
                            task,
                            node,
                            frozenset({agent.get_contract().id}),
                        ),
                    )
            except PermissionError as denial:
                execution = self._effect_denied(node, agent.get_contract().id, denial)
                handoff_extras = []
                failed = True
                break
            accumulated_retries.extend(retries)
            # Taken off the result so no dependency output or shared read shows it to a non-recipient.
            proposed_messages = execution.structured_data.pop(AGENT_MESSAGES_STRUCTURED_KEY, None)

            if CancellationCoordinator.is_requested(task.metadata):
                node.execution_result = execution
                node.status = ExecutionNodeStatus.SKIPPED
                node.metadata["cancelled"] = True
                if on_node_complete is not None:
                    on_node_complete(node)
                return _GraphNodeChildResult(
                    execution=execution,
                    retries=accumulated_retries,
                    failed=False,
                    cancelled=True,
                    handoff_extras=[],
                )

            node.execution_result = execution
            if execution.status == AgentExecutionStatus.NEEDS_INPUT:
                node.status = ExecutionNodeStatus.PENDING
                node.metadata["governance_pause"] = True
                if self._execution_tree_recorder is not None:
                    record_graph_node_completion(
                        self._execution_tree_recorder,
                        execution_id=child_execution_id,
                        node=node,
                        execution=execution,
                    )
                    sync_execution_tree_to_task(task, self._execution_tree_recorder)
                if on_node_complete is not None:
                    on_node_complete(node)
                return _GraphNodeChildResult(
                    execution=execution,
                    retries=accumulated_retries,
                    failed=False,
                    cancelled=False,
                    handoff_extras=[],
                )

            if validation.valid:
                node.status = ExecutionNodeStatus.COMPLETED
                self._context_manager.record_node_output(task, node, execution)
                self._share_node_artifacts(task, node, execution)
                handoff_extras = await self._maybe_execute_handoff(
                    graph,
                    task,
                    node,
                    execution,
                    prior_outputs,
                    runtime_ckpt=runtime_ckpt,
                    plan_criteria=plan_criteria,
                    on_retry=on_retry,
                    on_node_start=None,
                    on_node_complete=on_node_complete,
                    root_execution_authority=root_execution_authority,
                )
                self._route_agent_messages(graph, task, node, proposed_messages, producer_agent_id)
                failed = False
                break

            attempt = current_evaluator_loop_iteration(node)
            can_revise = (
                loop_spec is not None
                and loop_spec.revise_node_id == node.node_id
                and attempt + 1 < loop_spec.max_iterations
                and not is_safe_stop(recorded_stop_reason(execution))
            )
            if not can_revise:
                node.status = ExecutionNodeStatus.FAILED
                node.metadata["node_validation_errors"] = list(validation.errors)
                handoff_extras = []
                failed = True
                break

            set_evaluator_loop_iteration(node, attempt + 1)
            node.metadata["critic_feedback"] = list(validation.errors)
            prior_outputs[node.node_id] = execution
            accepted_goal, plan_step = self._context_plan_inputs(task, node)
            try:
                context_bundle = await self._context_manager.build_agent_context_async(
                    task,
                    node,
                    prior_outputs,
                    accepted_revision=task.accepted_goal_ref,
                    accepted_goal=accepted_goal,
                    plan_step=plan_step,
                )
            except ContextDistributionRefused as exc:
                execution = self._context_refused(node, exc)
                handoff_extras = []
                failed = True
                break
            active_node_task = self._context_manager.apply_to_task(task, context_bundle)
            if node.agent_id:
                active_node_task = active_node_task.model_copy(update={"agent_id": node.agent_id})
            if node.capability:
                active_node_task = active_node_task.model_copy(
                    update={
                        "context": active_node_task.context.model_copy(
                            update={"capability": node.capability},
                        ),
                    },
                )
            node.status = ExecutionNodeStatus.RUNNING

        if on_node_complete is not None:
            on_node_complete(node)

        if graph.plan_revision:
            node.metadata.pop(DECISION_REVISION_RERUN_NODE_KEY, None)

        if self._execution_tree_recorder is not None:
            record_graph_node_completion(
                self._execution_tree_recorder,
                execution_id=child_execution_id,
                node=node,
                execution=execution,
            )
            sync_execution_tree_to_task(task, self._execution_tree_recorder)

        return _GraphNodeChildResult(
            execution=execution,
            retries=accumulated_retries,
            failed=failed,
            cancelled=False,
            handoff_extras=handoff_extras,
        )

    def _context_plan_inputs(
        self,
        task: Task,
        node: ExecutionNode,
    ) -> tuple[AcceptedGoal | None, PlanStep | None]:
        """
        Accepted goal and plan step of ``node`` from the accepted plan of the run.

        The planning runner records that plan only for runs that may revise it; without it the
        context is assembled with neither.
        """
        context = PlanRevisionContext.from_metadata(task.metadata.get(PLAN_REVISION_CONTEXT_METADATA_KEY))
        if context is None:
            return None, None
        goal = context.goal
        if goal is not None and goal.revision_ref != task.accepted_goal_ref:
            goal = None
        step = next((step for step in context.plan.steps if step.step_id == node.node_id), None)
        return goal, step

    def _context_refused(
        self,
        node: ExecutionNode,
        refusal: ContextDistributionRefused,
    ) -> AgentExecutionResult:
        """Fail ``node`` with the refusal reason; its dependents are blocked, the rest runs on."""
        failed = AgentExecutionResult(
            agent_id=node.agent_id or "",
            run_id=self._require_run_id(),
            status=AgentExecutionStatus.FAILED,
            summary="",
            errors=[str(refusal)],
        )
        node.execution_result = failed
        node.status = ExecutionNodeStatus.FAILED
        node.metadata["context_distribution_refusal"] = refusal.reason.value
        return failed

    def _effect_denied(
        self,
        node: ExecutionNode,
        agent_id: str,
        denial: PermissionError,
    ) -> AgentExecutionResult:
        """
        Fail ``node``; no retry or exchange repeats the effect.

        A ``PermissionError`` without ``errno`` is a policy denial and is recorded as one. With ``errno``
        it is an operating system error: an ordinary failure, after which the effect may have started.
        """
        reason = str(denial) or type(denial).__name__
        if denial.errno is not None:
            os_failed = AgentExecutionResult(
                agent_id=agent_id,
                run_id=self._require_run_id(),
                status=AgentExecutionStatus.FAILED,
                summary="",
                errors=[reason],
            )
            node.execution_result = os_failed
            node.status = ExecutionNodeStatus.FAILED
            node.metadata[UNKNOWN_EFFECT_NODE_KEY] = True
            return os_failed
        decision = AgentDecision(type=AgentDecisionType.FAIL, reason=reason)
        resolution = GovernanceResolution(
            policy_decision=PolicyDecision(action=PolicyAction.DENY, reason=reason),
            agent_decision=decision,
        )
        failed = AgentExecutionResult(
            agent_id=agent_id,
            run_id=self._require_run_id(),
            status=AgentExecutionStatus.FAILED,
            summary="",
            errors=[reason],
            agent_decision=decision,
            structured_data={"governance": resolution.model_dump()},
        )
        node.execution_result = failed
        node.status = ExecutionNodeStatus.FAILED
        node.metadata["effect_denial"] = type(denial).__name__
        return failed

    def _route_agent_messages(
        self,
        graph: ExecutionGraph,
        task: Task,
        node: ExecutionNode,
        proposals: object,
        producer_agent_id: str,
    ) -> None:
        """Send what an accepted result proposed; a refusal is recorded and fails no work."""
        node.metadata.pop(AGENT_MESSAGE_REFUSALS_NODE_KEY, None)
        if proposals is None or node.status != ExecutionNodeStatus.COMPLETED:
            return
        recorder = self._execution_tree_recorder
        # The tree root is the run's execution and stays the same across a resume.
        execution_id = (
            require_active_execution_id()
            if recorder is None
            else next(e.execution_id for e in recorder.snapshot.entries if e.parent_execution_id is None)
        )
        refusals = route_proposed_messages(
            proposals,
            coordinator=self._handoff,
            context=self._context_manager,
            task=task,
            graph=graph,
            node=node,
            sender_agent_id=producer_agent_id,
            execution_id=execution_id,
            accepted_revision=None if self._current_goal_ref is None else self._current_goal_ref(),
        )
        if refusals:
            node.metadata[AGENT_MESSAGE_REFUSALS_NODE_KEY] = refusals

    def _share_node_artifacts(
        self,
        task: Task,
        node: ExecutionNode,
        execution: AgentExecutionResult,
    ) -> None:
        """
        Publish the durable artifact references of a completed node, as their producer.

        These are the durable references on the result and the cited artifacts the store proves this
        producer wrote for this task, run and attempt. Other payloads carry no digest and are left on
        the result. A rerun rewrites the same label; a refused reference is recorded on the node and
        does not fail it.
        """
        refusals: list[str] = []
        payloads = [
            payload
            for payload in execution.artifacts
            if payload.get("schema_version") == DurableArtifactRef.model_fields["schema_version"].default
        ]
        payloads.extend(self._proven_cited_artifacts(task, execution, refusals))
        for payload in payloads:
            try:
                artifact = DurableArtifactRef.model_validate(payload)
                if artifact.lineage.task_id not in (None, task.task_id):
                    raise SharedArtifactRefused(SharedArtifactRefusal.FOREIGN_TASK, artifact.artifact_id)
                self._context_manager.put_artifact(
                    task,
                    label=f"{node.node_id}:{artifact.artifact_id}",
                    artifact=artifact,
                    producer_agent_id=execution.agent_id or None,
                    goal_revision=task.accepted_goal_ref,
                )
            except (ValidationError, SharedArtifactRefused) as exc:
                refusals.append(str(exc))
        if refusals:
            node.metadata["shared_artifact_refusals"] = refusals
        else:
            node.metadata.pop("shared_artifact_refusals", None)

    def _proven_cited_artifacts(
        self,
        task: Task,
        execution: AgentExecutionResult,
        refusals: list[str],
    ) -> list[JsonObject]:
        """Durable references of the cited artifacts the store proves ``execution`` produced."""
        identity = peek_active_execution_identity()
        store = self._artifact_store
        if store is None or identity is None:
            return []
        proven: list[JsonObject] = []
        for entry in execution.evidence:
            token = cited_reference(entry)
            if token is None or token.tenant_id != task.tenant_id:
                continue
            artifact = read_artifact_store(
                partial(store.get_version, token.tenant_id, token.artifact_id, token.version)
            )
            if artifact is None:
                refusals.append(f"cited artifact {token.artifact_id!r} could not be read")
                continue
            if (
                artifact.content_digest != token.content_digest
                or artifact.producer is None
                or artifact.producer.created_by_agent_id != execution.agent_id
                or not produced_by_attempt(
                    artifact,
                    tenant_id=task.tenant_id,
                    task_id=task.task_id,
                    run_id=str(identity[0]),
                    attempt_id=str(identity[1]),
                )
            ):
                continue
            proven.append(artifact.to_durable_ref().model_dump(mode="json"))
        return proven

    async def _maybe_execute_handoff(
        self,
        graph: ExecutionGraph,
        task: Task,
        node: ExecutionNode,
        execution: AgentExecutionResult,
        prior_outputs: dict[str, AgentExecutionResult],
        *,
        runtime_ckpt: RuntimeCheckpoint | None,
        plan_criteria: list[str] | None,
        on_retry: RetryCallback | None,
        on_node_start: Callable[[ExecutionNode], None] | None,
        on_node_complete: Callable[[ExecutionNode], None] | None,
        root_execution_authority: ParentExecutionAuthority,
    ) -> list[HandoffExtra]:
        handoff = resolve_handoff_from_execution(execution)
        if handoff is None:
            return []

        validation = self._handoff.validate(
            handoff,
            from_agent_id=execution.agent_id,
            task=task,
        )
        if not validation.valid or validation.resolved_agent_id is None:
            node.status = ExecutionNodeStatus.FAILED
            node.metadata["handoff_validation_errors"] = validation.errors
            execution.errors.extend(validation.errors)
            return []

        hook_ctx = HookContext(
            task_id=task.task_id,
            run_id=self._require_run_id(),
            node_id=node.node_id,
            agent_id=execution.agent_id,
            phase=ExecutionPhase.STEP_EXECUTION,
        )
        before = await self._middleware.run_before(HookPoint.BEFORE_HANDOFF, hook_ctx)
        if before.action != HookAction.ALLOW:
            node.status = ExecutionNodeStatus.FAILED
            execution.errors.append(before.reason or "handoff blocked by hook")
            return []

        await self._emit_handoff_event(
            task,
            handoff,
            RuntimeEventType.HANDOFF_INITIATED,
            from_node_id=node.node_id,
            to_agent_id=validation.resolved_agent_id,
        )

        self._context_manager.put_structured_output(
            task,
            key=f"{HANDOFF_STRUCTURED_OUTPUT_PREFIX}{handoff.handoff_id}",
            payload={
                "from_agent_id": handoff.from_agent_id,
                "to_agent_id": validation.resolved_agent_id,
                "reason": handoff.reason,
                "payload": dict(handoff.payload),
                "artifacts": list(handoff.artifacts),
            },
        )

        handoff_node = self._handoff.apply_to_graph(
            graph,
            handoff,
            from_node_id=node.node_id,
            resolved_agent_id=validation.resolved_agent_id,
        )

        merged_prior = dict(prior_outputs)
        merged_prior[node.node_id] = execution
        handoff_execution, handoff_retries, handoff_failed, _, nested_extras = await self._execute_node(
            graph,
            task,
            handoff_node,
            merged_prior,
            runtime_ckpt=runtime_ckpt,
            plan_criteria=plan_criteria,
            on_retry=on_retry,
            on_node_start=on_node_start,
            on_node_complete=on_node_complete,
            root_execution_authority=root_execution_authority,
        )
        if handoff_execution.status is AgentExecutionStatus.NEEDS_INPUT:
            # Returned so the run sees the pause; the handoff completes after the human input.
            return [(handoff_node.node_id, handoff_execution), *nested_extras]
        if handoff_failed or handoff_execution.status != AgentExecutionStatus.COMPLETED:
            node.metadata["handoff_failed"] = True
            return []

        await self._emit_handoff_event(
            task,
            handoff,
            RuntimeEventType.HANDOFF_COMPLETED,
            from_node_id=node.node_id,
            to_agent_id=validation.resolved_agent_id,
            handoff_node_id=handoff_node.node_id,
        )
        await self._middleware.run_after(
            HookPoint.AFTER_HANDOFF,
            hook_ctx.model_copy(update={"agent_id": validation.resolved_agent_id}),
        )

        extras: list[HandoffExtra] = [(handoff_node.node_id, handoff_execution)]
        extras.extend(nested_extras)
        return extras

    async def _emit_delegation_granted(
        self,
        task: Task,
        node: ExecutionNode,
        *,
        parent_agent_id: str,
        child_agent_id: str,
    ) -> None:
        if self._event_bus is None or node.delegation is None:
            return
        delegation = node.delegation
        effective_authority = node.metadata.get(EFFECTIVE_DELEGATION_AUTHORITY_NODE_KEY)
        if not isinstance(effective_authority, EffectiveDelegationAuthority):
            return
        payload: dict[str, object] = {
            "parent_agent_id": parent_agent_id,
            "child_agent_id": child_agent_id,
            "node_id": node.node_id,
            "rationale": delegation.objective,
            "requested_permission_scopes": list(effective_authority.requested_permission_scopes),
            "effective_permission_scopes": list(effective_authority.effective_permission_scopes),
            "permission_scopes": list(effective_authority.effective_permission_scopes),
        }
        await self._event_bus.publish(
            self._runtime_event_for_task(
                task,
                node_id=node.node_id,
                agent_id=parent_agent_id,
                event_type=RuntimeEventType.DELEGATION_GRANTED,
                phase=ExecutionPhase.STEP_EXECUTION,
                payload=payload,
            )
        )

    async def _emit_handoff_event(
        self,
        task: Task,
        handoff: AgentHandoff,
        event_type: RuntimeEventType,
        *,
        from_node_id: str,
        to_agent_id: str,
        handoff_node_id: str | None = None,
    ) -> None:
        if self._event_bus is None:
            return
        payload: dict[str, object] = {
            "handoff_id": handoff.handoff_id,
            "from_agent_id": handoff.from_agent_id,
            "from_node_id": from_node_id,
            "to_agent_id": to_agent_id,
            "to_capability": handoff.to_capability,
            "reason": handoff.reason,
        }
        if handoff_node_id is not None:
            payload["handoff_node_id"] = handoff_node_id
        await self._event_bus.publish(
            self._runtime_event_for_task(
                task,
                node_id=handoff_node_id or from_node_id,
                agent_id=handoff.from_agent_id,
                event_type=event_type,
                phase=ExecutionPhase.STEP_EXECUTION,
                payload=payload,
            )
        )

    async def _emit_backpressure(self, task: Task, node_id: str) -> None:
        if self._event_bus is None:
            return
        await self._event_bus.publish(
            self._runtime_event_for_task(
                task,
                node_id=node_id,
                event_type=RuntimeEventType.GRAPH_BACKPRESSURE,
                phase=ExecutionPhase.STEP_EXECUTION,
                payload={"max_inflight_nodes": self._max_inflight_nodes},
            )
        )

    def _delegation_depth(self, graph: ExecutionGraph, node: ExecutionNode) -> int:
        if node.delegation is None:
            return 0
        parent_depth = 0
        for dep_id in node.depends_on:
            dep = graph.node_by_id(dep_id)
            parent_depth = max(parent_depth, self._delegation_depth(graph, dep))
        return 1 + parent_depth

    def _validate_delegation_constraints(
        self,
        graph: ExecutionGraph,
        node: ExecutionNode,
        *,
        root_execution_authority: ParentExecutionAuthority | None = None,
    ) -> str | None:
        if node.delegation is None:
            return None
        topology_error = delegation_topology_error(
            node.delegation,
            node_id=node.node_id,
            node_agent_id=node.agent_id,
            depends_on=tuple(node.depends_on),
            # only a declared parent run needs the active identity (fail-closed when declared)
            run_id="" if node.delegation.parent_run_id is None else str(self._require_run_id()),
        )
        if topology_error is not None:
            return topology_error
        if self._max_delegation_depth is not None:
            depth = self._delegation_depth(graph, node)
            if depth > self._max_delegation_depth:
                return f"max_delegation_depth exceeded: depth={depth} limit={self._max_delegation_depth}"
        delegation = node.delegation
        if delegation.max_llm_calls is not None and delegation.max_llm_calls < 1:
            return "delegation_budget_llm_calls_exhausted"
        if delegation.max_tool_calls is not None and delegation.max_tool_calls < 1:
            return "delegation_budget_tool_calls_exhausted"
        return None

    async def execute_orchestration_topology(
        self,
        graph: ExecutionGraph,
        task: Task,
        *,
        topology: OrchestrationTopology[PayloadT],
        node_execution: OrchestrationNodeExecutionPort[PayloadT, ResultT],
        scheduling_policy: OrchestrationSchedulingPolicy,
    ) -> OrchestrationResult[ResultT]:
        """Execute typed orchestration work nodes via canonical child execution scheduling."""
        validate_orchestration_topology(topology)
        validate_orchestration_scheduling_policy(scheduling_policy)
        require_active_execution_identity()
        require_active_execution_id()

        effective_max_concurrency = resolve_effective_orchestration_concurrency(
            self._max_parallel_nodes,
            scheduling_policy.max_concurrency,
        )
        outcomes_by_slot = await self._execute_orchestration_work_graph(
            graph,
            task,
            node_execution=node_execution,
            effective_max_concurrency=effective_max_concurrency,
        )

        return build_orchestration_result(
            topology,
            outcomes_by_slot=outcomes_by_slot,
        )

    async def continue_orchestration_topology_slot(
        self,
        graph: ExecutionGraph,
        task: Task,
        *,
        slot_id: OrchestrationSlotId,
        topology: OrchestrationTopology[PayloadT],
        node_execution: OrchestrationNodeExecutionPort[PayloadT, ResultT],
        scheduling_policy: OrchestrationSchedulingPolicy,
    ) -> OrchestrationSlotOutcome[ResultT]:
        """Execute one orchestration slot through canonical child execution scheduling."""
        validate_orchestration_topology(topology)
        validate_orchestration_scheduling_policy(scheduling_policy)
        require_active_execution_identity()
        require_active_execution_id()

        node = next(
            (candidate for candidate in graph.nodes if candidate.orchestration_slot_id == slot_id),
            None,
        )
        if node is None:
            raise RuntimeError(f"orchestration slot not found in graph: {slot_id!r}")

        work_delegate = _OrchestrationWorkChildDelegate[PayloadT, ResultT]()
        return await self._execute_orchestration_work_node(
            graph,
            task,
            node,
            node_execution=node_execution,
            work_delegate=work_delegate,
        )

    async def _execute_orchestration_work_graph(
        self,
        graph: ExecutionGraph,
        task: Task,
        *,
        node_execution: OrchestrationNodeExecutionPort[PayloadT, ResultT],
        effective_max_concurrency: int | None,
    ) -> dict[OrchestrationSlotId, OrchestrationSlotOutcome[ResultT]]:
        outcomes: dict[OrchestrationSlotId, OrchestrationSlotOutcome[ResultT]] = {}
        try:
            batches = graph.batches()
        except ExecutionGraphCycleError as exc:
            raise RuntimeError(str(exc)) from exc

        work_delegate = _OrchestrationWorkChildDelegate[PayloadT, ResultT]()
        for batch in batches:
            if CancellationCoordinator.is_requested(task.metadata):
                for node in batch:
                    slot_id = node.orchestration_slot_id
                    if slot_id is None:
                        continue
                    outcomes[slot_id] = OrchestrationSlotOutcome(
                        slot_id=slot_id,
                        status=OrchestrationSlotStatus.SKIPPED,
                        failure=OrchestrationSlotFailure(
                            code="task_cancelled",
                            message="orchestration topology cancelled",
                        ),
                    )
                continue

            # A slot starts only when every dependency has a current result.
            ready: list[ExecutionNode] = []
            for node in batch:
                if not graph.mark_blocked(node):
                    ready.append(node)
                    continue
                slot_id = node.orchestration_slot_id
                if slot_id is None:
                    continue
                block = node.metadata[NODE_BLOCKED_METADATA_KEY]
                outcomes[slot_id] = OrchestrationSlotOutcome(
                    slot_id=slot_id,
                    status=OrchestrationSlotStatus.SKIPPED,
                    failure=OrchestrationSlotFailure(
                        code=block["reason"],
                        message=f"orchestration slot blocked by {block['blocking_node_id']}",
                    ),
                )
            if not ready:
                continue

            if len(ready) == 1:
                node = ready[0]
                outcome = await self._execute_orchestration_work_node(
                    graph,
                    task,
                    node,
                    node_execution=node_execution,
                    work_delegate=work_delegate,
                )
                slot_id = node.orchestration_slot_id
                if slot_id is not None:
                    outcomes[slot_id] = outcome
                continue

            batch_outcomes = await self._execute_orchestration_work_parallel_batch(
                ready,
                graph=graph,
                task=task,
                node_execution=node_execution,
                work_delegate=work_delegate,
                effective_max_concurrency=effective_max_concurrency,
            )
            outcomes.update(batch_outcomes)

        expected_slot_ids = {
            node.orchestration_slot_id for node in graph.nodes if node.orchestration_slot_id is not None
        }
        missing = expected_slot_ids - outcomes.keys()
        if missing:
            raise RuntimeError(f"orchestration topology missing outcomes for slots: {sorted(missing)!r}")
        return outcomes

    async def _execute_orchestration_work_parallel_batch(
        self,
        batch: list[ExecutionNode],
        *,
        graph: ExecutionGraph,
        task: Task,
        node_execution: OrchestrationNodeExecutionPort[PayloadT, ResultT],
        work_delegate: _OrchestrationWorkChildDelegate[PayloadT, ResultT],
        effective_max_concurrency: int | None,
    ) -> dict[OrchestrationSlotId, OrchestrationSlotOutcome[ResultT]]:
        if self._inflight_semaphore is None and self._max_inflight_nodes is not None:
            self._inflight_semaphore = asyncio.Semaphore(self._max_inflight_nodes)

        limit = effective_max_concurrency
        if limit is None or limit >= len(batch):

            async def _run(node: ExecutionNode) -> tuple[OrchestrationSlotId, OrchestrationSlotOutcome[ResultT]]:
                outcome = await self._execute_orchestration_work_node(
                    graph,
                    task,
                    node,
                    node_execution=node_execution,
                    work_delegate=work_delegate,
                )
                slot_id = node.orchestration_slot_id
                if slot_id is None:
                    raise RuntimeError("orchestration work node missing orchestration_slot_id")
                return slot_id, outcome

            pairs = await asyncio.gather(*[_run(node) for node in batch])
            return dict(pairs)

        semaphore = asyncio.Semaphore(limit)

        async def _run_limited(
            node: ExecutionNode,
        ) -> tuple[OrchestrationSlotId, OrchestrationSlotOutcome[ResultT]]:
            inflight = self._inflight_semaphore
            if inflight is not None and inflight.locked():
                await self._emit_backpressure(task, node.node_id)
            async with semaphore:
                if inflight is not None:
                    async with inflight:
                        outcome = await self._execute_orchestration_work_node(
                            graph,
                            task,
                            node,
                            node_execution=node_execution,
                            work_delegate=work_delegate,
                        )
                else:
                    outcome = await self._execute_orchestration_work_node(
                        graph,
                        task,
                        node,
                        node_execution=node_execution,
                        work_delegate=work_delegate,
                    )
            slot_id = node.orchestration_slot_id
            if slot_id is None:
                raise RuntimeError("orchestration work node missing orchestration_slot_id")
            return slot_id, outcome

        pairs = await asyncio.gather(*[_run_limited(node) for node in batch])
        return dict(pairs)

    async def _execute_orchestration_work_node(
        self,
        graph: ExecutionGraph,
        task: Task,
        node: ExecutionNode,
        *,
        node_execution: OrchestrationNodeExecutionPort[PayloadT, ResultT],
        work_delegate: _OrchestrationWorkChildDelegate[PayloadT, ResultT],
    ) -> OrchestrationSlotOutcome[ResultT]:
        del graph
        slot_id = node.orchestration_slot_id
        if slot_id is None:
            raise RuntimeError("orchestration work node missing orchestration_slot_id")

        if CancellationCoordinator.is_requested(task.metadata):
            node.status = ExecutionNodeStatus.SKIPPED
            return OrchestrationSlotOutcome(
                slot_id=slot_id,
                status=OrchestrationSlotStatus.SKIPPED,
                failure=OrchestrationSlotFailure(
                    code="task_cancelled",
                    message="orchestration slot cancelled",
                ),
            )

        node.status = ExecutionNodeStatus.RUNNING
        child_request = _OrchestrationWorkChildRequest(
            node=node,
            node_execution=node_execution,
        )
        child_result = await self._child_runner.execute(
            request=child_request,
            delegate=work_delegate,
        )
        outcome = child_result.outcome
        if outcome.status is OrchestrationSlotStatus.SUCCESS:
            node.status = ExecutionNodeStatus.COMPLETED
        elif outcome.status is OrchestrationSlotStatus.SKIPPED:
            node.status = ExecutionNodeStatus.SKIPPED
        else:
            node.status = ExecutionNodeStatus.FAILED
        return outcome
