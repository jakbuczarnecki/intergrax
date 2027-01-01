# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Execution graph phase extracted from NexusLoop (Phase Q-N.1)."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from intergrax.contracts.accepted_goal import AcceptedGoal, GoalCriterionId, GoalRevisionRef
from intergrax.contracts.acp_metadata_keys import AcpStructuredDataKey
from intergrax.contracts.agent_decision import HumanRequest
from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.contracts.agent_execution_validation_engine import (
    AgentExecutionValidationEnginePort,
)
from intergrax.contracts.attempt_lifecycle import AttemptLifecycleError
from intergrax.contracts.council_strategy import (
    CouncilDeliberationInput,
    CouncilDeliberationResult,
    CouncilResolutionDisposition,
)
from intergrax.contracts.decision_disagreement import (
    DecisionDisagreementArtifact,
    DisagreementConflict,
    UnresolvedQuestion,
    decision_disagreement_artifact,
    disagreement_conflict,
    disagreement_position,
    unresolved_question,
)
from intergrax.contracts.decision_flow_gate import DecisionFlowResult
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    initial_decision_version,
    mint_decision_id,
)
from intergrax.contracts.decision_record import (
    decision_lineage_ref,
    decision_proposal_ref,
    validate_decision_artifact_kind,
    validate_decision_branch_id,
)
from intergrax.contracts.decision_revision import DecisionRevisionDisposition
from intergrax.contracts.evidence_claims import EvidenceReferenceId, validate_evidence_reference_id
from intergrax.contracts.execution_identity import (
    AttemptId,
    RunId,
    require_active_execution_id,
    require_active_execution_identity,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.execution_retry import (
    ExecutionRetryEligibilityRequest,
    RecoveryStrategy,
)
from intergrax.contracts.governed_continuation_correlation import ContinuationReason
from intergrax.contracts.progress_verdict import ProgressAction
from intergrax.contracts.reasoning_failure import ReasoningFailureKind
from intergrax.contracts.resilience_policy import FailureClass
from intergrax.contracts.runtime_event_metric import RuntimeEventMetricScope
from intergrax.contracts.task_metadata_keys import TaskResultMetadataKey
from intergrax.contracts.validation import ValidationResult
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.cancellation.coordinator import (
    CANCELLATION_REASON_KEY,
    CANCELLATION_REQUESTED_KEY,
    CancellationCoordinator,
)
from intergrax.runtime.decision_flow import DecisionFlowHostAction, DecisionFlowScope
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.execution.active_execution_budget import (
    peek_active_execution_budget,
    peek_active_execution_global_deadline_monotonic,
)
from intergrax.runtime.execution.artifact_receipt_composition import cited_artifact_digests
from intergrax.runtime.execution.attempt_lifecycle.durability_policy import (
    DURABLE_ATTEMPT_LIFECYCLE_REQUIRED_MSG,
)
from intergrax.runtime.execution.attempt_lifecycle.service import (
    AttemptLifecycleService,
)
from intergrax.runtime.execution.budget.models import ExecutionBudgetExhaustedError
from intergrax.runtime.execution.council_deliberation import untrusted_proposal_message_content
from intergrax.runtime.execution.execution_terminal.service import (
    ExecutionTerminalService,
)
from intergrax.runtime.execution.retry.service import ExecutionAttemptRetryService, classify_retry_failure
from intergrax.runtime.human.escalation import (
    bind_to_plan_revision,
    superseded_plan_violation,
    without_plan_binding,
)
from intergrax.runtime.human.pause import CONTROLLED_STOP_REASON_KEY
from intergrax.runtime.human.request_contract import (
    HumanTimeoutCoordinator,
    human_request_event_payload,
)
from intergrax.runtime.interrupts.handler import (
    DEFAULT_HUMAN_WAIT_SECONDS,
    bounded_human_wait,
    is_safe_stop,
    recorded_stop_reason,
)
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetExceededError
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import (
    GraphExecutor,
)
from intergrax.runtime.nexus.orchestration.goal_completion import (
    GoalCompletionProjection,
    GoalCriterionArtifact,
    GoalCriterionVerifierResolver,
    GoalProjectionRequest,
    VerifiedGoalEvidence,
    project_goal_completion,
    verify_goal_criteria,
)
from intergrax.runtime.nexus.orchestration.graph_trace_callbacks import (
    GraphTraceCallbacks,
)
from intergrax.runtime.nexus.orchestration.hitl_runner import NexusHitlRunner
from intergrax.runtime.nexus.orchestration.internal_continuation_orchestration import (
    InternalOrchestrationContinuation,
    establish_canonical_hitl_pause,
    execution_continuation_identity_for_task,
    require_internal_hitl_continuation,
    resolve_continuation_id_for_execution,
)
from intergrax.runtime.nexus.orchestration.internal_finish_task_fn import (
    NexusFinishTaskFn,
)
from intergrax.runtime.nexus.orchestration.non_progress import PROGRESS_VERDICT_METADATA_KEY
from intergrax.runtime.nexus.orchestration.task_events import NexusRuntimeEventPublisher
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan
from intergrax.runtime.nexus.response.final_response_composer import (
    FinalResponseComposer,
)
from intergrax.runtime.nexus.retry.coordinator import RetryCoordinator
from intergrax.runtime.nexus.retry.retry_engine import (
    RetryPolicy,
    RetryRecord,
    _resilience_policy_from_task,
)
from intergrax.runtime.observability.qualification_runtime_trace import (
    DeferredPersistedTraceFinalize,
)
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_lifecycle import TaskLifecycle
from intergrax.runtime.task.task_state import ControlledStopReason, stop_reason_for_obstacle
from intergrax.runtime.task.task_trace import (
    PersistingTaskTraceEmitter,
    TaskTraceEmitter,
)
from intergrax.utils.time_provider import SystemTimeProvider

if TYPE_CHECKING:
    from intergrax.contracts.execution_lineage import ExecutionLineagePersistence
    from intergrax.runtime.decision_flow import DecisionFlowGate
    from intergrax.runtime.nexus.orchestration.nexus_decision_exposure import (
        NexusDecisionExposureRunSession,
    )

FinalizeFn = Callable[..., Awaitable[None]]
CheckpointFn = Callable[..., Awaitable[None]]

NODE_VALIDATION_ERRORS_METADATA_KEY = "node_validation_errors"


@runtime_checkable
class _NodePartialVerifying(Protocol):
    verify_node_partial: bool


@runtime_checkable
class _GraphFinalVerifying(Protocol):
    verify_graph_final: bool


def _partial_completion_state(task: Task) -> TaskState:
    policy = _resilience_policy_from_task(task)
    if policy is not None and not policy.allow_partial_result:
        return TaskState.FAILED
    return TaskState.PARTIALLY_COMPLETED


def _project_goal(
    task: Task,
    request: GoalProjectionRequest,
    execution_state: TaskState,
) -> GoalCompletionProjection:
    """Project the goal for the active execution from its recorded verification results."""

    execution = _active_decision_lineage(task)
    return project_goal_completion(
        goal=request.goal,
        goal_ref=request.goal_ref,
        tenant_id=task.tenant_id,
        execution=execution,
        execution_state=execution_state,
        evidence=request.evidence.read(goal_ref=request.goal_ref, execution=execution),
    )


def project_unverified_goal(
    task: Task,
    goal: AcceptedGoal,
    goal_ref: GoalRevisionRef,
    execution_state: TaskState,
) -> GoalCompletionProjection:
    """Goal projection of a run that ended without verifying it: every criterion stays unmet."""
    return project_goal_completion(
        goal=goal,
        goal_ref=goal_ref,
        tenant_id=task.tenant_id,
        execution=_active_decision_lineage(task),
        execution_state=execution_state,
        evidence=(),
    )


def _active_decision_lineage(task: Task) -> DecisionExecutionLineage:
    from intergrax.runtime.decision_flow_host import agent_execution_decision_context

    run_id, attempt_id = require_active_execution_identity()
    context = agent_execution_decision_context(
        task_id=task.task_id,
        run_id=run_id,
        attempt_id=attempt_id,
        tenant_id=task.tenant_id,
    )
    return DecisionExecutionLineage(
        task_id=context.task_id,
        run_id=context.run_id,
        attempt_id=context.attempt_id,
        execution_id=context.execution_id,
    )


def _non_progress_stop_reason(task: Task) -> str | None:
    """Reason of a recorded non-progress stop; such a run is failed and never retried."""
    verdict = task.metadata.get(PROGRESS_VERDICT_METADATA_KEY)
    if isinstance(verdict, dict) and verdict.get("action") == ProgressAction.STOP.value:
        return str(verdict.get("reason"))
    return None


def _record_controlled_stop(task: Task, reason: ControlledStopReason) -> None:
    """Why the graph run stopped retrying, on the key the canonical wait projection uses."""
    task.metadata[CONTROLLED_STOP_REASON_KEY] = reason.value
    task.sync_metadata()


# Strongest first: an unsettled external effect forbids any repeat; a denial says the run may not do it,
# which more budget or progress would not change; a spent budget is a harder limit than a stall; and
# "impossible" is the least specific.
_FAILURE_REASON_PRECEDENCE = (
    ControlledStopReason.AWAITING_RECONCILIATION,
    ControlledStopReason.DENIED,
    ControlledStopReason.BUDGET_EXHAUSTED,
    ControlledStopReason.NON_PROGRESS,
    ControlledStopReason.IMPOSSIBLE,
)


def _failed_run_stop_reason(
    graph: ExecutionGraph,
    *known: ControlledStopReason | None,
) -> ControlledStopReason | None:
    """Strongest of ``known`` and the governance reasons recorded on the nodes that are failed now."""
    found = set(known)
    found.update(
        recorded_stop_reason(node.execution_result)
        for node in graph.nodes
        if node.status == ExecutionNodeStatus.FAILED and node.execution_result is not None
    )
    return next((reason for reason in _FAILURE_REASON_PRECEDENCE if reason in found), None)


def _accepted_plan(task: Task, plan: NexusPlan) -> NexusPlan:
    """The accepted plan of the current revision; ``plan`` itself when nothing revised it."""
    context = PlanRevisionContext.from_metadata(task.metadata.get(PLAN_REVISION_CONTEXT_METADATA_KEY))
    if context is None or context.plan.plan_id != plan.plan_id or context.plan.revision <= plan.revision:
        return plan
    return context.plan


@dataclass(frozen=True, slots=True)
class GoalRunBinding:
    """Goal of a live run and the host-composed verifiers its criteria name."""

    goal: AcceptedGoal
    goal_ref: GoalRevisionRef
    verifiers: GoalCriterionVerifierResolver
    #: Newest known revision; None when the goal can no longer be read, so nothing is verified.
    current_goal_ref: Callable[[], GoalRevisionRef | None]


# Bound Council: called with ``deliberation_input`` and ``budget_ledger``.
GraphCouncil = Callable[..., Awaitable[CouncilDeliberationResult[AgentExecutionResult]]]

# Node metadata: the recorded outcome of the node's alternative group.
ALTERNATIVE_RESOLUTION_NODE_KEY = "alternative_resolution.v1"
ALTERNATIVE_UNRESOLVED_ERROR = "alternative_group_unresolved"


# ``structured_data`` keys the runtime writes about a run; they are not part of the agent's answer.
_RUNTIME_OWNED_STRUCTURED_KEYS: frozenset[str] = frozenset(
    {
        AcpStructuredDataKey.TRACE_SUMMARY,
        TaskResultMetadataKey.SHADOW_WORKSPACE_ID,
        TaskResultMetadataKey.SHADOW_ARTIFACT_COUNT,
        TaskResultMetadataKey.SANDBOX_SESSION_ID,
        TaskResultMetadataKey.SANDBOX_OPERATION_COUNT,
        CANCELLATION_REQUESTED_KEY,
        "governance",
        "agent_validation_errors",
    }
)


def agent_result_position_key(result: AgentExecutionResult) -> object:
    """Position of an agent answer: status, summary, structured data and artifacts.

    Identity, cost, duration, confidence, tool lists, remarks and runtime-owned structured data are
    not the answer; any other structured key is. A failed or empty result, or content without a
    canonical JSON form, has no key and agrees with nothing.
    """
    summary = result.summary.strip()
    if result.status is AgentExecutionStatus.FAILED:
        return None
    data = {key: value for key, value in result.structured_data.items() if key not in _RUNTIME_OWNED_STRUCTURED_KEYS}
    if not (summary or data or result.artifacts):
        return None
    try:
        content = dumps([data, result.artifacts], sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return (result.status.value, summary, content)


def _position_digest(result: AgentExecutionResult) -> str | None:
    key = agent_result_position_key(result)
    return None if key is None else sha256(repr(key).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _AlternativeResolution:
    """What a conflicting alternative group came to: one synthesized answer, or a human question."""

    member_ids: tuple[str, ...]
    answer: AgentExecutionResult | None = None
    question: HumanRequest | None = None
    # A human already replied to ``question``; the reply does not select a position.
    answered: bool = False

    def goal_replacements(self) -> dict[str, AgentExecutionResult | None]:
        """The synthesized answer stands for the whole group; an unresolved group offers nothing."""
        replacements: dict[str, AgentExecutionResult | None] = dict.fromkeys(self.member_ids)
        replacements[self.member_ids[0]] = self.answer
        return replacements


def _recorded_alternative_outcome(
    task: Task,
    graph: ExecutionGraph,
    member_ids: tuple[str, ...],
) -> dict[str, Any] | None:
    """The record on the graph, or on the checkpoint a resumed run was restored from."""
    metadata = [node.metadata for node in graph.nodes if node.node_id in member_ids]
    checkpoint = task.runtime.orchestration.runtime_checkpoint
    snapshot = None if checkpoint is None else checkpoint.graph_snapshot
    if snapshot and snapshot.get("graph_id") == graph.graph_id:
        nodes = snapshot.get("nodes")
        if isinstance(nodes, list):
            metadata.extend(
                node.get("metadata") or {}
                for node in nodes
                if isinstance(node, dict) and node.get("node_id") in member_ids
            )
    for item in metadata:
        record = item.get(ALTERNATIVE_RESOLUTION_NODE_KEY)
        if (
            isinstance(record, dict)
            and record.get("plan_revision") == graph.plan_revision
            and record.get("members") == list(member_ids)
        ):
            return record
    return None


def agent_result_evidence_refs(result: AgentExecutionResult) -> tuple[EvidenceReferenceId, ...]:
    refs = {
        value
        for item in result.evidence
        for value in (item.get("evidence_ref"), item.get("evidence_id"))
        if isinstance(value, str) and value and value == value.strip()
    }
    return tuple(validate_evidence_reference_id(value) for value in sorted(refs | cited_artifact_digests(result)))


def _disagreement_with_results(
    identity: DecisionIdentity,
    results: dict[str, AgentExecutionResult],
    deliberated: DecisionDisagreementArtifact | None,
    question: str,
) -> DecisionDisagreementArtifact:
    """Keep the run's own results as positions, apart from whatever the Council proposed."""
    positions = tuple(
        disagreement_position(
            proposal_ref=decision_proposal_ref(
                identity=identity,
                lineage_ref=decision_lineage_ref(
                    identity.version,
                    validate_decision_branch_id(f"plan-step-result.{step_id}"),
                ),
            ),
            summary=(
                f"Result of plan step {step_id} (an existing run result, not a Council proposal): "
                f"{result.summary.strip() or '<no summary>'}"
            ),
            evidence_refs=agent_result_evidence_refs(result),
        )
        for step_id, result in results.items()
    )
    refs = tuple(position.proposal_ref for position in positions)
    conflicts: tuple[DisagreementConflict, ...] = ()
    questions: tuple[UnresolvedQuestion, ...] = ()
    if len(refs) >= 2:
        conflicts = (
            disagreement_conflict(
                dimension="alternative_group",
                proposal_refs=refs,
                summary="The alternatives of one question gave different answers.",
            ),
        )
        questions = (unresolved_question(question=question, related_proposal_refs=refs),)
    if deliberated is not None:
        refs += deliberated.proposal_refs
        positions += deliberated.positions
        conflicts += deliberated.conflicts
        questions += tuple(item for item in deliberated.unresolved_questions if item.question != question)
    artifact = decision_disagreement_artifact(
        proposal_refs=refs,
        positions=positions,
        conflicts=conflicts,
        unresolved_questions=questions,
    )
    if deliberated is None:
        return artifact
    return replace(
        artifact,
        excluded_evidence=deliberated.excluded_evidence,
        absent_participants=deliberated.absent_participants,
        justifying_evidence_refs=deliberated.justifying_evidence_refs,
    )


def _disagreement_record(artifact: DecisionDisagreementArtifact) -> dict[str, Any]:
    return {
        "positions": [
            {
                "branch": str(position.proposal_ref.lineage_ref.branch_id),
                "summary": position.summary,
                "evidence_refs": [str(ref) for ref in position.evidence_refs],
            }
            for position in artifact.positions
        ],
        "unresolved_questions": [item.question for item in artifact.unresolved_questions],
        "excluded_evidence": [
            [str(ref.lineage_ref.branch_id), str(evidence), reason]
            for ref, evidence, reason in artifact.excluded_evidence
        ],
        "absent_participants": [list(item) for item in artifact.absent_participants],
        "justifying_evidence_refs": [str(ref) for ref in artifact.justifying_evidence_refs],
    }


async def _verify_goal(
    task: Task,
    binding: GoalRunBinding,
    plan: NexusPlan,
    graph: ExecutionGraph,
    replacements: dict[str, AgentExecutionResult | None] | None = None,
) -> GoalProjectionRequest:
    """Offer each node result to the criteria its plan step covers and verify them."""
    execution = _active_decision_lineage(task)
    # A single step without declared coverage is the admitted "whole objective" plan.
    whole = len(plan.steps) == 1 and not plan.steps[0].covers_criteria
    results = {node.node_id: node.execution_result for node in graph.nodes} | (replacements or {})
    artifacts: list[GoalCriterionArtifact] = []
    for step in plan.steps:
        result = results.get(step.step_id)
        if result is None or result.status is not AgentExecutionStatus.COMPLETED:
            continue
        covered = [item.criterion_id for item in binding.goal.success_criteria] if whole else step.covers_criteria
        artifacts.extend(
            GoalCriterionArtifact(
                criterion_id=GoalCriterionId(criterion_id),
                execution=execution,
                plan_id=plan.plan_id,
                plan_revision=plan.revision,
                result=result,
            )
            for criterion_id in covered
        )
    current = binding.current_goal_ref()
    evidence = (
        VerifiedGoalEvidence(())
        if current is None
        else await verify_goal_criteria(
            goal=binding.goal,
            goal_ref=binding.goal_ref,
            current_goal_ref=current,
            tenant_id=task.tenant_id,
            execution=execution,
            current_plan_id=plan.plan_id,
            current_plan_revision=graph.plan_revision,
            artifacts=artifacts,
            verifiers=binding.verifiers,
        )
    )
    return GoalProjectionRequest(goal=binding.goal, goal_ref=binding.goal_ref, evidence=evidence)


def graph_failure_validation_errors(
    graph: ExecutionGraph,
    failed_nodes: list[str],
) -> list[str]:
    """Preserve typed node validation failures alongside graph-level failure markers."""
    errors: list[str] = [f"graph node failed: {failed_nodes}"]
    for node in graph.nodes:
        if node.node_id not in failed_nodes:
            continue
        node_errors = node.metadata.get(NODE_VALIDATION_ERRORS_METADATA_KEY)
        if isinstance(node_errors, list) and node_errors:
            errors.extend(str(item) for item in node_errors)
            continue
        critic_feedback = node.metadata.get("critic_feedback")
        if isinstance(critic_feedback, list) and critic_feedback:
            errors.extend(str(item) for item in critic_feedback)
    return list(dict.fromkeys(errors))


@dataclass(slots=True)
class GraphPhaseOutcome:
    """Result of the graph execution phase; ``early_result`` short-circuits NexusLoop."""

    early_result: TaskResult | None = None
    executions: list[AgentExecutionResult] | None = None
    retry_records: list[RetryRecord] | None = None
    graph: ExecutionGraph | None = None
    plan: NexusPlan | None = None
    final_validation: ValidationResult | None = None
    deferred_persisted_trace_finalize: DeferredPersistedTraceFinalize | None = None
    graph_final_decision_evaluated: bool = False
    goal_completion: GoalCompletionProjection | None = None


@dataclass
class NexusGraphRunner:
    registry: AgentRegistryRead
    graph_executor: GraphExecutor
    validation_engine: AgentExecutionValidationEnginePort
    composer: FinalResponseComposer
    hitl: NexusHitlRunner
    events: NexusRuntimeEventPublisher
    finish_task: NexusFinishTaskFn
    finalize_trace: FinalizeFn
    maybe_checkpoint: CheckpointFn
    attempt_lifecycle: AttemptLifecycleService
    execution_terminal: ExecutionTerminalService
    execution_lineage_persistence: ExecutionLineagePersistence | None = None
    max_run_retries: int = 0
    production_mode: bool = False
    hitl_continuation: InternalOrchestrationContinuation | None = None
    decision_flow_gate: DecisionFlowGate[AgentExecutionResult] | None = None
    council: GraphCouncil | None = None
    decision_exposure_session: NexusDecisionExposureRunSession | None = None

    def _attempt_retry_service(self) -> ExecutionAttemptRetryService:
        return ExecutionAttemptRetryService(
            self.attempt_lifecycle,
            lineage_persistence=self.execution_lineage_persistence,
            production_mode=self.production_mode,
        )

    def _current_attempt_number(self, task: Task, run_id: RunId) -> int:
        generation = self.attempt_lifecycle.get_current_generation(
            tenant_id=task.tenant_id,
            run_id=run_id,
        )
        return generation if generation is not None else 1

    def _ensure_attempt_lifecycle_seeded(
        self,
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId,
    ) -> None:
        """Align in-process graph execution with background re-entry attempt authority."""
        if (
            self.attempt_lifecycle.get_active_attempt_id(
                tenant_id=task.tenant_id,
                run_id=run_id,
            )
            is not None
        ):
            return
        try:
            self.attempt_lifecycle.record_initial_attempt(
                tenant_id=task.tenant_id,
                run_id=run_id,
                attempt_id=attempt_id,
            )
        except AttemptLifecycleError:
            if (
                self.attempt_lifecycle.get_active_attempt_id(
                    tenant_id=task.tenant_id,
                    run_id=run_id,
                )
                is None
            ):
                raise

    def _transition_attempt_for_retry(
        self,
        task: Task,
        *,
        run_id: RunId,
        expected_attempt_id: AttemptId,
    ) -> AttemptId | None:
        attempt_number = self._current_attempt_number(task, run_id)
        resilience_policy = _resilience_policy_from_task(task)
        max_attempts = resilience_policy.max_attempts if resilience_policy is not None else 3
        retry_service = self._attempt_retry_service()
        backoff = retry_service.compute_backoff(
            attempt_number=attempt_number,
            resilience_policy=resilience_policy,
        )
        now_monotonic = time.monotonic()
        request = ExecutionRetryEligibilityRequest(
            classification=classify_retry_failure(reason="graph_retry", failure_class=FailureClass.QUALITY_ERROR),
            attempt_number=attempt_number,
            max_attempts=max_attempts,
            cancelled=CancellationCoordinator.is_requested(task.metadata),
            proposed_backoff_seconds=backoff,
            now_monotonic=now_monotonic,
            global_deadline_monotonic=peek_active_execution_global_deadline_monotonic(),
        )
        try:
            transition = retry_service.transition_for_retry(
                tenant_id=task.tenant_id,
                task_id=task.task_id,
                run_id=run_id,
                expected_attempt_id=expected_attempt_id,
                request=request,
                context_inheritance=self.graph_executor.child_context_inheritance,
            )
        except AttemptLifecycleError as exc:
            if str(exc) == DURABLE_ATTEMPT_LIFECYCLE_REQUIRED_MSG:
                raise
            return None
        if transition is None:
            return None
        return transition.active_attempt_id

    async def _finalize_or_defer_persisted_trace(
        self,
        trace_emitter: TaskTraceEmitter,
        executions: list[AgentExecutionResult],
        *,
        task: Task,
        hold_persisted_trace_finalize: bool,
    ) -> DeferredPersistedTraceFinalize | None:
        if not isinstance(trace_emitter, PersistingTaskTraceEmitter):
            return None
        if hold_persisted_trace_finalize:
            from intergrax.contracts.execution_identity import (
                require_active_execution_id,
                require_active_execution_identity,
            )

            active_run_id, active_attempt_id = require_active_execution_identity()
            return DeferredPersistedTraceFinalize(
                trace_emitter=trace_emitter,
                task=task,
                executions=tuple(executions),
                run_id=active_run_id,
                attempt_id=active_attempt_id,
                execution_id=require_active_execution_id(),
            )
        await self.finalize_trace(trace_emitter, executions, task_id=task.task_id)
        return None

    async def run(
        self,
        task: Task,
        *,
        plan: NexusPlan,
        graph: ExecutionGraph,
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
        hold_persisted_trace_finalize: bool = False,
        goal_request: GoalProjectionRequest | None = None,
        goal_binding: GoalRunBinding | None = None,
    ) -> GraphPhaseOutcome:
        if goal_binding is not None and goal_request is not None:
            raise ValueError("pass either goal_request or goal_binding")
        if goal_request is not None:
            goal_request.require_bound_to(tenant_id=task.tenant_id)
        callbacks = GraphTraceCallbacks(task=task, trace_emitter=trace_emitter)
        runtime_diagnostic_port = callbacks.runtime_diagnostic_trace_port()
        retry_codes = frozenset({RuntimeErrorCode.VALIDATION_ERROR}) if self.max_run_retries > 0 else frozenset()
        coordinator = RetryCoordinator(
            max_run_retries=self.max_run_retries,
            retry_run_on=retry_codes,
        )

        if plan.graph_retry_on_error is not None:
            self.graph_executor.set_retry_policy(
                RetryPolicy(max_retries=plan.graph_retry_on_error),
            )

        seed_run_id, seed_attempt_id = self.graph_executor.execution_identity.require()
        self._ensure_attempt_lifecycle_seeded(
            task,
            run_id=seed_run_id,
            attempt_id=seed_attempt_id,
        )

        async def on_retry(record: RetryRecord) -> None:
            callbacks.on_retry(record)
            run_id, attempt_id = self.graph_executor.execution_identity.require()
            await self.events.publish(
                coordinator.scheduled_event_for_agent_retry(
                    task,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    record=record,
                ),
                task=task,
            )
            # A local retry keeps Run, Attempt and Execution; only a whole-Run retry
            # opens a new Attempt (IIS-W6-03). Retry execution in production still
            # requires a durable attempt lifecycle.
            if self.production_mode:
                self.attempt_lifecycle.require_durable()
            await self.events.publish(
                RetryCoordinator.build_started_event(
                    task,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    scope="agent",
                    retry_ordinal=record.attempt,
                    reason=record.reason,
                ),
                task=task,
            )

        async def on_plan_revised(revised_graph: ExecutionGraph) -> None:
            nonlocal plan
            plan = _accepted_plan(task, plan)
            self.graph_executor.sync_execution_tree_into_task(task)
            await self.maybe_checkpoint(
                task,
                progress_message="plan revised",
                plan=plan,
                graph=revised_graph,
            )

        refused = self._superseded_answer(task, _accepted_plan(task, plan))
        if refused is not None:
            return await self._refuse_superseded_answer(
                task,
                refused,
                plan=plan,
                graph=graph,
                lifecycle=lifecycle,
                trace_emitter=trace_emitter,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )

        run_attempt = 0
        executions: list[AgentExecutionResult] = []
        retry_records: list[RetryRecord] = []
        graph_cancelled = False
        while True:
            try:
                (
                    executions,
                    attempt_retries,
                    graph,
                    graph_cancelled,
                ) = await self.graph_executor.execute(
                    graph,
                    task,
                    plan_criteria=plan.validation_criteria,
                    on_retry=on_retry,
                    on_node_start=callbacks.on_node_start,
                    on_node_complete=callbacks.on_node_complete,
                    on_plan_revised=on_plan_revised,
                    runtime_diagnostic_trace_port=runtime_diagnostic_port,
                    current_goal_ref=None if goal_binding is None else goal_binding.current_goal_ref,
                )
            except (ExecutionBudgetExhaustedError, BudgetExceededError) as exhausted:
                return await self._stop_on_exhausted_budget(
                    task,
                    exhausted,
                    plan=_accepted_plan(task, plan),
                    graph=graph,
                    retry_records=retry_records,
                    lifecycle=lifecycle,
                    trace_emitter=trace_emitter,
                    runtime_event_metric_scope=runtime_event_metric_scope,
                )
            retry_records.extend(attempt_retries)
            failed_nodes = [n.node_id for n in graph.nodes if n.status == ExecutionNodeStatus.FAILED]
            if graph_cancelled:
                break
            if _non_progress_stop_reason(task) is not None:
                task.metadata["reasoning_failure_kind"] = ReasoningFailureKind.PLANNER_NON_PROGRESS.value
                _record_controlled_stop(task, ControlledStopReason.NON_PROGRESS)
                break
            if not failed_nodes:
                break
            if any(self.graph_executor.has_unsettled_effect(task, n) for n in graph.nodes if n.node_id in failed_nodes):
                _record_controlled_stop(task, ControlledStopReason.AWAITING_RECONCILIATION)
                break
            # No policy decision reserves a step here, so an ESCALATE choice stops like STOP.
            node_reason = _failed_run_stop_reason(graph)
            selection = coordinator.select_run_recovery(
                attempt=run_attempt,
                error_code=RuntimeErrorCode.VALIDATION_ERROR,
                policy_blocked=node_reason is ControlledStopReason.DENIED,
            )
            if (
                RuntimeErrorCode.VALIDATION_ERROR not in retry_codes
                or selection.chosen is not RecoveryStrategy.RETRY
                or is_safe_stop(node_reason)
            ):
                obstacle_reason = None if selection.obstacle is None else stop_reason_for_obstacle(selection.obstacle)
                _record_controlled_stop(
                    task,
                    _failed_run_stop_reason(graph, obstacle_reason)
                    or obstacle_reason
                    or ControlledStopReason.IMPOSSIBLE,
                )
                break
            run_id, attempt_id = self.graph_executor.execution_identity.require()
            await self.events.publish(
                coordinator.scheduled_event_for_run_retry(
                    task,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    attempt=run_attempt + 1,
                    error_code=RuntimeErrorCode.VALIDATION_ERROR,
                ),
                task=task,
            )
            new_attempt_id = self._transition_attempt_for_retry(
                task,
                run_id=run_id,
                expected_attempt_id=attempt_id,
            )
            if new_attempt_id is None:
                break
            await self.events.publish(
                RetryCoordinator.build_started_event(
                    task,
                    run_id=run_id,
                    attempt_id=new_attempt_id,
                    scope="run",
                    retry_ordinal=run_attempt + 1,
                    reason=RuntimeErrorCode.VALIDATION_ERROR.value,
                ),
                task=task,
            )
            run_attempt += 1
            for node in graph.nodes:
                if node.status is ExecutionNodeStatus.FAILED:
                    node.status = ExecutionNodeStatus.PENDING
                    node.execution_result = None

        early = await self._handle_graph_pass_outcome(
            task,
            plan=plan,
            graph=graph,
            executions=executions,
            retry_records=retry_records,
            graph_cancelled=graph_cancelled,
            lifecycle=lifecycle,
            trace_emitter=trace_emitter,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        if early is not None:
            return early

        final_validation = ValidationResult(valid=True)
        resolution = await self._resolve_alternative_group(task, plan, graph)
        if CancellationCoordinator.is_requested(task.metadata):
            return await self._handle_cancellation(
                task,
                plan=plan,
                graph=graph,
                executions=executions,
                retry_records=retry_records,
                lifecycle=lifecycle,
                trace_emitter=trace_emitter,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )
        if resolution is not None and resolution.answer is not None:
            grouped = [node.execution_result for node in graph.nodes if node.node_id in resolution.member_ids]
            executions = [
                *(item for item in executions if not any(item is result for result in grouped)),
                resolution.answer,
            ]
        elif resolution is not None and resolution.question is not None and not resolution.answered:
            members = [
                node.execution_result
                for node in graph.nodes
                if node.node_id in resolution.member_ids and node.execution_result is not None
            ]
            paused = (members or executions)[-1].model_copy(
                update={
                    "status": AgentExecutionStatus.NEEDS_INPUT,
                    "summary": resolution.question.prompt,
                    "human_request": resolution.question,
                },
            )
            return await self._handle_needs_input(
                task,
                plan=plan,
                graph=graph,
                executions=[*executions, paused],
                retry_records=retry_records,
                lifecycle=lifecycle,
                trace_emitter=trace_emitter,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )
        if resolution is not None and resolution.answered:
            # Both positions stay on the record; neither is accepted and nothing reports success.
            final_validation = ValidationResult(valid=False, errors=[ALTERNATIVE_UNRESOLVED_ERROR])
        elif executions:
            final_agent = self.registry.get(executions[-1].agent_id)
            final_contract = final_agent.get_contract()
            active_run_id, active_attempt_id = require_active_execution_identity()
            if self.decision_flow_gate is not None and self.decision_flow_gate.supports_scope(
                DecisionFlowScope.GRAPH_FINAL
            ):
                from intergrax.runtime.decision_flow_host import (
                    agent_execution_decision_context,
                    agent_execution_identity_seed,
                    build_agent_execution_flow_request,
                    decision_flow_result_to_validation_result,
                    evaluate_agent_execution_flow,
                )

                decision_context = agent_execution_decision_context(
                    task_id=task.task_id,
                    run_id=active_run_id,
                    attempt_id=active_attempt_id,
                    tenant_id=task.tenant_id,
                )
                identity_seed = agent_execution_identity_seed(
                    context=decision_context,
                    namespace="graph.final",
                    subject=graph.graph_id,
                )
                # Safety cap only: the gate counts revisions and returns EXHAUSTED.
                safety_cap = self.decision_flow_gate.capabilities.revision_policy.max_revisions
                revision_passes = 0
                revision_unmatched = False
                flow_results: list[DecisionFlowResult[AgentExecutionResult]] = []
                flow_result: DecisionFlowResult[AgentExecutionResult] | None = None
                while True:
                    flow_request = build_agent_execution_flow_request(
                        execution=executions[-1],
                        identity_seed=identity_seed,
                        flow_scope=DecisionFlowScope.GRAPH_FINAL,
                        revision_of=flow_result,
                    )
                    flow_result = await evaluate_agent_execution_flow(
                        self.decision_flow_gate,
                        flow_request,
                    )
                    flow_results.append(flow_result)
                    if not (
                        flow_result.host_action is DecisionFlowHostAction.BLOCK
                        and flow_result.revision_decision is not None
                        and flow_result.revision_decision.disposition is DecisionRevisionDisposition.ALLOWED
                        and revision_passes < safety_cap
                    ):
                        break
                    final_node = next(
                        (n for n in graph.nodes if n.execution_result is executions[-1]),
                        None,
                    )
                    if final_node is None:
                        # Fail closed: no node matches the judged result, so the
                        # non-terminal ALLOWED verdict is blocked and not exposed.
                        revision_unmatched = True
                        break
                    revision_passes += 1
                    rerun = await self._rerun_final_node_for_decision_revision(
                        task,
                        plan=plan,
                        graph=graph,
                        final_node=final_node,
                        flow_result=flow_result,
                        retry_records=retry_records,
                        callbacks=callbacks,
                        runtime_diagnostic_port=runtime_diagnostic_port,
                        on_retry=on_retry,
                    )
                    rerun_executions, rerun_cancelled = rerun
                    executions = [
                        *(e for e in executions[:-1]),
                        *rerun_executions,
                    ]
                    early = await self._handle_graph_pass_outcome(
                        task,
                        plan=plan,
                        graph=graph,
                        executions=executions,
                        retry_records=retry_records,
                        graph_cancelled=rerun_cancelled,
                        lifecycle=lifecycle,
                        trace_emitter=trace_emitter,
                        runtime_event_metric_scope=runtime_event_metric_scope,
                    )
                    if early is not None:
                        # Terminal path: keep already evaluated passes visible.
                        session = self.decision_exposure_session
                        if session is not None:
                            session.graph_final_flow_results.extend(flow_results)
                        return early
                    if not rerun_executions:
                        break
                if self.decision_exposure_session is not None:
                    from intergrax.runtime.nexus.orchestration.nexus_decision_exposure import (
                        append_graph_decision_flow_exposure_candidate,
                    )

                    session = self.decision_exposure_session
                    session.graph_final_flow_results.extend(flow_results)
                    if not revision_unmatched:
                        append_graph_decision_flow_exposure_candidate(
                            session,
                            flow_result=flow_result,
                            identity_seed=identity_seed,
                        )
                if flow_result.host_action is DecisionFlowHostAction.PENDING_HUMAN:
                    pending = flow_result.human_review_pending
                    if pending is None:
                        raise RuntimeError("PENDING_HUMAN carries no human review request")
                    executions[-1] = executions[-1].model_copy(
                        update={
                            "status": AgentExecutionStatus.NEEDS_INPUT,
                            "human_request": HumanRequest(
                                request_id=str(pending.request.request_id),
                                prompt=f"Review the final result ({pending.request.reason_code})",
                                options=["approve", "reject"],
                            ),
                        },
                    )
                    return await self._handle_needs_input(
                        task,
                        plan=plan,
                        graph=graph,
                        executions=executions,
                        retry_records=retry_records,
                        lifecycle=lifecycle,
                        trace_emitter=trace_emitter,
                        runtime_event_metric_scope=runtime_event_metric_scope,
                    )
                final_validation = decision_flow_result_to_validation_result(flow_result)
            else:
                lifecycle.transition(task, TaskState.VALIDATING)
                final_validation = self.validation_engine.validate(
                    executions[-1],
                    contract=final_contract,
                    capability=task.context.capability,
                    plan_criteria=plan.validation_criteria,
                )

        # VALIDATING admits no human pause, so a gated run enters it only once the gate asked for none.
        lifecycle.transition(task, TaskState.VALIDATING)
        if not final_validation.valid:
            final_state = TaskState.FAILED
        elif any(e.status == AgentExecutionStatus.PARTIAL for e in executions) or (
            len(executions) > 1 and not all(e.status == AgentExecutionStatus.COMPLETED for e in executions)
        ):
            final_state = _partial_completion_state(task)
        elif task.runtime.orchestration.needs_more_information:
            final_state = TaskState.NEEDS_MORE_INFORMATION
        else:
            final_state = TaskState.COMPLETED

        goal_completion: GoalCompletionProjection | None = None
        if goal_binding is not None:
            goal_request = await _verify_goal(
                task,
                goal_binding,
                plan,
                graph,
                None if resolution is None else resolution.goal_replacements(),
            )
        if goal_request is not None:
            goal_completion = _project_goal(task, goal_request, final_state)
            if final_state is TaskState.COMPLETED and not goal_completion.verified:
                # An incomplete goal is never reported as a plain success.
                final_state = _partial_completion_state(task)
                goal_completion = replace(goal_completion, execution_state=final_state)
        lifecycle.transition(task, final_state)

        deferred_finalize = await self._finalize_or_defer_persisted_trace(
            trace_emitter,
            executions,
            task=task,
            hold_persisted_trace_finalize=hold_persisted_trace_finalize,
        )

        graph_final_evaluated = False
        exposure_session = self.decision_exposure_session
        if exposure_session is not None:
            graph_final_evaluated = exposure_session.graph_final_evaluation_occurred
        return GraphPhaseOutcome(
            executions=executions,
            retry_records=retry_records,
            graph=graph,
            plan=plan,
            final_validation=final_validation,
            deferred_persisted_trace_finalize=deferred_finalize,
            graph_final_decision_evaluated=graph_final_evaluated,
            goal_completion=goal_completion,
        )

    async def _resolve_alternative_group(
        self,
        task: Task,
        plan: NexusPlan,
        graph: ExecutionGraph,
    ) -> _AlternativeResolution | None:
        """
        Settle the plan's alternative group before the graph-final gate (IIS-W4-05).

        ``None`` means there is nothing to settle. A conflict yields a Council candidate, which the
        gate still has to accept, or the question for a human. The outcome is recorded on the member
        nodes, so a resumed run does not deliberate again.
        """
        group = [step for step in plan.steps if step.alternative_group is not None]
        group_name = next((step.alternative_group for step in group), None)
        if group_name is None:
            return None
        member_ids = tuple(sorted(step.step_id for step in group))
        nodes = {node.node_id: node for node in graph.nodes if node.node_id in member_ids}
        results: dict[str, AgentExecutionResult] = {}
        # A result restored from a checkpoint keeps no payload, so it cannot be shown to agree.
        live: dict[str, str | None] = {}
        for step_id in member_ids:
            node = nodes.get(step_id)
            if node is None or not node.has_current_result or node.execution_result is None:
                continue
            if node.execution_result.status is not AgentExecutionStatus.COMPLETED:
                continue
            results[step_id] = node.execution_result
            if node.status is ExecutionNodeStatus.COMPLETED:
                live[step_id] = _position_digest(node.execution_result)

        record = _recorded_alternative_outcome(task, graph, member_ids)
        if record is not None and any(record["positions"].get(step_id) != digest for step_id, digest in live.items()):
            record = None
        if record is None:
            if len(results) < 2:
                return None
            digests = {live.get(step_id) for step_id in results}
            if len(digests) == 1 and None not in digests:
                record = {"outcome": "agreed"}
            else:
                record = await self._deliberate_alternatives(task, graph, group_name, results)
                if record is None:
                    return None
            record |= {
                "plan_revision": graph.plan_revision,
                "members": list(member_ids),
                "positions": {step_id: live.get(step_id) for step_id in results},
            }
        for node in nodes.values():
            node.metadata[ALTERNATIVE_RESOLUTION_NODE_KEY] = record

        if record["outcome"] == "synthesized":
            return _AlternativeResolution(member_ids, answer=AgentExecutionResult.model_validate(record["answer"]))
        if record["outcome"] != "unresolved":
            return None
        question = HumanRequest.model_validate(record["question"])
        resolved = task.runtime.governance.hitl_resolution
        return _AlternativeResolution(
            member_ids,
            question=question,
            answered=resolved is not None and resolved.human_request_id == question.request_id,
        )

    async def _deliberate_alternatives(
        self,
        task: Task,
        graph: ExecutionGraph,
        group_name: str,
        results: dict[str, AgentExecutionResult],
    ) -> dict[str, Any] | None:
        """Run the declared Council once; every other path ends unresolved. ``None``: cancelled."""
        from intergrax.runtime.decision_flow_host import (
            agent_execution_decision_context,
            agent_execution_identity_seed,
        )

        if CancellationCoordinator.is_requested(task.metadata):
            return None
        run_id, attempt_id = require_active_execution_identity()
        seed = agent_execution_identity_seed(
            context=agent_execution_decision_context(
                task_id=task.task_id,
                run_id=run_id,
                attempt_id=attempt_id,
                tenant_id=task.tenant_id,
                execution_id=require_active_execution_id(),
            ),
            namespace="graph.alternatives",
            subject=f"{graph.graph_id}:{graph.plan_revision}:{group_name}",
        )
        identity = DecisionIdentity(
            decision_id=mint_decision_id(),
            version=initial_decision_version(),
            scope=seed.scope,
            tenant_id=seed.tenant_id,
            execution=seed.execution,
        )
        question = (
            f"Plan steps {', '.join(results)} of alternative group {group_name!r} gave different answers. "
            "Which answer is correct?"
        )
        deliberation: CouncilDeliberationResult[AgentExecutionResult] | None = None
        gate = self.decision_flow_gate
        if self.council is None:
            reason = "no_council_declared"
        elif gate is None or not gate.supports_scope(DecisionFlowScope.GRAPH_FINAL):
            reason = "no_graph_final_gate"
        else:
            budget = peek_active_execution_budget()
            messages = [
                ChatMessage(role="user", content=task.message or f"Answer the question of group {group_name!r}."),
            ]
            messages.extend(
                ChatMessage(
                    role="user",
                    content=untrusted_proposal_message_content(
                        f"Existing result of plan step {step_id}: {result.summary}\n"
                        f"Evidence references: {', '.join(agent_result_evidence_refs(result)) or 'none'}",
                    ),
                )
                for step_id, result in results.items()
            )
            try:
                deliberation = await self.council(
                    deliberation_input=CouncilDeliberationInput(
                        identity=identity,
                        task_messages=tuple(messages),
                        context_surfaces=(),
                        output_type=AgentExecutionResult,
                        artifact_kind=validate_decision_artifact_kind("agent.execution.result"),
                    ),
                    budget_ledger=None if budget is None else budget.ledger,
                )
            except Exception as exc:  # a failed Council accepts nothing
                reason = f"council_failed:{type(exc).__name__}"
            else:
                candidate = deliberation.candidate
                if (
                    deliberation.disposition is CouncilResolutionDisposition.SYNTHESIZED
                    and candidate is not None
                    and candidate.artifact.content.status is AgentExecutionStatus.COMPLETED
                ):
                    # The graph's own agent stands behind the answer; the gate judges its content.
                    answer = candidate.artifact.content.model_copy(
                        update={"agent_id": list(results.values())[-1].agent_id, "run_id": str(run_id)},
                    )
                    disagreement = _disagreement_with_results(
                        identity,
                        results,
                        deliberation.disagreement,
                        question,
                    )
                    return {
                        "outcome": "synthesized",
                        "answer": answer.model_dump(mode="json"),
                        "disagreement": _disagreement_record(disagreement),
                    }
                code = deliberation.deadlock_reason
                reason = "unusable_candidate" if code is None else code.value
        disagreement = _disagreement_with_results(
            identity,
            results,
            None if deliberation is None else deliberation.disagreement,
            question,
        )
        recorded = _disagreement_record(disagreement)
        human_request = HumanRequest(
            request_id=f"alternative-conflict:{graph.graph_id}:{graph.plan_revision}:{group_name}",
            prompt=f"{question} ({reason})",
            options=list(results),
            context_artifacts=[dumps(recorded, sort_keys=True)],
        )
        return {
            "outcome": "unresolved",
            "reason": reason,
            "question": human_request.model_dump(mode="json"),
            "disagreement": recorded,
        }

    async def _handle_cancellation(
        self,
        task: Task,
        *,
        plan: NexusPlan,
        graph: ExecutionGraph,
        executions: list[AgentExecutionResult],
        retry_records: list[RetryRecord],
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> GraphPhaseOutcome:
        run_id, _ = require_active_execution_identity()
        reason = str(task.metadata.get(CANCELLATION_REASON_KEY, ""))
        self.execution_terminal.record_cancellation(
            tenant_id=task.tenant_id,
            task_id=task.task_id,
            run_id=run_id,
            reason=reason,
            production_mode=self.production_mode,
        )
        await self.events.publish_from_task_state(
            task,
            message="task cancellation propagated",
            event_type=RuntimeEventType.CANCELLED,
            phase=ExecutionPhase.COMPLETION,
            payload={"reason": reason},
        )
        lifecycle.transition(task, TaskState.VALIDATING)
        lifecycle.transition(task, TaskState.CANCELLED)
        # Runtime cleanup only — durable terminal authority blocks future resume.
        CancellationCoordinator.clear_checkpoint_state(task)
        CancellationCoordinator.clear(task)
        if isinstance(trace_emitter, PersistingTaskTraceEmitter):
            await self.finalize_trace(trace_emitter, executions, task_id=task.task_id)
        early = await self.finish_task(
            task,
            trace_emitter,
            answer=self.composer.compose_summary(executions),
            executions=executions,
            validation=ValidationResult(valid=False, errors=["task_cancelled"]),
            plan=plan,
            retry_records=retry_records,
            graph_id=graph.graph_id,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        return GraphPhaseOutcome(early_result=early)

    async def _handle_graph_pass_outcome(
        self,
        task: Task,
        *,
        plan: NexusPlan,
        graph: ExecutionGraph,
        executions: list[AgentExecutionResult],
        retry_records: list[RetryRecord],
        graph_cancelled: bool,
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> GraphPhaseOutcome | None:
        """Cancellation, NEEDS_INPUT and failed-node handling shared by every graph pass."""
        if graph_cancelled or CancellationCoordinator.is_requested(task.metadata):
            return await self._handle_cancellation(
                task,
                plan=plan,
                graph=graph,
                executions=executions,
                retry_records=retry_records,
                lifecycle=lifecycle,
                trace_emitter=trace_emitter,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )
        if executions and executions[-1].status == AgentExecutionStatus.NEEDS_INPUT:
            return await self._handle_needs_input(
                task,
                plan=plan,
                graph=graph,
                executions=executions,
                retry_records=retry_records,
                lifecycle=lifecycle,
                trace_emitter=trace_emitter,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )
        failed_nodes = [n.node_id for n in graph.nodes if n.status == ExecutionNodeStatus.FAILED]
        if failed_nodes or _non_progress_stop_reason(task) is not None:
            return await self._handle_graph_failure(
                task,
                plan=plan,
                graph=graph,
                executions=executions,
                retry_records=retry_records,
                failed_nodes=failed_nodes,
                lifecycle=lifecycle,
                trace_emitter=trace_emitter,
                runtime_event_metric_scope=runtime_event_metric_scope,
            )
        return None

    async def _rerun_final_node_for_decision_revision(
        self,
        task: Task,
        *,
        plan: NexusPlan,
        graph: ExecutionGraph,
        final_node: ExecutionNode,
        flow_result: DecisionFlowResult[AgentExecutionResult],
        retry_records: list[RetryRecord],
        callbacks: GraphTraceCallbacks,
        runtime_diagnostic_port: Any,
        on_retry: Any,
    ) -> tuple[list[AgentExecutionResult], bool]:
        """Re-run only the judged node with Decision challenge findings as ``critic_feedback``."""
        feedback = [
            record.challenge.finding.message
            for record in flow_result.verification_result.stage_records
            if record.challenge is not None
        ] or [flow_result.authority_reason or "decision_revision_required"]
        final_node.metadata["critic_feedback"] = feedback
        try:
            new_executions, attempt_retries, _graph, cancelled = await self.graph_executor.execute_node_revision(
                graph,
                task,
                final_node,
                plan_criteria=plan.validation_criteria,
                on_retry=on_retry,
                on_node_start=callbacks.on_node_start,
                on_node_complete=callbacks.on_node_complete,
                runtime_diagnostic_trace_port=runtime_diagnostic_port,
            )
        finally:
            final_node.metadata.pop("critic_feedback", None)
        retry_records.extend(attempt_retries)
        return new_executions, cancelled

    @staticmethod
    def _superseded_answer(task: Task, plan: NexusPlan) -> str | None:
        """
        Why the human answer behind this resume cannot be used under the accepted plan.

        A matching answer is checked once: the binding is dropped, so a later revision of the run
        does not refuse an answer that was already used.
        """
        gov = task.runtime.governance
        resolution, request = gov.hitl_resolution, gov.human_request
        if resolution is None or request is None or resolution.human_request_id != request.request_id:
            return None
        violation = superseded_plan_violation(request, plan_id=plan.plan_id, revision=plan.revision)
        if violation is None:
            gov.human_request = without_plan_binding(request)
            task.sync_metadata()
        return violation

    async def _refuse_superseded_answer(
        self,
        task: Task,
        violation: str,
        *,
        plan: NexusPlan,
        graph: ExecutionGraph,
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> GraphPhaseOutcome:
        """Stop before any step runs: nothing may act on an approval of another revision."""
        lifecycle.transition(task, TaskState.FAILED)
        _record_controlled_stop(task, ControlledStopReason.DENIED)
        if isinstance(trace_emitter, PersistingTaskTraceEmitter):
            await self.finalize_trace(trace_emitter, [], task_id=task.task_id)
        early = await self.finish_task(
            task,
            trace_emitter,
            answer="",
            executions=[],
            validation=ValidationResult(valid=False, errors=[violation]),
            plan=plan,
            retry_records=[],
            graph_id=graph.graph_id,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        return GraphPhaseOutcome(early_result=early)

    async def _handle_needs_input(
        self,
        task: Task,
        *,
        plan: NexusPlan,
        graph: ExecutionGraph,
        executions: list[AgentExecutionResult],
        retry_records: list[RetryRecord],
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> GraphPhaseOutcome:
        paused = executions[-1]
        created_at_utc = SystemTimeProvider.utc_now().isoformat()
        human_payload = (
            human_request_event_payload(
                paused.human_request,
                created_at_utc=created_at_utc,
            )
            if paused.human_request
            else {}
        )
        await self.events.publish_from_task_state(
            task,
            message="human approval requested",
            event_type=RuntimeEventType.HUMAN_APPROVAL_REQUESTED,
            phase=ExecutionPhase.HUMAN_APPROVAL,
            payload={"human_request": human_payload},
        )
        hook_failure = await self.hitl.run_before_human_pause(
            task,
            trace_emitter,
            lifecycle,
            agent_id=paused.agent_id,
            execution=paused,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        if hook_failure is not None:
            if isinstance(trace_emitter, PersistingTaskTraceEmitter):
                await self.finalize_trace(trace_emitter, executions, task_id=task.task_id)
            return GraphPhaseOutcome(early_result=hook_failure)
        self.graph_executor.sync_execution_tree_into_task(task)
        hitl = require_internal_hitl_continuation(self.hitl_continuation)
        run_id, attempt_id = require_active_execution_identity()
        execution_id = require_active_execution_id()
        runtime_checkpoint = task.runtime.orchestration.runtime_checkpoint
        if runtime_checkpoint is not None:
            execution_id = next(
                entry.execution_id
                for entry in runtime_checkpoint.execution_tree.entries
                if entry.parent_execution_id is None
            )
        identity = execution_continuation_identity_for_task(
            task,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
        )
        human_request = paused.human_request
        if human_request is None:
            raise RuntimeError("human_request required for graph HITL pause")
        accepted = _accepted_plan(task, plan)
        HumanTimeoutCoordinator.attach_to_task(
            task,
            bind_to_plan_revision(
                bounded_human_wait(human_request, default_wait_seconds=DEFAULT_HUMAN_WAIT_SECONDS),
                plan_id=accepted.plan_id,
                revision=accepted.revision,
            ),
        )
        pause_record = task.runtime.governance.pause_record
        if pause_record is not None and pause_record.human_request_id == human_request.request_id:
            pause_id = pause_record.pause_id
        else:
            pause_id = f"pause_{human_request.request_id}"
        governed = human_request.governed_continuation
        continuation_id = resolve_continuation_id_for_execution(paused, task=task)
        reason = governed.reason if governed is not None else ContinuationReason.COMPLIANCE
        establish_canonical_hitl_pause(
            task,
            identity=identity,
            continuation_id=continuation_id,
            reason=reason,
            pause_id=pause_id,
            human_request_id=human_request.request_id,
            capability=hitl,
            governed_correlation=governed,
            human_prompt=human_request.prompt,
            execution_interrupt=paused.execution_interrupt,
        )
        if paused.declarative_hitl_pending is not None:
            pending = paused.declarative_hitl_pending
            pause_record = task.runtime.governance.pause_record
            if pause_record is not None:
                pending = pending.model_copy(
                    update={
                        "human_request_id": pause_record.human_request_id,
                        "pause_id": pause_record.pause_id,
                    },
                )
            task.runtime.governance.declarative_hitl_pending = pending
            task.sync_metadata()
        lifecycle.transition(task, TaskState.WAITING_FOR_HUMAN)
        await self.maybe_checkpoint(
            task,
            progress_message="awaiting human input",
            plan=plan,
            graph=graph,
            last_execution=paused,
        )
        if isinstance(trace_emitter, PersistingTaskTraceEmitter):
            await self.finalize_trace(trace_emitter, executions, task_id=task.task_id)
        early = await self.finish_task(
            task,
            trace_emitter,
            answer=paused.summary,
            executions=executions,
            validation=ValidationResult(valid=False, errors=["awaiting human input"]),
            plan=plan,
            retry_records=retry_records,
            graph_id=graph.graph_id,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        return GraphPhaseOutcome(early_result=early)

    async def _stop_on_exhausted_budget(
        self,
        task: Task,
        exhausted: RuntimeError,
        *,
        plan: NexusPlan,
        graph: ExecutionGraph,
        retry_records: list[RetryRecord],
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> GraphPhaseOutcome:
        """A spent budget settles the run: the interrupted work fails and nothing further starts."""
        self.graph_executor.sync_execution_tree_into_task(task)
        interrupted = [node for node in graph.nodes if node.status is ExecutionNodeStatus.RUNNING]
        for node in interrupted:
            node.status = ExecutionNodeStatus.FAILED
            node.metadata[NODE_VALIDATION_ERRORS_METADATA_KEY] = [f"budget exhausted: {exhausted}"]
        failed_nodes = [node.node_id for node in graph.nodes if node.status is ExecutionNodeStatus.FAILED]
        unsettled = any(
            self.graph_executor.has_unsettled_effect(task, node) for node in graph.nodes if node.node_id in failed_nodes
        )
        _record_controlled_stop(
            task,
            ControlledStopReason.AWAITING_RECONCILIATION if unsettled else ControlledStopReason.BUDGET_EXHAUSTED,
        )
        return await self._handle_graph_failure(
            task,
            plan=plan,
            graph=graph,
            executions=[node.execution_result for node in graph.nodes if node.execution_result is not None],
            retry_records=retry_records,
            failed_nodes=failed_nodes,
            lifecycle=lifecycle,
            trace_emitter=trace_emitter,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )

    async def _handle_graph_failure(
        self,
        task: Task,
        *,
        plan: NexusPlan,
        graph: ExecutionGraph,
        executions: list[AgentExecutionResult],
        retry_records: list[RetryRecord],
        failed_nodes: list[str],
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
    ) -> GraphPhaseOutcome:
        lifecycle.transition(task, TaskState.VALIDATING)
        lifecycle.transition(task, TaskState.FAILED)
        # A later graph pass reaches here without the retry loop that records the stop.
        recorded = task.metadata.get(CONTROLLED_STOP_REASON_KEY)
        stop_reason = _failed_run_stop_reason(
            graph,
            next((reason for reason in _FAILURE_REASON_PRECEDENCE if reason.value == recorded), None),
            None if _non_progress_stop_reason(task) is None else ControlledStopReason.NON_PROGRESS,
        )
        if stop_reason is not None:
            _record_controlled_stop(task, stop_reason)
        # FAILED is terminal: durable resume admission rejects it (NPSC_5E_RECOVERY_CHECKPOINT_RETRY_ARCHITECTURE),
        # so persisting a checkpoint here only raised CheckpointNotResumableError and masked the node failure.
        if isinstance(trace_emitter, PersistingTaskTraceEmitter):
            await self.finalize_trace(trace_emitter, executions, task_id=task.task_id)
        early = await self.finish_task(
            task,
            trace_emitter,
            answer=self.composer.compose_summary(executions),
            executions=executions,
            validation=ValidationResult(
                valid=False,
                errors=list(
                    dict.fromkeys(
                        [
                            *graph_failure_validation_errors(graph, failed_nodes),
                            *filter(None, [_non_progress_stop_reason(task)]),
                        ]
                    )
                ),
            ),
            plan=plan,
            retry_records=retry_records,
            graph_id=graph.graph_id,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        return GraphPhaseOutcome(early_result=early)


@dataclass(slots=True)
class _VerificationTraceEmitter:
    """Canonical graph verification trace seam bound to active execution identity."""

    _run_id: RunId


def _build_critic_trace_emitter(
    *,
    task: Task,
    trace_emitter: TaskTraceEmitter,
    hooks: object | None,
) -> _VerificationTraceEmitter | None:
    """Build verification trace emitter from hook flags and active run identity."""
    if hooks is None:
        return None
    verify_node_partial = isinstance(hooks, _NodePartialVerifying) and bool(hooks.verify_node_partial)
    verify_graph_final = isinstance(hooks, _GraphFinalVerifying) and bool(hooks.verify_graph_final)
    if not verify_node_partial and not verify_graph_final:
        return None
    active_run_id, _ = require_active_execution_identity()
    _ = task
    _ = trace_emitter
    return _VerificationTraceEmitter(_run_id=active_run_id)
