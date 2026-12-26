# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Classification and planning phase (Phase Q+-N.2)."""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace

from intergrax.contracts.accepted_goal import AcceptedGoal
from intergrax.contracts.execution_identity import ActiveExecutionIdentity
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.governed_execution_governance_evidence import (
    GovernedExecutionEvaluationPoint,
)
from intergrax.contracts.progress_verdict import ProgressAction, ProgressObservation
from intergrax.contracts.reasoning_failure import ReasoningFailureKind
from intergrax.contracts.runtime_event_metric import RuntimeEventMetricScope
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.contracts.runtime_policy_context import (
    PreModelPhase,
    PreModelPolicyContext,
)
from intergrax.contracts.uaep_decision_record import DecisionRecord
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.events.trace_bridge import runtime_event_from_task_state
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.budget.consumption import consume_replan
from intergrax.runtime.execution.budget.models import ExecutionBudgetError
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
)
from intergrax.runtime.governance.governance_evidence_recorder import (
    GovernanceEvidenceRecorder,
)
from intergrax.runtime.governance.governance_policy_decision_evidence_recording import (
    record_governance_policy_decision_evidence,
)
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetExceededError
from intergrax.runtime.nexus.observability.planning_metrics import (
    record_planner_fallback,
    record_planner_latency,
    record_planning_failure,
)
from intergrax.runtime.nexus.orchestration.hitl_runner import NexusHitlRunner
from intergrax.runtime.nexus.orchestration.internal_continuation_orchestration import (
    InternalOrchestrationContinuation,
    canonical_allows_planning_progress_after_human_gate,
    execution_continuation_identity_for_task,
)
from intergrax.runtime.nexus.orchestration.internal_finish_task_fn import (
    NexusFinishTaskFn,
)
from intergrax.runtime.nexus.orchestration.non_progress import (
    PROGRESS_VERDICT_METADATA_KEY,
    assess_progress,
    history_from_plan,
    plan_signature,
    with_history,
)
from intergrax.runtime.nexus.orchestration.planning_coordination_advisory import (
    build_coordination_advisory_event,
)
from intergrax.runtime.nexus.planning.nexus_planner_protocol import (
    NexusTaskPlannerProtocol,
)
from intergrax.runtime.nexus.planning.plan_loop_models import (
    PLAN_ACCEPTED_GOAL_METADATA_KEY,
    PLAN_REPAIR_HISTORY_METADATA_KEY,
    PLAN_REPAIR_REQUEST_METADATA_KEY,
    PLAN_REPAIR_SUPPORTED_METADATA_KEY,
    PlanLoopPolicy,
)
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.nexus.planning.plan_validator import validate_nexus_plan
from intergrax.runtime.nexus.planning.task_planner import NexusPlan
from intergrax.runtime.nexus.task_classifier import TaskClassification
from intergrax.runtime.nexus.task_classifier_protocol import NexusTaskClassifierProtocol
from intergrax.runtime.policy.policy_engine import PolicyEngine
from intergrax.runtime.policy.pre_model_policy_evaluation import (
    PreModelPolicyConfigurationError,
)
from intergrax.runtime.policy.pre_model_principal import (
    require_orchestration_pre_model_governance_scope,
)
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_lifecycle import TaskLifecycle
from intergrax.runtime.task.task_trace import TaskTraceEmitter

PublishFn = Callable[[RuntimeEvent], Awaitable[None]]
CheckpointFn = Callable[..., Awaitable[None]]


@dataclass(slots=True)
class PlanningPhaseOutcome:
    early_result: TaskResult | None = None
    plan: NexusPlan | None = None
    classification: str = ""


@dataclass(slots=True)
class _PlanAdmission:
    """Result of validating and, if needed, repairing one plan."""

    plan: NexusPlan
    errors: list[str]
    proposed_step_count: int
    # ``None`` means the stop is not a planner failure (non-progress).
    stop_kind: ReasoningFailureKind | None = ReasoningFailureKind.PLANNER_VALIDATION_FAILED


@dataclass
class NexusPlanningRunner:
    classifier: NexusTaskClassifierProtocol
    planner: NexusTaskPlannerProtocol
    registry: AgentRegistryRead
    hitl: NexusHitlRunner
    publish: PublishFn
    finish_task: NexusFinishTaskFn
    maybe_checkpoint: CheckpointFn
    policy_engine: PolicyEngine | None = None
    emit_coordination_advisory: bool = False
    denied_planner_model_ids: tuple[str, ...] = ()
    planner_model_id: str | None = None
    execution_identity: ActiveExecutionIdentity | None = None
    hitl_continuation: InternalOrchestrationContinuation | None = None
    governance_evidence_recorder: GovernanceEvidenceRecorder | None = None
    production_mode: bool = False
    plan_loop_policy: PlanLoopPolicy = field(default_factory=PlanLoopPolicy)

    async def run(
        self,
        task: Task,
        *,
        lifecycle: TaskLifecycle,
        trace_emitter: TaskTraceEmitter,
        runtime_event_metric_scope: RuntimeEventMetricScope,
        accepted_goal: AcceptedGoal | None = None,
    ) -> PlanningPhaseOutcome:
        """
        Classify, plan and admit one task.

        ``accepted_goal`` is the seam for the goal reference admission will carry (IIS-W2-02).
        """
        hook_failure = await self.hitl.run_lifecycle_hook(
            before=True,
            point=HookPoint.BEFORE_TASK_INTAKE,
            task=task,
            phase=ExecutionPhase.INTAKE,
            trace_emitter=trace_emitter,
            lifecycle=lifecycle,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        if hook_failure is not None:
            return PlanningPhaseOutcome(early_result=hook_failure)

        if self.execution_identity is None:
            raise RuntimeError("active execution identity required for planning emission")
        run_id, attempt_id = self.execution_identity.require()
        await self.publish(
            runtime_event_from_task_state(
                task,
                run_id=run_id,
                attempt_id=attempt_id,
                message="task intake",
            ).model_copy(
                update={
                    "event_type": RuntimeEventType.TASK_CREATED,
                    "phase": ExecutionPhase.INTAKE,
                }
            )
        )

        hook_failure = await self.hitl.run_lifecycle_hook(
            before=False,
            point=HookPoint.AFTER_TASK_INTAKE,
            task=task,
            phase=ExecutionPhase.INTAKE,
            trace_emitter=trace_emitter,
            lifecycle=lifecycle,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        if hook_failure is not None:
            return PlanningPhaseOutcome(early_result=hook_failure)

        hook_failure = await self.hitl.run_lifecycle_hook(
            before=True,
            point=HookPoint.BEFORE_CLASSIFICATION,
            task=task,
            phase=ExecutionPhase.CLASSIFICATION,
            trace_emitter=trace_emitter,
            lifecycle=lifecycle,
            runtime_event_metric_scope=runtime_event_metric_scope,
        )
        if hook_failure is not None:
            return PlanningPhaseOutcome(early_result=hook_failure)

        task = self.classifier.classify(task)
        classification = task.classification or ""
        failure_kind = task.metadata.get("reasoning_failure_kind")
        if failure_kind:
            record_planning_failure(kind=str(failure_kind))
        lifecycle.transition(task, TaskState.CLASSIFIED)

        hook_failure = await self.hitl.run_lifecycle_hook(
            before=False,
            point=HookPoint.AFTER_CLASSIFICATION,
            task=task,
            phase=ExecutionPhase.CLASSIFICATION,
            trace_emitter=trace_emitter,
            lifecycle=lifecycle,
            runtime_event_metric_scope=runtime_event_metric_scope,
            extra={"classification": classification},
        )
        if hook_failure is not None:
            return PlanningPhaseOutcome(early_result=hook_failure)

        if classification == TaskClassification.UNSUPPORTED.value:
            unsupported_kind = ReasoningFailureKind.CLASSIFIER_UNSUPPORTED.value
            task.metadata["reasoning_failure_kind"] = unsupported_kind
            record_planning_failure(kind=unsupported_kind)
            task.sync_metadata()
            lifecycle.transition(task, TaskState.FAILED)
            return PlanningPhaseOutcome(
                early_result=await self.finish_task(
                    task,
                    trace_emitter,
                    answer="",
                    executions=[],
                    validation=ValidationResult(
                        valid=False,
                        errors=[task.runtime.classification.unsupported_reason or "unsupported task"],
                    ),
                    plan=None,
                    retry_records=[],
                    graph_id="",
                    runtime_event_metric_scope=runtime_event_metric_scope,
                ),
                classification=classification,
            )

        hook_failure = await self.hitl.run_lifecycle_hook(
            before=True,
            point=HookPoint.BEFORE_PLANNING,
            task=task,
            phase=ExecutionPhase.PLANNING,
            trace_emitter=trace_emitter,
            lifecycle=lifecycle,
            runtime_event_metric_scope=runtime_event_metric_scope,
            extra={"classification": classification},
        )
        if hook_failure is not None:
            return PlanningPhaseOutcome(early_result=hook_failure)

        planning_policy_action = PolicyAction.ALLOW.value
        governance_scope: ActiveExecutionGovernanceIdentity | None = None
        if self.policy_engine is not None:
            try:
                governance_scope = require_orchestration_pre_model_governance_scope(task)
            except PreModelPolicyConfigurationError as exc:
                failure_kind = ReasoningFailureKind.PLANNER_POLICY_BLOCKED
                task.metadata["reasoning_failure_kind"] = failure_kind.value
                record_planning_failure(kind=failure_kind.value)
                task.sync_metadata()
                lifecycle.transition(task, TaskState.FAILED)
                return PlanningPhaseOutcome(
                    early_result=await self.finish_task(
                        task,
                        trace_emitter,
                        answer="",
                        executions=[],
                        validation=ValidationResult(
                            valid=False,
                            errors=[str(exc)],
                        ),
                        plan=None,
                        retry_records=[],
                        graph_id="",
                        runtime_event_metric_scope=runtime_event_metric_scope,
                    ),
                    classification=classification,
                )
            policy_decision = self._evaluate_planning_policy(task, governance_scope)
            planning_policy_action = policy_decision.action.value
            if policy_decision.action is PolicyAction.DENY:
                failure_kind = ReasoningFailureKind.PLANNER_POLICY_BLOCKED
                task.metadata["reasoning_failure_kind"] = failure_kind.value
                record_planning_failure(kind=failure_kind.value)
                task.sync_metadata()
                lifecycle.transition(task, TaskState.FAILED)
                return PlanningPhaseOutcome(
                    early_result=await self.finish_task(
                        task,
                        trace_emitter,
                        answer="",
                        executions=[],
                        validation=ValidationResult(
                            valid=False,
                            errors=[policy_decision.reason or "planning_blocked_by_policy"],
                        ),
                        plan=None,
                        retry_records=[],
                        graph_id="",
                        runtime_event_metric_scope=runtime_event_metric_scope,
                    ),
                    classification=classification,
                )

        restored = self._restored_context(task)
        history = () if restored is None else history_from_plan(restored.plan)
        if restored is not None and self._same_goal(restored, accepted_goal):
            accepted_goal = restored.goal
            errors = validate_nexus_plan(
                restored.plan,
                self.registry,
                production_mode=self.production_mode,
                requested_capability=task.context.capability,
                goal=restored.goal,
                # Completed work of the paused run must not be charged against the budget again.
                remaining_budget=None,
            )
            admission = _PlanAdmission(plan=restored.plan, errors=errors, proposed_step_count=len(restored.plan.steps))
        else:
            restored = None
            admission = self._plan_and_admit(task, governance_scope, goal=accepted_goal)
            if not admission.errors:
                history = (*history, self._admission_observation(admission.plan, accepted_goal, history))
        if not admission.errors:
            admission, history = self._react_to_non_progress(
                task,
                governance_scope,
                admission,
                history,
                goal=accepted_goal,
                restored=restored is not None,
            )
        plan = admission.plan
        if admission.errors:
            # A non-progress stop is described by ``progress_verdict.v1``, not by a planner failure.
            if admission.stop_kind is not None:
                task.metadata["reasoning_failure_kind"] = admission.stop_kind.value
                record_planning_failure(kind=admission.stop_kind.value)
            task.sync_metadata()
            lifecycle.transition(task, TaskState.FAILED)
            return PlanningPhaseOutcome(
                early_result=await self.finish_task(
                    task,
                    trace_emitter,
                    answer="",
                    executions=[],
                    validation=ValidationResult(valid=False, errors=admission.errors),
                    plan=plan,
                    retry_records=[],
                    graph_id="",
                    runtime_event_metric_scope=runtime_event_metric_scope,
                ),
                classification=classification,
            )

        if plan.plan_metadata.get("used_fallback") == "true":
            record_planner_fallback()
            failure_kind = plan.plan_metadata.get("failure_kind")
            if failure_kind:
                record_planning_failure(kind=failure_kind)

        task.runtime.orchestration.plan_id = plan.plan_id
        for key, value in plan.plan_metadata.items():
            task.metadata[key] = value
        # Reserved for this runner: only an admitted plan can be the parent of a revision.
        task.metadata.pop(PLAN_REVISION_CONTEXT_METADATA_KEY, None)
        # Also for long-running tasks: a resume must find the accepted plan and its progress history.
        if (
            restored is not None
            or task.options.long_running.enabled
            or isinstance(task.metadata.get("replan_policy.v1"), dict)
        ):
            plan = with_history(plan, history)
            task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = PlanRevisionContext(
                plan=plan,
                goal=accepted_goal,
                requested_capability=task.context.capability,
                production_mode=self.production_mode,
            ).to_metadata()
        task.sync_metadata()
        lifecycle.transition(task, TaskState.PLANNED)
        planner_source = str(plan.plan_metadata.get("planner_source", "default"))
        run_id, attempt_id = self.execution_identity.require()
        decision = DecisionRecord(
            trace_id=task.task_id,
            run_id=run_id,
            tenant_id=task.tenant_id,
            task_id=task.task_id,
            decision_type="nexus_planning",
            rationale=(
                f"classification={classification}; planner_source={planner_source}; "
                f"planner_model_id={self.planner_model_id or ''}"
            ),
            policy_action=planning_policy_action,
            metadata={
                "classification": classification,
                "plan_id": plan.plan_id,
                "step_count": str(len(plan.steps)),
                "planner_source": planner_source,
                "planner_model_id": self.planner_model_id or "",
                "used_fallback": plan.plan_metadata.get("used_fallback", "false"),
                "failure_kind": plan.plan_metadata.get("failure_kind", ""),
            },
        )
        for key in ("proposed_step_count", "planning_latency_ms"):
            if key in plan.plan_metadata:
                decision.metadata[key] = plan.plan_metadata[key]
        repair_history = plan.plan_metadata.get(PLAN_REPAIR_HISTORY_METADATA_KEY)
        if repair_history:
            decision.metadata[PLAN_REPAIR_HISTORY_METADATA_KEY] = repair_history
        plan_payload: dict[str, object] = {
            "plan_id": plan.plan_id,
            "step_count": len(plan.steps),
            "task_state": task.state.value,
            "decision_record": decision.model_dump(mode="json"),
        }
        plan_payload.update(plan.plan_metadata)
        await self.publish(
            runtime_event_from_task_state(
                task,
                run_id=run_id,
                attempt_id=attempt_id,
                message="plan created",
            ).model_copy(
                update={
                    "event_type": RuntimeEventType.PLAN_CREATED,
                    "phase": ExecutionPhase.PLANNING,
                    "payload": plan_payload,
                }
            )
        )
        if self.emit_coordination_advisory:
            await self.publish(
                build_coordination_advisory_event(
                    task_id=task.task_id,
                    run_id=run_id,
                    tenant_id=task.tenant_id,
                )
            )

        hook_failure = await self.hitl.run_lifecycle_hook(
            before=False,
            point=HookPoint.AFTER_PLANNING,
            task=task,
            phase=ExecutionPhase.PLANNING,
            trace_emitter=trace_emitter,
            lifecycle=lifecycle,
            runtime_event_metric_scope=runtime_event_metric_scope,
            extra={"plan_id": plan.plan_id, "step_count": len(plan.steps)},
        )
        if hook_failure is not None:
            return PlanningPhaseOutcome(early_result=hook_failure)

        if classification == TaskClassification.HUMAN_APPROVAL_REQUIRED.value:
            run_id_gate, attempt_id_gate = self.execution_identity.require()
            execution_id_gate = self.execution_identity.require_execution_id()
            continuation_identity = execution_continuation_identity_for_task(
                task,
                run_id=run_id_gate,
                attempt_id=attempt_id_gate,
                execution_id=execution_id_gate,
            )
            if not canonical_allows_planning_progress_after_human_gate(
                self.hitl_continuation,
                identity=continuation_identity,
                human_approval_required=True,
            ):
                hook_failure = await self.hitl.run_before_human_pause(
                    task,
                    trace_emitter,
                    lifecycle,
                    runtime_event_metric_scope=runtime_event_metric_scope,
                )
                if hook_failure is not None:
                    return PlanningPhaseOutcome(early_result=hook_failure)
                lifecycle.transition(task, TaskState.WAITING_FOR_HUMAN)
                await self.maybe_checkpoint(
                    task,
                    progress_message="awaiting human approval",
                    plan=plan,
                )
                return PlanningPhaseOutcome(
                    early_result=await self.finish_task(
                        task,
                        trace_emitter,
                        answer="",
                        executions=[],
                        validation=ValidationResult(
                            valid=False,
                            errors=["awaiting human approval"],
                        ),
                        plan=plan,
                        retry_records=[],
                        graph_id="",
                        runtime_event_metric_scope=runtime_event_metric_scope,
                    ),
                    plan=plan,
                    classification=classification,
                )
            lifecycle.transition(task, TaskState.RUNNING)
        else:
            lifecycle.transition(task, TaskState.RUNNING)

        return PlanningPhaseOutcome(plan=plan, classification=classification)

    def _restored_context(self, task: Task) -> PlanRevisionContext | None:
        """
        The accepted plan of the paused run, only on a task restored from a checkpoint.

        Task input cannot supply it: the checkpoint coordinator replaces the metadata entry.
        """
        if task.runtime.orchestration.checkpoint_id is None:
            return None
        context = PlanRevisionContext.from_metadata(task.metadata.get(PLAN_REVISION_CONTEXT_METADATA_KEY))
        if context is None or context.plan.task_id != task.task_id:
            return None
        return context

    @staticmethod
    def _same_goal(context: PlanRevisionContext, goal: AcceptedGoal | None) -> bool:
        if goal is None:
            return True
        accepted = context.goal
        return accepted is not None and (accepted.goal_id, accepted.revision) == (goal.goal_id, goal.revision)

    @staticmethod
    def _admission_observation(
        plan: NexusPlan,
        goal: AcceptedGoal | None,
        history: tuple[ProgressObservation, ...],
    ) -> ProgressObservation:
        if history:
            unmet = history[-1].unmet_criteria
        else:
            unmet = () if goal is None else tuple(str(item.criterion_id) for item in goal.success_criteria)
        latency = plan.plan_metadata.get("planning_latency_ms")
        repairs = plan.plan_metadata.get(PLAN_REPAIR_HISTORY_METADATA_KEY)
        return ProgressObservation(
            plan_id=plan.plan_id,
            plan_revision=plan.revision,
            plan_signature=plan_signature(plan),
            admitted=True,
            unmet_criteria=unmet,
            planning_attempts=1 if not repairs else len(json.loads(repairs)),
            planning_latency_ms=None if latency is None else float(latency),
        )

    @staticmethod
    def _has_completed_work(task: Task) -> bool:
        checkpoint = task.runtime.orchestration.runtime_checkpoint
        if checkpoint is None:
            return False
        nodes = (checkpoint.graph_snapshot or {}).get("nodes")
        return (
            bool(checkpoint.prior_node_outputs)
            or "completed" in checkpoint.node_states.values()
            or any(isinstance(node, dict) and node.get("status") == "completed" for node in nodes or ())
        )

    def _react_to_non_progress(
        self,
        task: Task,
        governance_scope: ActiveExecutionGovernanceIdentity | None,
        admission: _PlanAdmission,
        history: tuple[ProgressObservation, ...],
        *,
        goal: AcceptedGoal | None,
        restored: bool,
    ) -> tuple[_PlanAdmission, tuple[ProgressObservation, ...]]:
        """
        Continue, take one alternative plan through the replan budget, or stop with the verdict.

        A restored plan with completed work is never replaced here: node results are restored by
        node id, so only a plan revision may change it.
        """
        verdict = assess_progress(history, self.plan_loop_policy)
        task.metadata.pop(PROGRESS_VERDICT_METADATA_KEY, None)
        if verdict.action is ProgressAction.CONTINUE:
            return admission, history
        task.metadata[PROGRESS_VERDICT_METADATA_KEY] = verdict.to_metadata()

        def _stop(cause: str) -> tuple[_PlanAdmission, tuple[ProgressObservation, ...]]:
            stopped = replace(verdict, action=ProgressAction.STOP, reason=f"{verdict.reason}; stop={cause}")
            task.metadata[PROGRESS_VERDICT_METADATA_KEY] = stopped.to_metadata()
            return replace(admission, errors=[stopped.reason], stop_kind=None), history

        if verdict.action is ProgressAction.STOP:
            return _stop("alternative_exhausted")
        if restored and self._has_completed_work(task):
            return _stop("alternative_requires_plan_revision")
        if governance_scope is not None:
            decision = self._evaluate_planning_policy(task, governance_scope, repair_attempt=len(history))
            if decision.action is PolicyAction.DENY:
                return _stop("alternative_denied_by_policy")
        started = time.perf_counter()
        try:
            consume_replan()
            plan = self._request_repair(task, [verdict.reason], use_fallback=False, goal=goal)
        except (ExecutionBudgetError, BudgetExceededError):
            return _stop("replan_budget_exhausted")
        if self._validate(task, plan, goal):
            return _stop("alternative_invalid")
        signature = plan_signature(plan)
        if any(item.plan_signature == signature for item in history):
            return _stop("planner_returned_equivalent_plan")
        latency = (time.perf_counter() - started) * 1000.0
        metadata = {
            **plan.plan_metadata,
            "proposed_step_count": str(len(plan.steps)),
            "accepted_step_count": str(len(plan.steps)),
            "planning_latency_ms": f"{latency:.1f}",
        }
        if goal is not None:
            metadata["goal_id"] = str(goal.goal_id)
            metadata["goal_revision"] = str(goal.revision)
        plan = plan.model_copy(update={"plan_metadata": metadata})
        observation = replace(
            self._admission_observation(plan, goal, history),
            alternative_for=verdict.repeated_element,
        )
        return replace(admission, plan=plan, errors=[]), (*history, observation)

    def _evaluate_planning_policy(
        self,
        task: Task,
        governance_scope: ActiveExecutionGovernanceIdentity,
        *,
        repair_attempt: int = 0,
    ) -> PolicyDecision:
        """Pre-LLM policy check and evidence for one planner call (first call or repair)."""
        if self.policy_engine is None:
            raise RuntimeError("policy engine required for planning policy evaluation")
        policy_decision = self.policy_engine.evaluate_pre_llm(
            tenant_id=governance_scope.tenant_id,
            principal_id=governance_scope.principal_id,
            agent_id=task.agent_id,
            message_count=1,
            context=PreModelPolicyContext(
                phase=PreModelPhase.NEXUS_PLANNING,
                planner_model_id=self.planner_model_id or "",
                denied_planner_model_ids=self.denied_planner_model_ids,
            ),
        )
        digest_payload: dict[str, object] = {
            "task_id": str(task.task_id),
            "tenant_id": governance_scope.tenant_id,
            "agent_id": task.agent_id or "",
            "phase": PreModelPhase.NEXUS_PLANNING.value,
            "policy_rule_id": policy_decision.policy_rule_id or "",
        }
        if repair_attempt:
            digest_payload["repair_attempt"] = repair_attempt
        record_governance_policy_decision_evidence(
            self.governance_evidence_recorder,
            evaluation_point=GovernedExecutionEvaluationPoint.PRE_MODEL,
            decision=policy_decision,
            tenant_id=governance_scope.tenant_id,
            workspace_id=governance_scope.workspace_id,
            principal_id=governance_scope.principal_id,
            action="nexus_planning.pre_llm",
            resource_type="llm_model",
            resource_scope=self.planner_model_id or "",
            digest_payload=digest_payload,
            idempotency_prefix="pre_model_orchestration",
        )
        return policy_decision

    def _call_planner(self, task: Task, goal: AcceptedGoal | None) -> tuple[NexusPlan, bool]:
        """Return the plan and whether the planner supports repair (the marker is consumed)."""
        started = time.perf_counter()
        # Reserved for this runner: the goal reaches the planner only for the duration of the call.
        task.metadata.pop(PLAN_ACCEPTED_GOAL_METADATA_KEY, None)
        if goal is not None:
            task.metadata[PLAN_ACCEPTED_GOAL_METADATA_KEY] = goal
        try:
            plan = self.planner.plan(task, self.registry)
        finally:
            task.metadata.pop(PLAN_ACCEPTED_GOAL_METADATA_KEY, None)
        record_planner_latency(latency_ms=(time.perf_counter() - started) * 1000.0)
        if PLAN_REPAIR_SUPPORTED_METADATA_KEY not in plan.plan_metadata:
            return plan, False
        metadata = dict(plan.plan_metadata)
        del metadata[PLAN_REPAIR_SUPPORTED_METADATA_KEY]
        return plan.model_copy(update={"plan_metadata": metadata}), True

    def _request_repair(
        self,
        task: Task,
        errors: list[str],
        *,
        use_fallback: bool,
        goal: AcceptedGoal | None,
    ) -> NexusPlan:
        task.metadata[PLAN_REPAIR_REQUEST_METADATA_KEY] = {
            "errors": list(errors),
            "use_fallback": use_fallback,
        }
        try:
            plan, _ = self._call_planner(task, goal)
        finally:
            task.metadata.pop(PLAN_REPAIR_REQUEST_METADATA_KEY, None)
        return plan

    def _validate(self, task: Task, plan: NexusPlan, goal: AcceptedGoal | None) -> list[str]:
        budget = peek_active_execution_budget()
        return validate_nexus_plan(
            plan,
            self.registry,
            production_mode=self.production_mode,
            requested_capability=task.context.capability,
            goal=goal,
            remaining_budget=None if budget is None else budget.ledger.snapshot_root_available(),
        )

    def _plan_and_admit(
        self,
        task: Task,
        governance_scope: ActiveExecutionGovernanceIdentity | None,
        *,
        goal: AcceptedGoal | None = None,
    ) -> _PlanAdmission:
        """Admit a plan and record what phase B needs to compare plan quality."""
        started = time.perf_counter()
        admission = self._validate_and_repair(task, governance_scope, goal)
        metadata = {
            **admission.plan.plan_metadata,
            "proposed_step_count": str(admission.proposed_step_count),
            "accepted_step_count": "0" if admission.errors else str(len(admission.plan.steps)),
            "planning_latency_ms": f"{(time.perf_counter() - started) * 1000.0:.1f}",
        }
        if goal is not None:
            metadata["goal_id"] = str(goal.goal_id)
            metadata["goal_revision"] = str(goal.revision)
        admission.plan = admission.plan.model_copy(update={"plan_metadata": metadata})
        return admission

    def _validate_and_repair(
        self,
        task: Task,
        governance_scope: ActiveExecutionGovernanceIdentity | None,
        goal: AcceptedGoal | None,
    ) -> _PlanAdmission:
        """
        Plan, validate and repair within ``PlanLoopPolicy.max_replans`` and the run replan budget.

        A planner that does not support repair is deterministic for the same input and is not
        called again. A returned plan with errors is never admitted.
        """
        # The key is reserved for this runner; task input must not steer the first call.
        task.metadata.pop(PLAN_REPAIR_REQUEST_METADATA_KEY, None)
        plan, repair_supported = self._call_planner(task, goal)
        proposed_step_count = len(plan.steps)
        errors = self._validate(task, plan, goal)
        if not errors:
            return _PlanAdmission(plan=plan, errors=[], proposed_step_count=proposed_step_count)

        history: list[dict[str, object]] = [{"attempt": 0, "outcome": "invalid", "errors": errors}]

        def _record(attempt: int, outcome: str, attempt_errors: list[str]) -> None:
            history.append({"attempt": attempt, "outcome": outcome, "errors": attempt_errors})

        def _finish(
            final: NexusPlan,
            final_errors: list[str],
            stop_kind: ReasoningFailureKind = ReasoningFailureKind.PLANNER_VALIDATION_FAILED,
        ) -> _PlanAdmission:
            encoded = json.dumps(history)
            task.metadata[PLAN_REPAIR_HISTORY_METADATA_KEY] = encoded
            metadata = {**final.plan_metadata, PLAN_REPAIR_HISTORY_METADATA_KEY: encoded}
            return _PlanAdmission(
                plan=final.model_copy(update={"plan_metadata": metadata}),
                errors=final_errors,
                proposed_step_count=proposed_step_count,
                stop_kind=stop_kind,
            )

        if not repair_supported:
            return _finish(plan, errors)

        attempt = 0
        for attempt in range(1, self.plan_loop_policy.max_replans + 1):
            if governance_scope is not None:
                decision = self._evaluate_planning_policy(task, governance_scope, repair_attempt=attempt)
                if decision.action is PolicyAction.DENY:
                    reason = decision.reason or "planning_blocked_by_policy"
                    _record(attempt, "policy_denied", [reason])
                    return _finish(plan, [reason, *errors], ReasoningFailureKind.PLANNER_POLICY_BLOCKED)
            try:
                consume_replan()
                plan = self._request_repair(task, errors, use_fallback=False, goal=goal)
            except (ExecutionBudgetError, BudgetExceededError) as exc:
                _record(attempt, "budget_exhausted", [str(exc)])
                break
            errors = self._validate(task, plan, goal)
            _record(attempt, "invalid" if errors else "repaired", errors)
            if not errors:
                return _finish(plan, [])

        fallback = self._request_repair(task, errors, use_fallback=True, goal=goal)
        fallback_errors = self._validate(task, fallback, goal)
        _record(attempt, "fallback_invalid" if fallback_errors else "fallback", fallback_errors)
        return _finish(fallback, fallback_errors)
