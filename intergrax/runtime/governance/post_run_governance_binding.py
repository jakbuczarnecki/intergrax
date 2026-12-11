# © Artur Czarnecki. All rights reserved.

"""Fail-closed post-run governance binding (EC-06): save the run record, then evaluate."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.contracts.agent_run_enums import AgentRunStatus
from intergrax.contracts.application_run_summary import (
    AgentInvocationSummary,
    ApplicationRunSummary,
)
from intergrax.contracts.executed_step_collector import active_run_is_resumed
from intergrax.contracts.sanctioned_external_work_operation import (
    META_SANCTIONED_MUTATION_OPERATION,
    SanctionedExternalWorkMutationOperation,
)
from intergrax.contracts.task_metadata_keys import TaskResultMetadataKey
from intergrax.logging import IntergraxLogging
from intergrax.runtime.execution.active_execution_resume import (
    peek_active_execution_resume_plan,
)
from intergrax.runtime.governance.governance_evidence_recorder import (
    GovernanceEvidenceRecorder,
)
from intergrax.runtime.governance.policy_actions import PolicyBlockedError
from intergrax.runtime.governance.post_run_governance_bridge import (
    PostRunGovernanceService,
    invoke_post_run_governance,
)
from intergrax.runtime.governance.production_governance_composition import (
    BundleBoundGovernanceService,
    ProductionGovernanceInputs,
    compose_production_governance_service,
)
from intergrax.runtime.human.pause import HumanPauseCoordinator
from intergrax.runtime.replay.contracts.run_record_dto import RunRecordDTO
from intergrax.runtime.replay.contracts.run_record_store import RunRecordStore
from intergrax.runtime.replay.policy import PolicyDecisionType
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_contract import TaskResultSummary, TaskValidationSummary
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)


# Replay steps carry no LLM or tool calls, so these rules would be judged on empty data.
def _unsupported_rules(config: ExecutionPolicyConfig) -> list[str]:
    rules = (
        ("max_total_tokens", config.max_total_tokens),
        ("max_llm_call_delta", config.max_llm_call_delta),
        ("min_tool_calls", config.min_tool_calls),
    )
    unsupported = [name for name, value in rules if value is not None]
    # No evaluator on this path ever sets final_answer_changed, so the rule would never fire.
    if config.fail_on_answer_change:
        unsupported.append("fail_on_answer_change")
    return unsupported


def configured_thresholds(config: ExecutionPolicyConfig) -> tuple[str, ...]:
    """Names of the threshold rules the operator configured; there is no default value."""
    rules = (
        ("max_total_tokens", config.max_total_tokens),
        ("max_llm_call_delta", config.max_llm_call_delta),
        ("min_tool_calls", config.min_tool_calls),
        ("max_steps", config.max_steps),
    )
    return tuple(name for name, value in rules if value is not None)


def _is_callable_member(read: Callable[[], object]) -> bool:
    try:
        return callable(read())
    except AttributeError:
        return False


class PostRunGovernanceBindingError(ValueError):
    """Raised at composition when the binding cannot be fail-closed."""


class PostRunFollowOnRefusal(StrEnum):
    """Why an accept follow-on is refused before it executes."""

    RUN_ALREADY_RECORDED = "run_already_recorded"
    RUN_RECORD_UNREADABLE = "run_record_unreadable"

    @property
    def reason(self) -> str:
        return f"post-run governance: follow-on refused before execution: {self.value}"


def _sanctioned_operation(task: Task) -> SanctionedExternalWorkMutationOperation | None:
    raw = (task.metadata or {}).get(META_SANCTIONED_MUTATION_OPERATION)
    try:
        return SanctionedExternalWorkMutationOperation(str(raw).strip())
    except ValueError:
        return None


def is_resumed_invocation(task: Task) -> bool:
    """Whether this invocation continues an earlier one; read it before execution starts.

    Signals come from the checkpoint and resume context, never from the step count.
    """
    orchestration = task.runtime.orchestration
    return (
        orchestration.runtime_checkpoint is not None
        or orchestration.checkpoint_id is not None
        or orchestration.resume_token is not None
        or task.options.long_running.resume_token is not None
        or task.runtime.governance.hitl_resolution is not None
        or HumanPauseCoordinator.is_resumed(task)
        or peek_active_execution_resume_plan() is not None
    )


@dataclass(frozen=True, slots=True)
class PostRunGovernanceBinding:
    """One post-run governance authority plus the run record store it reads."""

    governance_service: PostRunGovernanceService
    run_record_store: RunRecordStore
    replay_policy_config: ExecutionPolicyConfig

    def __post_init__(self) -> None:
        if not _is_callable_member(lambda: self.governance_service.evaluate):
            raise PostRunGovernanceBindingError("governance_service must provide evaluate()")
        if not _is_callable_member(lambda: self.run_record_store.save):
            raise PostRunGovernanceBindingError("run_record_store must provide save()")
        # Exact type: a subclass could add step or artifact rules this binding cannot judge.
        if type(self.replay_policy_config) is not ExecutionPolicyConfig:
            raise PostRunGovernanceBindingError("replay_policy_config must be ExecutionPolicyConfig")
        unsupported = _unsupported_rules(self.replay_policy_config)
        if unsupported:
            raise PostRunGovernanceBindingError(
                f"rules need LLM or tool calls, which are not persisted: {', '.join(unsupported)}"
            )

    def _bundle_provenance(self) -> dict[str, str]:
        """Identity of the bundle the authority is bound to; the tenant is the record's store key."""
        service = self.governance_service
        if not isinstance(service, BundleBoundGovernanceService):
            return {}
        bundle = service.policy_bundle
        return {
            "policy_bundle_id": bundle.bundle_id,
            "policy_bundle_version": bundle.version,
            "policy_bundle_digest": bundle.canonical_digest,
        }

    def follow_on_refusal(self, task: Task, *, run_id: str) -> PostRunFollowOnRefusal | None:
        """Refuse a quote acceptance that could not be judged after execution.

        A run record is immutable and keyed by run, so an invocation on a recorded run can
        only fail after its side effects. Only acceptance is refused up front: cancel is the
        compensating action and must still reach the provider.
        """
        if _sanctioned_operation(task) is not SanctionedExternalWorkMutationOperation.ACCEPT_QUOTE:
            return None
        try:
            self.run_record_store.get(task.tenant_id, run_id)
        except LookupError:
            return None
        except Exception as exc:  # noqa: BLE001 - an unknown state refuses the invocation
            IntergraxLogging.get_logger(__name__, component="governance").error(
                "post-run governance run record read failed for run %s: %s", run_id, type(exc).__name__
            )
            return PostRunFollowOnRefusal.RUN_RECORD_UNREADABLE
        return PostRunFollowOnRefusal.RUN_ALREADY_RECORDED

    def failure_reason(
        self,
        *,
        tenant_id: str,
        run_id: str,
        agent_id: str,
        started_at: float,
        status: str,
        final_answer: str | None,
        governance_evidence_recorder: GovernanceEvidenceRecorder | None = None,
        record_run_trace: Callable[[], int] | None = None,
    ) -> str | None:
        """Return ``None`` only when the run may succeed; any other outcome is a reason."""
        for name, value in (("tenant_id", tenant_id), ("run_id", run_id), ("agent_id", agent_id)):
            if not (value or "").strip():
                return f"post-run governance: blank {name}"
        thresholds = configured_thresholds(self.replay_policy_config)
        stage = "run trace write"
        try:
            recorded_steps = record_run_trace() if record_run_trace is not None else 0
            if self.replay_policy_config.max_steps is not None and active_run_is_resumed():
                return "post-run governance: resumed run cannot be judged by max_steps"
            if self.replay_policy_config.max_steps is not None and not recorded_steps:
                return "post-run governance: no step evidence for max_steps"
            stage = "run record save"
            self.run_record_store.save(
                tenant_id,
                RunRecordDTO(
                    run_id=run_id,
                    started_at=started_at,
                    finished_at=time.time(),
                    status=status,
                    final_answer=final_answer,
                    # Durable per-run evidence; empty means no threshold was configured.
                    metadata={"configured_thresholds": list(thresholds), **self._bundle_provenance()},
                ),
            )
            stage = "evaluation"
            evaluation = invoke_post_run_governance(
                self.governance_service,
                tenant_id=tenant_id,
                run_id=run_id,
                agent_id=agent_id,
                governance_evidence_recorder=governance_evidence_recorder,
            )
            if evaluation is None:
                return "post-run governance: no verdict"
            if evaluation.decision.decision == PolicyDecisionType.BLOCK:
                return f"post-run governance: blocked: {evaluation.decision.reasons}"
        except PolicyBlockedError as exc:
            return f"post-run governance: blocked: {exc.reasons}"
        except Exception as exc:  # noqa: BLE001 - any failure fails the run
            IntergraxLogging.get_logger(__name__, component="governance").error(
                "post-run governance %s failed for run %s: %s", stage, run_id, type(exc).__name__
            )
            return f"post-run governance: {stage} failed: {type(exc).__name__}"
        return None


def compose_post_run_governance_binding(
    inputs: ProductionGovernanceInputs,
    *,
    run_record_store: RunRecordStore,
) -> PostRunGovernanceBinding:
    """Compose the binding from host-admitted inputs; the config is the one the service uses."""
    return PostRunGovernanceBinding(
        governance_service=compose_production_governance_service(inputs),
        run_record_store=run_record_store,
        replay_policy_config=inputs.replay_policy_config,
    )


def refused_follow_on_task_result(task: Task, *, run_id: str, refusal: PostRunFollowOnRefusal) -> TaskResult:
    """Failed result for an invocation that never started."""
    refused = TaskResult(
        task_id=task.task_id,
        run_id=run_id,
        state=TaskState.FAILED,
        agent_id=task.agent_id,
        summary=TaskResultSummary(
            validation=TaskValidationSummary(valid=False, errors=[refusal.reason]),
        ),
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
    )
    refused.sync_metadata()
    return refused


def _withheld_run_summary(result: TaskResult) -> dict[str, object] | None:
    """Rebuild the run summary of a refused result from identity and accounting fields only.

    Allow-list on purpose: ``terminal_reason`` and ``metadata`` (artifact bundle) can carry
    agent output, so neither survives.
    """
    raw = result.metadata.get(TaskResultMetadataKey.APPLICATION_RUN_SUMMARY)
    if raw is None:
        return None
    original = ApplicationRunSummary.model_validate(raw)
    return ApplicationRunSummary(
        task_id=original.task_id,
        graph_id=original.graph_id,
        terminal_status=AgentRunStatus.FAILED,
        agent_invocations=[
            AgentInvocationSummary(
                agent_id=invocation.agent_id,
                run_id=invocation.run_id,
                status=AgentRunStatus.FAILED,
                step_count=invocation.step_count,
                total_llm_tokens=invocation.total_llm_tokens,
                total_tool_calls=invocation.total_tool_calls,
            )
            for invocation in original.agent_invocations
        ],
        total_agents=original.total_agents,
        total_steps=original.total_steps,
        total_llm_tokens=original.total_llm_tokens,
        completed_at=original.completed_at,
    ).model_dump(mode="json")


def withhold_task_result_output(result: TaskResult, failure: str) -> TaskResult:
    """Rebuild a refused result from identity and accounting fields only.

    Allow-list on purpose: every other field of the task result and of the agent execution
    result can carry agent output, including fields added later.
    """
    execution = result.execution_result
    withheld_execution = None
    if execution is not None:
        withheld_execution = AgentExecutionResult(
            agent_id=execution.agent_id,
            run_id=execution.run_id,
            status=AgentExecutionStatus.FAILED,
            errors=[failure],
            cost=execution.cost,
            duration_seconds=execution.duration_seconds,
        )
    withheld = TaskResult(
        task_id=result.task_id,
        run_id=result.run_id,
        state=TaskState.FAILED,
        agent_id=result.agent_id,
        execution_result=withheld_execution,
        summary=TaskResultSummary(
            validation=TaskValidationSummary(valid=False, errors=[failure]),
            metrics=result.summary.metrics,
        ),
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
    )
    withheld.sync_metadata()
    run_summary = _withheld_run_summary(result)
    if run_summary is not None:
        withheld.metadata[TaskResultMetadataKey.APPLICATION_RUN_SUMMARY] = run_summary
    return withheld
