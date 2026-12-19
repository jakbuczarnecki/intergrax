# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Graph host Decision exposure collection and terminal publication (P0-B-D1-I1-B)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.decision_authoritative_exposure import (
    AuthoritativeDecisionExposure,
    DecisionEvaluationScope,
    ExposureUnevaluated,
    ExposureUnevaluatedReason,
)
from intergrax.contracts.decision_exposure_selection import (
    DecisionExposureCandidateAppend,
    DecisionExposurePublicationPolicy,
    DecisionExposureSelectionFailure,
    DecisionExposureSelectionHostBinding,
    HostPublicationClass,
)
from intergrax.contracts.execution_identity import RunId, validate_run_id
from intergrax.runtime.decision_exposure_mapping import (
    decision_flow_result_to_authoritative_exposure,
    decision_flow_scope_to_evaluation_scope,
)
from intergrax.runtime.decision_flow import (
    DecisionFlowIdentitySeed,
    DecisionFlowResult,
    DecisionFlowScope,
)
from intergrax.runtime.execution.attempt_lifecycle import AttemptLifecycleService
from intergrax.runtime.execution.decision_exposure_collector import (
    DecisionExposureCandidateCollector,
)
from intergrax.runtime.execution.decision_exposure_selection_validation import (
    run_validated_decision_exposure_selection,
)
from intergrax.runtime.task.task_state import TaskState, task_state_requires_authoritative_exposure


class NexusDecisionExposureFailureCode(StrEnum):
    """Internal authoritative exposure resolution failure (not public Unevaluated reason)."""

    UNSUPPORTED_TASK_STATE = "unsupported_task_state"
    MISSING_EFFECTIVE_ATTEMPT = "missing_effective_attempt"
    SELECTION_FAILED = "selection_failed"


class NexusDecisionExposureError(RuntimeError):
    """Fail-closed authoritative exposure resolution failure."""

    def __init__(
        self,
        message: str,
        *,
        failure_code: NexusDecisionExposureFailureCode,
    ) -> None:
        super().__init__(message)
        self.failure_code = failure_code


GRAPH_HOST_DECISION_EXPOSURE_PUBLICATION_POLICY = DecisionExposurePublicationPolicy(
    eligible_terminal_scopes=frozenset({DecisionEvaluationScope.GRAPH_FINAL}),
)


_NON_TERMINAL_EXPOSURE_STATES = frozenset(
    {
        TaskState.WAITING_FOR_HUMAN,
        TaskState.NEEDS_MORE_INFORMATION,
        TaskState.WAITING_FOR_RESOURCES,
        TaskState.RUNNING,
        TaskState.VALIDATING,
        TaskState.CREATED,
        TaskState.CLASSIFIED,
        TaskState.PLANNED,
    },
)


def graph_host_publication_class_for_flow_scope(
    flow_scope: DecisionFlowScope,
) -> HostPublicationClass:
    if type(flow_scope) is not DecisionFlowScope:
        raise TypeError("flow_scope must be DecisionFlowScope")
    if flow_scope is DecisionFlowScope.GRAPH_FINAL:
        return HostPublicationClass.HOST_TERMINAL_CANDIDATE
    if flow_scope is DecisionFlowScope.UAEP_STEP:
        return HostPublicationClass.INTERMEDIATE
    raise ValueError(f"unsupported DecisionFlowScope for graph host: {flow_scope!r}")


@dataclass(slots=True)
class NexusDecisionExposureRunSession:
    """Per-run collector and selection context (not checkpoint-durable)."""

    collector: DecisionExposureCandidateCollector[AgentExecutionResult]
    selection: DecisionExposureSelectionHostBinding
    graph_final_gate_enabled: bool
    policy: DecisionExposurePublicationPolicy = GRAPH_HOST_DECISION_EXPOSURE_PUBLICATION_POLICY
    graph_final_evaluation_occurred: bool = field(default=False)
    graph_final_flow_results: list[DecisionFlowResult[AgentExecutionResult]] = field(
        default_factory=list,
    )
    """Every graph-final Decision flow pass in order (revision passes included)."""


DECISION_REVISION_RECORDS_METADATA_KEY = "decision_revision_records"


def graph_final_decision_records(
    session: NexusDecisionExposureRunSession,
) -> list[dict[str, object]]:
    """Plain per-pass Decision verification and revision records of one graph run."""
    if type(session) is not NexusDecisionExposureRunSession:
        raise TypeError("session must be NexusDecisionExposureRunSession")
    records: list[dict[str, object]] = []
    for index, flow in enumerate(session.graph_final_flow_results):
        revision = flow.revision_decision
        max_revisions = revision.policy.max_revisions if revision is not None else 0
        records.append(
            {
                "pass_index": index,
                "candidate_version": flow.candidate.identity.version.value,
                "host_action": flow.host_action.value,
                "verification_disposition": flow.verification_result.disposition.value,
                "revision_disposition": revision.disposition.value if revision is not None else None,
                "revision_number": revision.revision_number if revision is not None else None,
                "max_revisions": max_revisions,
                "revision_budget_remaining": max(max_revisions - index, 0) if revision is not None else 0,
                "resolution": (flow.resolution_record.resolution.value if flow.resolution_record is not None else None),
                "challenges": [
                    {
                        "stage": str(stage_record.stage),
                        "requirement_code": str(stage_record.challenge.requirement_code),
                        "finding_code": str(stage_record.challenge.finding.code),
                    }
                    for stage_record in flow.verification_result.stage_records
                    if stage_record.challenge is not None
                ],
            }
        )
    return records


def append_graph_decision_flow_exposure_candidate(
    session: NexusDecisionExposureRunSession,
    *,
    flow_result: DecisionFlowResult[AgentExecutionResult],
    identity_seed: DecisionFlowIdentitySeed,
) -> None:
    if type(session) is not NexusDecisionExposureRunSession:
        raise TypeError("session must be NexusDecisionExposureRunSession")
    if type(flow_result) is not DecisionFlowResult:
        raise TypeError("flow_result must be DecisionFlowResult")
    if type(identity_seed) is not DecisionFlowIdentitySeed:
        raise TypeError("identity_seed must be DecisionFlowIdentitySeed")
    if flow_result.flow_scope is DecisionFlowScope.GRAPH_FINAL:
        session.graph_final_evaluation_occurred = True
    exposure = decision_flow_result_to_authoritative_exposure(flow_result)
    if exposure is None:
        return
    fragment = DecisionExposureCandidateAppend(
        evaluation_scope=decision_flow_scope_to_evaluation_scope(flow_result.flow_scope),
        decision_scope=identity_seed.scope,
        execution_lineage=identity_seed.execution,
        host_publication_class=graph_host_publication_class_for_flow_scope(
            flow_result.flow_scope,
        ),
        exposure=exposure,
    )
    session.collector.append(fragment)


def resolve_authoritative_decision_exposure_for_task(
    *,
    task_state: TaskState,
    tenant_id: str,
    run_id: RunId | str,
    attempt_lifecycle: AttemptLifecycleService,
    session: NexusDecisionExposureRunSession | None,
) -> AuthoritativeDecisionExposure[AgentExecutionResult] | None:
    if type(task_state) is not TaskState:
        raise TypeError("task_state must be TaskState")
    if task_state in _NON_TERMINAL_EXPOSURE_STATES:
        return None
    if not task_state_requires_authoritative_exposure(task_state):
        raise NexusDecisionExposureError(
            f"unsupported task state for authoritative exposure: {task_state!r}",
            failure_code=NexusDecisionExposureFailureCode.UNSUPPORTED_TASK_STATE,
        )
    resolved_run_id = validate_run_id(run_id)
    if session is None or not session.graph_final_gate_enabled:
        return ExposureUnevaluated(
            scope=None,
            reason=ExposureUnevaluatedReason.NO_DECISION_GATE,
        )
    if task_state is TaskState.CANCELLED and not session.graph_final_evaluation_occurred:
        return ExposureUnevaluated(
            scope=DecisionEvaluationScope.GRAPH_FINAL,
            reason=ExposureUnevaluatedReason.EXECUTION_CANCELLED_BEFORE_DECISION,
        )
    if task_state is TaskState.FAILED and not session.graph_final_evaluation_occurred:
        return ExposureUnevaluated(
            scope=DecisionEvaluationScope.GRAPH_FINAL,
            reason=ExposureUnevaluatedReason.EXECUTION_FAILED_BEFORE_DECISION,
        )
    effective_attempt_id = attempt_lifecycle.get_active_attempt_id(
        tenant_id=tenant_id,
        run_id=resolved_run_id,
    )
    if effective_attempt_id is None:
        raise NexusDecisionExposureError(
            "terminal authoritative exposure requires effective attempt id",
            failure_code=NexusDecisionExposureFailureCode.MISSING_EFFECTIVE_ATTEMPT,
        )
    candidates = session.collector.candidates_for_attempt(effective_attempt_id)
    if not candidates and task_state in {
        TaskState.COMPLETED,
        TaskState.PARTIALLY_COMPLETED,
    }:
        return ExposureUnevaluated(
            scope=DecisionEvaluationScope.GRAPH_FINAL,
            reason=ExposureUnevaluatedReason.SCOPE_NOT_EVALUATED,
        )
    outcome = run_validated_decision_exposure_selection(
        session.selection.strategy,
        session.policy,
        candidates,
    )
    if type(outcome) is DecisionExposureSelectionFailure:
        raise NexusDecisionExposureError(
            f"authoritative decision exposure selection failed: {outcome.reason_code.value}: {outcome.detail}",
            failure_code=NexusDecisionExposureFailureCode.SELECTION_FAILED,
        )
    return outcome.selected
