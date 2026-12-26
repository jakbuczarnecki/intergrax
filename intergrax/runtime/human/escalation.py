# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Parse human responses, route escalations (Phase F.3) and apply controlled-stop rules (IIS-W6-08).

The rules are functions over existing records; no record type is declared here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from intergrax.contracts.agent_decision import AgentDecisionType, HumanRequest
from intergrax.contracts.autonomous_work.obstacle_recovery import RecoveryStrategy
from intergrax.contracts.execution_retry import ExecutionFailureKind, ExecutionRecoverySelection
from intergrax.contracts.runtime_event import RuntimeEventType
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.contracts.task_metadata_keys import TaskMetadataKey
from intergrax.runtime.human.models import (
    EscalationOutcome,
    EscalationTarget,
)
from intergrax.runtime.human.response_parser import parse_human_response
from intergrax.runtime.task.task_contract import EscalationStep
from intergrax.runtime.task.task_state import ControlledStopReason

if TYPE_CHECKING:
    from intergrax.contracts.accepted_goal import GoalRevisionRef
    from intergrax.contracts.execution_reconstruction_models import ExecutionReconstruction
    from intergrax.contracts.human_approver import HumanApproverEvidence
    from intergrax.contracts.runtime_event import RuntimeEvent
    from intergrax.runtime.task.task import Task

__all__ = [
    "STOP_REASON_PAYLOAD_KEY",
    "EscalationRefused",
    "EscalationRouter",
    "TaskMetadataKey",
    "answer_binding_violation",
    "bind_to_plan_revision",
    "parse_human_response",
    "reconstruct_stop",
    "require_escalation_admitted",
    "reserved_escalation_request",
    "superseded_plan_violation",
    "without_plan_binding",
]

STOP_REASON_PAYLOAD_KEY = "stop_reason"

# After one of these an earlier stop no longer describes the run.
_RUN_MOVED_ON = (
    RuntimeEventType.RESUMED,
    RuntimeEventType.RETRY_STARTED,
    RuntimeEventType.STEP_STARTED,
    RuntimeEventType.TASK_COMPLETED,
)
# A later end of the run closes a wait, even when it names no reason of its own.
_RUN_ENDED = (RuntimeEventType.TASK_FAILED, RuntimeEventType.CANCELLED)

_RUN_BINDING = "run:"
_GOAL_BINDING = "goal:"
_PRINCIPAL_BINDING = "principal:"
_PLAN_BINDING = "plan:"

_RESERVING_POLICY_ACTIONS = frozenset({PolicyAction.REQUIRE_HUMAN, PolicyAction.ESCALATE})
_ALTERNATIVES_EXHAUSTED = frozenset({RecoveryStrategy.STOP, RecoveryStrategy.ESCALATE})
_DENIED_KINDS = frozenset(
    {
        ExecutionFailureKind.GOVERNANCE_DENIED,
        ExecutionFailureKind.AUTHORITY_DENIED,
        ExecutionFailureKind.TRUST_DENIED,
        ExecutionFailureKind.TERMINAL_DENY,
    }
)


class EscalationRefused(ValueError):
    """An escalation that does not meet the controlled-stop rules."""


def require_escalation_admitted(reservation: PolicyDecision, recovery: ExecutionRecoverySelection) -> None:
    """Only a decision reserved by policy, after the recovery owner (IIS-W6-02) ran out."""
    if reservation.action not in _RESERVING_POLICY_ACTIONS:
        raise EscalationRefused("only a decision reserved by policy may be escalated")
    if recovery.classification.kind in _DENIED_KINDS:
        raise EscalationRefused("a denied action stays denied")
    if recovery.chosen not in _ALTERNATIVES_EXHAUSTED:
        raise EscalationRefused(f"recovery owner chose {recovery.chosen.value}: nothing to escalate")


def reserved_escalation_request(
    *,
    request_id: str,
    reservation: PolicyDecision,
    recovery: ExecutionRecoverySelection,
    options: tuple[str, ...],
    consequence_of_no_answer: str,
    timeout_seconds: int,
    run_id: str,
    goal_ref: GoalRevisionRef,
    authorized_user_id: str,
) -> HumanRequest:
    """Canonical HITL request for a reserved decision; expiry fails the run, it never approves."""
    require_escalation_admitted(reservation, recovery)
    if not options or not consequence_of_no_answer.strip():
        raise EscalationRefused("an escalation must state its options and the consequence of no answer")
    if not (run_id and authorized_user_id):
        raise EscalationRefused("an escalation names its run and its authorized principal")
    return HumanRequest(
        request_id=request_id,
        prompt=(
            f"Reserved decision: {reservation.reason}. Tried: {'; '.join(recovery.evidence)}. "
            f"Without an answer: {consequence_of_no_answer}"
        ),
        options=list(options),
        context_artifacts=[
            f"{_RUN_BINDING}{run_id}",
            f"{_GOAL_BINDING}{goal_ref.goal_id}@{goal_ref.revision}",
            f"{_PRINCIPAL_BINDING}{authorized_user_id}",
        ],
        timeout_seconds=timeout_seconds,
        default_on_timeout=AgentDecisionType.FAIL,
    )


def answer_binding_violation(
    request: HumanRequest,
    *,
    run_id: str,
    goal_ref: GoalRevisionRef | None,
    approver: HumanApproverEvidence,
) -> str | None:
    """Why an answer does not fit the run, goal revision or principal the request names."""
    current_goal = None if goal_ref is None else f"{goal_ref.goal_id}@{goal_ref.revision}"
    for artifact in request.context_artifacts:
        for prefix, current, label in (
            (_RUN_BINDING, run_id, "run"),
            (_GOAL_BINDING, current_goal, "goal revision"),
            (_PRINCIPAL_BINDING, approver.user_id, "authorized principal"),
        ):
            if artifact.startswith(prefix) and artifact[len(prefix) :] != current:
                return f"answer does not match the {label} of the request"
    return None


def without_plan_binding(request: HumanRequest) -> HumanRequest:
    artifacts = [item for item in request.context_artifacts if not item.startswith(_PLAN_BINDING)]
    return request.model_copy(update={"context_artifacts": artifacts})


def bind_to_plan_revision(request: HumanRequest, *, plan_id: str, revision: int) -> HumanRequest:
    """Name the plan revision the question is asked about; an earlier binding is replaced."""
    unbound = without_plan_binding(request)
    return unbound.model_copy(
        update={"context_artifacts": [*unbound.context_artifacts, f"{_PLAN_BINDING}{plan_id}@{revision}"]},
    )


def superseded_plan_violation(request: HumanRequest, *, plan_id: str, revision: int) -> str | None:
    """Why an answer cannot be used: its plan has moved past the revision the question named."""
    for artifact in request.context_artifacts:
        if not artifact.startswith(_PLAN_BINDING):
            continue
        bound_plan, _, bound_revision = artifact[len(_PLAN_BINDING) :].rpartition("@")
        if bound_plan == plan_id and bound_revision != str(revision):
            return f"answer was given for plan revision {bound_revision}; the accepted revision is {revision}"
    return None


def _standing_stop(reconstruction: ExecutionReconstruction) -> RuntimeEvent | None:
    """The last recorded stop that the run has not since left behind."""
    standing: RuntimeEvent | None = None
    for item in reconstruction.positioned_events:
        event = item.event
        if STOP_REASON_PAYLOAD_KEY in event.payload:
            standing = event
        elif standing is not None and (
            event.event_type in _RUN_MOVED_ON
            or (
                event.event_type in _RUN_ENDED
                and standing.payload[STOP_REASON_PAYLOAD_KEY] == ControlledStopReason.WAITING_FOR_HUMAN.value
            )
        ):
            standing = None
    return standing


def reconstruct_stop(
    reconstruction: ExecutionReconstruction,
) -> tuple[ControlledStopReason | None, tuple[RuntimeEvent, ...], tuple[str, ...]]:
    """Read-only trace of a stop: recorded reason, parent chain (cause first) and limitations."""
    events = {item.event.event_id: item.event for item in reconstruction.positioned_events}
    limitations = ["replay of execution is not supported; this is a read-only trace"]
    if not reconstruction.is_runtime_history_complete:
        limitations.append("runtime history is truncated")
    current = _standing_stop(reconstruction)
    if current is None:
        limitations.append("no stop reason recorded")
        return None, (), tuple(limitations)
    reason = ControlledStopReason(current.payload[STOP_REASON_PAYLOAD_KEY])
    chain: list[RuntimeEvent] = []
    seen: set[str] = set()
    while current is not None and current.event_id not in seen:
        seen.add(current.event_id)
        chain.append(current)
        parent_id = current.parent_event_id
        current = None if parent_id is None else events.get(parent_id)
        if parent_id is not None and current is None:
            limitations.append(f"parent event {parent_id} is not in the recorded history")
    return reason, tuple(reversed(chain)), tuple(limitations)


class EscalationRouter:
    """Routes HITL escalations per §42.38 (minimal laboratory policy)."""

    def __init__(self, *, max_levels: int = 3) -> None:
        self._max_levels = max(1, max_levels)

    def route(self, task: Task) -> EscalationOutcome:
        level = task.runtime.governance.escalation_level + 1
        if level >= self._max_levels:
            return EscalationOutcome(
                target=EscalationTarget.FAIL_TASK,
                level=level,
                message="escalation limit reached",
                fail_task=True,
            )
        if level >= 2:
            return EscalationOutcome(
                target=EscalationTarget.APPLICATION_ADMIN,
                level=level,
                message="escalated to application admin",
            )
        return EscalationOutcome(
            target=EscalationTarget.HUMAN_OPERATOR,
            level=level,
            message="escalated to human operator",
        )

    def apply_to_task(self, task: Task, outcome: EscalationOutcome) -> Task:
        gov = task.runtime.governance
        gov.escalation_level = outcome.level
        gov.escalation_target = outcome.target.value
        gov.escalation_chain.append(
            EscalationStep(
                level=outcome.level,
                target=outcome.target.value,
                message=outcome.message,
            )
        )
        task.sync_metadata()
        return task
