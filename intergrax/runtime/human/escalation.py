# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Parse human responses, route escalations (Phase F.3) and bound waits and stops (IIS-W6-08)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from intergrax.contracts.agent_decision import AgentDecisionType, HumanRequest
from intergrax.contracts.execution_reconstruction_models import ExecutionReconstruction
from intergrax.contracts.execution_retry import ExecutionRetryAction, ExecutionRetryEligibilityResult
from intergrax.contracts.human_approver import HumanApproverEvidence
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.contracts.task_metadata_keys import TaskMetadataKey
from intergrax.runtime.human.models import (
    EscalationOutcome,
    EscalationTarget,
)
from intergrax.runtime.human.response_parser import parse_human_response
from intergrax.runtime.task.task_contract import EscalationStep
from intergrax.runtime.task.task_state import (
    ControlledStopReason,
    TaskState,
    stop_reason_matches_state,
    terminal_outcome_for_task_state,
)

if TYPE_CHECKING:
    from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome
    from intergrax.runtime.task.task import Task

__all__ = [
    "BoundedWait",
    "DecisionBinding",
    "EscalationRefused",
    "EscalationRouter",
    "ReservedEscalation",
    "ReservedEscalationAnswer",
    "StopReconstruction",
    "StopTraceStep",
    "TaskMetadataKey",
    "WaitTrigger",
    "accept_reserved_answer",
    "bounded_wait_for_task",
    "parse_human_response",
    "reconstruct_stop",
]


class EscalationRefused(ValueError):
    """A wait, escalation or answer that does not meet the controlled-stop rules."""


class WaitTrigger(StrEnum):
    """What ends a wait before its deadline."""

    HUMAN_ANSWER = "human_answer"
    EFFECT_RECONCILIATION = "effect_reconciliation"
    RESOURCE_AVAILABLE = "resource_available"
    EXTERNAL_EVENT = "external_event"


_STOPS_NOT_ALLOWED_ON_EXPIRY = frozenset({ControlledStopReason.COMPLETED, ControlledStopReason.WAITING_FOR_HUMAN})


@dataclass(frozen=True, slots=True)
class BoundedWait:
    """A wait with a trigger and a deadline or a named expiry rule; expiry never approves."""

    trigger: WaitTrigger
    deadline_at_utc: datetime | None = None
    expiry_rule: str = ""
    on_expiry: ControlledStopReason = ControlledStopReason.DENIED

    def __post_init__(self) -> None:
        if not isinstance(self.trigger, WaitTrigger):
            raise EscalationRefused("a wait must name its trigger")
        if self.deadline_at_utc is None and not self.expiry_rule.strip():
            raise EscalationRefused("a wait must name a deadline or an expiry rule")
        if self.deadline_at_utc is not None and self.deadline_at_utc.tzinfo is None:
            raise EscalationRefused("a wait deadline must be timezone aware")
        if self.on_expiry in _STOPS_NOT_ALLOWED_ON_EXPIRY:
            raise EscalationRefused(f"an expired wait cannot end as {self.on_expiry.value}")

    def expired_stop_reason(self, now: datetime) -> ControlledStopReason | None:
        """The safe stop once the deadline is reached; rule-only expiry is its owner's call."""
        if self.deadline_at_utc is None or now < self.deadline_at_utc:
            return None
        return self.on_expiry


def bounded_wait_for_task(task: Task) -> BoundedWait:
    """Read the pending human wait of a task; refuses a wait that has no deadline."""
    gov = task.runtime.governance
    if gov.human_request is None:
        raise EscalationRefused("task has no pending human request")
    if not gov.human_request_expires_at:
        raise EscalationRefused("pending human request has no deadline")
    return BoundedWait(
        trigger=WaitTrigger.HUMAN_ANSWER,
        deadline_at_utc=datetime.fromisoformat(gov.human_request_expires_at),
    )


@dataclass(frozen=True, slots=True)
class DecisionBinding:
    """The exact run, goal revision and plan revision a reserved decision belongs to."""

    run_id: str
    goal_id: str
    goal_revision: int
    plan_id: str
    plan_revision: int

    def __post_init__(self) -> None:
        if not (self.run_id and self.goal_id and self.plan_id):
            raise EscalationRefused("run_id, goal_id and plan_id are required")


_RESERVING_POLICY_ACTIONS = frozenset({PolicyAction.REQUIRE_HUMAN, PolicyAction.ESCALATE})


@dataclass(frozen=True, slots=True)
class ReservedEscalation:
    """A decision the agents may not take, raised after authorized alternatives ran out.

    It carries no budget and no authority. ``reservation`` is the Governance decision that
    reserves it; ``recovery`` is the recovery owner's eligibility result (IIS-W6-02).
    """

    escalation_id: str
    human_request_id: str
    tenant_id: str
    authorized_user_id: str
    binding: DecisionBinding
    reservation: PolicyDecision
    recovery: ExecutionRetryEligibilityResult
    tried: tuple[str, ...]
    options: tuple[str, ...]
    consequence_of_no_answer: str
    wait: BoundedWait

    def __post_init__(self) -> None:
        if not (self.escalation_id and self.human_request_id and self.tenant_id and self.authorized_user_id):
            raise EscalationRefused("escalation, request, tenant and authorized principal ids are required")
        if self.reservation.action not in _RESERVING_POLICY_ACTIONS:
            raise EscalationRefused("only a decision reserved by policy may be escalated")
        if self.recovery.action is not ExecutionRetryAction.FAIL:
            raise EscalationRefused(f"recovery owner answered {self.recovery.action.value}: nothing to escalate")
        if not self.tried or not self.options:
            raise EscalationRefused("an escalation must state what was tried and the options")
        if not self.consequence_of_no_answer.strip():
            raise EscalationRefused("an escalation must state the consequence of no answer")
        if self.wait.trigger is not WaitTrigger.HUMAN_ANSWER or self.wait.deadline_at_utc is None:
            raise EscalationRefused("an escalation waits for a human answer until a deadline")

    @property
    def stop_reason(self) -> ControlledStopReason:
        return ControlledStopReason.WAITING_FOR_HUMAN

    def to_human_request(self, *, now: datetime) -> HumanRequest:
        """Render on the canonical HITL request; expiry fails the run, it never approves."""
        deadline = self.wait.deadline_at_utc
        if deadline is None or deadline <= now:
            raise EscalationRefused("escalation deadline has already passed")
        return HumanRequest(
            request_id=self.human_request_id,
            prompt=(
                f"Reserved decision: {self.reservation.reason}. Tried: {'; '.join(self.tried)}. "
                f"Without an answer: {self.consequence_of_no_answer}"
            ),
            options=list(self.options),
            timeout_seconds=max(1, int((deadline - now).total_seconds())),
            default_on_timeout=AgentDecisionType.FAIL,
        )


@dataclass(frozen=True, slots=True)
class ReservedEscalationAnswer:
    escalation_id: str
    binding: DecisionBinding
    approver: HumanApproverEvidence
    option: str


def accept_reserved_answer(
    task: Task,
    escalation: ReservedEscalation,
    answer: ReservedEscalationAnswer,
    *,
    current: DecisionBinding,
    now: datetime,
) -> ReservedEscalationAnswer:
    """Check an answer against its escalation; records nothing and resumes nothing.

    Single use is read from the canonical HITL resolution of the task.
    """
    resolution = task.runtime.governance.hitl_resolution
    if resolution is not None and resolution.human_request_id == escalation.human_request_id:
        raise EscalationRefused("escalation was already answered")
    if escalation.wait.expired_stop_reason(now) is not None:
        raise EscalationRefused("escalation expired; no answer is accepted")
    if answer.escalation_id != escalation.escalation_id:
        raise EscalationRefused("answer belongs to another escalation")
    if answer.binding != escalation.binding or current != escalation.binding:
        raise EscalationRefused("run, goal revision or plan revision does not match")
    if answer.approver.tenant_id != escalation.tenant_id or answer.approver.user_id != escalation.authorized_user_id:
        raise EscalationRefused("answer is not from the authorized principal")
    if answer.option not in escalation.options:
        raise EscalationRefused("answer is not one of the offered options")
    return answer


@dataclass(frozen=True, slots=True)
class StopTraceStep:
    event_id: str
    event_type: str
    parent_event_id: str | None


@dataclass(frozen=True, slots=True)
class StopReconstruction:
    """Derived diagnostic view of one stop; grants nothing and changes nothing."""

    tenant_id: str
    run_id: str
    state: TaskState
    reason: ControlledStopReason
    terminal_outcome: ExecutionTerminalOutcome | None
    causal_chain: tuple[StopTraceStep, ...]
    limitations: tuple[str, ...]

    @property
    def cause(self) -> StopTraceStep | None:
        """Root of the recorded parent chain of the last event."""
        return self.causal_chain[0] if self.causal_chain else None


def reconstruct_stop(
    reconstruction: ExecutionReconstruction,
    *,
    state: TaskState,
    reason: ControlledStopReason,
) -> StopReconstruction:
    """Explain a stop from canonical records; ``state`` and ``reason`` come from their owner."""
    if not stop_reason_matches_state(reason, state):
        raise EscalationRefused(f"reason {reason.value} does not match task state {state.value}")
    events = {item.event.event_id: item.event for item in reconstruction.positioned_events}
    limitations = ["replay of execution is not supported; this is a read-only trace"]
    if not reconstruction.is_runtime_history_complete:
        limitations.append("runtime history is truncated")
    chain: list[StopTraceStep] = []
    seen: set[str] = set()
    current = reconstruction.positioned_events[-1].event if reconstruction.positioned_events else None
    if current is None:
        limitations.append("no runtime events recorded")
    while current is not None and current.event_id not in seen:
        seen.add(current.event_id)
        parent_id = current.parent_event_id
        chain.append(StopTraceStep(current.event_id, current.event_type.value, parent_id))
        current = events.get(parent_id) if parent_id is not None else None
        if parent_id is not None and current is None:
            limitations.append(f"parent event {parent_id} is not in the recorded history")
    return StopReconstruction(
        tenant_id=reconstruction.tenant_id,
        run_id=reconstruction.run_id,
        state=state,
        reason=reason,
        terminal_outcome=terminal_outcome_for_task_state(state),
        causal_chain=tuple(reversed(chain)),
        limitations=tuple(limitations),
    )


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
