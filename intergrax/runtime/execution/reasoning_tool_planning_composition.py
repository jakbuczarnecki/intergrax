# © Artur Czarnecki. All rights reserved.

"""Tool planning composition and the feedback between tool, agent-step and strategic cognition.

Feedback moves one way, on existing carriers: tool verdicts (run trace) are read by the agent step,
whose plan revision request (``AgentDecision`` / ``PlanDelta``) reaches the strategic owner. Only
that owner accepts or refuses it (``nexus.planning.plan_revision``). Nothing here changes topology,
authority or budget, or selects a tool call.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, MutableMapping
from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.tracing.events import TraceEvent
from intergrax.runtime.execution.tool_planning_service_bridge import (
    ToolPlanningService,
    build_tool_planning_schema,
)
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.nexus.tools.catalog_tool_planner import CatalogToolPlanner
from intergrax.runtime.nexus.tools.tool_planning_config import ToolPlanningConfig
from intergrax.runtime.nexus.tools.tool_verify_hooks import ToolResultVerificationDiagV1

COGNITION_FEEDBACK_KEY = "cognition_feedback.v1"
# Position of the current step's first trace event, set by the step loop.
TOOL_EVIDENCE_MARK_KEY = "cognition_tool_evidence_mark"

REASON_TOOL_REJECTED = "tool_result_rejected"
REASON_TOOL_UNVERIFIED = "tool_result_unverified"
REASON_LOCAL_OBSERVATION = "local_observation"

_RUNTIME_STATE_KEY = "runtime_state"
_MAX_EVIDENCE_REFS = 32
# Check names are tokens; free text written by a tool or its output is never carried as a reason.
_REASON_TOKEN = re.compile(r"[A-Za-z0-9_.:\-]{1,64}")
# Human-gate fields of the decision payload that governance reads.
_GOVERNANCE_PAYLOAD_KEYS = ("urgency", "timeout_seconds", "default_on_timeout", "context_artifacts")


@runtime_checkable
class _TracedState(Protocol):
    @property
    def trace_events(self) -> list[TraceEvent]: ...


@dataclass(frozen=True, slots=True)
class ToolEvidence:
    """One verified, unverified or rejected tool result of the current step."""

    ref: str
    tool_id: str
    verdict: str
    reason_code: str | None = None


@dataclass(frozen=True, slots=True)
class CognitionFeedback:
    """Why an agent step asks the strategy to change; no free text and no authority."""

    proposal_id: str
    step_id: str
    proposed_by: str
    reason_code: str
    evidence_refs: tuple[str, ...]

    def to_wire(self) -> dict[str, object]:
        return {**asdict(self), "evidence_refs": list(self.evidence_refs)}


@dataclass(frozen=True)
class AcceptedPlanRef:
    """The accepted plan a revision request names as its parent."""

    plan_id: str
    revision: int


def accepted_plan_ref(metadata: Mapping[str, object]) -> AcceptedPlanRef | None:
    """
    The accepted plan recorded on the task, read from a step's request metadata.

    None when no plan context was recorded: there is then no parent to revise.
    """
    context = PlanRevisionContext.from_metadata(metadata.get(PLAN_REVISION_CONTEXT_METADATA_KEY))
    if context is None:
        return None
    return AcceptedPlanRef(plan_id=context.plan.plan_id, revision=context.plan.revision)


def mark_tool_evidence(metadata: MutableMapping[str, object]) -> None:
    """Call before a step, so that the step only sees its own tool results."""
    state = metadata.get(_RUNTIME_STATE_KEY)
    metadata[TOOL_EVIDENCE_MARK_KEY] = len(state.trace_events) if isinstance(state, _TracedState) else 0


def step_tool_evidence(metadata: Mapping[str, object]) -> tuple[ToolEvidence, ...]:
    """Tool verdicts of the current step, readable by ``run_step`` and ``decide_after_step``."""
    state = metadata.get(_RUNTIME_STATE_KEY)
    mark = metadata.get(TOOL_EVIDENCE_MARK_KEY)
    if not isinstance(state, _TracedState) or not isinstance(mark, int):
        return ()
    evidence: list[ToolEvidence] = []
    for event in state.trace_events[mark:]:
        diag = event.payload
        if not isinstance(diag, ToolResultVerificationDiagV1) or diag.alternative_tool_id is not None:
            continue
        reason = diag.reason
        if reason is not None and _REASON_TOKEN.fullmatch(reason) is None:
            reason = "unclassified"
        evidence.append(
            ToolEvidence(
                ref=f"tool_result_verification:{event.event_id}",
                tool_id=diag.tool_id,
                verdict=diag.verdict,
                reason_code=reason,
            )
        )
    return tuple(evidence)


def bind_strategy_feedback(
    decision: AgentDecision,
    *,
    metadata: Mapping[str, object],
    run_id: str,
    step_id: str,
    agent_id: str,
) -> AgentDecision:
    """Turn a plan revision request into a structured proposal; other decisions are unchanged.

    The agent's free text is dropped, the reason code and evidence come from the runtime's own
    records and ``requested_by`` is the executing agent. The request is still only a request.
    """
    delta = decision.suggested_plan_delta
    if (
        decision.type is not AgentDecisionType.MODIFY_PLAN
        or delta is None
        or not delta.is_revision_request
        or decision.handoff is not None
        or decision.payload.get("handoff")
    ):
        return decision
    evidence = step_tool_evidence(metadata)
    verdicts = {item.verdict for item in evidence}
    if "rejected" in verdicts:
        reason_code = REASON_TOOL_REJECTED
    elif "not_verified" in verdicts:
        reason_code = REASON_TOOL_UNVERIFIED
    else:
        reason_code = REASON_LOCAL_OBSERVATION
    feedback = CognitionFeedback(
        proposal_id=f"cfb:{run_id}:{step_id}",
        step_id=step_id,
        proposed_by=agent_id,
        reason_code=reason_code,
        evidence_refs=(f"uaep_step:{run_id}:{step_id}", *(item.ref for item in evidence))[:_MAX_EVIDENCE_REFS],
    )
    # The proposal id travels in the reason so the accepted or refused revision record carries it.
    reason = f"{reason_code} {feedback.proposal_id}"
    payload = {key: decision.payload[key] for key in _GOVERNANCE_PAYLOAD_KEYS if key in decision.payload}
    payload[COGNITION_FEEDBACK_KEY] = feedback.to_wire()
    return decision.model_copy(
        update={
            "reason": reason,
            "payload": payload,
            "suggested_plan_delta": delta.model_copy(update={"description": reason, "requested_by": agent_id}),
        }
    )


__all__ = [
    "COGNITION_FEEDBACK_KEY",
    "REASON_LOCAL_OBSERVATION",
    "REASON_TOOL_REJECTED",
    "REASON_TOOL_UNVERIFIED",
    "TOOL_EVIDENCE_MARK_KEY",
    "CatalogToolPlanner",
    "CognitionFeedback",
    "ToolEvidence",
    "ToolPlanningConfig",
    "ToolPlanningService",
    "bind_strategy_feedback",
    "build_tool_planning_schema",
    "mark_tool_evidence",
    "step_tool_evidence",
]
