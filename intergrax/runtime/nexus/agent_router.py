# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.event_severity import EventSeverity
from intergrax.contracts.execution_identity import (
    require_active_execution_id,
    require_active_execution_identity,
    validate_run_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.payload_registry import runtime_event_with_payload
from intergrax.runtime.events.payloads import AgentSelectionPayloadV1, DecisionPayloadV1
from intergrax.runtime.events.payloads.canonical import (
    AGENT_SELECTION_MAX_CANDIDATES,
    AGENT_SELECTION_MAX_TEXT,
    AgentCandidateRecordV1,
)
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.registry.agent_routing_policy import AgentRoutingDecision
from intergrax.runtime.registry.capability_routing import (
    select_best_capability_match,
    validate_task_for_capability_routing,
)
from intergrax.runtime.task.agent_capability_intake import task_envelope_for_agent_capability_match
from intergrax.runtime.task.task import Task


@dataclass(frozen=True)
class AgentRouteSelection:
    requested_agent_id: str
    selected_agent_id: str
    capability: str = ""
    match_score: float | None = None
    selection_reason: str = ""
    fallback_used: bool = False
    candidate_decisions: tuple[tuple[CapabilityMatchResult, AgentRoutingDecision | None], ...] = ()


def _candidate_records(
    decisions: tuple[tuple[CapabilityMatchResult, AgentRoutingDecision | None], ...],
    selected_agent_id: str,
) -> tuple[AgentCandidateRecordV1, ...]:
    """Bounded durable form of the candidate decisions; the selected agent is never truncated away."""
    ordered = sorted(decisions, key=lambda entry: entry[0].agent_id != selected_agent_id)
    return tuple(
        AgentCandidateRecordV1(
            agent_id=(match.agent_id or "")[:AGENT_SELECTION_MAX_TEXT],
            matched=match.matched,
            score=match.score,
            rationale=match.rationale[:AGENT_SELECTION_MAX_TEXT],
            routable=None if decision is None else decision.routable,
            rejection_reason=("" if decision is None else decision.reason or "")[:AGENT_SELECTION_MAX_TEXT],
        )
        for match, decision in ordered[:AGENT_SELECTION_MAX_CANDIDATES]
    )


class AgentRoutingError(RuntimeError):
    """No agent may be selected for the task under the router's posture."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str,
        capability: str = "",
        candidate_decisions: tuple[tuple[CapabilityMatchResult, AgentRoutingDecision | None], ...] = (),
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.capability = capability
        self.candidate_decisions = candidate_decisions


class AgentRouter:
    """
    Select agents from registry using explicit agent_id or capability matching (§10.4, §16).

    ``production_mode`` has no default: every construction states its posture. A named
    capability is served only by an admitted agent that declares it and accepts the task, and a
    named ``agent_id`` is never replaced by another agent. Both fallbacks (first routable
    agent, unqualified capability candidate) are default-deny; only
    ``lab_first_routable_fallback=True`` (LAB, never together with ``production_mode=True``)
    keeps them, and then the selection event carries ``fallback_used=True``.
    """

    def __init__(
        self,
        registry: AgentRegistryRead,
        *,
        production_mode: bool,
        event_bus: RuntimeEventBus | None = None,
        lab_first_routable_fallback: bool = False,
    ) -> None:
        if production_mode and lab_first_routable_fallback:
            raise ValueError(
                "lab_first_routable_fallback is a LAB opt-in and cannot be combined with production_mode=True",
            )
        self._registry = registry
        self._production_mode = production_mode
        self._event_bus = event_bus
        self._lab_first_routable_fallback = lab_first_routable_fallback

    @property
    def production_mode(self) -> bool:
        return self._production_mode

    def route(
        self,
        task: Task,
        *,
        run_id: str | None = None,
        node_id: str | None = None,
        required_capability: str = "",
    ) -> Tier2Agent:
        """``required_capability`` is one the work itself declares; an assigned agent must declare it."""
        try:
            agent, selection = self.route_with_selection(task, required_capability=required_capability)
        except AgentRoutingError as refusal:
            self._emit_selection_refused(task, refusal, run_id=run_id, node_id=node_id)
            raise
        self._emit_agent_selected(
            task,
            selection,
            run_id=run_id,
            node_id=node_id,
        )
        return agent

    def route_with_selection(
        self,
        task: Task,
        *,
        required_capability: str = "",
    ) -> tuple[Tier2Agent, AgentRouteSelection]:
        """Select one agent and return the decision record. Emits no event, admits nothing."""
        validate_task_for_capability_routing(task)
        requested = task.agent_id or ""
        capability = task.context.capability or ""

        if requested:
            return self._route_requested(requested, capability, required_capability)
        if capability:
            return self._route_by_capability(task, capability)
        return self._route_best_or_fallback(task, requested, capability)

    def route_roles(
        self,
        task: Task,
        capabilities: Sequence[str],
    ) -> tuple[tuple[Tier2Agent, AgentRouteSelection], ...]:
        """Select one agent per requested capability; all are covered or none is returned.

        A role is the requested capability an agent definition fills. It is not a principal and
        carries no authority. ``task.agent_id`` does not apply to a role.
        """
        tokens = sorted({token.strip() for token in capabilities if token.strip()})
        if not tokens:
            raise AgentRoutingError(
                "No capability was requested for role selection.",
                reason_code="no_capability_requested",
            )
        selected: list[tuple[Tier2Agent, AgentRouteSelection]] = []
        for token in tokens:
            role_task = task.model_copy(
                update={
                    "agent_id": None,
                    "context": task.context.model_copy(update={"capability": token}),
                }
            )
            selected.append(self.route_with_selection(role_task))
        return tuple(selected)

    def route_substitute(
        self,
        task: Task,
        *,
        excluded_agent_ids: frozenset[str],
        refuse: Callable[[str], tuple[str, ...]],
        run_id: str | None = None,
        node_id: str | None = None,
    ) -> Tier2Agent:
        """Select a qualified agent for the task capability to take over a role.

        Only an admitted candidate that accepts the task, is not excluded and passes ``refuse``
        is eligible; the best score wins, equal scores the lowest id. ``task.agent_id`` does not
        apply: whether an exchange is allowed is the caller's decision.
        """
        capability = task.context.capability or ""
        role_task = task.model_copy(update={"agent_id": None})
        decisions: tuple[tuple[CapabilityMatchResult, AgentRoutingDecision | None], ...] = ()
        eligible: list[tuple[float, str]] = []
        if capability:
            route = select_best_capability_match(
                self._registry,
                role_task,
                capability,
                production_mode=self._production_mode,
            )
            judged: list[tuple[CapabilityMatchResult, AgentRoutingDecision | None]] = []
            for match, admission in route.candidate_decisions:
                candidate_id = match.agent_id or ""
                if match.matched and (admission is None or admission.routable):
                    errors = ("already_tried",) if candidate_id in excluded_agent_ids else refuse(candidate_id)
                    if errors:
                        match = match.model_copy(update={"matched": False, "rationale": ", ".join(errors)})
                    else:
                        eligible.append((-match.score, candidate_id))
                judged.append((match, admission))
            decisions = tuple(judged)
        if not eligible:
            refusal = AgentRoutingError(
                f"No qualified substitute for capability '{capability}'.",
                reason_code="no_qualified_substitute",
                capability=capability,
                candidate_decisions=decisions,
            )
            self._emit_selection_refused(task, refusal, run_id=run_id, node_id=node_id)
            raise refusal
        selected_agent_id = min(eligible)[1]
        agent = self._registry.get(selected_agent_id)
        self._emit_agent_selected(
            task,
            AgentRouteSelection(
                requested_agent_id="",
                selected_agent_id=selected_agent_id,
                capability=capability,
                match_score=next(-score for score, agent_id in eligible if agent_id == selected_agent_id),
                selection_reason="role_replacement",
                candidate_decisions=decisions,
            ),
            run_id=run_id,
            node_id=node_id,
        )
        return agent

    def emit_role_decision(
        self,
        task: Task,
        *,
        decision_type: str,
        reason: str,
        agent_id: str,
        run_id: str | None,
        node_id: str | None,
    ) -> None:
        """Trace a role replacement or its refusal."""
        if self._event_bus is None:
            return
        base = self._selection_event(
            task,
            event_type=RuntimeEventType.DECISION_EMITTED,
            severity=EventSeverity.WARNING,
            agent_id=agent_id,
            run_id=run_id,
            node_id=node_id,
        )
        event = runtime_event_with_payload(
            base,
            DecisionPayloadV1(
                decision_type=decision_type,
                reason=reason,
                severity=EventSeverity.WARNING.value,
            ),
        )
        self._event_bus.record(event, tenant_id=task.tenant_id)

    def _route_requested(
        self,
        requested: str,
        capability: str,
        required_capability: str,
    ) -> tuple[Tier2Agent, AgentRouteSelection]:
        if not self._registry.has(requested):
            raise AgentRoutingError(
                f"Requested agent is not registered: {requested}",
                reason_code="requested_agent_not_registered",
                capability=capability,
            )
        if not self._registry.is_routable(requested, production_mode=self._production_mode):
            raise AgentRoutingError(
                f"Requested agent is not routable: {requested}",
                reason_code="requested_agent_not_routable",
                capability=capability,
            )
        if required_capability and required_capability not in self._registry.get_contract(requested).capabilities:
            raise AgentRoutingError(
                f"Requested agent {requested} does not declare the required capability: {required_capability}",
                reason_code="requested_agent_not_qualified",
                capability=required_capability,
            )
        agent = self._registry.get(requested)
        return agent, AgentRouteSelection(
            requested_agent_id=requested,
            selected_agent_id=agent.get_contract().id,
            capability=capability,
            selection_reason="explicit_agent_id",
        )

    def _route_by_capability(
        self,
        task: Task,
        capability: str,
    ) -> tuple[Tier2Agent, AgentRouteSelection]:
        route = select_best_capability_match(
            self._registry,
            task,
            capability,
            production_mode=self._production_mode,
            allow_unmatched_first=self._lab_first_routable_fallback,
        )
        if route.selected is None:
            if self._lab_first_routable_fallback:
                return self._route_best_or_fallback(task, "", capability)
            raise AgentRoutingError(
                f"No qualified agent for capability '{capability}': {route.selection_reason}",
                reason_code=route.selection_reason,
                capability=capability,
                candidate_decisions=route.candidate_decisions,
            )
        score: float | None = None
        if route.selected_match is not None and route.selected_match.matched:
            score = route.selected_match.score
        return route.selected, AgentRouteSelection(
            requested_agent_id="",
            selected_agent_id=route.selected.get_contract().id,
            capability=capability,
            match_score=score,
            selection_reason=route.selection_reason,
            fallback_used=route.selection_reason == "capability_first_match",
            candidate_decisions=route.candidate_decisions,
        )

    def _route_best_or_fallback(
        self,
        task: Task,
        requested: str,
        capability: str,
    ) -> tuple[Tier2Agent, AgentRouteSelection]:
        match = self._registry.find_best_match(
            task_envelope_for_agent_capability_match(task),
            production_mode=self._production_mode,
        )
        if match is not None:
            return match, AgentRouteSelection(
                requested_agent_id=requested,
                selected_agent_id=match.get_contract().id,
                capability=capability,
                selection_reason="registry_best_match",
            )

        if not self._lab_first_routable_fallback:
            raise AgentRoutingError(
                "No agent matches the task and the first-routable fallback is not enabled for this router.",
                reason_code="no_matching_agent",
                capability=capability,
            )
        ids = self._registry.list_routable_agent_ids(production_mode=self._production_mode)
        if not ids:
            raise AgentRoutingError(
                "AgentRegistry has no routable agents.",
                reason_code="no_routable_agents",
                capability=capability,
            )
        agent = self._registry.get(ids[0])
        return agent, AgentRouteSelection(
            requested_agent_id=requested,
            selected_agent_id=agent.get_contract().id,
            capability=capability,
            selection_reason="fallback_first_routable",
            fallback_used=True,
        )

    def _selection_event(
        self,
        task: Task,
        *,
        event_type: RuntimeEventType,
        severity: EventSeverity,
        agent_id: str,
        run_id: str | None,
        node_id: str | None,
    ) -> RuntimeEvent:
        active_run_id, attempt_id = require_active_execution_identity()
        execution_id = require_active_execution_id()
        resolved_run_id = validate_run_id(run_id) if run_id else active_run_id
        if resolved_run_id != active_run_id:
            raise RuntimeError("run_id conflicts with active execution identity")
        return RuntimeEvent(
            tenant_id=task.tenant_id,
            task_id=task.task_id,
            run_id=resolved_run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            agent_id=agent_id,
            node_id=node_id,
            event_type=event_type,
            # Each event type keeps its catalogued phase; only a selection is AGENT_SELECTION.
            phase=(
                ExecutionPhase.AGENT_SELECTION
                if event_type is RuntimeEventType.AGENT_SELECTED
                else ExecutionPhase.STEP_EXECUTION
            ),
            severity=severity,
            correlation_id=task.task_id,
        )

    def _emit_selection_refused(
        self,
        task: Task,
        refusal: AgentRoutingError,
        *,
        run_id: str | None,
        node_id: str | None,
    ) -> None:
        if self._event_bus is None:
            return
        base = self._selection_event(
            task,
            event_type=RuntimeEventType.DECISION_EMITTED,
            severity=EventSeverity.WARNING,
            agent_id="",
            run_id=run_id,
            node_id=node_id,
        )
        records = _candidate_records(refusal.candidate_decisions, "")
        event = runtime_event_with_payload(
            base,
            DecisionPayloadV1(
                decision_type="agent_selection_refused",
                reason=refusal.reason_code,
                severity=EventSeverity.WARNING.value,
            ),
            promote_fields={
                "capability": refusal.capability[:AGENT_SELECTION_MAX_TEXT],
                "candidate_decisions": [record.model_dump(mode="json") for record in records],
                "candidate_count": len(refusal.candidate_decisions),
            },
        )
        self._event_bus.record(event, tenant_id=task.tenant_id)

    def _emit_agent_selected(
        self,
        task: Task,
        selection: AgentRouteSelection,
        *,
        run_id: str | None,
        node_id: str | None,
    ) -> None:
        if self._event_bus is None:
            return
        base = self._selection_event(
            task,
            event_type=RuntimeEventType.AGENT_SELECTED,
            severity=EventSeverity.INFO,
            agent_id=selection.selected_agent_id,
            run_id=run_id,
            node_id=node_id,
        )
        typed = AgentSelectionPayloadV1(
            requested_agent_id=selection.requested_agent_id,
            selected_agent_id=selection.selected_agent_id,
            capability=selection.capability,
            match_score=selection.match_score,
            selection_reason=selection.selection_reason,
            fallback_used=selection.fallback_used,
            candidate_decisions=_candidate_records(selection.candidate_decisions, selection.selected_agent_id),
            candidate_count=len(selection.candidate_decisions),
        )
        event = runtime_event_with_payload(
            base,
            typed,
            promote_fields={
                "selected_agent_id": selection.selected_agent_id,
                "selection_reason": selection.selection_reason,
            },
        )
        self._event_bus.record(event, tenant_id=task.tenant_id)
