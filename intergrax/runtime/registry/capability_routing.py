# © Artur Czarnecki. All rights reserved.

"""Capability-token agent resolution for Nexus (ACP-CON-6)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.routable_tier2_agent import (
    AgentRoutingContractError,
    RoutableTier2Agent,
)
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.contracts.task_routing import validate_task_routing_payload
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.registry.agent_routing_policy import (
    AgentRoutingDecision,
    evaluate_agent_routing,
)
from intergrax.runtime.task.agent_capability_intake import task_envelope_for_agent_capability_match
from intergrax.runtime.task.task import Task


@dataclass(frozen=True, slots=True)
class RoutableAgentMatchEvidence:
    """Single can_handle evaluation for one routable candidate."""

    agent: RoutableTier2Agent
    match: CapabilityMatchResult


@dataclass(frozen=True, slots=True)
class CapabilityRouteResult:
    """Outcome of capability-based agent resolution.

    ``candidate_decisions`` holds one ``(eligibility, admission)`` pair per candidate, chosen and
    rejected. Eligibility is the candidate's ``can_handle`` outcome with the reason in
    ``rationale``. Admission is the routing-policy decision, kept separate: declaring a
    capability (visibility) does not admit. ``None`` means this call did not evaluate it.
    Neither value is an Execution admission or a permission grant.
    """

    capability: str
    candidates: tuple[Tier2Agent, ...]
    selected: RoutableTier2Agent | None
    selection_reason: str
    selected_match: CapabilityMatchResult | None = None
    candidate_decisions: tuple[tuple[CapabilityMatchResult, AgentRoutingDecision | None], ...] = ()


def evaluate_routable_candidates(
    envelope: TaskEnvelope,
    candidates: Sequence[Tier2Agent],
) -> tuple[RoutableAgentMatchEvidence, ...]:
    """Canonical can_handle scoring — at most one call per routable candidate."""
    evidence: list[RoutableAgentMatchEvidence] = []
    for agent in candidates:
        if not isinstance(agent, RoutableTier2Agent):
            continue
        evidence.append(RoutableAgentMatchEvidence(agent=agent, match=agent.can_handle(envelope)))
    return tuple(evidence)


def _best_matched_evidence(
    evidence: Sequence[RoutableAgentMatchEvidence],
) -> RoutableAgentMatchEvidence | None:
    best: RoutableAgentMatchEvidence | None = None
    for item in evidence:
        if not item.match.matched:
            continue
        if best is None or item.match.score > best.match.score:
            best = item
    return best


def select_best_matched_routable_agent(
    *,
    envelope: TaskEnvelope,
    candidates: Sequence[Tier2Agent],
) -> RoutableTier2Agent | None:
    """Highest-scoring matched routable agent; no fallback when nothing matched."""
    best = _best_matched_evidence(evaluate_routable_candidates(envelope, candidates))
    return best.agent if best is not None else None


def validate_task_for_capability_routing(task: Task) -> None:
    """Ensure task payload uses capability routing contract."""
    validate_task_routing_payload(
        metadata={
            "task.agent_id": task.agent_id,
            "task.context.capability": task.context.capability,
        },
    )
    validate_task_routing_payload(
        metadata=task.metadata,
        context_metadata=task.context.metadata,
    )


def resolve_agents_for_capability(
    registry: AgentRegistryRead,
    capability: str,
    *,
    production_mode: bool = False,
) -> list[Tier2Agent]:
    """Resolve registry agents by capability token (§37.6)."""
    token = capability.strip()
    if not token:
        return []
    return registry.find_by_capability(token, production_mode=production_mode)


def select_best_routable_agent(
    *,
    capability: str,
    envelope: TaskEnvelope,
    candidates: Sequence[Tier2Agent],
    allow_unmatched_first: bool = False,
) -> CapabilityRouteResult:
    """Pick the highest-scoring qualified agent among pre-resolved capability matches.

    Equal scores resolve to the lowest agent id, so registration order does not matter.
    When every candidate declines, nothing is selected; ``allow_unmatched_first`` is the LAB
    opt-in that keeps the first routable candidate instead.
    """
    if not candidates:
        return CapabilityRouteResult(
            capability=capability,
            candidates=(),
            selected=None,
            selection_reason="no_capability_match",
        )

    candidate_tuple = tuple(sorted(candidates, key=lambda agent: agent.get_contract().id))
    scored = evaluate_routable_candidates(envelope, candidate_tuple)
    if not scored:
        raise AgentRoutingContractError(
            f"No registered agent for capability '{capability}' implements RoutableTier2Agent (can_handle)"
        )
    best = _best_matched_evidence(scored)
    if best is not None:
        selected: RoutableTier2Agent | None = best.agent
        selection_reason = "capability_best_score"
    elif allow_unmatched_first:
        selected = scored[0].agent
        selection_reason = "capability_first_match"
    else:
        selected = None
        selection_reason = "no_qualified_candidate"

    matches = {item.agent.get_contract().id: item.match for item in scored}
    decisions: list[tuple[CapabilityMatchResult, AgentRoutingDecision | None]] = []
    for agent in candidate_tuple:
        agent_id = agent.get_contract().id
        match = matches.get(agent_id)
        if match is None:
            match = CapabilityMatchResult(
                matched=False,
                rationale="does not implement RoutableTier2Agent (can_handle)",
            )
        decisions.append((match.model_copy(update={"agent_id": agent_id}), None))

    return CapabilityRouteResult(
        capability=capability,
        candidates=candidate_tuple,
        selected=selected,
        selection_reason=selection_reason,
        selected_match=best.match if best is not None else None,
        candidate_decisions=tuple(decisions),
    )


def select_best_capability_match(
    registry: AgentRegistryRead,
    task: Task,
    capability: str,
    *,
    production_mode: bool = False,
    allow_unmatched_first: bool = False,
) -> CapabilityRouteResult:
    """Select among registry agents declaring ``capability`` and record every decision."""
    validate_task_for_capability_routing(task)
    candidates = resolve_agents_for_capability(
        registry,
        capability,
        production_mode=production_mode,
    )
    route = select_best_routable_agent(
        capability=capability,
        envelope=task_envelope_for_agent_capability_match(task),
        candidates=candidates,
        allow_unmatched_first=allow_unmatched_first,
    )

    eligibility = {match.agent_id: match for match, _ in route.candidate_decisions}
    token = capability.strip()
    decisions: list[tuple[CapabilityMatchResult, AgentRoutingDecision | None]] = []
    for contract in sorted(registry.list_contracts(), key=lambda item: item.id):
        if contract.id in eligibility:
            decisions.append((eligibility[contract.id], AgentRoutingDecision(routable=True)))
            continue
        if token not in contract.capabilities:
            continue
        admission = evaluate_agent_routing(contract, production_mode=production_mode)
        if admission.routable:
            # The registry refused an agent the local policy would admit; the registry wins.
            admission = AgentRoutingDecision(routable=False, reason="refused by agent registry")
        decisions.append(
            (
                CapabilityMatchResult(
                    matched=False,
                    agent_id=contract.id,
                    rationale="not evaluated: not admitted",
                ),
                admission,
            )
        )

    selection_reason = route.selection_reason
    if decisions and not candidates:
        selection_reason = "no_admitted_candidate"
    return replace(
        route,
        selection_reason=selection_reason,
        candidate_decisions=tuple(decisions),
    )
