# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.agents.harness_reference_agent import assert_uaep_reference_agent
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.routable_tier2_agent import RoutableTier2Agent
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.registry.agent_assembly_resolver import assert_agent_assembly_valid
from intergrax.runtime.registry.agent_routing_policy import evaluate_agent_routing
from intergrax.runtime.registry.capability_routing import select_best_matched_routable_agent
from intergrax.skills.integration.contract_resolution import resolve_contract_tools
from intergrax.skills.registry.bootstrap import register_default_skills
from intergrax.skills.registry.factory import build_registry_from_profile
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry
from intergrax.skills.resolver import ResolvedSkillPack, SkillResolver
from intergrax.tools.registry.profile import ToolProfile
from intergrax.tools.registry.runtime import ToolRegistry


def _bootstrap_default_skill_registry() -> SkillRegistry:
    """
    Materialize the first-party skill catalog for discovery/resolution only.

    Catalog registration does not imply host SkillProfile enablement; eligibility
    is enforced via ``skill_profile`` at ``resolve_contract_tools``.
    """
    register_default_skills()
    return build_registry_from_profile(SkillProfile(register_all_catalog_bundles=True))


class AgentRegistry:
    """
    Central registry for Tier-2 agents (canonical architecture §15).

    Nexus and AgentEngine use this for discovery and selection.
    """

    def __init__(self) -> None:
        self._agents: dict[str, Tier2Agent] = {}
        self._contracts: dict[str, AgentContract] = {}
        self._resolved_skill_packs: dict[str, ResolvedSkillPack] = {}
        self._tool_profile_applied: dict[str, bool] = {}

    def register(
        self,
        agent: Tier2Agent,
        *,
        contract: AgentContract | None = None,
        skill_registry: SkillRegistry | None = None,
        skill_profile: SkillProfile | None = None,
        tool_registry: ToolRegistry | None = None,
        tool_profile: ToolProfile | None = None,
        event_bus: RuntimeEventBus | None = None,
        requires_uaep: bool = False,
    ) -> None:
        if requires_uaep:
            assert_uaep_reference_agent(agent)
        meta = contract or agent.get_contract()
        assert_agent_assembly_valid(meta)
        if meta.id in self._agents:
            raise ValueError(f"Agent already registered: {meta.id}")
        resolved_pack: ResolvedSkillPack | None = None
        if meta.skills or meta.extra_tools:
            if skill_registry is None:
                skill_registry = _bootstrap_default_skill_registry()
            resolver = SkillResolver(skill_registry, tool_registry)
            meta, resolved_pack = resolve_contract_tools(
                meta,
                skill_resolver=resolver,
                tool_registry=tool_registry,
                skill_profile=skill_profile,
                tool_profile=tool_profile,
            )
        elif meta.allowed_tools and tool_profile is not None:
            from intergrax.skills.integration.contract_resolution import (
                clamp_tool_candidates_to_profile,
            )

            clamped = clamp_tool_candidates_to_profile(meta.allowed_tools, tool_profile)
            meta = meta.model_copy(update={"allowed_tools": clamped})
        self._agents[meta.id] = agent
        self._contracts[meta.id] = meta
        self._tool_profile_applied[meta.id] = tool_profile is not None
        if resolved_pack is not None:
            self._resolved_skill_packs[meta.id] = resolved_pack

    def mark_retired(self, agent_id: str) -> AgentContract:
        """Project a distribution-level retirement into this registry (PDC-D1-R014).

        The distribution plane owns the retire decision (``AgentPlatformAdminService.retire_agent``);
        this projection only flips the registered contract copy to ``RETIRED`` so
        ``evaluate_agent_routing`` removes the agent from selection. The agent and its
        contract stay registered (evidence and in-flight runs keep resolving them).
        Idempotent; not an install API.
        """
        contract = self.get_contract(agent_id)
        if contract.lifecycle_state is not AgentLifecycleState.RETIRED:
            contract = contract.model_copy(update={"lifecycle_state": AgentLifecycleState.RETIRED})
            self._contracts[agent_id] = contract
        return contract

    def get(self, agent_id: str) -> Tier2Agent:
        try:
            return self._agents[agent_id]
        except KeyError as exc:
            raise KeyError(f"Agent not registered: {agent_id}") from exc

    def get_contract(self, agent_id: str) -> AgentContract:
        try:
            return self._contracts[agent_id]
        except KeyError as exc:
            raise KeyError(f"Agent not registered: {agent_id}") from exc

    def get_resolved_skill_pack(self, agent_id: str) -> ResolvedSkillPack | None:
        """Return the immutable skill composition snapshot bound at registration, if any."""
        return self._resolved_skill_packs.get(agent_id)

    def tool_profile_applied(self, agent_id: str) -> bool:
        """True only if a ToolProfile clamped this agent's allowed_tools at registration."""
        return self._tool_profile_applied.get(agent_id, False)

    def has(self, agent_id: str) -> bool:
        return agent_id in self._agents

    def list_agent_ids(self) -> list[str]:
        return sorted(self._agents.keys())

    def list_contracts(self) -> list[AgentContract]:
        return [self._contracts[aid] for aid in self.list_agent_ids()]

    def is_routable(self, agent_id: str, *, production_mode: bool = False) -> bool:
        contract = self.get_contract(agent_id)
        return evaluate_agent_routing(contract, production_mode=production_mode).routable

    def list_routable_agent_ids(self, *, production_mode: bool = False) -> list[str]:
        return [
            agent_id
            for agent_id in self.list_agent_ids()
            if self.is_routable(agent_id, production_mode=production_mode)
        ]

    def find_by_capability(
        self,
        capability: str,
        *,
        production_mode: bool = False,
    ) -> list[Tier2Agent]:
        matched: list[Tier2Agent] = []
        for agent_id, contract in self._contracts.items():
            if capability not in contract.capabilities:
                continue
            if not self.is_routable(agent_id, production_mode=production_mode):
                continue
            matched.append(self._agents[agent_id])
        return matched

    def find_best_match(
        self,
        task_context: TaskEnvelope,
        *,
        production_mode: bool = False,
    ) -> RoutableTier2Agent | None:
        eligible: list[Tier2Agent] = []
        for agent_id, agent in self._agents.items():
            if not self.is_routable(agent_id, production_mode=production_mode):
                continue
            eligible.append(agent)
        return select_best_matched_routable_agent(
            envelope=task_context,
            candidates=eligible,
        )
