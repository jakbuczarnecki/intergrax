# © Artur Czarnecki. All rights reserved.

"""Declarative agent roster for dispute_sim_application (Tier-3 product host)."""

from __future__ import annotations

from intergrax.applications._shared.agent_certification_wiring import apply_roster_agent_governance
from intergrax.applications._shared.budget_wiring import product_agent_budget_slice
from intergrax.applications._shared.ownership_wiring import standard_product_operational_ownership
from intergrax.applications._shared.reference_capability_bundle import lab_reference_tool_profile
from intergrax.applications._shared.skill_wiring import legal_skill_profile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.integrations.contracts.ref import normalize_integration_binding
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.skills.registry.profile import SkillProfile

from dispute_analyst.dispute_analyst_agent import DisputeAnalystAgent
from dispute_intake.dispute_intake_agent import DisputeIntakeAgent
from dispute_scenario.dispute_scenario_agent import DisputeScenarioAgent
from dispute_sim_application.host.agent_factories import (
    build_dispute_sim_dispute_analyst_from_context,
    build_dispute_sim_dispute_intake_from_context,
    build_dispute_sim_dispute_scenario_from_context,
    build_dispute_sim_dispute_strategist_from_context,
)
from dispute_strategist.dispute_strategist_agent import DisputeStrategistAgent

_DISPUTE_SIM_AGENTS = [
    AgentBinding.mount(
        DisputeIntakeAgent,
        contract_id="dispute_intake",
        factory=build_dispute_sim_dispute_intake_from_context,
        capabilities=["dispute.intake"],
        default=True,
        budget_slice=product_agent_budget_slice(),
    ),
    AgentBinding.mount(
        DisputeAnalystAgent,
        contract_id="dispute_analyst",
        factory=build_dispute_sim_dispute_analyst_from_context,
        capabilities=["dispute.analyze"],
        budget_slice=product_agent_budget_slice(),
    ),
    AgentBinding.mount(
        DisputeStrategistAgent,
        contract_id="dispute_strategist",
        factory=build_dispute_sim_dispute_strategist_from_context,
        capabilities=["dispute.strategy"],
        budget_slice=product_agent_budget_slice(),
    ),
    AgentBinding.mount(
        DisputeScenarioAgent,
        contract_id="dispute_scenario",
        factory=build_dispute_sim_dispute_scenario_from_context,
        capabilities=["dispute.scenario"],
        budget_slice=product_agent_budget_slice(),
    ),
]


def _dispute_sim_environment() -> ApplicationEnvironmentProfile:
    base = (
        ApplicationEnvironmentProfile.product_defaults(
            profile_id="dispute_sim.product",
            skill_bundles=["harness", "legal"],
        )
        .model_copy(
            update={
                "integration_profile": IntegrationProfile.legal_product().model_copy(
                    update={"embedding_provider": normalize_integration_binding("ollama")},
                ),
                "context_profile": ApplicationEnvironmentProfile.product_defaults().context_profile.model_copy(
                    update={"enable_rag": True, "enable_websearch": False}
                ),
            }
        )
        .with_harness_memory()
        .with_reference_host_platform_defaults(multi_agent_critic=True)
    )
    dispute_skills = SkillProfile(
        enabled_bundles=["harness", *legal_skill_profile().enabled_bundles, "memory", "research"],
    )
    capability_stack = base.capabilities.model_copy(
        update={
            "skills": dispute_skills,
            "tools": lab_reference_tool_profile(harness_tools=True),
            "context": base.capabilities.context.model_copy(
                update={"enable_rag": True, "enable_websearch": True},
            ),
        },
    )
    base = base.model_copy(update={"capabilities": capability_stack})
    return apply_roster_agent_governance(base, agents=_DISPUTE_SIM_AGENTS, app_id="dispute_sim")


DISPUTE_SIM_APPLICATION_MANIFEST = ApplicationManifest.product(
    app_id="dispute_sim",
    name="Intergrax Dispute Simulation Workspace API",
    route_prefix="/v1/dispute_sim",
    env_prefix="DISPUTE_SIM_",
    default_port=8025,
    default_capability="dispute.intake",
    integration_profile=IntegrationProfile.legal_product(),
    environment=_dispute_sim_environment(),
    agents=list(_DISPUTE_SIM_AGENTS),
    description="Dispute Simulation Workspace — multi-agent litigation prep and scenario host",
    ownership=standard_product_operational_ownership("dispute_sim"),
)

# Backward-compatible alias for scaffold-generated imports.
APPLICATION_MANIFEST = DISPUTE_SIM_APPLICATION_MANIFEST


def build_dispute_sim_manifest() -> ApplicationManifest:
    return DISPUTE_SIM_APPLICATION_MANIFEST
