# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.applications._shared.strict_host_dependency_concurrency_admission import (
    REFERENCE_STRICT_PRODUCT_TOOL_MAX_CONCURRENT_CALLS,
    build_reference_host_tool_dependency_concurrency_admission,
)
from intergrax.applications._shared.wiring import build_manifest_development_registry
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.registry.factory import build_profile_from_env
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.tools.registry.bootstrap import register_default_tools

from dispute_sim_application.host.agent_builders import DISPUTE_SIM_AGENT_BUILDERS
from dispute_sim_application.host.environment_profile import build_dispute_sim_environment_profile
from dispute_sim_application.host.settings import DisputeSimBackendSettings
from dispute_sim_application.manifest import DISPUTE_SIM_APPLICATION_MANIFEST


class DisputeSimHostConfigurationError(ValueError):
    """The Dispute Sim host composition lacks a required operator or process input."""


def apply_operator_notification_channel(env: ApplicationEnvironmentProfile) -> ApplicationEnvironmentProfile:
    """Bind the notification channel the operator selected; the product names no channel of its own."""
    category = IntegrationCategory.NOTIFICATION_CHANNEL.value
    binding = build_profile_from_env().notification_channel
    if binding is None:
        return env
    profile = (env.integration_profile or IntegrationProfile()).model_copy(update={category: binding})
    return env.model_copy(update={"integration_profile": profile})


def declare_dispute_sim_tool_admission(env: ApplicationEnvironmentProfile) -> ApplicationEnvironmentProfile:
    """Declare reference-host TOOL admission once the tool catalog exists (the manifest is built before it)."""
    if env.reliability_profile.dependency_concurrency_admission is not None:
        return env
    register_default_tools()
    admission = build_reference_host_tool_dependency_concurrency_admission(
        env.tool_profile,
        max_concurrent_calls=REFERENCE_STRICT_PRODUCT_TOOL_MAX_CONCURRENT_CALLS,
    )
    reliability = env.reliability_profile.model_copy(update={"dependency_concurrency_admission": admission})
    return env.model_copy(update={"governance": env.governance.model_copy(update={"reliability": reliability})})


def build_dispute_sim_manifest(settings: DisputeSimBackendSettings) -> ApplicationManifest:
    default_idx = next(
        (i for i, b in enumerate(DISPUTE_SIM_APPLICATION_MANIFEST.agents) if b.default),
        0,
    )
    agents = list(DISPUTE_SIM_APPLICATION_MANIFEST.agents)
    agents[default_idx] = agents[default_idx].model_copy(update={"contract_id": settings.default_agent_id})
    return DISPUTE_SIM_APPLICATION_MANIFEST.model_copy(update={"agents": agents})


def build_dispute_sim_registry(
    settings: DisputeSimBackendSettings | None = None,
) -> AgentRegistry:
    settings = settings or DisputeSimBackendSettings.from_env()
    manifest = build_dispute_sim_manifest(settings)
    env = manifest.environment or build_dispute_sim_environment_profile(settings)
    if manifest.environment is None:
        manifest = manifest.model_copy(update={"environment": env})
    env_wiring = wire_application_environment(manifest, env, settings=settings)
    return build_manifest_development_registry(
        manifest,
        env_wiring.build_context,
        builders=DISPUTE_SIM_AGENT_BUILDERS,
    )
