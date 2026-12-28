# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Construct Tier-2 Legal Agent and registry from :class:`~legal_application.host.settings.LegalBackendSettings`."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.applications._shared.strict_host_dependency_concurrency_admission import (
    REFERENCE_STRICT_PRODUCT_TOOL_MAX_CONCURRENT_CALLS,
    build_reference_host_tool_dependency_concurrency_admission,
)
from intergrax.applications._shared.wiring import build_manifest_development_registry
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.registry.factory import build_profile_from_env
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.llm_adapters.registry.profile import LLMProfile, llm_profile_from_env
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.skills.providers.legal.plugin import LegalSkillPlugin
from intergrax.skills.registry.profile import SkillProfile
from intergrax.tools.registry.bootstrap import register_default_tools

from legal.legal_agent import LegalAgent
from legal_application.host.host_runtime_composition import resolve_legal_memory_admission_evidence
from legal_application.host.settings import LegalBackendSettings

_logger = logging.getLogger(__name__)


class LegalHostConfigurationError(ValueError):
    """The Legal host composition lacks a required operator or process input."""


def resolve_legal_llm_profile(settings: LegalBackendSettings) -> LLMProfile | None:
    """``LEGAL_LLM_PROVIDER`` wins, else ``INTERGRAX_LLM_*``, else no selection."""
    provider = settings.legal_llm_provider
    if provider is not None and provider.strip():
        return LLMProfile(provider=provider.strip(), model=settings.legal_llm_model)
    return llm_profile_from_env(prefix="INTERGRAX_LLM")


def apply_legal_llm_profile(
    env: ApplicationEnvironmentProfile, settings: LegalBackendSettings
) -> ApplicationEnvironmentProfile:
    llm_profile = resolve_legal_llm_profile(settings)
    if llm_profile is None:
        return env
    return env.model_copy(update={"llm_profile": llm_profile})


def build_legal_manifest(settings: LegalBackendSettings) -> ApplicationManifest:
    """Legal manifest with runtime contract id and LLM selection from settings."""
    from legal_application.manifest import LEGAL_APPLICATION_MANIFEST

    base = LEGAL_APPLICATION_MANIFEST.agents[0]
    binding = base.model_copy(update={"contract_id": settings.legal_default_agent_id})
    update: dict[str, object] = {"agents": [binding]}
    if LEGAL_APPLICATION_MANIFEST.environment is not None:
        update["environment"] = apply_legal_llm_profile(LEGAL_APPLICATION_MANIFEST.environment, settings)
    return LEGAL_APPLICATION_MANIFEST.model_copy(update=update)


def apply_operator_notification_channel(env: ApplicationEnvironmentProfile) -> ApplicationEnvironmentProfile:
    """Bind the notification channel the operator selected; the product names no channel of its own."""
    category = IntegrationCategory.NOTIFICATION_CHANNEL.value
    binding = build_profile_from_env().notification_channel
    if binding is None:
        return env
    profile = (env.integration_profile or IntegrationProfile()).model_copy(update={category: binding})
    return env.model_copy(update={"integration_profile": profile})


def build_legal_skill_profile(tool_ids: Sequence[str]) -> SkillProfile:
    """Enable the legal skills whose required tools and skills are all available; log the rest.

    ``enabled_bundles`` would enable every skill of the bundle, so only ``enabled`` is set.
    """
    available = set(tool_ids)
    selected: list[str] = []
    # The bundle lists a skill after the skills it requires.
    for skill in LegalSkillPlugin.skill_manifests():
        missing_tools = sorted(set(skill.tool_ids) - available)
        missing_skills = sorted(set(skill.requires_skills) - set(selected))
        if missing_tools or missing_skills:
            _logger.warning(
                "legal skill %s left out: tools not enabled %s, required skills left out %s",
                skill.skill_id,
                missing_tools,
                missing_skills,
            )
            continue
        selected.append(skill.skill_id)
    return SkillProfile(enabled=selected)


def declare_legal_tool_admission(env: ApplicationEnvironmentProfile) -> ApplicationEnvironmentProfile:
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


def build_legal_environment_profile(settings: LegalBackendSettings) -> ApplicationEnvironmentProfile:
    """Product environment for legal host (H-APP.5.2)."""
    from intergrax.contracts.modality_profile import ModalityPlane, ModalityProfile

    from legal_application.manifest import LEGAL_APPLICATION_MANIFEST

    tool_ids = list(settings.enabled_tool_ids)
    modality_profile = None
    if settings.enable_modality_tools:
        modality_profile = ModalityProfile(
            profile_id="legal.modality",
            allowed_planes={ModalityPlane.DEDICATED_INFERENCE},
        )
        for tool_id in (
            "vision.detect",
            "vision.segment",
            "vision.ocr_regions",
            "speech.synthesize",
            "speech.transcribe",
            "ml.predict",
            "ml.explain",
            "ml.batch_predict",
        ):
            if tool_id not in tool_ids:
                tool_ids.append(tool_id)
    profile = (
        ApplicationEnvironmentProfile.product_defaults(
            profile_id="legal.product",
            tool_ids=tool_ids,
            domain_fragments={"legal.contract_review.policy": "legal.contract_review.policy"},
        )
        .model_copy(
            update={
                "integration_profile": LEGAL_APPLICATION_MANIFEST.integration_profile,
                "modality_profile": modality_profile,
            },
        )
        .with_harness_memory()
    )
    capabilities = profile.capabilities.model_copy(update={"skills": build_legal_skill_profile(tool_ids)})
    profile = profile.model_copy(update={"capabilities": capabilities})
    if settings.enable_llm_guardrails:
        from intergrax.applications.contracts.environment_profile import GuardrailProfile
        from intergrax.integrations.registry.presets import harness_guardrail_stack

        profile = profile.model_copy(
            update={
                "integration_profile": harness_guardrail_stack(
                    primary=settings.llm_guardrail_primary,
                    semantic=settings.llm_guardrail_semantic,
                ),
                "guardrail_profile": GuardrailProfile(
                    enabled=True,
                    scan_input=True,
                    scan_output=True,
                    secondary_slug=settings.llm_guardrail_semantic,
                ),
            },
        )
    return apply_legal_llm_profile(profile, settings).with_reference_host_platform_defaults()


def build_legal_registry(settings: LegalBackendSettings) -> AgentRegistry:
    """Materialize Legal agent via unified Tier-3 environment wiring."""
    manifest = build_legal_manifest(settings)
    env = manifest.environment or build_legal_environment_profile(settings)
    if manifest.environment is None:
        manifest = manifest.model_copy(update={"environment": env})
    env_wiring = wire_application_environment(
        manifest,
        env,
        settings=settings,
        tenant_id=settings.host_tenant_id.strip() or None,
        memory_admission_evidence=resolve_legal_memory_admission_evidence(),
    )
    return build_manifest_development_registry(manifest, env_wiring.build_context)


def build_legal_agent(
    settings: LegalBackendSettings,
    *,
    ctx: ApplicationBuildContext | None = None,
) -> LegalAgent:
    """Scaffold baseline: zero-arg UAEP agent; Tier-3 supplies tools/skills via ``ctx``."""
    _ = settings, ctx
    return LegalAgent()
