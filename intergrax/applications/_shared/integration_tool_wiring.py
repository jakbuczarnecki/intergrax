# © Artur Czarnecki. All rights reserved.

"""Wire Phase M.6 P6 integration categories into ``ToolWiringContext``."""

from __future__ import annotations

from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.registry.factory import resolve_from_profile
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.integrations.registry.speech_bridge import (
    IntegrationSpeechAdapter,
    infer_speech_provider_slug,
)
from intergrax.speech_adapters.registry.profile import SPEECH_PROFILE_EXTRA_KEY
from intergrax.tools.providers.speech.backends import SPEECH_BACKEND_EXTRA_KEY
from intergrax.tools.registry.wiring import ToolWiringContext, document_store_surface


def wire_integration_tool_context(
    ctx: ToolWiringContext,
    integration_profile: IntegrationProfile,
) -> ToolWiringContext:
    """
    Resolve P6 integration categories and populate typed tool wiring slots.

    Reuses ``ToolWiringContext.from_integration_profile`` outputs when present.
    """
    updated = ToolWiringContext(
        issue_tracker=ctx.issue_tracker,
        search_provider=ctx.search_provider,
        wiki_knowledge=ctx.wiki_knowledge,
        notification_channel=ctx.notification_channel,
        observability_backend=ctx.observability_backend,
        observability_backends=dict(ctx.observability_backends),
        observability_role_backends=ctx.observability_role_backends,
        object_storage=ctx.object_storage or _resolve_optional(integration_profile, IntegrationCategory.OBJECT_STORAGE),
        relational_store=ctx.relational_store
        or _resolve_optional(integration_profile, IntegrationCategory.RELATIONAL_STORE),
        document_store=ctx.document_store
        or document_store_surface(_resolve_optional(integration_profile, IntegrationCategory.DOCUMENT_STORE)),
        browser_automation=ctx.browser_automation
        or _resolve_optional(integration_profile, IntegrationCategory.BROWSER_AUTOMATION),
        document_parser=ctx.document_parser
        or _resolve_optional(integration_profile, IntegrationCategory.DOCUMENT_PARSER),
        secrets_store=ctx.secrets_store or _resolve_optional(integration_profile, IntegrationCategory.SECRETS_STORE),
        feature_flag_backend=ctx.feature_flag_backend
        or _resolve_optional(integration_profile, IntegrationCategory.FEATURE_FLAG),
        ci_cd_backend=ctx.ci_cd_backend or _resolve_optional(integration_profile, IntegrationCategory.CI_CD),
        message_bus=_selected_message_bus_runtime(ctx, integration_profile),
        graph_store=ctx.graph_store or _resolve_optional(integration_profile, IntegrationCategory.GRAPH_STORE),
        collaboration_suite=ctx.collaboration_suite
        or _resolve_optional(integration_profile, IntegrationCategory.COLLABORATION_SUITE),
        key_value_cache=ctx.key_value_cache
        or _resolve_optional(integration_profile, IntegrationCategory.KEY_VALUE_CACHE),
        shadow_workspace=ctx.shadow_workspace,
        human_decision_store=ctx.human_decision_store,
        session_storage=ctx.session_storage,
        scheduled_notification_store=ctx.scheduled_notification_store,
        memory_view=ctx.memory_view,
        trace_reader=ctx.trace_reader,
        evaluation_registry=ctx.evaluation_registry,
        integration_profile=integration_profile,
        rag_manager=ctx.rag_manager,
        vectorstore_manager=ctx.vectorstore_manager,
        embedding_manager=ctx.embedding_manager,
        retriever_manager=ctx.retriever_manager,
        reranker_manager=ctx.reranker_manager,
        rag_profile=ctx.rag_profile,
        retrieval_service=ctx.retrieval_service,
        websearch_executor=ctx.websearch_executor,
        sandbox_session=ctx.sandbox_session,
        security_scanner=ctx.security_scanner
        or _resolve_optional(integration_profile, IntegrationCategory.SECURITY_SCANNER),
        sandbox_host=ctx.sandbox_host or _resolve_optional(integration_profile, IntegrationCategory.SANDBOX_HOST),
        identity_provider=ctx.identity_provider
        or _resolve_optional(integration_profile, IntegrationCategory.IDENTITY_PROVIDER),
        speech_provider=ctx.speech_provider
        or _resolve_optional(integration_profile, IntegrationCategory.SPEECH_PROVIDER),
        workflow_orchestrator=ctx.workflow_orchestrator
        or _resolve_optional(integration_profile, IntegrationCategory.WORKFLOW_ORCHESTRATOR),
        billing_meter=ctx.billing_meter or _resolve_optional(integration_profile, IntegrationCategory.BILLING_METER),
        crm_backend=ctx.crm_backend or _resolve_optional(integration_profile, IntegrationCategory.CRM),
        cloud_platform=ctx.cloud_platform or _resolve_optional(integration_profile, IntegrationCategory.CLOUD_PLATFORM),
        read_allowlist_roots=ctx.read_allowlist_roots,
        run_budget=ctx.run_budget,
        cost_envelopes=ctx.cost_envelopes,
        cost_quotas=ctx.cost_quotas,
        extras=dict(ctx.extras),
    )

    speech_slug = integration_profile.slug_for_category(IntegrationCategory.SPEECH_PROVIDER)
    if updated.speech_provider is not None:
        provider_slug = speech_slug or infer_speech_provider_slug(updated.speech_provider) or "stub"
        updated.extras[SPEECH_BACKEND_EXTRA_KEY] = IntegrationSpeechAdapter(
            updated.speech_provider,
            provider_slug=provider_slug,
        )
        updated.extras.pop(SPEECH_PROFILE_EXTRA_KEY, None)

    return updated


def _selected_message_bus_runtime(
    ctx: ToolWiringContext,
    profile: IntegrationProfile,
) -> object | None:
    """Return only pre-materialized message bus instances for wiring context.

    Catalog bindings on ``IntegrationProfile`` declare selection only; runtime
    materialization belongs to explicit composition roots (for example
    ``profile.resolve`` or provider factories), not host environment wiring.
    """
    if ctx.message_bus is not None:
        return ctx.message_bus
    return profile.instance_for_category(IntegrationCategory.MESSAGE_BUS)


def _resolve_optional(profile: IntegrationProfile, category: IntegrationCategory) -> object | None:
    instance = profile.instance_for_category(category)
    if instance is not None:
        return instance
    slug = profile.slug_for_category(category)
    if slug is None:
        return None
    try:
        return resolve_from_profile(profile, category)
    except Exception:
        return None
