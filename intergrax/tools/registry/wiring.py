# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tier-3 dependency injection for tool handlers (Phase O.2)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol, cast

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.execution_environment_isolation import (
    ProfileSandboxIsolationSource,
)
from intergrax.integrations.contracts.billing_meter import BillingMeterBackend
from intergrax.integrations.contracts.browser_automation import BrowserAutomation
from intergrax.integrations.contracts.ci_cd import CiCdBackend
from intergrax.integrations.contracts.cloud_platform import CloudPlatform
from intergrax.integrations.contracts.collaboration_suite import CollaborationSuite
from intergrax.integrations.contracts.configured_relational_store_execution import (
    ConfiguredRelationalStoreExecutionPort,
)
from intergrax.integrations.contracts.crm import CrmBackend
from intergrax.integrations.contracts.document_parser import DocumentParser
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.integrations.contracts.feature_flag import FeatureFlagBackend
from intergrax.integrations.contracts.graph_store import GraphStore
from intergrax.integrations.contracts.http_client import HttpClientBackend
from intergrax.integrations.contracts.identity_provider import IdentityProviderBackend
from intergrax.integrations.contracts.issue_tracker import IssueTracker
from intergrax.integrations.contracts.key_value_cache import KeyValueCache
from intergrax.integrations.contracts.managed_retrieval import ManagedRetrievalBackend
from intergrax.integrations.contracts.message_bus import MessageBus
from intergrax.integrations.contracts.notification_channel import NotificationChannel
from intergrax.integrations.contracts.object_storage import ObjectStorage
from intergrax.integrations.contracts.observability_backend import ObservabilityBackend
from intergrax.integrations.contracts.relational_store import RelationalStore
from intergrax.integrations.contracts.sandbox_host import SandboxHostBackend
from intergrax.integrations.contracts.search_provider import SearchProvider
from intergrax.integrations.contracts.secrets_store import SecretsStore
from intergrax.integrations.contracts.security_scanner import SecurityScannerBackend
from intergrax.integrations.contracts.speech_provider import SpeechProviderBackend
from intergrax.integrations.contracts.wiki_knowledge import WikiKnowledge
from intergrax.integrations.contracts.workflow_orchestrator import (
    WorkflowOrchestratorBackend,
)
from intergrax.integrations.relational_store_execution_adapter import (
    RelationalStoreExecutionAdapter,
)
from intergrax.model_inference.media_boundary import RemoteMediaEgressPolicy
from intergrax.runtime.integrations.document_store import DocumentStoreVendorIntegrationContract
from intergrax.runtime.workspace.execution_port import WorkspaceExecutionPort
from intergrax.tools.providers.websearch.executor_contract import WebSearchQueryExecutor
from intergrax.tools.registry.runtime_bindings import (
    AgentRegistryBinding,
    HumanDecisionStoreBinding,
    OnlineEvaluationRegistryBinding,
    RunTraceReaderBinding,
    ScheduledNotificationBinding,
    SessionStorageBinding,
    SkillResolverBinding,
    TaskMemoryViewBinding,
    UserProfileManagerBinding,
)

if TYPE_CHECKING:
    from intergrax.distributed.source_operation import SourceOperationCoordinator


class StorageAccessOutcome(StrEnum):
    ALLOWED = "allowed"
    DENIED = "denied"


def document_store_surface(resolved: object) -> Any:
    """Return the ``DocumentStore`` behind a resolved document-store binding.

    Vendor integrations are catalog entrypoints; their I/O surface is ``as_document_store()``.
    Bindings that already implement ``DocumentStore`` (or ``None``) pass through unchanged.
    """
    if isinstance(resolved, DocumentStoreVendorIntegrationContract) and not isinstance(resolved, DocumentStore):
        return resolved.as_document_store()
    return resolved


@dataclass(frozen=True)
class StorageAccessAuditEvent:
    tenant_id: str
    tool_id: str
    outcome: StorageAccessOutcome
    key_digest: str
    reason_code: str


class StorageAccessAuditSink(Protocol):
    def record(self, event: StorageAccessAuditEvent) -> None: ...


@dataclass
class ListStorageAccessAuditSink:
    """In-process collector for storage tool access audit events (tests and host wiring)."""

    events: list[StorageAccessAuditEvent] = field(default_factory=list)

    def record(self, event: StorageAccessAuditEvent) -> None:
        self.events.append(event)


@dataclass(frozen=True)
class ObservabilityRoleBackends:
    errors: ObservabilityBackend | None = None
    traces: ObservabilityBackend | None = None
    logs: ObservabilityBackend | None = None
    eval: ObservabilityBackend | None = None


@dataclass
class ToolWiringContext:
    """
    Composed dependencies passed into catalog tool registration.

    Tier-3 applications build this from ``IntegrationProfile`` and runtime
    services (RAG manager, websearch executor, …). Tool handlers MUST NOT
    resolve integrations themselves.
    """

    issue_tracker: IssueTracker | None = None
    search_provider: SearchProvider | None = None
    managed_retrieval: ManagedRetrievalBackend | None = None
    wiki_knowledge: WikiKnowledge | None = None
    notification_channel: NotificationChannel | None = None
    observability_backend: ObservabilityBackend | None = None
    observability_backends: dict[str, ObservabilityBackend] = field(default_factory=dict)
    observability_role_backends: ObservabilityRoleBackends = field(
        default_factory=ObservabilityRoleBackends,
    )
    tenant_id: str | None = None
    storage_audit_sink: StorageAccessAuditSink | None = None
    object_storage: ObjectStorage | None = None
    relational_store: RelationalStore | None = None
    relational_store_execution: ConfiguredRelationalStoreExecutionPort | None = None
    document_store: DocumentStore | None = None
    source_operation_coordinator: SourceOperationCoordinator | None = None
    browser_automation: BrowserAutomation | None = None
    document_parser: DocumentParser | None = None
    secrets_store: SecretsStore | None = None
    feature_flag_backend: FeatureFlagBackend | None = None
    ci_cd_backend: CiCdBackend | None = None
    message_bus: MessageBus | None = None
    graph_store: GraphStore | None = None
    collaboration_suite: CollaborationSuite | None = None
    key_value_cache: KeyValueCache | None = None
    shadow_workspace: WorkspaceExecutionPort | None = None
    human_decision_store: HumanDecisionStoreBinding | None = None
    session_storage: SessionStorageBinding | None = None
    scheduled_notification_store: ScheduledNotificationBinding | None = None
    memory_view: TaskMemoryViewBinding | None = None
    trace_reader: RunTraceReaderBinding | None = None
    evaluation_registry: OnlineEvaluationRegistryBinding | None = None
    integration_profile: Any | None = None
    rag_manager: Any | None = None
    vectorstore_manager: Any | None = None
    embedding_manager: Any | None = None
    retriever_manager: Any | None = None
    reranker_manager: Any | None = None
    rag_profile: Any | None = None
    retrieval_service: Any | None = None
    rag_graph_store: Any | None = None
    toc_vectorstore_manager: Any | None = None
    security_profile: Any | None = None
    websearch_executor: WebSearchQueryExecutor | None = None
    sandbox_session: Any | None = None
    # Tenant of the current run (not the host's ``tenant_id``); sandbox sessions refuse without it.
    run_tenant_id: str | None = None
    # Canonical identity of the current run; wins over the host-wired ``extras`` identity.
    run_identity: RequestIdentity | None = None
    sandbox_isolation_authority: ProfileSandboxIsolationSource | None = None
    security_scanner: SecurityScannerBackend | None = None
    sandbox_host: SandboxHostBackend | None = None
    identity_provider: IdentityProviderBackend | None = None
    speech_provider: SpeechProviderBackend | None = None
    workflow_orchestrator: WorkflowOrchestratorBackend | None = None
    billing_meter: BillingMeterBackend | None = None
    crm_backend: CrmBackend | None = None
    cloud_platform: CloudPlatform | None = None
    http_client: HttpClientBackend | None = None
    agent_registry: AgentRegistryBinding | None = None
    skill_resolver: SkillResolverBinding | None = None
    user_profile_manager: UserProfileManagerBinding | None = None
    read_allowlist_roots: frozenset[str] | None = None
    remote_media_egress_policy: RemoteMediaEgressPolicy | None = None
    run_budget: Any | None = None
    cost_envelopes: tuple[Any, ...] = ()
    cost_quotas: tuple[Any, ...] = ()
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_integration_profile(
        cls,
        profile: Any,
        *,
        rag_manager: Any | None = None,
        vectorstore_manager: Any | None = None,
        embedding_manager: Any | None = None,
        retriever_manager: Any | None = None,
        reranker_manager: Any | None = None,
        rag_profile: Any | None = None,
        retrieval_service: Any | None = None,
        websearch_executor: WebSearchQueryExecutor | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> ToolWiringContext:
        """
        Resolve common integration contract slots from an ``IntegrationProfile``.

        Categories without a configured slug are skipped (``None``).
        """
        from intergrax.integrations.contracts.base import (
            IntegrationCategory,
            UnknownIntegrationError,
        )
        from intergrax.integrations.contracts.binding import IntegrationBinding
        from intergrax.integrations.contracts.prebuilt_category_guard import (
            validated_prebuilt_instance_for_category,
        )
        from intergrax.integrations.registry.catalog import get_entry
        from intergrax.integrations.registry.factory import (
            resolve,
            resolve_from_profile,
        )

        obs_category = IntegrationCategory.OBSERVABILITY_BACKEND

        def _materialize_observability_binding(
            binding: IntegrationBinding | None,
        ) -> ObservabilityBackend | None:
            if binding is None:
                return None
            instance = binding.instance
            if instance is not None:
                return cast(
                    ObservabilityBackend,
                    validated_prebuilt_instance_for_category(obs_category, instance),
                )
            slug = binding.resolved_slug()
            if slug is None:
                manifest = binding.catalog_manifest()
                if manifest is not None:
                    slug = manifest.slug
            if slug is None:
                return None
            return cast(
                ObservabilityBackend,
                resolve(obs_category, slug=slug, profile=profile),
            )

        def _optional(category: IntegrationCategory) -> Any | None:
            instance = profile.instance_for_category(category)
            if instance is not None:
                return document_store_surface(instance)
            slug = profile.slug_for_category(category)
            if slug is None:
                return None
            try:
                return document_store_surface(resolve_from_profile(profile, category))
            except Exception:
                return None

        primary_obs = _optional(IntegrationCategory.OBSERVABILITY_BACKEND)
        obs_backends: dict[str, Any] = {}
        primary_binding = profile.binding_for_field("observability_backend")
        if primary_binding is not None and primary_obs is not None:
            primary_slug = primary_binding.resolved_slug()
            if primary_slug:
                obs_backends[primary_slug] = primary_obs
        for slug in profile.options:
            try:
                entry = get_entry(slug)
            except UnknownIntegrationError:
                continue
            if IntegrationCategory.OBSERVABILITY_BACKEND not in entry.categories:
                continue
            if slug in obs_backends:
                continue
            try:
                obs_backends[slug] = resolve(
                    IntegrationCategory.OBSERVABILITY_BACKEND,
                    slug=slug,
                    profile=profile,
                )
            except Exception:
                continue

        role_bindings = profile.observability_roles
        observability_role_backends = ObservabilityRoleBackends(
            errors=_materialize_observability_binding(role_bindings.errors),
            traces=_materialize_observability_binding(role_bindings.traces),
            logs=_materialize_observability_binding(role_bindings.logs),
            eval=_materialize_observability_binding(role_bindings.eval),
        )

        relational_store = _optional(IntegrationCategory.RELATIONAL_STORE)
        relational_store_execution = (
            RelationalStoreExecutionAdapter(relational_store) if relational_store is not None else None
        )

        return cls(
            issue_tracker=_optional(IntegrationCategory.ISSUE_TRACKER),
            search_provider=_optional(IntegrationCategory.SEARCH_PROVIDER),
            managed_retrieval=_optional(IntegrationCategory.MANAGED_RETRIEVAL),
            wiki_knowledge=_optional(IntegrationCategory.WIKI_KNOWLEDGE),
            notification_channel=_optional(IntegrationCategory.NOTIFICATION_CHANNEL),
            observability_backend=primary_obs,
            observability_backends=obs_backends,
            observability_role_backends=observability_role_backends,
            object_storage=_optional(IntegrationCategory.OBJECT_STORAGE),
            relational_store=relational_store,
            relational_store_execution=relational_store_execution,
            document_store=_optional(IntegrationCategory.DOCUMENT_STORE),
            browser_automation=_optional(IntegrationCategory.BROWSER_AUTOMATION),
            document_parser=_optional(IntegrationCategory.DOCUMENT_PARSER),
            secrets_store=_optional(IntegrationCategory.SECRETS_STORE),
            feature_flag_backend=_optional(IntegrationCategory.FEATURE_FLAG),
            ci_cd_backend=_optional(IntegrationCategory.CI_CD),
            message_bus=_optional(IntegrationCategory.MESSAGE_BUS),
            graph_store=_optional(IntegrationCategory.GRAPH_STORE),
            collaboration_suite=_optional(IntegrationCategory.COLLABORATION_SUITE),
            key_value_cache=_optional(IntegrationCategory.KEY_VALUE_CACHE),
            security_scanner=_optional(IntegrationCategory.SECURITY_SCANNER),
            sandbox_host=_optional(IntegrationCategory.SANDBOX_HOST),
            identity_provider=_optional(IntegrationCategory.IDENTITY_PROVIDER),
            speech_provider=_optional(IntegrationCategory.SPEECH_PROVIDER),
            workflow_orchestrator=_optional(IntegrationCategory.WORKFLOW_ORCHESTRATOR),
            billing_meter=_optional(IntegrationCategory.BILLING_METER),
            crm_backend=_optional(IntegrationCategory.CRM),
            cloud_platform=_optional(IntegrationCategory.CLOUD_PLATFORM),
            integration_profile=profile,
            rag_manager=rag_manager,
            vectorstore_manager=vectorstore_manager,
            embedding_manager=embedding_manager,
            retriever_manager=retriever_manager,
            reranker_manager=reranker_manager,
            rag_profile=rag_profile,
            retrieval_service=retrieval_service,
            websearch_executor=websearch_executor,
            extras=dict(extras or {}),
        )
