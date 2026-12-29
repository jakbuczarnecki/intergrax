# © Artur Czarnecki. All rights reserved.

"""Public managed workspace HTTP routes (LKW-PRODUCT-1 / LKW-PRODUCT-1-HARDENING)."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import (
    APIRouter,
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from intergrax.applications._shared.fastapi_lifespan import combine_lifespans
from intergrax.integrations.contracts.object_storage import ObjectStorage
from intergrax.runtime.task.task import Task, TaskContext, TaskResult
from intergrax.runtime.vendor_knowledge.live.bootstrap import (
    build_vendor_knowledge_live_registration_registry,
)
from intergrax.runtime.vendor_knowledge.tenant_connection_capabilities import (
    TenantConnectionPort,
    TenantLiveCapabilityCatalogPort,
)
from intergrax.runtime.vendor_knowledge.tenant_connection_rehydration import (
    TenantConnectionIntegrationFactory,
)
from intergrax.tools.providers.filesystem.allowlist import read_allowlist_roots_from_env

from local_workspace_application.host.host_runtime_composition import (
    LocalWorkspaceHostRuntimeAuthorityError,
)
from local_workspace_application.host.lifecycle import LocalWorkspaceHostLifecycle
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.host.source_scope_authority import LkwSourceScopeAuthority
from local_workspace_application.host.task_executor import LocalWorkspaceTaskExecutor
from local_workspace_application.serving.knowledge_configuration_http import (
    hash_knowledge_configuration_idempotency_key,
    require_knowledge_configuration_idempotency_key,
)
from local_workspace_application.serving.knowledge_connected_source_routes import (
    mount_connected_source_knowledge_routes,
)
from local_workspace_application.serving.knowledge_connection_attachment_routes import (
    mount_knowledge_connection_attachment_routes,
)
from local_workspace_application.serving.knowledge_live_access_routes import (
    mount_knowledge_live_access_routes,
)
from local_workspace_application.serving.knowledge_query_policy_routes import (
    mount_knowledge_query_policy_routes,
)
from local_workspace_application.serving.run_metadata import (
    attach_lkw_evidence_metadata,
)
from local_workspace_application.serving.source_projection import safe_source_label
from local_workspace_application.serving.tenant_authority import lkw_host_identity, resolve_lkw_request_tenant
from local_workspace_application.serving.workspace_schemas import (
    CreateWorkspaceRequestV1,
    DocumentInspectLocationResponseV1,
    DocumentInspectResponseV1,
    KnowledgeItemOperationRequestV1,
    ManagedFileBatchAcceptedV1,
    ManagedFileBatchItemAcceptedV1,
    OperationListResponseV1,
    OperationResponseV1,
    RegisterSourceRequestV1,
    SourceCandidateAcceptedV1,
    SourceCandidateListResponseV1,
    SourceCandidateSummaryV1,
    SourceListResponseV1,
    SourceResponseV1,
    SourceSummaryResponseV1,
    SyncOperationAcceptedV1,
    WebUrlAcceptedV1,
    WebUrlIntakeRequestV1,
    WorkspaceAskCitationLocationV1,
    WorkspaceAskCitationV1,
    WorkspaceAskErrorV1,
    WorkspaceAskRequestV1,
    WorkspaceAskRequestV2,
    WorkspaceAskResponseV1,
    WorkspaceListResponseV1,
    WorkspaceResponseV1,
    WorkspaceSearchRequestV1,
    WorkspaceSearchResponseV1,
)
from local_workspace_application.workspaces.ask_models import WorkspaceAskRun
from local_workspace_application.workspaces.ask_repository import (
    WorkspaceAskRepository,
    WorkspaceAskRepositoryError,
)
from local_workspace_application.workspaces.ask_service import (
    WorkspaceAskLookupError,
    WorkspaceAskNotFoundError,
    WorkspaceAskPersistenceError,
    WorkspaceAskService,
)
from local_workspace_application.workspaces.connected_source_wiring import (
    ConnectedSourceWiring,
)
from local_workspace_application.workspaces.destructive_action_confirmation import (
    HmacDestructiveActionConfirmationCodec,
)
from local_workspace_application.workspaces.document_indexing import (
    WorkspaceDocumentIndexingService,
)
from local_workspace_application.workspaces.document_inspect_service import (
    DocumentInspectError,
    DocumentInspectService,
)
from local_workspace_application.workspaces.document_store_factory import (
    resolve_managed_workspace_document_store,
)
from local_workspace_application.workspaces.hybrid_ask_execution import (
    KnowledgeConnectionRegistryIntegrationResolverV1,
    KnowledgeQueryOrchestratorV1,
    LiveCapabilityExecutorV1,
    WorkspaceIndexedEvidenceRetrieverV1,
)
from local_workspace_application.workspaces.hybrid_ask_models import WorkspaceAskRunV2
from local_workspace_application.workspaces.hybrid_ask_policy import (
    AudienceContextV1,
    HybridAskPolicyError,
    KnowledgeQueryAudienceV1,
)
from local_workspace_application.workspaces.hybrid_ask_service import (
    BindingResourceScopeValidator,
    SafeCapabilityRequestEnvelopeValidator,
    UnavailableTenantLiveCapabilityCatalog,
    WorkspaceAskCommandV2,
    WorkspaceAskServiceV2,
    WorkspaceAskV2Error,
    WorkspaceAskV2LookupError,
    WorkspaceAskV2PersistenceError,
)
from local_workspace_application.workspaces.indexed_vector_verifier import (
    ManagedWorkspaceIndexedVectorVerifier,
)
from local_workspace_application.workspaces.ingestion_recovery import (
    KnowledgeIngestionRecoveryService,
)
from local_workspace_application.workspaces.knowledge_administration_service import (
    DeterministicKnowledgeAdministrationIntentInterpreter,
    HmacKnowledgeAdministrationConfirmationCodec,
    KnowledgeAdministrationConfirmationError,
    KnowledgeAdministrationConfirmationV1,
    KnowledgeAdministrationService,
    Sha256KnowledgeAdministrationIdempotencyKeyFactory,
)
from local_workspace_application.workspaces.knowledge_ask_scope_models import KnowledgeAskScopeV1
from local_workspace_application.workspaces.knowledge_configuration_handlers import (
    AttachConnectionMutationHandler,
    CreateIndexedSourceMutationHandler,
    DisableIndexedSourceMutationHandler,
)
from local_workspace_application.workspaces.knowledge_configuration_models import (
    WorkspaceKnowledgeMutationOperationV1,
)
from local_workspace_application.workspaces.knowledge_configuration_mutation_engine import (
    WorkspaceKnowledgeConfigurationMutationEngine,
)
from local_workspace_application.workspaces.knowledge_configuration_service import (
    WorkspaceKnowledgeConfigurationService,
    WorkspaceKnowledgeConfigurationServiceError,
)
from local_workspace_application.workspaces.knowledge_connection_attachment_service import (
    WorkspaceConnectionAttachmentService,
)
from local_workspace_application.workspaces.knowledge_connection_detachment_handler import (
    DetachConnectionMutationHandler,
)
from local_workspace_application.workspaces.knowledge_connection_detachment_service import (
    WorkspaceConnectionDetachmentService,
)
from local_workspace_application.workspaces.knowledge_ingestion import (
    KnowledgeIngestionProcessorRouter,
    KnowledgeIngestionService,
)
from local_workspace_application.workspaces.knowledge_inspection_operations_service import (
    KnowledgeInspectionService,
    KnowledgeInventoryError,
    KnowledgeInventoryV1,
    KnowledgeOperationCommandV1,
    KnowledgeOperationError,
    KnowledgeOperationResultV1,
    KnowledgeOperationsService,
    KnowledgeOperationV1,
)
from local_workspace_application.workspaces.knowledge_intake import (
    KnowledgeInputSourceResolverRouter,
    KnowledgeIntakeDispatchError,
    KnowledgeIntakeService,
)
from local_workspace_application.workspaces.knowledge_live_access_handlers import (
    CreateLiveAccessBindingMutationHandler,
    DetachLiveAccessBindingMutationHandler,
    DisableLiveAccessBindingMutationHandler,
)
from local_workspace_application.workspaces.knowledge_live_access_service import (
    LiveAccessLifecycleService,
    LiveAccessRemoteResourceLookupPort,
    WorkspaceLiveAccessBindingService,
    WorkspaceLiveAccessRuntimeAuthority,
)
from local_workspace_application.workspaces.knowledge_query_policy_handlers import (
    UpdateQueryPolicyMutationHandler,
)
from local_workspace_application.workspaces.knowledge_query_policy_service import (
    WorkspaceQueryPolicyService,
)
from local_workspace_application.workspaces.local_folder_indexing import (
    LocalFolderIndexingService,
)
from local_workspace_application.workspaces.managed_file_ingestion import (
    ManagedFileKnowledgeIngestionProcessor,
    ManagedObjectMaterializer,
)
from local_workspace_application.workspaces.managed_files import (
    IntakeBatchIdempotencyConflict,
    ManagedFileBatchCandidate,
    ManagedFileIntakeService,
    ManagedFileObjectCleanup,
    ManagedFileSourceResolver,
    ManagedFileValidationError,
    managed_file_request_fingerprint,
    normalize_managed_file_item_error_code,
)
from local_workspace_application.workspaces.models import (
    IntakeBatchItemStatus,
    IntakeBatchStatus,
    KnowledgeInputKind,
    Workspace,
    WorkspaceOperation,
    WorkspaceOperationStatus,
    WorkspaceSource,
)
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository
from local_workspace_application.workspaces.search_evidence import (
    SearchEvidenceIncompleteError,
    map_search_hits,
)
from local_workspace_application.workspaces.service import (
    ConcurrentSyncError,
    ManagedWorkspaceService,
)
from local_workspace_application.workspaces.source_candidates import (
    SourceCandidateAlreadyRegistered,
    SourceCandidateIdempotencyConflict,
    SourceCandidateIntakeService,
    SourceCandidateKnowledgeIngestionProcessor,
    SourceCandidateRegistry,
    SourceCandidateRegistryError,
    SourceCandidateSourceResolver,
    SourceCandidateUnavailable,
)
from local_workspace_application.workspaces.sync_enqueue import (
    enqueue_managed_workspace_sync,
)
from local_workspace_application.workspaces.sync_jobs import ManagedWorkspaceSyncJob
from local_workspace_application.workspaces.sync_runtime import (
    ManagedWorkspaceSyncRuntime,
    build_managed_workspace_sync_runtime,
)
from local_workspace_application.workspaces.sync_service import (
    ManagedWorkspaceSyncService,
)
from local_workspace_application.workspaces.vector_cleanup import (
    VectorstoreManagerWorkspaceCleanup,
)
from local_workspace_application.workspaces.web_url_ingestion import (
    WebUrlAlreadyRegistered,
    WebUrlIdempotencyConflict,
    WebUrlIntakeService,
    WebUrlKnowledgeIngestionProcessor,
    WebUrlSourceResolver,
    WebUrlStateConflict,
    WebUrlTextMaterializer,
    WebUrlValidationError,
    http_status_for_web_url_error,
)
from local_workspace_application.workspaces.workspace_setup_snapshot_service import (
    WorkspaceSetupSnapshotService,
    WorkspaceSetupSnapshotV1,
)

logger = logging.getLogger(__name__)


def _workspace_response(workspace: Workspace) -> WorkspaceResponseV1:
    return WorkspaceResponseV1(
        workspace_id=workspace.workspace_id,
        tenant_id=workspace.tenant_id,
        name=workspace.name,
        description=workspace.description,
        status=workspace.status.value,
        created_at=workspace.created_at,
        updated_at=workspace.updated_at,
    )


def _source_response(source: WorkspaceSource) -> SourceResponseV1:
    return SourceResponseV1(
        source_id=source.source_id,
        workspace_id=source.workspace_id,
        source_type=source.source_type.value,
        path=source.path,
        status=source.status.value,
        recursive=source.recursive,
        created_at=source.created_at,
        last_sync_at=source.last_sync_at,
    )


def _source_summary_response(source: WorkspaceSource) -> SourceSummaryResponseV1:
    source_type = source.source_type.value
    return SourceSummaryResponseV1(
        source_id=source.source_id,
        workspace_id=source.workspace_id,
        source_type=source_type,
        label=safe_source_label(source_type=source_type, path=source.path),
        status=source.status.value,
        recursive=source.recursive,
        created_at=source.created_at,
        last_sync_at=source.last_sync_at,
    )


def _operation_response(operation: WorkspaceOperation) -> OperationResponseV1:
    return OperationResponseV1(
        operation_id=operation.operation_id,
        operation_type=operation.operation_type.value,
        status=operation.status.value,
        workspace_id=operation.workspace_id,
        source_id=operation.source_id,
        files_discovered=operation.files_discovered,
        files_processed=operation.files_processed,
        files_failed=operation.files_failed,
        documents_indexed=operation.documents_indexed,
        documents_unchanged=operation.documents_unchanged,
        started_at=operation.started_at,
        completed_at=operation.completed_at,
        error=operation.error,
        error_code=operation.error_code,
    )


def _knowledge_inventory_http_exception(exc: KnowledgeInventoryError) -> HTTPException:
    code = exc.error_code
    if code == "knowledge_item_not_found":
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=code)
    if code == "knowledge_operation_conflict":
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=code)
    if code in {
        "knowledge_inventory_unavailable",
        "indexed_source_unavailable",
        "live_access_unavailable",
    }:
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=code)
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=code)


def _knowledge_operation_http_exception(exc: KnowledgeOperationError) -> HTTPException:
    code = exc.error_code
    if code == "knowledge_item_not_found":
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=code)
    if code in {
        "knowledge_operation_conflict",
        "knowledge_operation_invalid_state",
    }:
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=code)
    if code in {
        "knowledge_operation_not_supported",
        "knowledge_operation_retry_target_required",
    }:
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=code)
    if code in {
        "indexed_source_unavailable",
        "live_access_unavailable",
        "knowledge_operation_unavailable",
    }:
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=code)
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=code)


def _knowledge_confirmation_codec(
    settings: LocalWorkspaceBackendSettings,
) -> HmacKnowledgeAdministrationConfirmationCodec | None:
    secret = settings.knowledge_admin_confirmation_secret.strip()
    if not secret:
        return None
    return HmacKnowledgeAdministrationConfirmationCodec(secret=secret.encode("utf-8"))


def _parse_knowledge_operation(value: str) -> KnowledgeOperationV1:
    try:
        return KnowledgeOperationV1(value)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="knowledge_operation_not_supported",
        ) from exc


def resolve_tenant_id(
    request: Request,
    *,
    body_tenant_id: str | None = None,
    header_tenant_id: str | None = None,
) -> str:
    """Tenant of a managed workspace route; header and body are assertions only (W-19)."""
    return resolve_lkw_request_tenant(request, header_tenant_id, body_tenant_id)


async def _prepare_managed_file_batch_candidate(
    upload: UploadFile,
    *,
    max_bytes: int,
) -> ManagedFileBatchCandidate:
    raw_file_name = upload.filename or ""
    raw_content_type = upload.content_type or ""
    hasher = hashlib.sha256()
    chunks: list[bytes] = []
    total = 0
    exceeded = False
    read_failed = False
    try:
        while True:
            chunk = await upload.read(64 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
            if exceeded:
                continue
            if total > max_bytes:
                exceeded = True
                chunks.clear()
            else:
                chunks.append(chunk)
    except Exception:
        read_failed = True
    try:
        await upload.close()
    except Exception:
        read_failed = True

    body_hash = f"sha256:{hasher.hexdigest()}"
    request_state = "read_failed" if read_failed else "complete"
    request_fingerprint = managed_file_request_fingerprint(
        raw_file_name=raw_file_name,
        raw_content_type=raw_content_type,
        size_bytes=total,
        body_hash=body_hash,
        request_state=request_state,
    )
    if read_failed:
        return ManagedFileBatchCandidate(
            raw_file_name=raw_file_name,
            raw_content_type=raw_content_type,
            body=None,
            size_bytes=total,
            body_hash=body_hash,
            request_fingerprint=request_fingerprint,
            preflight_error_code="managed_file_upload_read_failed",
        )
    if exceeded:
        return ManagedFileBatchCandidate(
            raw_file_name=raw_file_name,
            raw_content_type=raw_content_type,
            body=None,
            size_bytes=total,
            body_hash=body_hash,
            request_fingerprint=request_fingerprint,
            preflight_error_code="managed_file_too_large",
        )
    return ManagedFileBatchCandidate(
        raw_file_name=raw_file_name,
        raw_content_type=raw_content_type,
        body=b"".join(chunks),
        size_bytes=total,
        body_hash=body_hash,
        request_fingerprint=request_fingerprint,
        preflight_error_code=None,
    )


def _require_recovery_tenants_of_host(
    settings: LocalWorkspaceBackendSettings,
    host_tenant_id: str,
) -> None:
    """Refuse a tenant-bound host whose recovery list or enabled file watcher names another tenant."""
    listed = (
        ("LOCAL_WORKSPACE_TENANT_CONNECTION_BOOTSTRAP_TENANT_IDS", settings.tenant_connection_bootstrap_tenant_ids),
        ("LOCAL_WORKSPACE_SLACK_TENANT_ID", (settings.slack_tenant_id,)),
        (
            "LOCAL_WORKSPACE_FILE_WATCHER_TENANT_ID",
            (settings.file_watcher_tenant_id,) if settings.file_watcher_enabled else (),
        ),
    )
    for setting, tenant_ids in listed:
        if any(tenant_id.strip() not in ("", host_tenant_id) for tenant_id in tenant_ids):
            raise LocalWorkspaceHostRuntimeAuthorityError(f"local_workspace_host_recovery_tenant_mismatch: {setting}")


def mount_managed_workspace_routes(
    app: FastAPI,
    *,
    task_executor: LocalWorkspaceTaskExecutor,
    settings: LocalWorkspaceBackendSettings,
    prefix: str = "/v1/local_workspace",
    repository: ManagedWorkspaceRepository | None = None,
    sync_runtime: ManagedWorkspaceSyncRuntime | None = None,
    ask_service: WorkspaceAskService | None = None,
    llm_adapter: Any | None = None,
    vectorstore_manager: Any | None = None,
    tenant_vectorstore_cache: dict[str, Any] | None = None,
    integration_profile: Any | None = None,
    object_storage: ObjectStorage | None = None,
    web_url_access_policy: Any | None = None,
    web_content_capture: Any | None = None,
    indexing_service: WorkspaceDocumentIndexingService | None = None,
    connected_source_wiring: ConnectedSourceWiring | None = None,
    legacy_local_integration: Any | None = None,
    # Compatibility alias for callers from the pre-neutral composition boundary.
    shared_slack_integration: Any | None = None,
    tenant_connection_secrets_store: Any | None = None,
    tenant_connection_factory_registry: TenantConnectionIntegrationFactory | None = None,
    msgraph_mailbox_user_id: str | None = None,
    msgraph_teams_channel_team_id: str | None = None,
    tenant_connection_port: TenantConnectionPort | None = None,
    tenant_live_capability_catalog: TenantLiveCapabilityCatalogPort | None = None,
    live_access_remote_resource_lookup_port: LiveAccessRemoteResourceLookupPort | None = None,
    ask_service_v2: WorkspaceAskServiceV2 | None = None,
    host_lifecycle: LocalWorkspaceHostLifecycle | None = None,
    source_scope_authority: LkwSourceScopeAuthority | None = None,
    on_workspace_created: Callable[[str, str], None] | None = None,
    host_tenant_id: str | None = None,
) -> ManagedWorkspaceService:
    from pathlib import Path

    from intergrax.runtime.wiring.llm_resolver import resolve_llm_adapter
    from intergrax.websearch.capture import (
        SecureHttpWebContentCapture,
        WebUrlAccessPolicy,
    )

    if host_tenant_id:
        _require_recovery_tenants_of_host(settings, host_tenant_id)

    configured = settings.allowed_read_roots or read_allowlist_roots_from_env()
    allowlist = frozenset(set(configured) | {settings.managed_upload_staging_dir, settings.web_url_staging_dir})
    shadow_roots = (Path(settings.shadow_workspaces_dir),)
    owns_repository = repository is None
    if repository is None:
        store = (
            resolve_managed_workspace_document_store()
            if settings.document_store_backend == "auto"
            else resolve_managed_workspace_document_store(
                backend=settings.document_store_backend,
            )
        )
        repository = ManagedWorkspaceRepository(store)
    ask_repository = WorkspaceAskRepository(repository.document_store)
    vector_cleanup = None
    if vectorstore_manager is not None:
        vector_cleanup = VectorstoreManagerWorkspaceCleanup(vectorstore_manager)

    managed_file_cleanup = None
    if object_storage is not None:
        managed_file_cleanup = ManagedFileObjectCleanup(repository, object_storage)

    service = ManagedWorkspaceService(
        repository,
        allowlist_roots=frozenset(allowlist) if allowlist else None,
        shadow_roots=shadow_roots,
        ask_repository=ask_repository,
        vector_cleanup=vector_cleanup,
        managed_file_cleanup=managed_file_cleanup,
        on_workspace_created=on_workspace_created,
    )
    indexing_service = indexing_service or WorkspaceDocumentIndexingService(
        repository,
        task_executor,
        indexed_vector_verifier=(
            ManagedWorkspaceIndexedVectorVerifier(
                vectorstore_manager,
                tenant_vectorstore_cache=tenant_vectorstore_cache,
                integration_profile=integration_profile,
            )
            if vectorstore_manager is not None
            else None
        ),
    )
    folder_indexing = LocalFolderIndexingService(
        indexing_service,
        allowlist_roots=frozenset(allowlist) if allowlist else None,
    )
    configuration_service = WorkspaceKnowledgeConfigurationService(repository, service)
    mutation_engine = WorkspaceKnowledgeConfigurationMutationEngine(
        repository,
        service,
        configuration_service,
        {
            WorkspaceKnowledgeMutationOperationV1.CREATE_INDEXED_SOURCE: (CreateIndexedSourceMutationHandler()),
            WorkspaceKnowledgeMutationOperationV1.DISABLE_INDEXED_SOURCE: (DisableIndexedSourceMutationHandler()),
            WorkspaceKnowledgeMutationOperationV1.ATTACH_CONNECTION: (AttachConnectionMutationHandler()),
            WorkspaceKnowledgeMutationOperationV1.DETACH_CONNECTION: (DetachConnectionMutationHandler()),
            WorkspaceKnowledgeMutationOperationV1.CREATE_LIVE_ACCESS_BINDING: (
                CreateLiveAccessBindingMutationHandler()
            ),
            WorkspaceKnowledgeMutationOperationV1.DISABLE_LIVE_ACCESS_BINDING: (
                DisableLiveAccessBindingMutationHandler()
            ),
            WorkspaceKnowledgeMutationOperationV1.DETACH_LIVE_ACCESS_BINDING: (
                DetachLiveAccessBindingMutationHandler()
            ),
            WorkspaceKnowledgeMutationOperationV1.UPDATE_QUERY_POLICY: (UpdateQueryPolicyMutationHandler()),
        },
    )
    query_policy_service = WorkspaceQueryPolicyService(
        repository=repository,
        configuration_service=configuration_service,
        mutation_engine=mutation_engine,
    )
    mount_knowledge_query_policy_routes(
        app,
        query_policy_service=query_policy_service,
        configuration_service=configuration_service,
        prefix=prefix,
    )
    connected_wiring = connected_source_wiring
    from local_workspace_application.workspaces.connected_source_host_wiring import (
        build_connected_source_host_bundle,
        resolve_connected_source_host_mapping,
    )

    host_bundle = build_connected_source_host_bundle(
        settings=settings,
        repository=repository,
        workspace_service=service,
        configuration_service=configuration_service,
        mutation_engine=mutation_engine,
        indexing_service=indexing_service,
        legacy_local_integration=legacy_local_integration or shared_slack_integration,
        sync_runtime=sync_runtime,
        tenant_connection_secrets_store=tenant_connection_secrets_store,
        tenant_connection_factory_registry=tenant_connection_factory_registry,
        msgraph_mailbox_user_id=msgraph_mailbox_user_id,
        msgraph_teams_channel_team_id=msgraph_teams_channel_team_id,
    )
    app.state.lkw_connected_source_readiness = host_bundle.readiness
    app.state.lkw_legacy_local_integration = host_bundle.legacy_local_integration
    if connected_wiring is None:
        connected_wiring = host_bundle.wiring
    runtime_connection_registry = (
        connected_wiring.connection_registry
        if connected_wiring is not None
        else host_bundle.hybrid_ask_connection_registry
    )
    app.state.lkw_tenant_connection_port = host_bundle.tenant_connection_port
    app.state.lkw_tenant_live_capability_catalog = host_bundle.tenant_live_capability_catalog
    app.state.lkw_tenant_source_catalog = host_bundle.tenant_source_catalog
    connection_port_for_routes = tenant_connection_port or host_bundle.tenant_connection_port
    if tenant_connection_secrets_store is not None:
        from intergrax.runtime.vendor_knowledge.provider_composition import (
            build_default_vendor_knowledge_connection_factory_registry,
        )
        from intergrax.runtime.vendor_knowledge.tenant_connection_document_store import (
            DocumentStoreTenantConnectionRepository,
        )
        from intergrax.runtime.vendor_knowledge.tenant_connection_rehydration import (
            TenantConnectionRehydrator,
        )

        from local_workspace_application.serving.tenant_connection_routes import (
            mount_tenant_connection_routes,
        )
        from local_workspace_application.workspaces.tenant_connection_auth_composition import (
            build_tenant_connection_auth_provider_registry,
        )
        from local_workspace_application.workspaces.tenant_connection_authorization_transaction import (
            TenantConnectionAuthorizationTransactionRepository,
        )
        from local_workspace_application.workspaces.tenant_connection_product_orchestration import (
            TenantConnectionProductOrchestrationConfig,
            TenantConnectionProductOrchestrationFactory,
        )

        connection_repository = DocumentStoreTenantConnectionRepository(
            repository.document_store,
        )
        transaction_repository = TenantConnectionAuthorizationTransactionRepository(
            repository.document_store,
        )
        auth_registry = build_tenant_connection_auth_provider_registry(settings)
        factory_registry = (
            tenant_connection_factory_registry or build_default_vendor_knowledge_connection_factory_registry()
        )
        rehydrator = host_bundle.tenant_connection_rehydrator
        if rehydrator is None:
            rehydrator = TenantConnectionRehydrator(
                repository=connection_repository,
                secrets_store=tenant_connection_secrets_store,
                integration_factory=factory_registry,
                connection_registry=runtime_connection_registry,
            )
        orchestration_factory = TenantConnectionProductOrchestrationFactory(
            connection_repository=connection_repository,
            transaction_repository=transaction_repository,
            secrets_store=tenant_connection_secrets_store,
            auth_provider_registry=auth_registry,
            rehydrator=rehydrator,
            connection_registry=runtime_connection_registry,
            config=TenantConnectionProductOrchestrationConfig(
                redirect_allowlist=frozenset(settings.connection_auth_redirect_allowlist),
                transaction_ttl_seconds=settings.connection_auth_transaction_ttl_seconds,
                completion_claim_ttl_seconds=settings.connection_auth_completion_claim_ttl_seconds,
            ),
        )
        app.state.lkw_tenant_connection_orchestration_factory = orchestration_factory
        mount_tenant_connection_routes(
            app,
            orchestration_factory=orchestration_factory,
            prefix=prefix,
        )
    ask_capability_catalog = tenant_live_capability_catalog or host_bundle.tenant_live_capability_catalog
    hybrid_ask_connection_registry = runtime_connection_registry
    recovery_tenant_ids: tuple[str, ...] = ()
    if connected_wiring is not None:
        legacy_tenant_id, _ = resolve_connected_source_host_mapping(settings)
        recovery_tenant_ids = tuple(
            dict.fromkeys(
                (
                    *settings.tenant_connection_bootstrap_tenant_ids,
                    *((legacy_tenant_id,) if legacy_tenant_id else ()),
                )
            )
        )
    sync_service = ManagedWorkspaceSyncService(
        repository,
        task_executor,
        allowlist_roots=frozenset(allowlist) if allowlist else None,
        indexing_service=indexing_service,
        folder_indexing=folder_indexing,
        connected_source_sync=(
            connected_wiring.connected_source_sync_service if connected_wiring is not None else None
        ),
    )
    owns_runtime = sync_runtime is None
    if sync_runtime is None:
        sync_runtime = build_managed_workspace_sync_runtime(
            document_store=repository.document_store,
            sync_service=sync_service,
            repository=repository,
            connected_source_recovery_tenant_ids=recovery_tenant_ids,
            host_tenant_id=host_tenant_id,
        )
        app.state.lkw_managed_workspace_sync_runtime = sync_runtime
        # Hosted shutdown stops this worker's intake and drains its claimed tasks (WL-K1-A-07).
        app.state.queue_active_work_sources = (sync_runtime.worker,)

    if connected_wiring is not None:
        connected_wiring.connected_source_sync_service.attach_continuation(
            __import__(
                "local_workspace_application.workspaces.connected_source_wiring",
                fromlist=["_SyncRuntimeContinuation"],
            )._SyncRuntimeContinuation(sync_runtime)
        )
        connected_wiring.connected_source_sync_service.attach_sync_enqueue_context(sync_runtime.wiring_context)
        app.state.lkw_connected_source_wiring = connected_wiring
        mount_connected_source_knowledge_routes(
            app,
            wiring=connected_wiring,
            workspace_service=service,
            sync_runtime=sync_runtime,
            prefix=prefix,
        )

    connection_attachment_service: WorkspaceConnectionAttachmentService | None = None
    if connection_port_for_routes is not None:
        connection_attachment_service = WorkspaceConnectionAttachmentService(
            connection_port=connection_port_for_routes,
            configuration_service=configuration_service,
            mutation_engine=mutation_engine,
        )
        detachment_service: WorkspaceConnectionDetachmentService | None = None
        if connected_wiring is not None:
            detachment_service = WorkspaceConnectionDetachmentService(
                configuration_service=configuration_service,
                mutation_engine=mutation_engine,
                tenant_binding_port=connected_wiring.tenant_binding_port,
                repository=repository,
            )
        app.state.lkw_connection_attachment_service = connection_attachment_service
        mount_knowledge_connection_attachment_routes(
            app,
            attachment_service=connection_attachment_service,
            detachment_service=detachment_service,
            prefix=prefix,
        )

    resolved_live_capability_catalog = (
        ask_capability_catalog
        if ask_capability_catalog is not None
        and not isinstance(ask_capability_catalog, UnavailableTenantLiveCapabilityCatalog)
        else None
    )
    live_access_route_deps = (
        connection_port_for_routes,
        resolved_live_capability_catalog,
        live_access_remote_resource_lookup_port,
    )
    live_access_lifecycle_service: LiveAccessLifecycleService | None = None
    live_runtime_authority: WorkspaceLiveAccessRuntimeAuthority | None = None
    if connection_port_for_routes is not None and resolved_live_capability_catalog is not None:
        live_runtime_authority = WorkspaceLiveAccessRuntimeAuthority(
            configuration_service=configuration_service,
            tenant_connection_port=connection_port_for_routes,
            capability_catalog=resolved_live_capability_catalog,
        )
    # The binding routes need a remote-resource lookup port that the caller supplies; the connection
    # port and live catalog also come from the host bundle. A host without a lookup port mounts no
    # live-access binding routes (the runtime authority above stays), but a supplied lookup port
    # without its connection port and live catalog is an incomplete wiring and still refuses.
    if live_access_remote_resource_lookup_port is not None:
        if not all(dep is not None for dep in live_access_route_deps):
            raise RuntimeError("live_access_wiring_incomplete")
        assert connection_port_for_routes is not None
        assert resolved_live_capability_catalog is not None
        assert live_access_remote_resource_lookup_port is not None
        assert connection_attachment_service is not None
        live_access_service = WorkspaceLiveAccessBindingService(
            repository=repository,
            configuration_service=configuration_service,
            mutation_engine=mutation_engine,
            tenant_connection_port=connection_port_for_routes,
            capability_catalog=resolved_live_capability_catalog,
            remote_resource_lookup_port=live_access_remote_resource_lookup_port,
        )
        live_access_lifecycle_service = LiveAccessLifecycleService(
            configuration_service=configuration_service,
            live_access_binding_service=live_access_service,
            connection_attachment_service=connection_attachment_service,
            tenant_connection_port=connection_port_for_routes,
            capability_catalog=resolved_live_capability_catalog,
        )
        app.state.lkw_live_access_lifecycle_service = live_access_lifecycle_service
        mount_knowledge_live_access_routes(
            app,
            live_access_service=live_access_service,
            repository=repository,
            prefix=prefix,
        )

    indexed_source_lifecycle_service = (
        connected_wiring.indexed_source_lifecycle_service
        if connected_wiring is not None
        else (host_bundle.wiring.indexed_source_lifecycle_service if host_bundle.wiring is not None else None)
    )
    knowledge_inspection_service = KnowledgeInspectionService(
        configuration_service=configuration_service,
        indexed_source_lifecycle_service=indexed_source_lifecycle_service,
        live_access_lifecycle_service=live_access_lifecycle_service,
    )
    knowledge_operations_service = KnowledgeOperationsService(
        inspection_service=knowledge_inspection_service,
        indexed_source_lifecycle_service=indexed_source_lifecycle_service,
        live_access_lifecycle_service=(
            live_access_lifecycle_service if live_access_lifecycle_service is not None else None
        ),
    )
    setup_snapshot_service = WorkspaceSetupSnapshotService(
        workspace_service=service,
        inspection_service=knowledge_inspection_service,
        readiness_provider=host_bundle.readiness,
    )
    document_inspect_service = DocumentInspectService(repository=repository)
    knowledge_administration_service: KnowledgeAdministrationService | None = None
    confirmation_secret = settings.knowledge_admin_confirmation_secret.strip()
    destructive_confirmation_codec: HmacDestructiveActionConfirmationCodec | None = None
    if confirmation_secret:
        destructive_confirmation_codec = HmacDestructiveActionConfirmationCodec(
            secret=confirmation_secret.encode("utf-8")
        )
    if confirmation_secret:
        knowledge_administration_service = KnowledgeAdministrationService(
            inspection_service=knowledge_inspection_service,
            operations_service=knowledge_operations_service,
            interpreter=DeterministicKnowledgeAdministrationIntentInterpreter(),
            idempotency_key_factory=Sha256KnowledgeAdministrationIdempotencyKeyFactory(),
            confirmation_port=HmacKnowledgeAdministrationConfirmationCodec(secret=confirmation_secret.encode("utf-8")),
        )

    source_candidate_registry = SourceCandidateRegistry.load(settings.source_candidates_file)
    resolver_map: dict[KnowledgeInputKind, object] = {
        KnowledgeInputKind.SOURCE_CANDIDATE: SourceCandidateSourceResolver(
            repository,
            source_candidate_registry,
            allowlist_roots=frozenset(allowlist) if allowlist else None,
            shadow_roots=shadow_roots,
        ),
    }
    processor_map: dict[KnowledgeInputKind, object] = {
        KnowledgeInputKind.SOURCE_CANDIDATE: SourceCandidateKnowledgeIngestionProcessor(
            folder_indexing,
        ),
    }

    if object_storage is not None:
        materializer = ManagedObjectMaterializer(
            object_storage,
            Path(settings.managed_upload_staging_dir),
        )
        processor_map[KnowledgeInputKind.MANAGED_FILE] = ManagedFileKnowledgeIngestionProcessor(
            repository,
            materializer,
            indexing_service,
        )
        resolver_map[KnowledgeInputKind.MANAGED_FILE] = ManagedFileSourceResolver(repository)

    web_url_policy = web_url_access_policy or WebUrlAccessPolicy()
    web_url_capture = web_content_capture or SecureHttpWebContentCapture(policy=web_url_policy)
    web_url_materializer = WebUrlTextMaterializer(Path(settings.web_url_staging_dir))
    processor_map[KnowledgeInputKind.WEB_URL] = WebUrlKnowledgeIngestionProcessor(
        repository,
        web_url_capture,
        indexing_service,
        web_url_materializer,
    )
    resolver_map[KnowledgeInputKind.WEB_URL] = WebUrlSourceResolver(repository)

    source_resolver = KnowledgeInputSourceResolverRouter(resolver_map)  # type: ignore[arg-type]
    processor = KnowledgeIngestionProcessorRouter(processor_map)  # type: ignore[arg-type]
    knowledge_ingestion_service = KnowledgeIngestionService(repository, processor)
    sync_runtime.register_knowledge_ingestion_service(knowledge_ingestion_service)
    knowledge_intake_service = KnowledgeIntakeService(
        repository,
        source_resolver,
        sync_runtime.wiring_context,
    )
    managed_file_intake_service: ManagedFileIntakeService | None = None
    if object_storage is not None:
        managed_file_intake_service = ManagedFileIntakeService(
            repository,
            object_storage,
            knowledge_intake_service,
            max_bytes=settings.managed_file_max_bytes,
            max_batch_files=settings.managed_file_max_batch_files,
        )
    recovery = KnowledgeIngestionRecoveryService(
        repository,
        knowledge_intake_service,
        host_tenant_id=host_tenant_id,
    )
    sync_runtime.attach_recovery_service(recovery)
    source_candidate_intake_service = SourceCandidateIntakeService(
        repository,
        source_candidate_registry,
        knowledge_intake_service,
        allowlist_roots=frozenset(allowlist) if allowlist else None,
        shadow_roots=shadow_roots,
    )
    web_url_intake_service = WebUrlIntakeService(
        repository,
        knowledge_intake_service,
        web_url_policy,
        preflight_timeout_seconds=settings.web_url_preflight_timeout_seconds,
    )

    if owns_runtime:

        async def _start_managed_workspace_sync_runtime() -> None:
            import asyncio

            sync_runtime.bind_main_loop(asyncio.get_running_loop())
            try:
                sync_runtime.start()
            except Exception as exc:
                try:
                    sync_runtime.stop()
                except Exception:
                    pass
                if owns_repository:
                    try:
                        repository.document_store.close()
                    except Exception:
                        pass
                if host_lifecycle is not None:
                    host_lifecycle.update_component(
                        "sync_runtime",
                        healthy=False,
                        detail="startup_failed",
                    )
                raise RuntimeError("lkw_sync_runtime_start_failed") from exc
            if host_lifecycle is not None:
                host_lifecycle.update_component(
                    "sync_runtime",
                    healthy=True,
                    detail="running",
                )

        async def _stop_managed_workspace_sync_runtime() -> None:
            try:
                sync_runtime.stop()
            finally:
                if host_lifecycle is not None:
                    host_lifecycle.update_component(
                        "sync_runtime",
                        healthy=False,
                        detail="stopped",
                    )
                if owns_repository:
                    repository.document_store.close()

        @asynccontextmanager
        async def _sync_runtime_lifespan(_app: FastAPI) -> AsyncIterator[None]:
            await _start_managed_workspace_sync_runtime()
            try:
                yield
            finally:
                await _stop_managed_workspace_sync_runtime()

        # Not ``on_event``: an app built with ``lifespan=`` never runs event handlers.
        app.router.lifespan_context = combine_lifespans(app.router.lifespan_context, _sync_runtime_lifespan)

    if ask_service is None:
        ask_service = WorkspaceAskService(
            workspace_service=service,
            workspace_repository=repository,
            ask_repository=ask_repository,
            task_executor=task_executor,
            llm_adapter=llm_adapter,
            llm_adapter_factory=(None if llm_adapter is not None else (lambda: resolve_llm_adapter(None))),
            knowledge_inspection_service=knowledge_inspection_service,
            source_scope_authority=source_scope_authority,
        )

    if ask_service_v2 is None:
        if resolved_live_capability_catalog is not None and live_runtime_authority is None:
            raise RuntimeError("hybrid_ask_live_runtime_authority_unavailable")
        live_registration_registry = build_vendor_knowledge_live_registration_registry()
        published_live_registration = live_registration_registry.publish()
        ask_service_v2 = WorkspaceAskServiceV2(
            workspace_service=service,
            workspace_repository=repository,
            ask_repository=ask_repository,
            configuration_service=configuration_service,
            capability_catalog=(ask_capability_catalog or UnavailableTenantLiveCapabilityCatalog()),
            request_envelope_validator=SafeCapabilityRequestEnvelopeValidator(
                schema_registry=published_live_registration.schemas
            ),
            resource_scope_validator=BindingResourceScopeValidator(),
            orchestrator=KnowledgeQueryOrchestratorV1(
                indexed_retriever=WorkspaceIndexedEvidenceRetrieverV1(
                    task_executor=task_executor,
                    workspace_repository=repository,
                ),
                live_executor=LiveCapabilityExecutorV1(
                    published_registration=published_live_registration,
                    integration_resolver=KnowledgeConnectionRegistryIntegrationResolverV1(
                        hybrid_ask_connection_registry
                    ),
                    runtime_authority=live_runtime_authority,
                ),
            ),
            llm_adapter=llm_adapter,
            llm_adapter_factory=(None if llm_adapter is not None else (lambda: resolve_llm_adapter(None))),
        )

    app.state.lkw_managed_workspace_service = service
    app.state.lkw_managed_workspace_repository = repository
    app.state.lkw_managed_workspace_repository_owned = owns_repository
    app.state.lkw_managed_workspace_sync_runtime = sync_runtime
    app.state.lkw_ask_service = ask_service
    app.state.lkw_ask_service_v2 = ask_service_v2
    app.state.lkw_knowledge_inspection_service = knowledge_inspection_service
    app.state.lkw_knowledge_operations_service = knowledge_operations_service
    app.state.lkw_workspace_setup_snapshot_service = setup_snapshot_service
    app.state.lkw_document_inspect_service = document_inspect_service
    app.state.lkw_knowledge_administration_service = knowledge_administration_service
    app.state.lkw_destructive_confirmation_codec = destructive_confirmation_codec
    app.state.lkw_managed_file_intake_service = managed_file_intake_service
    app.state.lkw_knowledge_intake_service = knowledge_intake_service
    app.state.lkw_knowledge_ingestion_service = knowledge_ingestion_service
    app.state.lkw_source_candidate_registry = source_candidate_registry
    app.state.lkw_source_candidate_intake_service = source_candidate_intake_service
    app.state.lkw_web_url_intake_service = web_url_intake_service
    app.state.lkw_local_folder_indexing_service = folder_indexing

    router = APIRouter(prefix=prefix, tags=["local_workspace_managed"])

    def _not_found() -> HTTPException:
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")

    @router.post(
        "/workspaces",
        response_model=WorkspaceResponseV1,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_workspace(
        request: Request,
        body: CreateWorkspaceRequestV1,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceResponseV1:
        tenant_id = resolve_tenant_id(
            request,
            body_tenant_id=body.tenant_id,
            header_tenant_id=x_tenant_id,
        )
        workspace = service.create_workspace(
            tenant_id=tenant_id,
            name=body.name,
            description=body.description,
        )
        return _workspace_response(workspace)

    @router.get("/workspaces", response_model=WorkspaceListResponseV1)
    async def list_workspaces(
        request: Request,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceListResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        items = service.list_workspaces(tenant_id=tenant_id)
        return WorkspaceListResponseV1(workspaces=[_workspace_response(item) for item in items])

    @router.get("/workspaces/{workspace_id}", response_model=WorkspaceResponseV1)
    async def get_workspace(
        request: Request,
        workspace_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        workspace = service.get_workspace(tenant_id=tenant_id, workspace_id=workspace_id)
        if workspace is None:
            raise _not_found()
        return _workspace_response(workspace)

    @router.delete(
        "/workspaces/{workspace_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        response_model=None,
    )
    async def delete_workspace(
        request: Request,
        workspace_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> None:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        current: ManagedWorkspaceService = request.app.state.lkw_managed_workspace_service
        try:
            deleted = current.delete_workspace(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
            )
        except RuntimeError as exc:
            logger.warning(
                "workspace_delete_failed kind=%s",
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="workspace_delete_failed",
            ) from exc
        if not deleted:
            raise _not_found()

    @router.post(
        "/workspaces/{workspace_id}/knowledge/files",
        response_model=ManagedFileBatchAcceptedV1,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def upload_managed_files(
        request: Request,
        workspace_id: str,
        files: list[UploadFile] = File(...),
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> ManagedFileBatchAcceptedV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        intake: ManagedFileIntakeService | None = request.app.state.lkw_managed_file_intake_service
        if intake is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="managed_file_storage_unavailable",
            )
        if not idempotency_key or not idempotency_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="idempotency_key_required",
            )
        if not files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="managed_file_batch_empty",
            )
        if len(files) > settings.managed_file_max_batch_files:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="managed_file_batch_too_large",
            )
        if service.require_workspace(tenant_id=tenant_id, workspace_id=workspace_id) is None:
            raise _not_found()

        candidates: list[ManagedFileBatchCandidate] = []
        for upload in files:
            candidates.append(
                await _prepare_managed_file_batch_candidate(
                    upload,
                    max_bytes=settings.managed_file_max_bytes,
                )
            )

        try:
            batch = intake.accept_prepared_many(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                idempotency_key=idempotency_key.strip(),
                candidates=candidates,
            )
        except LookupError:
            raise _not_found() from None
        except IntakeBatchIdempotencyConflict:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="intake_batch_idempotency_conflict",
            ) from None
        except ManagedFileValidationError as exc:
            status_code = status.HTTP_400_BAD_REQUEST
            if exc.error_code == "managed_file_batch_too_large":
                status_code = status.HTTP_413_CONTENT_TOO_LARGE
            raise HTTPException(status_code=status_code, detail=exc.error_code) from None

        status_map = {
            IntakeBatchStatus.ACCEPTED: "accepted",
            IntakeBatchStatus.PARTIAL: "partial",
            IntakeBatchStatus.FAILED: "failed",
            IntakeBatchStatus.ACCEPTING: "partial",
        }
        items: list[ManagedFileBatchItemAcceptedV1] = []
        for item in batch.items:
            op_status = None
            if item.operation_id:
                operation = repository.get_operation(
                    tenant_id=tenant_id,
                    operation_id=item.operation_id,
                )
                if operation is not None:
                    op_status = operation.status.value
            items.append(
                ManagedFileBatchItemAcceptedV1(
                    position=item.position,
                    file_name=item.safe_file_name,
                    status=("accepted" if item.status is IntakeBatchItemStatus.ACCEPTED else "failed"),
                    input_id=item.input_id,
                    source_id=item.source_id,
                    operation_id=item.operation_id,
                    operation_status=op_status,
                    error_code=(normalize_managed_file_item_error_code(item.error_code) if item.error_code else None),
                )
            )
        accepted_count = sum(1 for item in items if item.status == "accepted")
        failed_count = sum(1 for item in items if item.status == "failed")
        return ManagedFileBatchAcceptedV1(
            batch_id=batch.batch_id,
            workspace_id=batch.workspace_id,
            status=status_map[batch.status],  # type: ignore[arg-type]
            accepted_count=accepted_count,
            failed_count=failed_count,
            items=items,
        )

    @router.get(
        "/workspaces/{workspace_id}/source-candidates",
        response_model=SourceCandidateListResponseV1,
    )
    async def list_source_candidates(
        request: Request,
        workspace_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> SourceCandidateListResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        try:
            candidates = source_candidate_intake_service.list_candidates(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
            )
        except LookupError:
            raise _not_found() from None
        except SourceCandidateRegistryError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="source_candidate_registry_unavailable",
            ) from None
        return SourceCandidateListResponseV1(
            workspace_id=workspace_id,
            candidates=[
                SourceCandidateSummaryV1(
                    candidate_id=item.candidate_id,
                    label=item.label,
                    description=item.description,
                    source_type="local_folder",
                    available=item.available,
                )
                for item in candidates
            ],
        )

    @router.post(
        "/workspaces/{workspace_id}/knowledge/source-candidates/{candidate_id}",
        response_model=SourceCandidateAcceptedV1,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def accept_source_candidate(
        request: Request,
        workspace_id: str,
        candidate_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> SourceCandidateAcceptedV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        if idempotency_key is None or not idempotency_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="idempotency_key_required",
            )
        try:
            accepted = source_candidate_intake_service.accept(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                candidate_id=candidate_id,
                idempotency_key=idempotency_key.strip(),
            )
        except LookupError:
            raise _not_found() from None
        except SourceCandidateRegistryError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="source_candidate_registry_unavailable",
            ) from None
        except SourceCandidateUnavailable:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="source_candidate_unavailable",
            ) from None
        except SourceCandidateIdempotencyConflict:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="source_candidate_idempotency_conflict",
            ) from None
        except SourceCandidateAlreadyRegistered:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="source_candidate_already_registered",
            ) from None
        except KnowledgeIntakeDispatchError:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="source_candidate_dispatch_failed",
            ) from None
        return SourceCandidateAcceptedV1(
            candidate_id=accepted.candidate_id,
            label=accepted.label,
            workspace_id=accepted.workspace_id,
            source_id=accepted.source_id,
            operation_id=accepted.operation_id,
            status=accepted.status,  # type: ignore[arg-type]
        )

    @router.post(
        "/workspaces/{workspace_id}/knowledge/web-urls",
        response_model=WebUrlAcceptedV1,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def accept_web_url(
        request: Request,
        workspace_id: str,
        body: WebUrlIntakeRequestV1,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> WebUrlAcceptedV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        if idempotency_key is None or not idempotency_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="idempotency_key_required",
            )
        try:
            accepted = await web_url_intake_service.accept(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                raw_url=body.url,
                idempotency_key=idempotency_key.strip(),
            )
        except LookupError:
            raise _not_found() from None
        except WebUrlValidationError as exc:
            raise HTTPException(
                status_code=http_status_for_web_url_error(exc.error_code),
                detail=exc.error_code,
            ) from None
        except WebUrlIdempotencyConflict:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="web_url_idempotency_conflict",
            ) from None
        except WebUrlAlreadyRegistered:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="web_url_already_registered",
            ) from None
        except WebUrlStateConflict as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc) or "web_url_state_conflict",
            ) from None
        except KnowledgeIntakeDispatchError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="web_url_dispatch_failed",
            ) from None
        return WebUrlAcceptedV1(
            input_id=accepted.input_id,
            workspace_id=accepted.workspace_id,
            source_id=accepted.source_id,
            operation_id=accepted.operation_id,
            status=accepted.status,  # type: ignore[arg-type]
            safe_display_url=accepted.safe_display_url,
        )

    @router.post(
        "/workspaces/{workspace_id}/sources",
        response_model=SourceResponseV1,
        status_code=status.HTTP_201_CREATED,
    )
    async def register_source(
        request: Request,
        workspace_id: str,
        body: RegisterSourceRequestV1,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> SourceResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        try:
            source = service.register_local_folder_source(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                path=body.path,
                recursive=body.recursive,
            )
        except LookupError:
            raise _not_found() from None
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return _source_response(source)

    @router.get(
        "/workspaces/{workspace_id}/sources",
        response_model=SourceListResponseV1,
    )
    async def list_sources(
        request: Request,
        workspace_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> SourceListResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        sources = service.list_sources(tenant_id=tenant_id, workspace_id=workspace_id)
        if sources is None:
            raise _not_found()
        return SourceListResponseV1(sources=[_source_summary_response(item) for item in sources])

    @router.post(
        "/workspaces/{workspace_id}/sources/{source_id}/sync",
        response_model=SyncOperationAcceptedV1,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def start_sync(
        request: Request,
        workspace_id: str,
        source_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> SyncOperationAcceptedV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        try:
            operation = service.create_sync_operation(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                source_id=source_id,
            )
        except LookupError:
            raise _not_found() from None
        except ConcurrentSyncError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "error": "sync_already_in_progress",
                    "operation_id": exc.active.operation_id,
                    "status": exc.active.status.value,
                },
            ) from exc

        job = ManagedWorkspaceSyncJob(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            source_id=source_id,
            operation_id=operation.operation_id,
            operation_type="source_sync",
        )
        try:
            enqueue_managed_workspace_sync(
                sync_runtime.wiring_context,
                job,
                principal_id=operation.originating_principal_id,
            )
        except Exception as exc:
            service.repository.put_operation(
                operation.model_copy(
                    update={
                        "status": WorkspaceOperationStatus.FAILED,
                        "error": f"enqueue_failed:{exc.__class__.__name__}",
                    }
                )
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="sync_enqueue_failed",
            ) from exc

        return SyncOperationAcceptedV1(
            operation_id=operation.operation_id,
            workspace_id=operation.workspace_id,
            source_id=operation.source_id,
            status=operation.status.value,
        )

    @router.get(
        "/workspaces/{workspace_id}/knowledge/inventory",
        response_model=KnowledgeInventoryV1,
    )
    async def get_knowledge_inventory(
        request: Request,
        workspace_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> KnowledgeInventoryV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        if service.get_workspace(tenant_id=tenant_id, workspace_id=workspace_id) is None:
            raise _not_found()
        inspection: KnowledgeInspectionService = request.app.state.lkw_knowledge_inspection_service
        try:
            return inspection.list_items(tenant_id=tenant_id, workspace_id=workspace_id)
        except KnowledgeInventoryError as exc:
            raise _knowledge_inventory_http_exception(exc) from exc

    @router.get(
        "/workspaces/{workspace_id}/setup-snapshot",
        response_model=WorkspaceSetupSnapshotV1,
    )
    async def get_workspace_setup_snapshot(
        request: Request,
        workspace_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceSetupSnapshotV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        if service.get_workspace(tenant_id=tenant_id, workspace_id=workspace_id) is None:
            raise _not_found()
        snapshot_service: WorkspaceSetupSnapshotService = request.app.state.lkw_workspace_setup_snapshot_service
        try:
            return snapshot_service.derive_snapshot(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
            )
        except KnowledgeInventoryError as exc:
            raise _knowledge_inventory_http_exception(exc) from exc

    @router.get(
        "/workspaces/{workspace_id}/documents/{document_id}",
        response_model=DocumentInspectResponseV1,
    )
    async def inspect_workspace_document(
        request: Request,
        workspace_id: str,
        document_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> DocumentInspectResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        if service.get_workspace(tenant_id=tenant_id, workspace_id=workspace_id) is None:
            raise _not_found()
        inspect_service: DocumentInspectService = request.app.state.lkw_document_inspect_service
        try:
            view = inspect_service.inspect(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                document_id=document_id,
            )
        except DocumentInspectError as exc:
            if exc.error_code == "document_forbidden":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="document_forbidden",
                ) from exc
            raise _not_found() from exc
        location = None
        if view.location is not None:
            location = DocumentInspectLocationResponseV1(
                page=view.location.page,
                logical_location=view.location.logical_location,
            )
        return DocumentInspectResponseV1(
            document_id=view.document_id,
            source_id=view.source_id,
            display_name=view.display_name,
            source_type=view.source_type,
            source_label=view.source_label,
            logical_location=view.logical_location,
            location=location,
            preview=view.preview,
            external_url=view.external_url,
        )

    @router.post(
        "/workspaces/{workspace_id}/knowledge/items/{item_id}/operations",
        response_model=KnowledgeOperationResultV1,
    )
    async def execute_knowledge_item_operation(
        request: Request,
        workspace_id: str,
        item_id: str,
        body: KnowledgeItemOperationRequestV1,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> KnowledgeOperationResultV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        if service.get_workspace(tenant_id=tenant_id, workspace_id=workspace_id) is None:
            raise _not_found()
        operation = _parse_knowledge_operation(body.operation)
        idempotency = require_knowledge_configuration_idempotency_key(idempotency_key)
        inspection: KnowledgeInspectionService = request.app.state.lkw_knowledge_inspection_service
        operations: KnowledgeOperationsService = request.app.state.lkw_knowledge_operations_service
        expected_revision = body.expected_revision
        if operation is KnowledgeOperationV1.DETACH:
            codec = _knowledge_confirmation_codec(settings)
            if codec is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="knowledge_confirmation_unavailable",
                )
            if not body.confirmation_token:
                try:
                    item = inspection.get_item(
                        tenant_id=tenant_id,
                        workspace_id=workspace_id,
                        knowledge_item_id=item_id,
                    )
                except KnowledgeInventoryError as exc:
                    raise _knowledge_inventory_http_exception(exc) from exc
                token = codec.issue(
                    KnowledgeAdministrationConfirmationV1(
                        token="",
                        tenant_id=tenant_id,
                        workspace_id=workspace_id,
                        knowledge_item_id=item_id,
                        operation=operation,
                        expected_revision=item.revision,
                        expires_at=datetime.now(UTC) + timedelta(minutes=5),
                    )
                )
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "error_code": "knowledge_admin_confirmation_required",
                        "confirmation_token": token,
                    },
                )
            try:
                confirmation = codec.verify(body.confirmation_token)
            except KnowledgeAdministrationConfirmationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=exc.error_code,
                ) from exc
            if (
                confirmation.tenant_id != tenant_id
                or confirmation.workspace_id != workspace_id
                or confirmation.knowledge_item_id != item_id
                or confirmation.operation is not operation
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="knowledge_admin_confirmation_invalid",
                )
            expected_revision = confirmation.expected_revision

        command = KnowledgeOperationCommandV1(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            knowledge_item_id=item_id,
            operation=operation,
            expected_revision=expected_revision,
            idempotency_key_hash=hash_knowledge_configuration_idempotency_key(idempotency),
            operation_id=body.operation_id,
        )
        try:
            return await operations.execute(command)
        except KnowledgeOperationError as exc:
            raise _knowledge_operation_http_exception(exc) from exc

    @router.get(
        "/workspaces/{workspace_id}/operations",
        response_model=OperationListResponseV1,
    )
    async def list_workspace_operations(
        request: Request,
        workspace_id: str,
        limit: int = 50,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> OperationListResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        current: ManagedWorkspaceService = request.app.state.lkw_managed_workspace_service
        if current.get_workspace(tenant_id=tenant_id, workspace_id=workspace_id) is None:
            raise _not_found()
        operations = current.list_workspace_operations(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            limit=limit,
        )
        return OperationListResponseV1(
            workspace_id=workspace_id,
            operations=[_operation_response(item) for item in operations],
        )

    @router.get("/operations/{operation_id}", response_model=OperationResponseV1)
    async def get_operation(
        request: Request,
        operation_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> OperationResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        operation = service.get_operation(tenant_id=tenant_id, operation_id=operation_id)
        if operation is None:
            raise _not_found()
        return _operation_response(operation)

    @router.post(
        "/workspaces/{workspace_id}/search",
        response_model=WorkspaceSearchResponseV1,
    )
    async def search_workspace(
        request: Request,
        workspace_id: str,
        body: WorkspaceSearchRequestV1,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceSearchResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        workspace = service.get_workspace(tenant_id=tenant_id, workspace_id=workspace_id)
        if workspace is None:
            raise _not_found()

        task = Task(
            tenant_id=tenant_id,
            user_id="lkw.managed_workspace",
            message=body.query,
            context=TaskContext(capability="local.workspace.search"),
            metadata={
                "tenant_id": tenant_id,
                "workspace_id": workspace_id,
                "collection_id": workspace_id,
                "query": body.query,
                "top_k": max(body.limit, 10),
                "requested_by": "lkw.managed_workspace.search",
            },
            canonical_identity=lkw_host_identity(tenant_id, "lkw.managed_workspace"),
        )
        try:
            result: TaskResult = await task_executor.execute(task)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"search_error: {exc.__class__.__name__}",
            ) from exc

        result_metadata = dict(result.metadata)
        attach_lkw_evidence_metadata(
            result_metadata,
            task_result=result,
            capability="local.workspace.search",
        )
        result = result.model_copy(update={"metadata": result_metadata})

        try:
            hits = map_search_hits(
                repository=repository,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                task_result=result,
                limit=body.limit,
            )
        except SearchEvidenceIncompleteError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="search_evidence_incomplete",
            ) from exc

        return WorkspaceSearchResponseV1(
            workspace_id=workspace_id,
            query=body.query,
            results=hits,
        )

    @router.post(
        "/workspaces/{workspace_id}/ask",
        response_model=WorkspaceAskResponseV1,
    )
    async def ask_workspace(
        request: Request,
        workspace_id: str,
        body: WorkspaceAskRequestV1,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceAskResponseV1:
        header_tenant = (x_tenant_id or "").strip() or None
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        if header_tenant and header_tenant != tenant_id:
            logger.warning("ask_tenant_resolution reason=tenant_scope_mismatch")
        current_ask: WorkspaceAskService = request.app.state.lkw_ask_service
        managed_service: ManagedWorkspaceService = request.app.state.lkw_managed_workspace_service
        managed_repository: ManagedWorkspaceRepository = request.app.state.lkw_managed_workspace_repository
        current_ask.use_workspace_authority(managed_service, managed_repository)
        knowledge_scope = None
        if body.knowledge_item_ids is not None:
            knowledge_scope = KnowledgeAskScopeV1(knowledge_item_ids=body.knowledge_item_ids)
        try:
            run = await current_ask.ask(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                question=body.question,
                limit=body.limit,
                knowledge_scope=knowledge_scope,
            )
        except WorkspaceAskLookupError as exc:
            reason = exc.reason
            if header_tenant and header_tenant != tenant_id and reason == "workspace_lookup_failed":
                reason = "tenant_scope_mismatch"
            logger.warning("ask_workspace_http_404 reason=%s", reason)
            raise _not_found() from exc
        except SearchEvidenceIncompleteError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="search_evidence_incomplete",
            ) from exc
        except WorkspaceAskPersistenceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="ask_persistence_failed",
            ) from exc
        except Exception as exc:
            # KeyError/IndexError are LookupError subclasses — must not become 404.
            logger.warning(
                "ask_workspace_failed kind=%s",
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"ask_error: {exc.__class__.__name__}",
            ) from exc
        return _ask_response(run)

    @router.get(
        "/asks/{run_id}",
        response_model=WorkspaceAskResponseV1,
    )
    async def get_ask_run(
        request: Request,
        run_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceAskResponseV1:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        current_ask: WorkspaceAskService = request.app.state.lkw_ask_service
        managed_service: ManagedWorkspaceService = request.app.state.lkw_managed_workspace_service
        managed_repository: ManagedWorkspaceRepository = request.app.state.lkw_managed_workspace_repository
        current_ask.use_workspace_authority(managed_service, managed_repository)
        try:
            run = current_ask.get_run(tenant_id=tenant_id, run_id=run_id)
        except WorkspaceAskNotFoundError as exc:
            raise _not_found() from exc
        except WorkspaceAskRepositoryError as exc:
            if exc.error_code == "ask_run_schema_version_mismatch":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="ask_run_version_mismatch",
                ) from exc
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="ask_run_read_failed",
            ) from exc
        return _ask_response(run)

    v2_prefix = prefix.replace("/v1", "/v2", 1)
    v2_router = APIRouter(prefix=v2_prefix, tags=["local_workspace_ask_v2"])

    def _v2_http_exception(error_code: str) -> HTTPException:
        if error_code in {"workspace_not_found", "ask_run_not_found"}:
            code = status.HTTP_404_NOT_FOUND
        elif error_code in {
            "query_policy_required",
            "configuration_revision_mismatch",
            "configuration_projection_unstable",
            "live_binding_unavailable",
            "ask_run_version_mismatch",
        }:
            code = status.HTTP_409_CONFLICT
        elif error_code == "query_mode_not_allowed":
            code = status.HTTP_403_FORBIDDEN
        elif error_code in {
            "live_binding_not_found",
        }:
            code = status.HTTP_404_NOT_FOUND
        elif error_code in {
            "evidence_plan_invalid",
            "live_request_invalid",
            "live_capability_not_allowed",
            "audience_mismatch",
        }:
            code = status.HTTP_422_UNPROCESSABLE_ENTITY
        elif error_code == "live_result_too_large":
            code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
        elif error_code == "live_execution_timeout":
            code = status.HTTP_504_GATEWAY_TIMEOUT
        elif error_code in {
            "live_capability_unavailable",
            "query_policy_invalid",
            "configuration_projection_invalid",
        }:
            code = status.HTTP_503_SERVICE_UNAVAILABLE
        elif error_code in {
            "indexed_retrieval_failed",
            "live_execution_failed",
            "live_result_invalid",
            "assembly_failed",
            "unknown_evidence_id",
            "citation_validation_failed",
        }:
            code = status.HTTP_502_BAD_GATEWAY
        elif error_code == "ask_run_persistence_failed":
            code = status.HTTP_500_INTERNAL_SERVER_ERROR
        else:
            code = status.HTTP_500_INTERNAL_SERVER_ERROR
        return HTTPException(status_code=code, detail=error_code)

    @v2_router.post(
        "/workspaces/{workspace_id}/ask",
        response_model=WorkspaceAskRunV2,
    )
    async def ask_workspace_v2(
        request: Request,
        workspace_id: str,
        body: WorkspaceAskRequestV2,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceAskRunV2:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        current_v2: WorkspaceAskServiceV2 = request.app.state.lkw_ask_service_v2
        try:
            return await current_v2.ask(
                WorkspaceAskCommandV2(
                    tenant_id=tenant_id,
                    workspace_id=workspace_id,
                    question=body.question,
                    requested_mode=body.mode,
                    audience_context=AudienceContextV1(audience=KnowledgeQueryAudienceV1.PERSONAL),
                    indexed_max_results=body.indexed_max_results,
                    ordered_live_call_proposals=body.ordered_live_call_proposals,
                )
            )
        except WorkspaceAskV2PersistenceError as exc:
            raise _v2_http_exception("ask_run_persistence_failed") from exc
        except WorkspaceAskV2LookupError as exc:
            raise _v2_http_exception(exc.error_code) from exc
        except WorkspaceAskV2Error as exc:
            raise _v2_http_exception(exc.error_code) from exc
        except HybridAskPolicyError as exc:
            raise _v2_http_exception(exc.error_code) from exc
        except WorkspaceKnowledgeConfigurationServiceError as exc:
            raise _v2_http_exception(exc.error_code) from exc
        except Exception as exc:
            logger.warning("ask_workspace_v2_failed kind=%s", type(exc).__name__)
            raise _v2_http_exception("internal_error") from exc

    async def _read_ask_run_v2(
        request: Request,
        *,
        run_id: str,
        workspace_id: str | None,
        x_tenant_id: str | None,
    ) -> WorkspaceAskRunV2:
        tenant_id = resolve_tenant_id(request, header_tenant_id=x_tenant_id)
        managed_service: ManagedWorkspaceService = request.app.state.lkw_managed_workspace_service
        current_v2: WorkspaceAskServiceV2 = request.app.state.lkw_ask_service_v2
        try:
            run = current_v2.get_run(tenant_id=tenant_id, run_id=run_id)
        except WorkspaceAskV2LookupError as exc:
            raise _v2_http_exception(exc.error_code) from exc
        except WorkspaceAskRepositoryError as exc:
            if exc.error_code == "ask_run_schema_version_mismatch":
                raise _v2_http_exception("ask_run_version_mismatch") from exc
            raise _v2_http_exception("ask_run_read_failed") from exc
        if (
            managed_service.get_workspace(
                tenant_id=tenant_id,
                workspace_id=run.workspace_id,
            )
            is None
        ):
            raise _v2_http_exception("workspace_not_found")
        if workspace_id is not None and run.workspace_id != workspace_id:
            raise _v2_http_exception("workspace_not_found")
        return run

    @v2_router.get("/asks/{run_id}", response_model=WorkspaceAskRunV2)
    async def get_ask_run_v2(
        request: Request,
        run_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceAskRunV2:
        return await _read_ask_run_v2(
            request,
            run_id=run_id,
            workspace_id=None,
            x_tenant_id=x_tenant_id,
        )

    @v2_router.get(
        "/workspaces/{workspace_id}/ask-runs/{run_id}",
        response_model=WorkspaceAskRunV2,
    )
    async def get_workspace_ask_run_v2(
        request: Request,
        workspace_id: str,
        run_id: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> WorkspaceAskRunV2:
        return await _read_ask_run_v2(
            request,
            run_id=run_id,
            workspace_id=workspace_id,
            x_tenant_id=x_tenant_id,
        )

    app.include_router(router)
    app.include_router(v2_router)
    return service


def _ask_response(run: WorkspaceAskRun) -> WorkspaceAskResponseV1:
    return WorkspaceAskResponseV1(
        run_id=run.run_id,
        workspace_id=run.workspace_id,
        status=run.status.value,  # type: ignore[arg-type]
        question=run.question,
        answer=run.answer,
        citations=[
            WorkspaceAskCitationV1(
                evidence_id=item.evidence_id,
                document_id=item.document_id,
                source_id=item.source_id,
                workspace_id=item.workspace_id,
                source_path=item.source_path,
                file_name=item.file_name,
                excerpt=item.excerpt,
                score=item.score,
                chunk_id=item.chunk_id,
                location=(
                    WorkspaceAskCitationLocationV1(page=item.location.page) if item.location is not None else None
                ),
            )
            for item in run.citations
        ],
        created_at=run.created_at,
        completed_at=run.completed_at,
        error=(WorkspaceAskErrorV1(code=run.error.code, message=run.error.message) if run.error is not None else None),
    )


__all__ = ("SearchEvidenceIncompleteError", "mount_managed_workspace_routes", "resolve_tenant_id")
