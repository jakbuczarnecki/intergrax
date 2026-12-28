# © Artur Czarnecki. All rights reserved.

"""Reusable pytest plugin for local-workspace Vendor Knowledge E2Es."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.providers.conversation_channel.slack.integration import (
    SLACK_CONVERSATION_CHANNEL_PROVIDER_ID,
    SlackConversationChannelIntegration,
)
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import (
    build_adapter_response,
)
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.runtime.vendor_knowledge.provider_composition import (
    build_default_vendor_knowledge_connection_factory_registry,
)
from intergrax.runtime.vendor_knowledge.tenant_connection_document_store import (
    DocumentStoreTenantConnectionRepository,
)
from intergrax.runtime.vendor_knowledge.tenant_connections import (
    TenantConnection,
    TenantConnectionAdministrativeStatus,
    TenantConnectionService,
)
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.host.host_runtime_composition import (
    LocalWorkspaceHostTenantBinding,
    build_local_workspace_harness_host_runtime,
)
from local_workspace_application.host.lifecycle import LocalWorkspaceHostLifecycle
from local_workspace_application.host.lkw_task_enricher import (
    build_lkw_combined_task_enricher,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.host.task_executor import LocalWorkspaceTaskExecutor
from local_workspace_application.serving import workspace_routes
from local_workspace_application.serving.workspace_routes import (
    mount_managed_workspace_routes,
)
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_collaborative_governance_seed import (
    use_lkw_ingest_governance_seed,
    use_offline_lexical_embedding,
)
from local_workspace_application.tests.lkw_test_composition import use_lkw_strict_composition
from local_workspace_application.workspaces.document_indexing import (
    WorkspaceDocumentIndexingService,
)
from local_workspace_application.workspaces.knowledge_configuration_models import (
    WorkspaceConnectionAttachment,
    WorkspaceConnectionAttachmentStatusV1,
)
from local_workspace_application.workspaces.models import (
    Workspace,
    WorkspaceStatus,
)
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository

from .workspaces.rag_e2e_support import (
    _CONNECTION,
    _GRAPH_MAILBOX,
    _GRAPH_TEAM_ID,
    _MARKER_ROOT,
    _NOW,
    _SIGNING_KEY,
    _TENANT,
    _WORKSPACE,
    _RecordingFakeLLM,
    _RecordingSecretsStore,
    _SlackFakeBackend,
)


class _EvidenceCitingFakeLLM(_RecordingFakeLLM):
    """Answers with a fixed text and cites the prompt evidence that contains it, whatever its rank.

    Scenarios whose evidence does not contain that text cite the top-ranked item. A scenario that
    scripts its own response through ``_fixed_text`` gets exactly that response.
    """

    def __init__(self, *, answer: str) -> None:
        super().__init__(fixed_text="")
        self._answer = answer

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        scripted = super().generate_messages(messages, temperature=temperature, max_tokens=max_tokens, run_id=run_id)
        if self._fixed_text:
            return scripted
        evidence = json.loads(messages[-1].content)["evidence"]
        used = [item["evidence_id"] for item in evidence if self._answer in item["snippet"]] or ["E1"]
        return build_adapter_response(
            content=json.dumps(
                {
                    "status": "completed",
                    "answer": self._answer,
                    "used_evidence_ids": used,
                }
            )
        )


@pytest.fixture
def rag_e2e_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, otlp_loopback_endpoint: str):
    """Build an isolated application/RAG environment for each provider E2E."""
    store = ProcessRestartQualificationDocumentStore()
    data_home = tmp_path / "lkw-data"
    sqlite_dir = tmp_path / "sqlite"
    shadow_dir = tmp_path / "shadow"
    user_docs = tmp_path / "docs"
    for path in (data_home, sqlite_dir, shadow_dir, user_docs):
        path.mkdir(parents=True, exist_ok=True)

    use_lkw_strict_composition(monkeypatch)
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", _TENANT)
    monkeypatch.setenv("LOCAL_WORKSPACE_OBSERVABILITY_OTLP_ENDPOINT", otlp_loopback_endpoint)
    monkeypatch.setenv("LOCAL_WORKSPACE_LOCAL_PRINCIPAL_ID", "lkw-test-operator")
    # The fixture provisions ingest governance itself, for its one tenant and workspace; no shipped LKW
    # deployment does.
    use_lkw_ingest_governance_seed(monkeypatch, tenant_id=_TENANT, workspace_ids=(_WORKSPACE,))
    use_offline_lexical_embedding(monkeypatch)
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_RAG", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_RAG_INGEST", "true")
    monkeypatch.setenv("INTERGRAX_RAG_CHUNKING_STRATEGY", "recursive")
    monkeypatch.setenv("INTERGRAX_RAG_FINAL_TOP_K", "10")
    monkeypatch.setenv("INTERGRAX_ALLOWED_READ_ROOTS", str(user_docs.resolve()))
    monkeypatch.setenv("LKW_DATA_HOME", str(data_home))
    monkeypatch.setenv("INTERGRAX_SQLITE_DATA_DIR", str(sqlite_dir))
    monkeypatch.setenv("INTERGRAX_SHADOW_ROOT", str(shadow_dir))
    monkeypatch.setenv("LOCAL_WORKSPACE_CONNECTED_SOURCE_OPAQUE_REF_SIGNING_KEY", _SIGNING_KEY)
    monkeypatch.delenv("INTERGRAX_MONGODB_URI", raising=False)
    monkeypatch.setattr(
        workspace_routes,
        "resolve_managed_workspace_document_store",
        lambda document_store=None: store,
    )

    settings = replace(
        LocalWorkspaceBackendSettings.from_env(),
        data_home=str(data_home),
        connected_source_opaque_ref_signing_key=_SIGNING_KEY,
        slack_tenant_id=_TENANT,
        connected_source_slack_connection_ref=_CONNECTION,
    )
    env = build_local_workspace_environment_profile(settings)
    harness_runtime = build_local_workspace_harness_host_runtime(
        own_indexing_governance=True,
        settings=settings,
        environment=env,
        tenant_binding=LocalWorkspaceHostTenantBinding(tenant_id=_TENANT),
        document_store=store,
        registry_projection=build_lkw_test_registry_projection(settings),
    ).runtime
    lifecycle = LocalWorkspaceHostLifecycle()
    lifecycle.transition_to_ready()
    lifecycle.set_executor_available(True)
    task_enricher = build_lkw_combined_task_enricher(
        env,
        default_capability="local.workspace.search",
        agent_checkpoint_store=harness_runtime.agent_checkpoint_store,
        compensation_queue_store=harness_runtime.compensation_queue_store,
        idempotency_store=harness_runtime.reliability.idempotency_store,
    )
    task_executor = LocalWorkspaceTaskExecutor(
        harness_runtime.execution,
        task_enricher=task_enricher,
        readiness=lifecycle,
    )
    repo = ManagedWorkspaceRepository(store)
    workspace = Workspace(
        workspace_id=_WORKSPACE,
        tenant_id=_TENANT,
        name="ws",
        status=WorkspaceStatus.ACTIVE,
        created_at=_NOW,
        updated_at=_NOW,
    )
    repo.put_workspace(workspace)
    repo.put_knowledge_connection_attachment_version_if_absent(
        WorkspaceConnectionAttachment(
            attachment_id="att-1",
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            connection_ref=_CONNECTION,
            safe_display_label="Slack",
            status=WorkspaceConnectionAttachmentStatusV1.ATTACHED,
            mutation_id="mut-1",
            effective_revision=1,
            created_at=_NOW,
            updated_at=_NOW,
        )
    )
    head_mod = __import__(
        "local_workspace_application.workspaces.knowledge_configuration_models",
        fromlist=["WorkspaceKnowledgeConfigurationHead"],
    )
    repo.put_knowledge_configuration_head_if_absent(
        head_mod.WorkspaceKnowledgeConfigurationHead(
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            committed_revision=1,
            updated_at=_NOW,
        )
    )
    backend = _SlackFakeBackend()
    connection_repository = DocumentStoreTenantConnectionRepository(store)
    TenantConnectionService(
        tenant_id=_TENANT,
        repository=connection_repository,
    ).create(
        TenantConnection(
            connection_ref=_CONNECTION,
            tenant_id=_TENANT,
            provider_id=SLACK_CONVERSATION_CHANNEL_PROVIDER_ID,
            integration_kind=IntegrationCategory.CONVERSATION_CHANNEL,
            safe_display_name="Slack",
            administrative_status=TenantConnectionAdministrativeStatus.ACTIVE,
            credential_ref="secrets/tenant-a/slack",
            validated_secret_free_config={},
            configuration_version=1,
            created_at=_NOW,
            updated_at=_NOW,
        )
    )
    secrets = _RecordingSecretsStore(
        json.dumps(
            {
                "app_token": "xapp-test",
                "bot_token": "xoxb-test",
            }
        )
    )
    factory_registry = build_default_vendor_knowledge_connection_factory_registry(
        slack_runtime_builder=lambda config: SlackConversationChannelIntegration.from_backend(
            backend,
            enabled=True,
            config=config,
        ),
    )
    indexing = WorkspaceDocumentIndexingService(repo, task_executor)
    llm = _EvidenceCitingFakeLLM(answer=_MARKER_ROOT)
    app = FastAPI()
    mount_managed_workspace_routes(
        app,
        task_executor=task_executor,
        settings=settings,
        repository=repo,
        indexing_service=indexing,
        tenant_connection_secrets_store=secrets,
        tenant_connection_factory_registry=factory_registry,
        msgraph_mailbox_user_id=_GRAPH_MAILBOX,
        msgraph_teams_channel_team_id=_GRAPH_TEAM_ID,
        llm_adapter=llm,
        vectorstore_manager=harness_runtime.env_wiring.tool_wiring.wiring_context.vectorstore_manager,
    )
    with TestClient(app) as client:
        wiring = app.state.lkw_connected_source_wiring
        runtime = app.state.lkw_managed_workspace_sync_runtime
        integration = wiring.connection_registry.resolve(
            tenant_id=_TENANT,
            connection_ref=_CONNECTION,
            provider_id=SLACK_CONVERSATION_CHANNEL_PROVIDER_ID,
            integration_kind=IntegrationCategory.CONVERSATION_CHANNEL,
        )
        yield {
            "client": client,
            "app": app,
            "backend": backend,
            "wiring": wiring,
            "repo": repo,
            "integration": integration,
            "runtime": runtime,
            "source_catalog": app.state.lkw_tenant_source_catalog,
            "live_catalog": app.state.lkw_tenant_live_capability_catalog,
            "harness_runtime": harness_runtime,
            "settings": settings,
            "llm": llm,
        }
