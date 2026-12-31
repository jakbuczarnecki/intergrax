# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""IIS W8-04: a run reads no document outside the namespace and workspace its store manager is bound to."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile, PolicyRulesProfile
from intergrax.integrations.providers.vector_store.inmemory.rag_store import InMemoryVectorStore
from intergrax.knowledge.contracts import KnowledgeDocument
from intergrax.rag.vectorstore.contracts.native_vectorstore import VectorStoreRecord, VectorStoreScope
from intergrax.rag.vectorstore.vectorstore_manager import VectorstoreManager
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.rag.bundle import register_rag_tools
from intergrax.tools.providers.rag.index_lifecycle_contracts import (
    RagGetDocumentInput,
    RagListDocumentsInput,
    RagPurgeCollectionInput,
    RagSearchByMetadataInput,
)
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope

pytestmark = pytest.mark.unit

_TENANT = "test-tenant"
_RUN = "bound_scope_run"
_OWN = VectorStoreScope(tenant_id=_TENANT, namespace="ns-a", workspace_id="ws-a")


def _record(vector_id: str, namespace: str, workspace_id: str) -> tuple[VectorStoreRecord, VectorStoreScope]:
    document = KnowledgeDocument.model_validate(
        {
            "schema_version": 1,
            "identity": {"document_id": vector_id, "root_document_id": vector_id},
            "scope": {"tenant_id": _TENANT, "namespace": namespace, "workspace_id": workspace_id},
            "content": f"text of {vector_id}",
            "metadata": {},
            "provenance": {"source_kind": "test", "source_id": vector_id},
        }
    )
    scope = VectorStoreScope(tenant_id=_TENANT, namespace=namespace, workspace_id=workspace_id)
    return VectorStoreRecord(document=document, embedding=[1.0, 0.0], vector_id=vector_id), scope


@pytest.fixture
def store() -> InMemoryVectorStore:
    store = InMemoryVectorStore(tenant_id=_TENANT)
    for vector_id, namespace, workspace_id in (
        ("other-namespace", "ns-b", "ws-a"),
        ("own-1", "ns-a", "ws-a"),
        ("other-workspace", "ns-a", "ws-b"),
        ("own-2", "ns-a", "ws-a"),
    ):
        record, scope = _record(vector_id, namespace, workspace_id)
        store.add_records([record], scope=scope)
    return store


def _invoke(store: InMemoryVectorStore, tool_id: str, params: BaseModel) -> Any:
    registry = ToolRegistry()
    register_rag_tools(registry, ToolWiringContext(vectorstore_manager=VectorstoreManager(store, scope=_OWN)))
    invoker = RuntimeToolInvoker(registry=registry, executor=RegistryToolExecutor(registry))
    state = build_runtime_state_for_tests(run_id=_RUN)
    policy = ApplicationEnvironmentProfile.lab_defaults(profile_id="bound-scope-test").model_copy(
        update={
            "policy_rules": PolicyRulesProfile(
                inline_rules=[
                    {
                        "rule_id": "purge.allow",
                        "handler_id": "deny_tool",
                        "resource_kind": "tool",
                        "resource_id": "rag.purge_collection",
                        "action": "allow",
                    }
                ],
                policy_enforcement_mode="enforce",
            ),
        },
    )
    cfg = replace(state.context.config, policy_bundle=wire_policy_bundle(policy))
    state = replace(state, context=replace(state.context, config=cfg))
    request = ToolExecutionRequest(run_id=_RUN, step_id="step-1", tool_id=tool_id, input=params)
    with canonical_governed_execution_scope(_RUN, governance_tenant_id=_TENANT, governance_principal_id="u1"):
        result = invoker.invoke(state=state, agent_id="agent", request=request)
    assert result.success is True, result.error
    return result.output


def test_list_returns_only_the_bound_documents(store: InMemoryVectorStore) -> None:
    out = _invoke(store, "rag.list_documents", RagListDocumentsInput(limit=10))
    page = _invoke(store, "rag.list_documents", RagListDocumentsInput(limit=1, offset=1))

    assert [item.document_id for item in out.documents] == ["own-1", "own-2"]
    assert [item.document_id for item in page.documents] == ["own-2"]


@pytest.mark.parametrize("document_id", ("other-namespace", "other-workspace"))
def test_get_refuses_a_document_outside_the_bound_scope(store: InMemoryVectorStore, document_id: str) -> None:
    out = _invoke(store, "rag.get_document", RagGetDocumentInput(document_id=document_id))

    assert (out.used, out.reason, out.text) == (False, "document_not_found", "")


def test_get_reads_a_bound_document(store: InMemoryVectorStore) -> None:
    out = _invoke(store, "rag.get_document", RagGetDocumentInput(document_id="own-2"))

    assert (out.used, out.text) == (True, "text of own-2")


def test_search_stays_in_the_bound_scope(store: InMemoryVectorStore) -> None:
    out = _invoke(store, "rag.search_by_metadata", RagSearchByMetadataInput(limit=10))
    foreign = _invoke(store, "rag.search_by_metadata", RagSearchByMetadataInput(filters={"workspace_id": "ws-b"}))

    assert [item.document_id for item in out.matches] == ["own-1", "own-2"]
    assert (foreign.used, foreign.reason, foreign.matches) == (False, "bound_scope_conflict", [])


@pytest.mark.parametrize("dry_run", (True, False))
def test_tenant_wide_purge_is_refused(store: InMemoryVectorStore, dry_run: bool) -> None:
    out = _invoke(store, "rag.purge_collection", RagPurgeCollectionInput(dry_run=dry_run))

    assert (out.used, out.reason) == (False, "purge_collection_not_supported_for_bound_scope")
    assert len(store.list_document_ids(limit=10)) == 4
