# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tenant isolation at the tool invoker and provider handlers (AFS-W7-05-P353)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.application_owned_tool_conformance import (
    merge_application_owned_tool_registry,
)
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.integrations.contracts.document_parser import DocumentParser, ParsedDocumentFragment
from intergrax.integrations.providers.vector_store.inmemory.rag_store import InMemoryVectorStore
from intergrax.integrations.registry.reference_document_store import create_reference_in_memory_document_store
from intergrax.integrations.relational_store_execution_adapter import RelationalStoreExecutionAdapter
from intergrax.rag.vectorstore.vectorstore_manager import VectorstoreManager
from intergrax.runtime.codecraft.ephemeral_registry import (
    EphemeralToolRegistryStore,
)
from intergrax.runtime.codecraft.ownership import resolve_codecraft_ownership
from intergrax.runtime.codecraft.session_manager import get_session_manager
from intergrax.runtime.nexus.errors.tool_scope_violation_error import (
    TOOL_HOST_TENANT_MISMATCH,
    ToolHostTenantViolationError,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.runtime.sandbox.session import SandboxSession
from intergrax.tools.core.run_tenant_handler import (
    RUN_TENANT_MISMATCH,
    RUN_TENANT_MISSING,
    RunTenantRefusedError,
)
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.codecraft.contracts import CodeCraftListEphemeralToolsInput
from intergrax.tools.providers.codecraft.service import codecraft_list_ephemeral_tools
from intergrax.tools.providers.database.contracts import DatabaseExecuteInput, DatabaseQueryInput
from intergrax.tools.providers.database.handlers import (
    DATABASE_PROFILE_STORE_NOT_TENANT_BOUND,
    DatabaseExecuteHandler,
    DatabaseQueryHandler,
)
from intergrax.tools.providers.document.contracts import DocumentParseInput, DocumentParsePreviewInput
from intergrax.tools.providers.document.handlers import DocumentParseHandler, DocumentParsePreviewHandler
from intergrax.tools.providers.graph.contracts import GraphGetNodeInput, GraphRunQueryInput
from intergrax.tools.providers.graph.handlers import (
    GRAPH_QUERY_SHARED_WITH_GRAPH_RAG,
    GraphGetNodeHandler,
    GraphRunQueryHandler,
)
from intergrax.tools.providers.rag.run_tenant import (
    RAG_RUN_TENANT_MISMATCH,
    RAG_RUN_TENANT_MISSING,
    RAG_STORE_TENANT_UNBOUND,
    RagRunTenantRefusedError,
)
from intergrax.tools.providers.records.bundle import register_records_tools
from intergrax.tools.providers.records.contracts import RecordsGetInput, RecordsPutInput
from intergrax.tools.providers.records.handlers import RecordsGetHandler, RecordsPutHandler
from intergrax.tools.providers.vector_store.contracts import (
    VectorStoreCountInput,
    VectorStoreDeleteInput,
    VectorStoreHealthInput,
    VectorStoreListCollectionsInput,
)
from intergrax.tools.providers.vector_store.handlers import (
    VectorStoreCountHandler,
    VectorStoreDeleteHandler,
    VectorStoreHealthHandler,
    VectorStoreListCollectionsHandler,
)
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _request(params: BaseModel, run_tenant: str | None) -> ToolExecutionRequest:
    return ToolExecutionRequest(
        run_id="run-a", step_id="step/1", tool_id="t.tool", input=params, run_tenant_id=run_tenant
    )


def _records_registry(*, wired_tenant: str, store: MagicMock) -> ToolRegistry:
    registry = ToolRegistry()
    register_records_tools(registry, ToolWiringContext(document_store=store, tenant_id=wired_tenant))
    return registry


def _invoke_records_get(*, wired_tenant: str, run_tenant: str, store: MagicMock, registry: ToolRegistry | None = None):
    registry = registry or _records_registry(wired_tenant=wired_tenant, store=store)
    invoker = RuntimeToolInvoker(registry=registry, executor=RegistryToolExecutor(registry))
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="tenant-gate-test").model_copy(
        update={
            "policy_rules": PolicyRulesProfile(
                inline_rules=[
                    {
                        "rule_id": "tenant_gate_test.allow",
                        "handler_id": "deny_tool",
                        "resource_kind": "tool",
                        "resource_id": "records.get",
                        "action": "allow",
                    }
                ],
                policy_enforcement_mode="enforce",
            )
        }
    )
    state = build_runtime_state_for_tests(run_id="tenant_gate")
    state = replace(
        state,
        context=replace(
            state.context, config=replace(state.context.config, policy_bundle=wire_policy_bundle(environment))
        ),
        request=replace(state.request, tenant_id=run_tenant),
    )
    request = ToolExecutionRequest(
        run_id="tenant_gate",
        step_id="step/1",
        tool_id="records.get",
        input=RecordsGetInput(partition_key="p", row_key="r"),
    )
    with canonical_governed_execution_scope(
        "tenant_gate", governance_tenant_id=run_tenant, governance_principal_id="test-user"
    ):
        return invoker.invoke(state=state, agent_id="agent", request=request)


def test_invoker_refuses_a_run_of_another_tenant_than_the_wiring() -> None:
    store = MagicMock()

    with pytest.raises(ToolHostTenantViolationError) as refused:
        _invoke_records_get(wired_tenant="tenant-a", run_tenant="tenant-b", store=store)

    assert refused.value.reason == TOOL_HOST_TENANT_MISMATCH
    assert store.mock_calls == []


def test_invoker_admits_a_run_of_the_wiring_tenant() -> None:
    store = MagicMock()
    store.get.return_value = None

    result = _invoke_records_get(wired_tenant="tenant-a", run_tenant="tenant-a", store=store)

    assert result.success is True
    store.get.assert_called_once()


def test_invoker_refuses_a_foreign_run_of_an_application_owned_tool_without_wiring_context() -> None:
    contract = _records_registry(wired_tenant="tenant-a", store=MagicMock()).get("records.get").contract
    handler = MagicMock()
    application_registry = ToolRegistry()
    application_registry.register(contract, handler)
    merged = merge_application_owned_tool_registry(
        catalog_registry=ToolRegistry(),
        application_registry=application_registry,
        declared_tool_ids=frozenset({"records.get"}),
        wiring_tenant_id="tenant-a",
    )

    with pytest.raises(ToolHostTenantViolationError) as refused:
        _invoke_records_get(wired_tenant="tenant-a", run_tenant="tenant-b", store=MagicMock(), registry=merged)

    assert refused.value.reason == TOOL_HOST_TENANT_MISMATCH
    handler.execute.assert_not_called()


def test_invoker_refuses_a_foreign_run_on_the_redrive_attempt_path() -> None:
    # A redrive reaches ``_execute_once`` without the attempt authorization of ``invoke``.
    store = MagicMock()
    registry = _records_registry(wired_tenant="tenant-a", store=store)
    invoker = RuntimeToolInvoker(registry=registry, executor=RegistryToolExecutor(registry))
    state = build_runtime_state_for_tests(run_id="tenant_gate")
    state = replace(state, request=replace(state.request, tenant_id="tenant-b"))
    request = ToolExecutionRequest(
        run_id="tenant_gate",
        step_id="step/1",
        tool_id="records.get",
        input=RecordsGetInput(partition_key="p", row_key="r"),
    )

    with (
        canonical_governed_execution_scope("tenant_gate"),
        pytest.raises(ToolHostTenantViolationError) as refused,
    ):
        invoker._execute_once(state, "agent", registry.get("records.get").contract, request)

    assert refused.value.reason == TOOL_HOST_TENANT_MISMATCH
    assert store.mock_calls == []


def test_records_are_partitioned_by_run_tenant_on_a_tenantless_host() -> None:
    ctx = ToolWiringContext(document_store=create_reference_in_memory_document_store())
    put = RecordsPutInput(partition_key="p", row_key="r", data={"owner": "a"})
    get = RecordsGetInput(partition_key="p", row_key="r")

    with pytest.raises(RunTenantRefusedError, match=RUN_TENANT_MISSING):
        RecordsPutHandler(ctx).execute(_request(put, None))
    RecordsPutHandler(ctx).execute(_request(put, "tenant-a"))

    assert RecordsGetHandler(ctx).execute(_request(get, "tenant-b")).found is False
    assert RecordsGetHandler(ctx).execute(_request(get, "tenant-a")).found is True


@pytest.mark.parametrize(
    "handler_type,params",
    [
        (VectorStoreCountHandler, VectorStoreCountInput(tenant_id="tenant-a")),
        (VectorStoreDeleteHandler, VectorStoreDeleteInput(tenant_id="tenant-a", document_ids=["d"])),
        (VectorStoreListCollectionsHandler, VectorStoreListCollectionsInput(tenant_id="tenant-a")),
        (VectorStoreHealthHandler, VectorStoreHealthInput(tenant_id="tenant-a")),
    ],
)
def test_vector_store_tools_refuse_another_tenant(handler_type: type, params: BaseModel) -> None:
    own_store = MagicMock(wraps=VectorstoreManager(InMemoryVectorStore(tenant_id="tenant-a")))
    own_store.bound_scope = VectorstoreManager(InMemoryVectorStore(tenant_id="tenant-a")).bound_scope
    handler = handler_type(ToolWiringContext(vectorstore_manager=own_store))

    for run_tenant, reason in ((None, RAG_RUN_TENANT_MISSING), ("tenant-b", RAG_RUN_TENANT_MISMATCH)):
        with pytest.raises(RagRunTenantRefusedError, match=reason):
            handler.execute(_request(params, run_tenant))
    foreign_input = params.model_copy(update={"tenant_id": "tenant-b"})
    with pytest.raises(RagRunTenantRefusedError, match=RAG_RUN_TENANT_MISMATCH):
        handler.execute(_request(foreign_input, "tenant-a"))
    assert own_store.mock_calls == []

    assert handler.execute(_request(params, "tenant-a")).used is True


@pytest.mark.parametrize(
    "handler_type,params",
    [
        (VectorStoreCountHandler, VectorStoreCountInput(tenant_id="tenant-a")),
        (VectorStoreDeleteHandler, VectorStoreDeleteInput(tenant_id="tenant-a", document_ids=["d"])),
        (VectorStoreListCollectionsHandler, VectorStoreListCollectionsInput(tenant_id="tenant-a")),
        (VectorStoreHealthHandler, VectorStoreHealthInput(tenant_id="tenant-a")),
    ],
)
def test_vector_store_tools_refuse_an_unbound_or_missing_wired_store(handler_type: type, params: BaseModel) -> None:
    unbound_store = MagicMock(spec=["count", "delete"])
    for store in (None, unbound_store):
        handler = handler_type(ToolWiringContext(vectorstore_manager=store))
        with pytest.raises(RagRunTenantRefusedError, match=RAG_STORE_TENANT_UNBOUND):
            handler.execute(_request(params, "tenant-a"))

    assert unbound_store.mock_calls == []


@pytest.mark.parametrize(
    "handler_type,params",
    [
        (DatabaseQueryHandler, DatabaseQueryInput(sql="SELECT 1")),
        (DatabaseExecuteHandler, DatabaseExecuteInput(sql="DELETE FROM t")),
    ],
)
def test_raw_sql_refuses_the_profile_store(handler_type: type, params: BaseModel) -> None:
    store = MagicMock()
    handler = handler_type(ToolWiringContext(relational_store_execution=RelationalStoreExecutionAdapter(store)))

    with pytest.raises(RunTenantRefusedError, match=DATABASE_PROFILE_STORE_NOT_TENANT_BOUND):
        handler.execute(_request(params, "tenant-a"))
    assert store.mock_calls == []

    port = MagicMock()
    port.query.return_value = SimpleNamespace(rows=[], row_count=0, truncated=False, limit_reason="")
    handler_type(ToolWiringContext(relational_store_execution=port)).execute(_request(params, "tenant-a"))
    assert len(port.mock_calls) == 1


def test_graph_node_of_another_tenant_is_refused() -> None:
    graph = MagicMock()
    graph.get_node.return_value = SimpleNamespace(id="n", labels=[], properties={"tenant_id": "tenant-a"})
    handler = GraphGetNodeHandler(ToolWiringContext(graph_store=graph))
    params = GraphGetNodeInput(node_id="n")

    for run_tenant, reason in ((None, RUN_TENANT_MISSING), ("tenant-b", RUN_TENANT_MISMATCH)):
        with pytest.raises(RunTenantRefusedError, match=reason):
            handler.execute(_request(params, run_tenant))

    assert handler.execute(_request(params, "tenant-a")).found is True


def test_raw_cypher_is_refused_on_the_graph_rag_store() -> None:
    graph = MagicMock()
    graph.run_query.return_value = SimpleNamespace(records=[], summary="")
    params = GraphRunQueryInput(statement="MATCH (n) RETURN n")
    shared = ToolWiringContext(graph_store=graph, rag_profile=SimpleNamespace(graph_rag_enabled=True))

    with pytest.raises(RunTenantRefusedError, match=GRAPH_QUERY_SHARED_WITH_GRAPH_RAG):
        GraphRunQueryHandler(shared).execute(_request(params, "tenant-a"))
    assert graph.mock_calls == []

    GraphRunQueryHandler(ToolWiringContext(graph_store=graph)).execute(_request(params, "tenant-a"))
    graph.run_query.assert_called_once()


class _Parser(DocumentParser):
    def __init__(self) -> None:
        self.parsed: list[str] = []

    def parser_id(self) -> str:
        return "fake"

    def is_available(self) -> bool:
        return True

    def parse_file(self, source_path: str) -> list[ParsedDocumentFragment]:
        self.parsed.append(source_path)
        return [ParsedDocumentFragment(text="t", metadata={})]


@pytest.mark.parametrize(
    "handler_type,input_type",
    [(DocumentParseHandler, DocumentParseInput), (DocumentParsePreviewHandler, DocumentParsePreviewInput)],
)
def test_document_parse_is_confined_to_the_read_allowlist(tmp_path: Path, handler_type: type, input_type: type) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    parser = _Parser()
    handler = handler_type(ToolWiringContext(document_parser=parser, read_allowlist_roots=frozenset({str(allowed)})))
    outside = input_type(source_path=str(tmp_path / "other-tenant.txt"))

    with pytest.raises(RuntimeError, match="path_not_in_allowlist"):
        handler.execute(_request(outside, "tenant-a"))
    with pytest.raises(RuntimeError, match="read_allowlist_not_configured"):
        handler_type(ToolWiringContext(document_parser=parser)).execute(_request(outside, "tenant-a"))
    assert parser.parsed == []

    handler.execute(_request(input_type(source_path=str(allowed / "a.txt")), "tenant-a"))
    assert parser.parsed == [str((allowed / "a.txt").resolve())]


def test_ephemeral_tools_are_listed_for_an_owned_craft_only(tmp_path: Path) -> None:
    store = EphemeralToolRegistryStore()
    store.for_craft("craft-foreign-p353").register("ephemeral.foreign")
    store.for_craft("craft-own-p353").register("ephemeral.own")
    ctx = ToolWiringContext(
        sandbox_session=SandboxSession.create(tmp_path, tenant_id="tenant-a", task_id="task-1"),
        run_tenant_id="tenant-a",
        extras={"codecraft_ephemeral_registry": store},
    )

    with canonical_governed_execution_scope(
        "craft_run", governance_tenant_id="tenant-a", governance_principal_id="test-user"
    ):
        get_session_manager(ctx).open(
            goal="g", ownership=resolve_codecraft_ownership(ctx), mode="supervised", craft_id="craft-own-p353"
        )

        def listed(craft_id: str) -> list[str]:
            params = CodeCraftListEphemeralToolsInput(craft_id=craft_id, tenant_id="tenant-a", task_id="task-1")
            return codecraft_list_ephemeral_tools(ctx, params).tool_ids

        assert listed("craft-foreign-p353") == []
        assert listed("craft-own-p353") == ["ephemeral.own"]
