# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""AFS-W7-05-P336 (DF-250): a RAG tool tenant is the run tenant, never the argument."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.integrations.providers.vector_store.inmemory.rag_store import InMemoryVectorStore
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.knowledge.contracts.document import KnowledgeDocument
from intergrax.rag.profiles.rag_profile import RagProfile
from intergrax.rag.vectorstore.contracts.native_vectorstore import VectorStoreRecord, VectorStoreScope
from intergrax.rag.vectorstore.vectorstore_manager import VectorstoreManager
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.rag.bundle import register_rag_tools
from intergrax.tools.providers.rag.contracts import RagRetrieveInput
from intergrax.tools.providers.rag.graph_maintenance_contracts import RagScheduleGraphMaintenanceJobInput
from intergrax.tools.providers.rag.graph_maintenance_handler import RagScheduleGraphMaintenanceJobHandler
from intergrax.tools.providers.rag.handler import RagRetrieveHandler
from intergrax.tools.providers.rag.index_lifecycle_contracts import (
    RagCheckIndexStatusInput,
    RagGetDocumentInput,
    RagListDocumentsInput,
    RagPurgeCollectionInput,
    RagSearchByMetadataInput,
)
from intergrax.tools.providers.rag.index_lifecycle_handler import (
    RagCheckIndexStatusHandler,
    RagGetDocumentHandler,
    RagListDocumentsHandler,
    RagPurgeCollectionHandler,
    RagSearchByMetadataHandler,
)
from intergrax.tools.providers.rag.ingest_contracts import RagIngestInput, RagScheduleIngestJobInput
from intergrax.tools.providers.rag.ingest_handler import RagIngestHandler
from intergrax.tools.providers.rag.ingest_job_handler import RagScheduleIngestJobHandler
from intergrax.tools.providers.rag.lifecycle_contracts import (
    RagDeleteDocumentsInput,
    RagDescribeCollectionInput,
)
from intergrax.tools.providers.rag.lifecycle_handler import (
    RagDeleteDocumentsHandler,
    RagDescribeCollectionHandler,
)
from intergrax.tools.providers.rag.list_collections_contracts import RagListCollectionsInput
from intergrax.tools.providers.rag.list_collections_handler import RagListCollectionsHandler
from intergrax.tools.providers.rag.preview_handler import RagPreviewRetrievalHandler
from intergrax.tools.providers.rag.run_tenant import (
    RAG_RUN_TENANT_MISMATCH,
    RAG_RUN_TENANT_MISSING,
    RAG_STORE_TENANT_UNBOUND,
    RagRunTenantRefusedError,
)
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_PROFILE = RagProfile(
    enable_rerank=False,
    route_mode="off",
    retriever_id="vector_similarity",
    graph_rag_enabled=True,
)


class _Embeddings:
    def embed_one(self, text: str, *args: Any, **kwargs: Any) -> list[float]:
        return [1.0, 0.0]

    def embed_texts(self, texts: list[str], *args: Any, **kwargs: Any) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def _manager(tenant: str) -> VectorstoreManager:
    manager = VectorstoreManager(InMemoryVectorStore(tenant_id=tenant))
    document = KnowledgeDocument.model_validate(
        {
            "schema_version": 1,
            "identity": {"document_id": f"d-{tenant}", "root_document_id": f"d-{tenant}"},
            "scope": {"tenant_id": tenant},
            "content": f"SECRET OF {tenant}",
            "provenance": {"source_kind": "test", "source_id": tenant},
        }
    )
    manager.add_records(
        [VectorStoreRecord(document=document, embedding=[1.0, 0.0], vector_id=f"v-{tenant}")],
        scope=VectorStoreScope(tenant_id=tenant),
    )
    return manager


class _Splitter:
    def split_documents(self, docs: list[Any], **_: Any) -> list[Any]:
        return docs


def _two_tenant_ctx(wired: str = "tenant-a") -> ToolWiringContext:
    """Probe scenario: integration profile wired, two tenants in the vector backend."""
    managers = {tenant: _manager(tenant) for tenant in ("tenant-a", "tenant-b")}
    return ToolWiringContext(
        vectorstore_manager=managers[wired],
        embedding_manager=_Embeddings(),
        integration_profile=IntegrationProfile(vector_store="inmemory"),
        rag_profile=_PROFILE,
        extras={"tenant_vectorstore_managers": managers, "documents_splitter": _Splitter()},
    )


def _request(params: BaseModel, run_tenant: str | None) -> ToolExecutionRequest[BaseModel]:
    return ToolExecutionRequest(
        run_id="run-1",
        step_id="step/1",
        tool_id="rag.test",
        input=params,
        run_tenant_id=run_tenant,
    )


def _texts(output: Any) -> list[str]:
    return [chunk.text for chunk in output.chunks]


@pytest.mark.parametrize("handler", [RagRetrieveHandler, RagPreviewRetrievalHandler])
def test_retrieval_reads_only_the_run_tenant(handler: type) -> None:
    tool = handler(_two_tenant_ctx())
    for argument in (None, "tenant-a"):
        output = tool.execute(_request(RagRetrieveInput(query="secret", tenant_id=argument), "tenant-a"))
        assert _texts(output) == ["SECRET OF tenant-a"]


@pytest.mark.parametrize("handler", [RagRetrieveHandler, RagPreviewRetrievalHandler])
def test_retrieval_omitted_argument_uses_run_tenant_not_wired_tenant(handler: type) -> None:
    tool = handler(_two_tenant_ctx(wired="tenant-a"))
    output = tool.execute(_request(RagRetrieveInput(query="secret"), "tenant-b"))
    assert _texts(output) == ["SECRET OF tenant-b"]


_REFUSED_CASES = [
    (RagRetrieveHandler, RagRetrieveInput(query="secret", tenant_id="tenant-b")),
    (RagPreviewRetrievalHandler, RagRetrieveInput(query="secret", tenant_id="tenant-b")),
    (RagIngestHandler, RagIngestInput(source_path=__file__, tenant_id="tenant-b")),
    (RagIngestHandler, RagIngestInput(source_path=__file__, metadata={"tenant_id": "tenant-b"})),
    (RagScheduleIngestJobHandler, RagScheduleIngestJobInput(source_path=__file__, tenant_id="tenant-b")),
    (
        RagScheduleIngestJobHandler,
        RagScheduleIngestJobInput(source_path=__file__, metadata={"tenant_id": "tenant-b"}),
    ),
    (RagScheduleGraphMaintenanceJobHandler, RagScheduleGraphMaintenanceJobInput(tenant_id="tenant-b")),
    (RagSearchByMetadataHandler, RagSearchByMetadataInput(filters={"source": "x"}, tenant_id="tenant-b")),
    (RagSearchByMetadataHandler, RagSearchByMetadataInput(filters={"tenant_id": "tenant-b"})),
    (RagPurgeCollectionHandler, RagPurgeCollectionInput(dry_run=False, tenant_id="tenant-b")),
]


@pytest.mark.parametrize(("handler", "params"), _REFUSED_CASES)
def test_argument_tenant_other_than_run_tenant_is_refused_without_backend_access(
    handler: type,
    params: BaseModel,
) -> None:
    backend = MagicMock()
    ctx = ToolWiringContext(
        vectorstore_manager=backend,
        embedding_manager=backend,
        workflow_orchestrator=backend,
        integration_profile=backend,
        rag_profile=_PROFILE,
    )
    with pytest.raises(RagRunTenantRefusedError) as refused:
        handler(ctx).execute(_request(params, "tenant-a"))
    assert refused.value.reason == RAG_RUN_TENANT_MISMATCH
    assert backend.mock_calls == []


@pytest.mark.parametrize(("handler", "params"), _REFUSED_CASES)
def test_missing_run_tenant_is_refused_without_backend_access(handler: type, params: BaseModel) -> None:
    backend = MagicMock()
    ctx = ToolWiringContext(vectorstore_manager=backend, workflow_orchestrator=backend)
    with pytest.raises(RagRunTenantRefusedError) as refused:
        handler(ctx).execute(_request(params, None))
    assert refused.value.reason == RAG_RUN_TENANT_MISSING
    assert backend.mock_calls == []


@pytest.mark.parametrize("argument", [None, "tenant-a"])
def test_ingest_writes_under_the_run_tenant(tmp_path: Path, argument: str | None) -> None:
    source = tmp_path / "note.txt"
    source.write_text("fresh note", encoding="utf-8")
    ctx = _two_tenant_ctx()
    managers = ctx.extras["tenant_vectorstore_managers"]

    output = RagIngestHandler(ctx).execute(
        _request(RagIngestInput(source_path=str(source), tenant_id=argument), "tenant-a")
    )

    assert output.used is True, output.reason
    assert managers["tenant-a"].count() > 1
    assert managers["tenant-b"].count() == 1


def test_ingest_without_profile_refuses_a_store_of_another_tenant(tmp_path: Path) -> None:
    source = tmp_path / "note.txt"
    source.write_text("fresh note", encoding="utf-8")
    manager = _manager("tenant-b")
    ctx = ToolWiringContext(vectorstore_manager=manager, embedding_manager=_Embeddings())

    output = RagIngestHandler(ctx).execute(_request(RagIngestInput(source_path=str(source)), "tenant-a"))

    assert (output.used, output.reason) == (False, "tenant_scope_conflict")
    assert manager.count() == 1


@pytest.mark.parametrize("argument", [None, "tenant-a"])
def test_job_scheduling_passes_the_run_tenant(argument: str | None) -> None:
    for handler, params in (
        (RagScheduleIngestJobHandler, RagScheduleIngestJobInput(source_path=__file__, tenant_id=argument)),
        (RagScheduleGraphMaintenanceJobHandler, RagScheduleGraphMaintenanceJobInput(tenant_id=argument)),
    ):
        backend = MagicMock()
        backend.list_runs.return_value = []
        backend.trigger_run.return_value = MagicMock(run_id="r", status="queued", url="")
        ctx = ToolWiringContext(workflow_orchestrator=backend, rag_profile=_PROFILE)

        handler(ctx).execute(_request(params, "tenant-a"))

        assert backend.trigger_run.call_args.kwargs["parameters"]["tenant_id"] == "tenant-a"


@pytest.mark.parametrize("argument", ["", "tenant-a"])
def test_search_and_purge_use_the_run_tenant(argument: str) -> None:
    ctx = _two_tenant_ctx()
    found = RagSearchByMetadataHandler(ctx).execute(
        _request(RagSearchByMetadataInput(filters={"tenant_id": "tenant-a"}, tenant_id=argument), "tenant-a")
    )
    assert [match.document_id for match in found.matches] == ["v-tenant-a"]

    purged = RagPurgeCollectionHandler(ctx).execute(
        _request(RagPurgeCollectionInput(dry_run=True, tenant_id=argument), "tenant-a")
    )
    assert (purged.used, purged.tenant_id, purged.would_delete) == (True, "tenant-a", 1)


@pytest.mark.parametrize(("argument", "allowed"), [("tenant-b", False), (None, True)])
def test_probe_scenario_through_the_runtime_invoker(argument: str | None, allowed: bool) -> None:
    """End to end from ``RuntimeToolInvoker``, which sets the run tenant from the run state."""
    run_seed = f"rag-run-tenant-{argument}"
    state = build_runtime_state_for_tests(run_id=run_seed)
    run_tenant = state.tenant_id
    managers = {tenant: _manager(tenant) for tenant in (run_tenant, "tenant-b")}
    ctx = ToolWiringContext(
        vectorstore_manager=managers[run_tenant],
        embedding_manager=_Embeddings(),
        integration_profile=IntegrationProfile(vector_store="inmemory"),
        rag_profile=_PROFILE,
        extras={"tenant_vectorstore_managers": managers},
    )
    registry = ToolRegistry()
    register_rag_tools(registry, ctx)
    invoker = RuntimeToolInvoker(registry=registry, executor=RegistryToolExecutor(registry))
    request = ToolExecutionRequest(
        run_id=str(state.run_id),
        step_id="step/1",
        tool_id="rag.retrieve",
        input=RagRetrieveInput(query="secret", tenant_id=argument),
    )

    with canonical_governed_execution_scope(run_seed):
        result = invoker.invoke(state=state, agent_id="agent", request=request)

    assert result.success is allowed
    if allowed:
        assert _texts(result.output) == [f"SECRET OF {run_tenant}"]
    else:
        assert "SECRET OF tenant-b" not in repr(result)
        assert RAG_RUN_TENANT_MISMATCH in repr(result)


_WIRED_STORE_CASES = [
    (RagListDocumentsHandler, RagListDocumentsInput()),
    (RagGetDocumentHandler, RagGetDocumentInput(document_id="v-tenant-a")),
    (RagCheckIndexStatusHandler, RagCheckIndexStatusInput()),
    (RagDeleteDocumentsHandler, RagDeleteDocumentsInput(document_ids=["v-tenant-a"])),
    (RagDescribeCollectionHandler, RagDescribeCollectionInput()),
    (RagListCollectionsHandler, RagListCollectionsInput()),
]


@pytest.mark.parametrize(("handler", "params"), _WIRED_STORE_CASES)
@pytest.mark.parametrize(
    ("run_tenant", "reason"),
    [("tenant-b", RAG_RUN_TENANT_MISMATCH), (None, RAG_RUN_TENANT_MISSING)],
)
def test_wired_store_of_another_tenant_is_not_touched(
    handler: type,
    params: BaseModel,
    run_tenant: str | None,
    reason: str,
) -> None:
    manager = MagicMock()
    manager.bound_scope = VectorStoreScope(tenant_id="tenant-a")
    graph = MagicMock()
    ctx = ToolWiringContext(vectorstore_manager=manager, rag_graph_store=graph)

    with pytest.raises(RagRunTenantRefusedError) as refused:
        handler(ctx).execute(_request(params, run_tenant))

    assert refused.value.reason == reason
    assert manager.mock_calls == []
    assert graph.mock_calls == []


@pytest.mark.parametrize(("handler", "params"), _WIRED_STORE_CASES)
def test_store_without_a_bound_tenant_is_refused(handler: type, params: BaseModel) -> None:
    manager = MagicMock()
    manager.bound_scope = None

    with pytest.raises(RagRunTenantRefusedError) as refused:
        handler(ToolWiringContext(vectorstore_manager=manager)).execute(_request(params, "tenant-a"))

    assert refused.value.reason == RAG_STORE_TENANT_UNBOUND
    assert manager.mock_calls == []


def test_matching_run_tenant_reads_and_deletes_its_wired_store() -> None:
    manager = _manager("tenant-a")
    graph = MagicMock()
    graph.unlink_chunks.return_value = 0
    ctx = ToolWiringContext(vectorstore_manager=manager, rag_graph_store=graph)

    found = RagGetDocumentHandler(ctx).execute(_request(RagGetDocumentInput(document_id="v-tenant-a"), "tenant-a"))
    assert (found.used, found.text) == (True, "SECRET OF tenant-a")

    deleted = RagDeleteDocumentsHandler(ctx).execute(
        _request(RagDeleteDocumentsInput(document_ids=["v-tenant-a"]), "tenant-a")
    )
    assert (deleted.used, manager.count()) == (True, 0)
    graph.unlink_chunks.assert_called_once_with(["v-tenant-a"])


class _Orchestrator:
    def __init__(self) -> None:
        self.runs: list[MagicMock] = []

    def list_runs(self, *, workflow_id: str, limit: int) -> list[MagicMock]:
        return list(self.runs)

    def trigger_run(self, workflow_id: str, *, parameters: dict[str, str]) -> MagicMock:
        run_id = f"run-{len(self.runs) + 1}"
        self.runs.append(
            MagicMock(
                run_id=run_id,
                status="running",
                metadata={"idempotency_key": parameters["idempotency_key"]},
            )
        )
        return MagicMock(run_id=run_id, status="queued", url="")

    def poll_status(self, run_id: str) -> MagicMock:
        return MagicMock(status="running", logs_uri="")


@pytest.mark.parametrize(
    ("handler", "params", "key"),
    [
        (RagScheduleIngestJobHandler, RagScheduleIngestJobInput(source_path=__file__), "nightly"),
        (
            RagScheduleGraphMaintenanceJobHandler,
            RagScheduleGraphMaintenanceJobInput(),
            "graph-maint:orphan_prune:tenant-a:default",
        ),
    ],
)
@pytest.mark.parametrize("first", ["tenant-a", "tenant-b"])
def test_explicit_job_key_never_matches_a_run_of_another_tenant(
    handler: type,
    params: BaseModel,
    key: str,
    first: str,
) -> None:
    second = "tenant-b" if first == "tenant-a" else "tenant-a"
    tool = handler(ToolWiringContext(workflow_orchestrator=_Orchestrator(), rag_profile=_PROFILE))
    keyed = params.model_copy(update={"idempotency_key": key})

    owned = tool.execute(_request(keyed, first))
    other = tool.execute(_request(keyed, second))
    repeated = tool.execute(_request(keyed, first))

    assert (other.reason, other.run_id != owned.run_id) == ("scheduled", True)
    assert (repeated.reason, repeated.run_id) == ("idempotent_reuse", owned.run_id)


def test_default_graph_job_of_one_tenant_cannot_be_taken_by_an_explicit_key() -> None:
    tool = RagScheduleGraphMaintenanceJobHandler(
        ToolWiringContext(workflow_orchestrator=_Orchestrator(), rag_profile=_PROFILE)
    )
    owned = tool.execute(_request(RagScheduleGraphMaintenanceJobInput(), "tenant-a"))

    other = tool.execute(
        _request(
            RagScheduleGraphMaintenanceJobInput(idempotency_key=owned.idempotency_key),
            "tenant-b",
        )
    )

    assert (other.reason, other.run_id != owned.run_id) == ("scheduled", True)
