# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""IIS HW-I: store-selected catalog tools and ingest sources are confined to the run."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.rag.vectorstore.contracts.native_vectorstore import VectorStoreScope
from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.memory import contracts as memory_contracts
from intergrax.tools.providers.rag import (
    index_lifecycle_handler,
    index_lifecycle_service,
    ingest_handler,
    ingest_job_handler,
    ingest_job_service,
    ingest_service,
    lifecycle_handler,
    lifecycle_service,
    list_collections_handler,
    list_collections_service,
)
from intergrax.tools.providers.rag.index_lifecycle_contracts import (
    RagCheckIndexStatusInput,
    RagGetDocumentInput,
    RagListDocumentsInput,
)
from intergrax.tools.providers.rag.ingest_contracts import RagIngestInput, RagScheduleIngestJobInput
from intergrax.tools.providers.rag.lifecycle_contracts import (
    RagDeleteDocumentsInput,
    RagDescribeCollectionInput,
)
from intergrax.tools.providers.rag.list_collections_contracts import RagListCollectionsInput
from intergrax.tools.providers.rag.run_tenant import RagRunTenantRefusedError
from intergrax.tools.providers.vector_store import handlers as vector_handlers
from intergrax.tools.providers.vector_store import service as vector_service
from intergrax.tools.providers.vector_store.contracts import (
    VectorStoreCountInput,
    VectorStoreDeleteInput,
    VectorStoreHealthInput,
    VectorStoreListCollectionsInput,
)
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel

pytestmark = pytest.mark.unit

_RUN_TENANT = "t1"
_OTHER_TENANT = "t2"


class _ScopedStore:
    def __init__(self, tenant_id: str) -> None:
        self.bound_scope = VectorStoreScope(tenant_id=tenant_id)


class _UnscopedStore:
    bound_scope = None


# (handler, service module, in-process port behind the store check, input)
_CASES: list[tuple[type[ServiceToolHandler], ModuleType, str, BaseModel]] = [
    (
        index_lifecycle_handler.RagListDocumentsHandler,
        index_lifecycle_service,
        "perform_rag_list_documents",
        RagListDocumentsInput(),
    ),
    (
        index_lifecycle_handler.RagGetDocumentHandler,
        index_lifecycle_service,
        "perform_rag_get_document",
        RagGetDocumentInput(document_id="d"),
    ),
    (
        index_lifecycle_handler.RagCheckIndexStatusHandler,
        index_lifecycle_service,
        "perform_rag_check_index_status",
        RagCheckIndexStatusInput(),
    ),
    (
        lifecycle_handler.RagDeleteDocumentsHandler,
        lifecycle_service,
        "perform_rag_delete_documents",
        RagDeleteDocumentsInput(document_ids=["d"]),
    ),
    (
        lifecycle_handler.RagDescribeCollectionHandler,
        lifecycle_service,
        "perform_rag_describe_collection",
        RagDescribeCollectionInput(),
    ),
    (
        list_collections_handler.RagListCollectionsHandler,
        list_collections_service,
        "perform_rag_list_collections",
        RagListCollectionsInput(),
    ),
    (
        vector_handlers.VectorStoreCountHandler,
        vector_service,
        "vector_store_count",
        VectorStoreCountInput(tenant_id=_RUN_TENANT),
    ),
    (
        vector_handlers.VectorStoreDeleteHandler,
        vector_service,
        "vector_store_delete",
        VectorStoreDeleteInput(tenant_id=_RUN_TENANT, document_ids=["d"]),
    ),
    (
        vector_handlers.VectorStoreListCollectionsHandler,
        vector_service,
        "vector_store_list_collections",
        VectorStoreListCollectionsInput(tenant_id=_RUN_TENANT),
    ),
    (
        vector_handlers.VectorStoreHealthHandler,
        vector_service,
        "vector_store_health",
        VectorStoreHealthInput(tenant_id=_RUN_TENANT),
    ),
]


def _execute(
    handler_cls: type[ServiceToolHandler],
    params: BaseModel,
    ctx: ToolWiringContext,
    *,
    run_tenant_id: str | None = _RUN_TENANT,
) -> Any:
    request = ToolExecutionRequest(
        run_id="run-1",
        step_id="step-1",
        tool_id="tool",
        input=params,
        run_tenant_id=run_tenant_id,
    )
    return handler_cls(ctx).execute(request)


def _spy(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, port: str, handler_cls: type[ServiceToolHandler]
) -> MagicMock:
    spy = MagicMock()
    # A handler whose service is the port itself holds its own reference to it.
    if handler_cls.__dict__.get("_service") is getattr(module, port):
        monkeypatch.setattr(handler_cls, "_service", spy)
    monkeypatch.setattr(module, port, spy)
    return spy


@pytest.mark.parametrize(("handler_cls", "module", "port", "params"), _CASES)
@pytest.mark.parametrize("store", [_ScopedStore(_OTHER_TENANT), _UnscopedStore()], ids=["foreign", "unscoped"])
def test_store_outside_the_run_tenant_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    store: object,
    handler_cls: type[ServiceToolHandler],
    module: ModuleType,
    port: str,
    params: BaseModel,
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)
    with pytest.raises(RagRunTenantRefusedError):
        _execute(handler_cls, params, ToolWiringContext(vectorstore_manager=store))
    spy.assert_not_called()


@pytest.mark.parametrize(("handler_cls", "module", "port", "params"), _CASES)
def test_missing_run_tenant_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    handler_cls: type[ServiceToolHandler],
    module: ModuleType,
    port: str,
    params: BaseModel,
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)
    ctx = ToolWiringContext(vectorstore_manager=_ScopedStore(_RUN_TENANT))
    with pytest.raises(RagRunTenantRefusedError):
        _execute(handler_cls, params, ctx, run_tenant_id=None)
    spy.assert_not_called()


@pytest.mark.parametrize(("handler_cls", "module", "port", "params"), _CASES)
def test_store_of_the_run_tenant_reaches_the_port(
    monkeypatch: pytest.MonkeyPatch,
    handler_cls: type[ServiceToolHandler],
    module: ModuleType,
    port: str,
    params: BaseModel,
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)
    out = _execute(handler_cls, params, ToolWiringContext(vectorstore_manager=_ScopedStore(_RUN_TENANT)))
    assert out is spy.return_value


def test_vector_store_input_cannot_name_another_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _spy(monkeypatch, vector_service, "vector_store_count", vector_handlers.VectorStoreCountHandler)
    ctx = ToolWiringContext(vectorstore_manager=_ScopedStore(_RUN_TENANT))
    with pytest.raises(RagRunTenantRefusedError):
        _execute(vector_handlers.VectorStoreCountHandler, VectorStoreCountInput(tenant_id=_OTHER_TENANT), ctx)
    spy.assert_not_called()


# (handler, service module, in-process port, input for a given source path)
_SOURCE_CASES: list[tuple[type[ServiceToolHandler], ModuleType, str, Any]] = [
    (
        ingest_handler.RagIngestHandler,
        ingest_service,
        "perform_rag_ingest",
        lambda path: RagIngestInput(source_path=path),
    ),
    (
        ingest_job_handler.RagScheduleIngestJobHandler,
        ingest_job_service,
        "perform_rag_schedule_ingest_job",
        lambda path: RagScheduleIngestJobInput(source_path=path),
    ),
]


def _ingest_ctx(roots: frozenset[str] | None) -> ToolWiringContext:
    return ToolWiringContext(
        read_allowlist_roots=roots,
        extras={"request_identity": RequestIdentity(tenant_id=_RUN_TENANT, user_id="u1")},
    )


@pytest.mark.parametrize(("handler_cls", "module", "port", "build"), _SOURCE_CASES)
@pytest.mark.parametrize("source", ["outside", "traversal", "relative"])
def test_source_outside_the_read_allowlist_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: str,
    handler_cls: type[ServiceToolHandler],
    module: ModuleType,
    port: str,
    build: Any,
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)
    root = tmp_path / "allowed"
    root.mkdir()
    paths = {
        "outside": str(tmp_path / "secret.txt"),
        "traversal": str(root / ".." / "secret.txt"),
        "relative": "secret.txt",
    }
    out = _execute(handler_cls, build(paths[source]), _ingest_ctx(frozenset({str(root)})))
    assert out.used is False
    assert out.reason in {"path_not_in_allowlist", "path_must_be_absolute"}
    spy.assert_not_called()


@pytest.mark.parametrize(("handler_cls", "module", "port", "build"), _SOURCE_CASES)
def test_source_inside_the_read_allowlist_reaches_the_port_resolved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    handler_cls: type[ServiceToolHandler],
    module: ModuleType,
    port: str,
    build: Any,
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)
    source = tmp_path / "a.md"
    _execute(handler_cls, build(str(source)), _ingest_ctx(frozenset({str(tmp_path)})))
    assert spy.call_args.args[1].source_path == str(source.resolve())


@pytest.mark.parametrize(("handler_cls", "module", "port", "build"), _SOURCE_CASES)
def test_host_without_read_allowlist_keeps_the_source_path(
    monkeypatch: pytest.MonkeyPatch,
    handler_cls: type[ServiceToolHandler],
    module: ModuleType,
    port: str,
    build: Any,
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)
    _execute(handler_cls, build("notes/a.md"), _ingest_ctx(None))
    assert spy.call_args.args[1].source_path == "notes/a.md"


@pytest.mark.parametrize(
    "contract",
    [
        memory_contracts.MemoryReadInput,
        memory_contracts.MemoryWriteInput,
        memory_contracts.MemoryListKeysInput,
        memory_contracts.MemorySearchInput,
        memory_contracts.MemoryDeleteKeyInput,
    ],
)
def test_task_memory_inputs_cannot_name_a_tenant_user_or_task(contract: type[BaseModel]) -> None:
    assert not {"tenant_id", "user_id", "task_id"} & set(contract.model_fields)
