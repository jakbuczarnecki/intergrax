# © Artur Czarnecki. All rights reserved.

"""LKW-WORKSPACE-MANAGEMENT-1 — backend create/delete lifecycle cleanup."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.providers.vector_store.inmemory.rag_store import InMemoryVectorStore
from intergrax.knowledge.contracts import KnowledgeDocument
from intergrax.rag.vectorstore.contracts.native_vectorstore import VectorStoreScope
from intergrax.rag.vectorstore.vectorstore_manager import VectorstoreManager

from local_workspace_application.host import host_runtime_composition
from local_workspace_application.host.factory import create_local_workspace_backend_app
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (
    LKW_TEST_HOST_TENANT_ID,
    durable_runtime_document_store_resolver,
    lkw_strict_host,  # noqa: F401
    use_lkw_strict_composition,
)
from local_workspace_application.workspaces.ask_models import AskRunStatus, WorkspaceAskRun
from local_workspace_application.workspaces.ask_repository import WorkspaceAskRepository
from local_workspace_application.workspaces.models import (
    WorkspaceDocumentReference,
)
from local_workspace_application.workspaces.repository import ManagedWorkspaceRepository
from local_workspace_application.workspaces.service import ManagedWorkspaceService
from local_workspace_application.workspaces.vector_cleanup import (
    VectorstoreManagerWorkspaceCleanup,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host")]

_PREFIX = "/v1/local_workspace"


def _unique_tenant(prefix: str = "tenant") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


@pytest.fixture
def workspace_root(tmp_path: Path) -> Path:
    root = tmp_path / "user_docs"
    root.mkdir()
    return root


@pytest.fixture
def api_client(workspace_root: Path, monkeypatch: pytest.MonkeyPatch):
    # One durable store shared by every host a test opens (file-backed, as strict composition requires).
    store = durable_runtime_document_store_resolver()()
    data_home = workspace_root.parent / "lkw-data"
    sqlite_dir = workspace_root.parent / "sqlite"
    shadow_dir = workspace_root.parent / "shadow"
    for path in (data_home, sqlite_dir, shadow_dir):
        path.mkdir(parents=True, exist_ok=True)
    use_lkw_strict_composition(monkeypatch)
    monkeypatch.setenv("INTERGRAX_ALLOWED_READ_ROOTS", str(workspace_root.resolve()))
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_RAG", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_ENABLE_RAG_INGEST", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_INCLUDE_MCP", "false")
    monkeypatch.setenv("DATA_HOME", str(data_home))
    monkeypatch.setenv("LKW_DATA_HOME", str(data_home))
    monkeypatch.setenv("INTERGRAX_SQLITE_DATA_DIR", str(sqlite_dir))
    monkeypatch.setenv("INTERGRAX_SHADOW_ROOT", str(shadow_dir))
    monkeypatch.delenv("INTERGRAX_MONGODB_URI", raising=False)
    monkeypatch.setattr(
        host_runtime_composition,
        "resolve_lkw_runtime_document_store",
        lambda settings=None: store,
    )
    with _open_host(monkeypatch, LKW_TEST_HOST_TENANT_ID) as client:
        yield client, store, workspace_root


@contextmanager
def _open_host(monkeypatch: pytest.MonkeyPatch, tenant_id: str) -> Iterator[TestClient]:
    """One LKW host bound to ``tenant_id``; hosts opened in one test share the patched managed store."""
    monkeypatch.setenv("LOCAL_WORKSPACE_HOST_TENANT_ID", tenant_id)
    settings = LocalWorkspaceBackendSettings.from_env()
    app = create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(settings), settings=settings
    )
    # Avoid live Qdrant from the application manifest in unit API tests.
    # Vector-scoped cleanup is covered by the service-level lifecycle test.
    app.state.lkw_managed_workspace_service._vector_cleanup = None  # noqa: SLF001
    with TestClient(app) as client:
        yield client


@pytest.fixture
def other_tenant_host(api_client, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, TestClient]]:
    """A second host, bound to its own tenant, over the same shared managed store as ``api_client``."""
    other_tenant = _unique_tenant("other")
    with _open_host(monkeypatch, other_tenant) as other_client:
        yield other_tenant, other_client


def _headers(tenant_id: str) -> dict[str, str]:
    return {"X-Tenant-Id": tenant_id}


def test_same_tenant_create(api_client) -> None:
    client, _, _ = api_client
    tenant = LKW_TEST_HOST_TENANT_ID
    created = client.post(
        f"{_PREFIX}/workspaces",
        headers=_headers(tenant),
        json={"name": "Alpha Case"},
    )
    assert created.status_code == 201
    assert created.json()["tenant_id"] == tenant
    assert created.json()["name"] == "Alpha Case"


def test_host_refuses_foreign_tenant_header(api_client) -> None:
    """A host serves its one bound tenant: a request naming another tenant is refused, nothing is written."""
    client, store, _ = api_client
    foreign = _unique_tenant("foreign")
    refused = client.post(
        f"{_PREFIX}/workspaces",
        headers=_headers(foreign),
        json={"name": "Foreign"},
    )
    assert refused.status_code == 400, refused.text
    own = client.get(f"{_PREFIX}/workspaces", headers=_headers(LKW_TEST_HOST_TENANT_ID))
    assert own.status_code == 200
    assert own.json()["workspaces"] == []
    assert ManagedWorkspaceRepository(store).list_workspaces(tenant_id=foreign) == []


def test_cross_tenant_isolation(api_client, other_tenant_host) -> None:
    client_a, store, _ = api_client
    tenant_a = LKW_TEST_HOST_TENANT_ID
    tenant_b, client_b = other_tenant_host
    created = client_a.post(
        f"{_PREFIX}/workspaces",
        headers=_headers(tenant_a),
        json={"name": "Private"},
    )
    assert created.status_code == 201, created.text
    workspace_id = created.json()["workspace_id"]
    # Both hosts read the same store, so the empty view of host B is isolation, not separate storage.
    shared = ManagedWorkspaceRepository(store)
    assert [w.workspace_id for w in shared.list_workspaces(tenant_id=tenant_a)] == [workspace_id]
    listed_b = client_b.get(f"{_PREFIX}/workspaces", headers=_headers(tenant_b))
    assert listed_b.status_code == 200
    assert listed_b.json()["workspaces"] == []
    fetched = client_b.get(
        f"{_PREFIX}/workspaces/{workspace_id}",
        headers=_headers(tenant_b),
    )
    assert fetched.status_code == 404
    # Host B cannot be steered into tenant A's data by naming tenant A.
    steered = client_b.get(
        f"{_PREFIX}/workspaces/{workspace_id}",
        headers=_headers(tenant_a),
    )
    assert steered.status_code == 400, steered.text


def test_same_tenant_delete_and_list_gone(api_client) -> None:
    client, _, _ = api_client
    tenant = LKW_TEST_HOST_TENANT_ID
    created = client.post(
        f"{_PREFIX}/workspaces",
        headers=_headers(tenant),
        json={"name": "To Delete"},
    )
    workspace_id = created.json()["workspace_id"]
    deleted = client.delete(
        f"{_PREFIX}/workspaces/{workspace_id}",
        headers=_headers(tenant),
    )
    assert deleted.status_code == 204, deleted.text
    assert deleted.content in (b"", b"null")
    listed = client.get(f"{_PREFIX}/workspaces", headers=_headers(tenant))
    assert listed.status_code == 200
    assert listed.json()["workspaces"] == []


def test_unknown_delete_404(api_client) -> None:
    client, _, _ = api_client
    tenant = LKW_TEST_HOST_TENANT_ID
    response = client.delete(
        f"{_PREFIX}/workspaces/{uuid.uuid4()}",
        headers=_headers(tenant),
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "not_found"


def test_cross_tenant_delete_404(api_client, other_tenant_host) -> None:
    client_a, _, _ = api_client
    tenant_a = LKW_TEST_HOST_TENANT_ID
    tenant_b, client_b = other_tenant_host
    created = client_a.post(
        f"{_PREFIX}/workspaces",
        headers=_headers(tenant_a),
        json={"name": "Owned"},
    )
    workspace_id = created.json()["workspace_id"]
    response = client_b.delete(
        f"{_PREFIX}/workspaces/{workspace_id}",
        headers=_headers(tenant_b),
    )
    assert response.status_code == 404
    # Naming the owner tenant on host B is refused, not honoured.
    steered = client_b.delete(
        f"{_PREFIX}/workspaces/{workspace_id}",
        headers=_headers(tenant_a),
    )
    assert steered.status_code == 400, steered.text
    still = client_a.get(
        f"{_PREFIX}/workspaces/{workspace_id}",
        headers=_headers(tenant_a),
    )
    assert still.status_code == 200


def test_delete_cleans_sources_docs_ops_ask_vectors_and_preserves_files(
    workspace_root: Path,
) -> None:
    store = InMemoryDocumentStore()
    repo = ManagedWorkspaceRepository(store)
    ask_repo = WorkspaceAskRepository(store)
    vector_store = InMemoryVectorStore(tenant_id="t-life")
    manager = VectorstoreManager(vector_store)
    delete_scopes: list[VectorStoreScope] = []
    native_delete = vector_store.delete

    def record_scoped_delete(ids, *, scope: VectorStoreScope) -> None:
        delete_scopes.append(scope)
        native_delete(ids, scope=scope)

    vector_store.delete = record_scoped_delete  # type: ignore[method-assign]
    service = ManagedWorkspaceService(
        repo,
        allowlist_roots=frozenset({str(workspace_root.resolve())}),
        ask_repository=ask_repo,
        vector_cleanup=VectorstoreManagerWorkspaceCleanup(manager),
    )

    keep = service.create_workspace(tenant_id="t-life", name="Keep")
    target = service.create_workspace(tenant_id="t-life", name="Target")
    source_file = workspace_root / "contract.txt"
    source_file.write_text("hello evidence", encoding="utf-8")
    source = service.register_local_folder_source(
        tenant_id="t-life",
        workspace_id=target.workspace_id,
        path=str(workspace_root),
    )
    keep_source = service.register_local_folder_source(
        tenant_id="t-life",
        workspace_id=keep.workspace_id,
        path=str(workspace_root),
    )
    op = service.create_sync_operation(
        tenant_id="t-life",
        workspace_id=target.workspace_id,
        source_id=source.source_id,
    )
    keep_op = service.create_sync_operation(
        tenant_id="t-life",
        workspace_id=keep.workspace_id,
        source_id=keep_source.source_id,
    )
    now = datetime.now(UTC)
    repo.put_document_ref(
        WorkspaceDocumentReference(
            document_id="doc-target-1",
            tenant_id="t-life",
            workspace_id=target.workspace_id,
            source_id=source.source_id,
            source_path="contract.txt",
            file_name="contract.txt",
            content_hash="abc",
            indexed_at=now,
        )
    )
    repo.put_document_ref(
        WorkspaceDocumentReference(
            document_id="doc-keep-1",
            tenant_id="t-life",
            workspace_id=keep.workspace_id,
            source_id=keep_source.source_id,
            source_path="contract.txt",
            file_name="contract.txt",
            content_hash="abc",
            indexed_at=now,
        )
    )
    ask_repo.put_run(
        WorkspaceAskRun(
            run_id="ask-target",
            tenant_id="t-life",
            workspace_id=target.workspace_id,
            question="Q?",
            status=AskRunStatus.COMPLETED,
            answer="A",
            created_at=now,
            completed_at=now,
        )
    )
    ask_repo.put_run(
        WorkspaceAskRun(
            run_id="ask-keep",
            tenant_id="t-life",
            workspace_id=keep.workspace_id,
            question="Q2?",
            status=AskRunStatus.COMPLETED,
            answer="A2",
            created_at=now,
            completed_at=now,
        )
    )
    manager.add_documents(
        [
            KnowledgeDocument.model_validate(
                {
                    "schema_version": 1,
                    "identity": {
                        "document_id": "vec-target",
                        "root_document_id": "vec-target",
                    },
                    "scope": {
                        "tenant_id": "t-life",
                        "workspace_id": target.workspace_id,
                    },
                    "content": "target chunk",
                    "metadata": {},
                    "provenance": {
                        "source_kind": "test",
                        "source_id": source.source_id,
                    },
                }
            )
        ],
        [[0.1, 0.2]],
        ids=["vec-target"],
        scope=VectorStoreScope(tenant_id="t-life", workspace_id=target.workspace_id),
    )
    manager.add_documents(
        [
            KnowledgeDocument.model_validate(
                {
                    "schema_version": 1,
                    "identity": {
                        "document_id": "vec-keep",
                        "root_document_id": "vec-keep",
                    },
                    "scope": {
                        "tenant_id": "t-life",
                        "workspace_id": keep.workspace_id,
                    },
                    "content": "keep chunk",
                    "metadata": {},
                    "provenance": {
                        "source_kind": "test",
                        "source_id": keep_source.source_id,
                    },
                }
            )
        ],
        [[0.3, 0.4]],
        ids=["vec-keep"],
        scope=VectorStoreScope(tenant_id="t-life", workspace_id=keep.workspace_id),
    )

    assert service.delete_workspace(
        tenant_id="t-life",
        workspace_id=target.workspace_id,
    )
    assert delete_scopes == [VectorStoreScope(tenant_id="t-life", workspace_id=target.workspace_id)]
    assert service.get_workspace(tenant_id="t-life", workspace_id=target.workspace_id) is None
    assert repo.list_sources(tenant_id="t-life", workspace_id=target.workspace_id) == []
    assert repo.list_document_refs(tenant_id="t-life", workspace_id=target.workspace_id) == []
    assert repo.get_operation(tenant_id="t-life", operation_id=op.operation_id) is None
    assert ask_repo.get_run(tenant_id="t-life", run_id="ask-target") is None

    # Other workspace untouched.
    assert service.get_workspace(tenant_id="t-life", workspace_id=keep.workspace_id) is not None
    assert len(repo.list_sources(tenant_id="t-life", workspace_id=keep.workspace_id)) == 1
    assert len(repo.list_document_refs(tenant_id="t-life", workspace_id=keep.workspace_id)) == 1
    assert repo.get_operation(tenant_id="t-life", operation_id=keep_op.operation_id) is not None
    assert ask_repo.get_run(tenant_id="t-life", run_id="ask-keep") is not None

    remaining = manager.search_by_metadata(
        conditions={"tenant_id": "t-life"},
        limit=50,
    )
    remaining_ids = {item["id"] for item in remaining}
    assert "vec-target" not in remaining_ids
    assert "vec-keep" in remaining_ids

    # Local files never touched.
    assert source_file.exists()
    assert source_file.read_text(encoding="utf-8") == "hello evidence"


def test_vector_cleanup_uses_store_tenant_when_product_tenant_differs() -> None:
    """Slack product tenant must not fail Qdrant/InMemory fixed-tenant search."""
    vector_store = InMemoryVectorStore(tenant_id="default")
    manager = VectorstoreManager(vector_store)
    cleanup = VectorstoreManagerWorkspaceCleanup(manager)
    workspace_id = "ws-product-tenant-mismatch"
    manager.add_documents(
        [
            KnowledgeDocument.model_validate(
                {
                    "schema_version": 1,
                    "identity": {"document_id": "vec-mismatch", "root_document_id": "vec-mismatch"},
                    "scope": {
                        "tenant_id": "default",
                        "workspace_id": workspace_id,
                    },
                    "content": "chunk",
                    "metadata": {},
                    "provenance": {
                        "source_kind": "test",
                        "source_id": "source-mismatch",
                    },
                }
            )
        ],
        [[0.1, 0.2]],
        ids=["vec-mismatch"],
        scope=VectorStoreScope(tenant_id="default", workspace_id=workspace_id),
    )

    deleted = cleanup.delete_workspace_vectors(
        tenant_id="lkw-ask-qdrant-durability",
        workspace_id=workspace_id,
    )
    assert deleted >= 1
    remaining = manager.search_by_metadata(
        conditions={"tenant_id": "default"},
        limit=50,
    )
    assert "vec-mismatch" not in {item["id"] for item in remaining}


def test_vector_cleanup_absent_qdrant_collection_is_empty_not_error() -> None:
    """Never-indexed workspace: missing Qdrant collection must delete 0, not raise."""

    class _UnexpectedResponse(Exception):
        pass

    class _AbsentCollectionStore:
        tenant_id = "default"

        def search_by_metadata(self, *, conditions: dict, limit: int = 50) -> list[dict]:
            raise _UnexpectedResponse(
                "Unexpected Response: 404 (Not Found)\n"
                "Raw response content:\n"
                'b\'{"status":{"error":"Not found: Collection '
                "`local_workspace__tenant__default` doesn't exist!"
                '},"time":2.496e-6}\''
            )

        def delete(self, ids: list[str]) -> None:
            raise AssertionError("delete must not be called when collection is absent")

    cleanup = VectorstoreManagerWorkspaceCleanup(_AbsentCollectionStore())
    assert (
        cleanup.delete_workspace_vectors(
            tenant_id="lkw-ask-qdrant-durability",
            workspace_id="adfcd45f-45e1-4d5f-a8f8-01e13a4ebcb8",
        )
        == 0
    )


def test_delete_continues_when_vector_cleanup_unsupported(workspace_root: Path) -> None:
    store = InMemoryDocumentStore()
    repo = ManagedWorkspaceRepository(store)

    class _BrokenCleanup:
        def delete_workspace_vectors(self, *, tenant_id: str, workspace_id: str) -> int:
            raise RuntimeError("vectorstore_workspace_cleanup_not_supported")

    service = ManagedWorkspaceService(
        repo,
        allowlist_roots=frozenset({str(workspace_root.resolve())}),
        vector_cleanup=_BrokenCleanup(),
    )
    created = service.create_workspace(tenant_id="t-soft", name="Soft Fail")
    assert service.delete_workspace(
        tenant_id="t-soft",
        workspace_id=created.workspace_id,
    )
    assert service.get_workspace(tenant_id="t-soft", workspace_id=created.workspace_id) is None
