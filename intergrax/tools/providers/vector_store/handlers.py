# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.rag.run_tenant import (
    RAG_RUN_TENANT_MISMATCH,
    RAG_RUN_TENANT_MISSING,
    RagRunTenantRefusedError,
    RagWiredStoreToolHandler,
)
from intergrax.tools.providers.vector_store.contracts import (
    VectorStoreCountInput,
    VectorStoreCountOutput,
    VectorStoreDeleteInput,
    VectorStoreDeleteOutput,
    VectorStoreHealthInput,
    VectorStoreHealthOutput,
    VectorStoreListCollectionsInput,
    VectorStoreListCollectionsOutput,
)
from intergrax.tools.providers.vector_store.service import (
    vector_store_count,
    vector_store_delete,
    vector_store_health,
    vector_store_list_collections,
)
from intergrax.tools.tool_executor import InModelT, OutModelT


class _WiredStoreTenantHandler(RagWiredStoreToolHandler[InModelT, OutModelT]):
    """
    Wired store of the run tenant only, refused unless every side of the binding is known.

    A run tenant is required, the ``tenant_id`` input must equal it, and a wired store
    with a bound tenant must exist (the base class requires that it is the run tenant).
    """

    _requires_wired_store = True

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        run_tenant = (request.run_tenant_id or "").strip()
        if not run_tenant:
            raise RagRunTenantRefusedError(RAG_RUN_TENANT_MISSING)
        if request.input.model_dump()["tenant_id"].strip() != run_tenant:
            raise RagRunTenantRefusedError(RAG_RUN_TENANT_MISMATCH)
        return super().execute(request)


class VectorStoreCountHandler(_WiredStoreTenantHandler[VectorStoreCountInput, VectorStoreCountOutput]):
    _service = vector_store_count


class VectorStoreDeleteHandler(_WiredStoreTenantHandler[VectorStoreDeleteInput, VectorStoreDeleteOutput]):
    _service = vector_store_delete


class VectorStoreListCollectionsHandler(
    ServiceToolHandler[VectorStoreListCollectionsInput, VectorStoreListCollectionsOutput]
):
    _service = vector_store_list_collections


class VectorStoreHealthHandler(ServiceToolHandler[VectorStoreHealthInput, VectorStoreHealthOutput]):
    _service = vector_store_health
