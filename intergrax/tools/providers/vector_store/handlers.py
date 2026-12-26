# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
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
    vector_store_count_for_run,
    vector_store_delete_for_run,
    vector_store_health_for_run,
    vector_store_list_collections_for_run,
)


class VectorStoreCountHandler(RunTenantScopedToolHandler[VectorStoreCountInput, VectorStoreCountOutput]):
    _service = vector_store_count_for_run


class VectorStoreDeleteHandler(RunTenantScopedToolHandler[VectorStoreDeleteInput, VectorStoreDeleteOutput]):
    _service = vector_store_delete_for_run


class VectorStoreListCollectionsHandler(
    RunTenantScopedToolHandler[VectorStoreListCollectionsInput, VectorStoreListCollectionsOutput]
):
    _service = vector_store_list_collections_for_run


class VectorStoreHealthHandler(RunTenantScopedToolHandler[VectorStoreHealthInput, VectorStoreHealthOutput]):
    _service = vector_store_health_for_run
