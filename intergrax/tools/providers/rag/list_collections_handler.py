# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.rag.list_collections_contracts import RagListCollectionsInput
from intergrax.tools.providers.rag.list_collections_service import perform_rag_list_collections_for_run


class RagListCollectionsHandler(RunTenantScopedToolHandler[RagListCollectionsInput, object]):
    _service = perform_rag_list_collections_for_run
