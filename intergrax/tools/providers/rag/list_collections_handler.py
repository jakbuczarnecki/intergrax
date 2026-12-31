# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.providers.rag.list_collections_contracts import RagListCollectionsInput
from intergrax.tools.providers.rag.list_collections_service import perform_rag_list_collections
from intergrax.tools.providers.rag.run_tenant import RagWiredStoreToolHandler


class RagListCollectionsHandler(RagWiredStoreToolHandler[RagListCollectionsInput, object]):
    _service = perform_rag_list_collections
