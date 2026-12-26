# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.rag.index_lifecycle_contracts import (
    RagCheckIndexStatusInput,
    RagCheckIndexStatusOutput,
    RagGetDocumentInput,
    RagGetDocumentOutput,
    RagListDocumentsInput,
    RagListDocumentsOutput,
    RagPurgeCollectionInput,
    RagPurgeCollectionOutput,
    RagSearchByMetadataInput,
    RagSearchByMetadataOutput,
)
from intergrax.tools.providers.rag.index_lifecycle_service import (
    perform_rag_check_index_status,
    perform_rag_get_document,
    perform_rag_list_documents,
    perform_rag_purge_collection_for_run,
    perform_rag_search_by_metadata_for_run,
)


class RagListDocumentsHandler(ServiceToolHandler[RagListDocumentsInput, RagListDocumentsOutput]):
    _service = perform_rag_list_documents


class RagGetDocumentHandler(ServiceToolHandler[RagGetDocumentInput, RagGetDocumentOutput]):
    _service = perform_rag_get_document


class RagCheckIndexStatusHandler(ServiceToolHandler[RagCheckIndexStatusInput, RagCheckIndexStatusOutput]):
    _service = perform_rag_check_index_status


class RagSearchByMetadataHandler(RunTenantScopedToolHandler[RagSearchByMetadataInput, RagSearchByMetadataOutput]):
    _service = perform_rag_search_by_metadata_for_run


class RagPurgeCollectionHandler(RunTenantScopedToolHandler[RagPurgeCollectionInput, RagPurgeCollectionOutput]):
    _service = perform_rag_purge_collection_for_run
