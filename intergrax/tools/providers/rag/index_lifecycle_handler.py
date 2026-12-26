# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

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
    perform_rag_check_index_status_for_run,
    perform_rag_get_document_for_run,
    perform_rag_list_documents_for_run,
    perform_rag_purge_collection_for_run,
    perform_rag_search_by_metadata_for_run,
)


class RagListDocumentsHandler(RunTenantScopedToolHandler[RagListDocumentsInput, RagListDocumentsOutput]):
    _service = perform_rag_list_documents_for_run


class RagGetDocumentHandler(RunTenantScopedToolHandler[RagGetDocumentInput, RagGetDocumentOutput]):
    _service = perform_rag_get_document_for_run


class RagCheckIndexStatusHandler(RunTenantScopedToolHandler[RagCheckIndexStatusInput, RagCheckIndexStatusOutput]):
    _service = perform_rag_check_index_status_for_run


class RagSearchByMetadataHandler(RunTenantScopedToolHandler[RagSearchByMetadataInput, RagSearchByMetadataOutput]):
    _service = perform_rag_search_by_metadata_for_run


class RagPurgeCollectionHandler(RunTenantScopedToolHandler[RagPurgeCollectionInput, RagPurgeCollectionOutput]):
    _service = perform_rag_purge_collection_for_run
