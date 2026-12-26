# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.rag.lifecycle_contracts import (
    RagDeleteDocumentsInput,
    RagDeleteDocumentsOutput,
    RagDescribeCollectionInput,
    RagDescribeCollectionOutput,
)
from intergrax.tools.providers.rag.lifecycle_service import (
    perform_rag_delete_documents_for_run,
    perform_rag_describe_collection_for_run,
)


class RagDeleteDocumentsHandler(RunTenantScopedToolHandler[RagDeleteDocumentsInput, RagDeleteDocumentsOutput]):
    _service = perform_rag_delete_documents_for_run


class RagDescribeCollectionHandler(RunTenantScopedToolHandler[RagDescribeCollectionInput, RagDescribeCollectionOutput]):
    _service = perform_rag_describe_collection_for_run
