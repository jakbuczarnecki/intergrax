# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.providers.rag.lifecycle_contracts import (
    RagDeleteDocumentsInput,
    RagDeleteDocumentsOutput,
    RagDescribeCollectionInput,
    RagDescribeCollectionOutput,
)
from intergrax.tools.providers.rag.lifecycle_service import (
    perform_rag_delete_documents,
    perform_rag_describe_collection,
)
from intergrax.tools.providers.rag.run_tenant import RagWiredStoreToolHandler


class RagDeleteDocumentsHandler(RagWiredStoreToolHandler[RagDeleteDocumentsInput, RagDeleteDocumentsOutput]):
    _service = perform_rag_delete_documents


class RagDescribeCollectionHandler(RagWiredStoreToolHandler[RagDescribeCollectionInput, RagDescribeCollectionOutput]):
    _service = perform_rag_describe_collection
