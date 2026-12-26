# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.rag.contracts import RagRetrieveInput, RagRetrieveOutput
from intergrax.tools.providers.rag.service import perform_rag_retrieve_for_run


class RagRetrieveHandler(RunTenantScopedToolHandler[RagRetrieveInput, RagRetrieveOutput]):
    """Tool handler for ``rag.retrieve``."""

    _service = perform_rag_retrieve_for_run
