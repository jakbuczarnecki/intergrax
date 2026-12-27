# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.providers.rag.ingest_contracts import RagIngestInput, RagIngestOutput
from intergrax.tools.providers.rag.ingest_service import perform_rag_ingest
from intergrax.tools.providers.rag.run_tenant import RagRunTenantToolHandler


class RagIngestHandler(RagRunTenantToolHandler[RagIngestInput, RagIngestOutput]):
    _service = perform_rag_ingest
