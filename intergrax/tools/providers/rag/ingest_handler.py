# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.providers.rag.ingest_contracts import RagIngestInput, RagIngestOutput
from intergrax.tools.providers.rag.ingest_service import perform_rag_ingest_for_run
from intergrax.tools.providers.rag.run_tenant import RagRunOwnerToolHandler


class RagIngestHandler(RagRunOwnerToolHandler[RagIngestInput, RagIngestOutput]):
    _service = perform_rag_ingest_for_run
