# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import (
    RUN_TENANT_MISMATCH,
    RUN_TENANT_MISSING,
    RunTenantRefusedError,
)
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request
from intergrax.tools.providers.graph.contracts import (
    GraphGetNodeInput,
    GraphNodeOutput,
    GraphRunQueryInput,
    GraphRunQueryOutput,
)
from intergrax.tools.providers.graph.service import graph_get_node, graph_run_query

GRAPH_QUERY_SHARED_WITH_GRAPH_RAG = "graph_query_shared_with_graph_rag"


class GraphRunQueryHandler(ServiceToolHandler[GraphRunQueryInput, GraphRunQueryOutput]):
    """Raw Cypher cannot be tenant-filtered, so it is refused on the store graph RAG fills."""

    _service = graph_run_query

    def execute(self, request: ToolExecutionRequest[GraphRunQueryInput]) -> GraphRunQueryOutput:
        profile = effective_wiring_for_request(request, self._ctx).rag_profile
        if profile is not None and profile.graph_rag_enabled:
            raise RunTenantRefusedError(GRAPH_QUERY_SHARED_WITH_GRAPH_RAG)
        return super().execute(request)


class GraphGetNodeHandler(ServiceToolHandler[GraphGetNodeInput, GraphNodeOutput]):
    """A node that names a tenant is returned to that tenant's runs only."""

    _service = graph_get_node

    def execute(self, request: ToolExecutionRequest[GraphGetNodeInput]) -> GraphNodeOutput:
        output = super().execute(request)
        owner = output.properties.get("tenant_id")
        run_tenant = (request.run_tenant_id or "").strip()
        if owner is not None and str(owner) != run_tenant:
            raise RunTenantRefusedError(RUN_TENANT_MISMATCH if run_tenant else RUN_TENANT_MISSING)
        return output
