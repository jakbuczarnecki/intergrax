# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.rag.graph_maintenance_contracts import (
    RagScheduleGraphMaintenanceJobInput,
    RagScheduleGraphMaintenanceJobOutput,
)
from intergrax.tools.providers.rag.graph_maintenance_service import (
    perform_rag_schedule_graph_maintenance_job_for_run,
)


class RagScheduleGraphMaintenanceJobHandler(
    RunTenantScopedToolHandler[RagScheduleGraphMaintenanceJobInput, RagScheduleGraphMaintenanceJobOutput]
):
    _service = perform_rag_schedule_graph_maintenance_job_for_run
