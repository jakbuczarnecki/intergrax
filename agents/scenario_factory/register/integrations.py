# © Artur Czarnecki. All rights reserved.

"""The integrations one scenario uses: its own qualifications and its declared reuses."""

from __future__ import annotations

from intergrax.runtime.vendor_knowledge.tenant_connections import (
    TenantConnectionAdministrativeStatus,
    TenantConnectionRepository,
)

from ..blueprint.errors import ApprovalError
from ..catalog.loading import load_ref
from ..execution.connection_records import ConnectionQualification
from ..resolution.inventory import SystemInventory
from .approval import IntegrationUseApprovalService, use_approval_artifact_id
from .contracts import ConnectionState, IntegrationUse, IntegrationUseApproval, UsedIntegration
from .sources import ScenarioSources


class IntegrationReader:
    def __init__(self, connections: TenantConnectionRepository, approvals: IntegrationUseApprovalService) -> None:
        self._connections = connections
        self._approvals = approvals

    def qualified(
        self, sources: ScenarioSources, artifact_id: str, *, scenario_approved: bool
    ) -> UsedIntegration | None:
        """A qualification of this scenario; the approval of the scenario covers it."""
        record = sources.read(
            "INTEGRATION",
            f"connection qualification {artifact_id}",
            lambda: sources.records.current(sources.scope, artifact_id, ConnectionQualification),
        )
        if record is None:
            return None
        return UsedIntegration(
            system_id=record.system_id,
            system_name=self._system_name(sources, sources.scenario_id, record),
            operation_ids=record.operation_ids,
            connection_ref=record.connection_ref,
            configuration_version=record.configuration_version,
            basis="QUALIFIED_HERE",
            reused_from_scenario_id=None,
            approved=scenario_approved,
            connection_state=self._state(sources, record.connection_ref, record.configuration_version),
        )

    def reused(self, sources: ScenarioSources, artifact_id: str) -> UsedIntegration | None:
        use = sources.read(
            "INTEGRATION",
            f"integration use {artifact_id}",
            lambda: sources.records.current(sources.scope, artifact_id, IntegrationUse),
        )
        if use is None:
            return None
        qualification = sources.read(
            "INTEGRATION",
            f"the qualification the use of {use.system_id} rests on",
            lambda: load_ref(
                sources.records,
                sources.scope,
                use.source_scenario_id,
                use.qualification_ref,
                ConnectionQualification,
            ),
        )
        name = None if qualification is None else self._system_name(sources, use.source_scenario_id, qualification)
        return UsedIntegration(
            system_id=use.system_id,
            system_name=name,
            operation_ids=use.operation_ids,
            connection_ref=use.connection_ref,
            configuration_version=use.configuration_version,
            basis="REUSED",
            reused_from_scenario_id=use.source_scenario_id,
            approved=self._approved(sources, use) and qualification is not None,
            connection_state=self._state(sources, use.connection_ref, use.configuration_version),
        )

    def _approved(self, sources: ScenarioSources, use: IntegrationUse) -> bool:
        artifact_id = use_approval_artifact_id(use)
        if sources.records.current_version_number(sources.scope, artifact_id) == 0:
            return False
        approval = sources.read(
            "INTEGRATION",
            f"approval of the use of {use.system_id}",
            lambda: sources.records.current(sources.scope, artifact_id, IntegrationUseApproval),
        )
        if approval is None or approval.use_ref != use.artifact_ref():
            return False
        try:
            self._approvals.require_use_approval(approval, use)
        except ApprovalError:
            sources.gap(
                "INTEGRATION",
                "sfx.register.approval_not_backed",
                f"the approval of the use of {use.system_id} has no decision behind it",
            )
            return False
        return True

    def _system_name(
        self, sources: ScenarioSources, owner_scenario_id: str, qualification: ConnectionQualification
    ) -> str | None:
        inventory = sources.read(
            "INTEGRATION",
            f"the system inventory of {qualification.system_id}",
            lambda: load_ref(
                sources.records, sources.scope, owner_scenario_id, qualification.inventory_ref, SystemInventory
            ),
        )
        system = None if inventory is None else inventory.system(qualification.system_id)
        return None if system is None else system.name

    def _state(self, sources: ScenarioSources, connection_ref: str, configuration_version: int) -> ConnectionState:
        found = self._connections.get(tenant_id=sources.scope.tenant_id, connection_ref=connection_ref)
        if found is None or found.tenant_id != sources.scope.tenant_id:
            sources.gap("CONNECTION", "sfx.register.connection_missing", f"connection {connection_ref} is missing")
            return "UNKNOWN"
        if found.administrative_status is TenantConnectionAdministrativeStatus.REVOKED:
            return "REVOKED"
        if found.administrative_status is not TenantConnectionAdministrativeStatus.ACTIVE:
            return "DISABLED"
        return "ACTIVE" if found.configuration_version == configuration_version else "CHANGED"
