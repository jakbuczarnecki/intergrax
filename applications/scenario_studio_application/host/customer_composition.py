# © Artur Czarnecki. All rights reserved.

"""Composition of the audit export and of opening and closing a customer.

Each port is bound only when everything it acts on is composed. Without a durable write ledger
there is no audit export and therefore no closing, which delivers one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from agents.scenario_factory.audit_export import AuditExportApprovalService, AuditExportService
from agents.scenario_factory.customer import (
    CustomerAccess,
    CustomerClosing,
    CustomerClosureApprovalService,
    CustomerFiles,
    CustomerOpening,
)
from agents.scenario_factory.deployment import IncidentService
from agents.scenario_factory.execution.action_approval import ActionApprovalService
from agents.scenario_factory.intake import CustomerDataPlane, MalwareScanner, SourceIntakeService
from agents.scenario_factory.intake.erasure import ContentEraser
from agents.scenario_factory.persistence import SfxArtifactStore
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.services.ports import SfxPorts
from intergrax.collaborative_work.content_storage import ArtifactContentStore
from intergrax.collaborative_work.decision_binding_composition import build_collaborative_decision_binding_service
from intergrax.collaborative_work.decision_binding_service import CollaborativeDecisionBindingService
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.collaborative_work.repository import (
    CollaborativeDecisionBindingRepository,
    WorkArtifactVersionRepository,
    WorkItemRepository,
)
from intergrax.contracts.idempotency_store import IdempotencyStore


@dataclass(frozen=True)
class CustomerHosting:
    """What a host supplies beyond the scenario records; a missing member leaves its ports unbound."""

    host_tenant_id: str | None
    access: CustomerAccess | None
    write_ledger: IdempotencyStore | None
    #: The roots the host gives to jobs and to composition, and where a closing delivers its export.
    workspace_root: Path | None
    runtime_root: Path | None
    export_root: Path | None


def with_customer_ports(
    ports: SfxPorts,
    hosting: CustomerHosting,
    *,
    records: SfxArtifactStore,
    work_items: WorkItemRepository,
    versions: WorkArtifactVersionRepository,
    bindings: CollaborativeDecisionBindingRepository,
    gate: CollaborativeWorkEnforcementGate,
    decisions: PlatformApprovalDecisions | None,
    content: ArtifactContentStore,
    scanner: MalwareScanner | None,
    eraser: ContentEraser | None,
    incidents: IncidentService | None,
    clock: Callable[[], datetime],
) -> SfxPorts:
    # One binding service per approval service, as everywhere in this host.
    def service() -> CollaborativeDecisionBindingService:
        return build_collaborative_decision_binding_service(
            work_item_repository=work_items,
            work_artifact_version_repository=versions,
            binding_repository=bindings,
            enforcement_gate=gate,
        )

    closure_approvals = CustomerClosureApprovalService(
        bindings=service(), artifact_versions=versions, authority=gate, decisions=decisions
    )
    audit = None
    if hosting.write_ledger is not None and decisions is not None:
        audit = AuditExportService(
            records=records,
            bindings=service(),
            action_approvals=ActionApprovalService(
                bindings=service(), artifact_versions=versions, authority=gate, decisions=decisions
            ),
            rejections=decisions,
            ledger=hosting.write_ledger,
            approvals=AuditExportApprovalService(
                bindings=service(), artifact_versions=versions, authority=gate, decisions=decisions
            ),
            clock=clock,
        )
    opening = None
    closing = None
    if hosting.host_tenant_id is not None and hosting.access is not None and eraser is not None:
        plane = CustomerDataPlane(
            records=records,
            intake=SourceIntakeService(content_store=content, scanner=scanner),
            eraser=eraser,
            clock=clock,
        )
        opening = CustomerOpening(
            host_tenant_id=hosting.host_tenant_id, records=records, access=hosting.access, plane=plane, clock=clock
        )
        workspace_root, runtime_root = hosting.workspace_root, hosting.runtime_root
        if (
            audit is not None
            and incidents is not None
            and workspace_root is not None
            and runtime_root is not None
            and hosting.export_root is not None
        ):
            closing = CustomerClosing(
                host_tenant_id=hosting.host_tenant_id,
                records=records,
                access=hosting.access,
                approvals=closure_approvals,
                incidents=incidents,
                audit=audit,
                plane=plane,
                eraser=eraser,
                files=CustomerFiles(workspace_root=workspace_root, runtime_root=runtime_root),
                clock=clock,
            )
    return replace(
        ports,
        audit_export=audit,
        customer_opening=opening,
        customer_closing=closing,
        closure_approvals=closure_approvals,
        customer_export_root=hosting.export_root,
    )
