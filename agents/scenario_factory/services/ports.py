# © Artur Czarnecki. All rights reserved.

"""The capabilities the operations act through. An unbound port refuses; nothing is stubbed."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from intergrax.collaborative_work.content_storage import ArtifactContentStore
from intergrax.collaborative_work.repository import (
    CollaborativeDecisionBindingRepository,
    WorkItemRepository,
    WorkspaceMembershipRepository,
)
from intergrax.integrations.contracts.secrets_store import SecretsStore
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.vendor_knowledge.tenant_connections import TenantConnectionRepository

from ..blueprint import SandboxBudgets, ScenarioApprovalService
from ..contracts import PrincipalRef
from ..customer_map.rediagnosis import EventStarter
from ..deployment.incident import IncidentService
from ..deployment.service import DeploymentService
from ..deployment.suspension import SuspensionBoard
from ..engineering.agentic import AgenticEngineeringAdapter
from ..engineering.delegated import DelegatedEngineeringAdapter
from ..evaluation import ScenarioEvaluationService
from ..execution import DeliveredPackage, SandboxRuntime, SandboxScenarioRunner
from ..handover.publish import ResultPublisher
from ..intake import MalwareScanner
from ..intake.erasure import ContentEraser
from ..jobs import EngineeringJobService, SandboxRunClaims
from ..mission.step_job import MissionStepService
from ..model_configuration.platform import AdapterFactory, platform_adapter
from ..persistence import ScenarioSessionStore, SfxArtifactStore
from ..persistence.lifecycle import DecisionApprovalReader
from ..proposal.approval import ProposalApprovalService
from ..register.approval import IntegrationUseApprovalService
from ..reporting import EvidenceResolver
from ..resolution.resolver import CatalogSnapshotSource
from ..safety import RecordedSafetyGates, SafetyGateService
from ..takeover.scenario_list import ScenarioList
from ..value.service import BusinessMeasurementReader
from .discovery_records import StoredDiscoveryRecords
from .errors import SfxError

if TYPE_CHECKING:  # their owners read through the services, which read these ports
    from ..audit_export.service import AuditExportService
    from ..customer.approval import CustomerClosureApprovalService
    from ..customer.closing import CustomerClosing
    from ..customer.opening import CustomerOpening


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class SfxPorts:
    records: SfxArtifactStore | None = None
    sessions: ScenarioSessionStore | None = None
    approvals: ScenarioApprovalService | None = None
    #: The decision on one proposal export (SFP-S8-08).
    proposal_approvals: ProposalApprovalService | None = None
    #: Unbound where the host has no document store that survives a restart: a stop must not be forgotten.
    suspensions: SuspensionBoard | None = None
    jobs: EngineeringJobService | None = None
    #: One mission step of one caller as a queued job.
    mission_steps: MissionStepService | None = None
    #: The worker principal that engineering jobs are assigned to and run as.
    job_worker_principal_id: str | None = None
    #: Server-configured directory of generated trees; a caller never names a path.
    workspace_root: Path | None = None
    safety: SafetyGateService | None = None
    recorded_safety: RecordedSafetyGates | None = None
    sandbox: SandboxScenarioRunner | None = None
    #: The read side of the claim the sandbox runner holds while it runs a package.
    sandbox_runs: SandboxRunClaims | None = None
    #: The sandbox runtime of one tenant.
    sandbox_runtime: Callable[[str, DeliveredPackage], SandboxRuntime] | None = None
    evaluation: ScenarioEvaluationService | None = None
    agentic: AgenticEngineeringAdapter | None = None
    discovery_records: StoredDiscoveryRecords | None = None
    #: The model that proposes assumptions from an answer; ``None``: discovery asks its fixed questions only.
    discovery_model: LLMAdapter | None = None
    #: Where an assigned model is built and where the key behind its reference is read.
    model_factory: AdapterFactory = platform_adapter
    model_environment: Mapping[str, str] = field(default_factory=lambda: os.environ)
    secrets_store: SecretsStore | None = None
    #: Delegated submission in the name of one caller; off unless the host enables it.
    delegated: Callable[[PrincipalRef], DelegatedEngineeringAdapter] | None = None
    #: Resolves the platform evidence a run report names.
    run_evidence: EvidenceResolver | None = None
    #: Digests of sealed evaluation content that never leaves in a package; configured by its custodian.
    sealed_digests: frozenset[str] = frozenset()
    business_measurements: BusinessMeasurementReader | None = None
    content_store: ArtifactContentStore | None = None
    #: Without a scanner every source stays quarantined.
    malware_scanner: MalwareScanner | None = None
    capability_catalog: CatalogSnapshotSource | None = None
    memberships: WorkspaceMembershipRepository | None = None
    #: Platform read contracts behind the workspace listings.
    work_items: WorkItemRepository | None = None
    decision_bindings: CollaborativeDecisionBindingRepository | None = None
    #: Server settings; a command names no budget and no authority level.
    sandbox_budgets: SandboxBudgets | None = None
    sandbox_authority_level: Literal["L1", "L2"] = "L2"
    #: The read side of the platform decision records, for gated lifecycle moves.
    decision_approvals: DecisionApprovalReader | None = None
    #: Starts the repeated diagnosis; ``None``: it cannot be requested or compared in this host.
    rediagnosis_starter: EventStarter | None = None
    clock: Callable[[], datetime] = field(default=_now)
    #: The tenant's connections to the customer's systems, and the approvals of their reuse.
    connections: TenantConnectionRepository | None = None
    incidents: IncidentService | None = None
    #: Opening and closing a customer, and where the closing delivers its export.
    customer_opening: CustomerOpening | None = None
    customer_closing: CustomerClosing | None = None
    closure_approvals: CustomerClosureApprovalService | None = None
    customer_export_root: Path | None = None
    #: Bound only with a durable write ledger.
    audit_export: AuditExportService | None = None
    result_publisher: ResultPublisher | None = None
    #: Deploys an admitted package; ``None``: this host runs no deployed scenarios.
    deployments: DeploymentService | None = None
    use_approvals: IntegrationUseApprovalService | None = None
    #: The scenarios that exist, as the repository of this host lists them.
    scenario_list: ScenarioList | None = None
    #: Erases released source content when a person asks for the data of a processing to be deleted.
    content_eraser: ContentEraser | None = None


def bound[PortT](port: PortT | None, name: str) -> PortT:
    if port is None:
        raise SfxError("sfx.port.unbound", f"no implementation of {name} is composed into this host")
    return port
