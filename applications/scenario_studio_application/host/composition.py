# © Artur Czarnecki. All rights reserved.

"""Composition root: the SFX ports over the platform resources a deployment supplies.

A port is composed only when every resource it needs is present; otherwise it stays unbound
and its operations refuse. ``DecisionApprovalReader`` has no implementation and is not bound.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from agents.scenario_factory.autonomy import AutonomyGrantService
from agents.scenario_factory.blueprint import (
    SandboxBudgets,
    SandboxL2Profile,
    ScenarioApprovalService,
    blueprint_contributors,
    compose_sandbox_profile,
)
from agents.scenario_factory.contracts import (
    EngineeringHandoffRequest,
    EngineeringJobOutput,
    PrincipalRef,
    ScenarioBlueprint,
    SefJobRef,
)
from agents.scenario_factory.customer import CustomerAccess
from agents.scenario_factory.customer_map.rediagnosis import EventStarter
from agents.scenario_factory.deployment import DeploymentService, IncidentService, SuspensionBoard
from agents.scenario_factory.engineering import DeterministicScaffoldAdapter, require_outside_checkout
from agents.scenario_factory.engineering.agentic import AgenticEngineeringAdapter
from agents.scenario_factory.engineering.agentic.ledger import DocumentStoreSubmissionLedger
from agents.scenario_factory.engineering.delegated import DelegatedEngineeringAdapter, DelegatedSubmitSettings
from agents.scenario_factory.evaluation import ScenarioEvaluationService
from agents.scenario_factory.execution import (
    DeliveredPackage,
    MeasurementShaSource,
    SandboxRunRecorder,
    SandboxRuntime,
    SandboxScenarioRunner,
)
from agents.scenario_factory.handover.publish import ResultPublisher
from agents.scenario_factory.intake import MalwareScanner
from agents.scenario_factory.intake.erasure import ContentEraser
from agents.scenario_factory.jobs import EngineeringJobService, SandboxRunClaims
from agents.scenario_factory.mission.driver import MissionDriver
from agents.scenario_factory.mission.engineering_adapter import DelegatedCandidateEngineering
from agents.scenario_factory.mission.errors import MissionRefused
from agents.scenario_factory.mission.gates_adapter import SafetyCandidateGates
from agents.scenario_factory.mission.ports import MissionOrder
from agents.scenario_factory.mission.runner_adapter import SandboxCandidateRunner
from agents.scenario_factory.mission.step_job import MissionStepService
from agents.scenario_factory.persistence import (
    MissionStore,
    ScenarioCheckpointStore,
    ScenarioSessionStore,
    SfxArtifactStore,
    SfxScope,
)
from agents.scenario_factory.proposal.approval import ProposalApprovalService
from agents.scenario_factory.register.approval import IntegrationUseApprovalService
from agents.scenario_factory.reporting import PlatformEventEvidence
from agents.scenario_factory.resolution.resolver import CatalogSnapshotSource
from agents.scenario_factory.safety import (
    RecordedSafetyGates,
    SafetyEngineeringGates,
    SafetyGateService,
    SandboxProfileSource,
)
from agents.scenario_factory.services.approvals import RecordedBlueprintApprovals
from agents.scenario_factory.services.case_inputs import ReleasedFixtures
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.services.discovery_records import StoredDiscoveryRecords
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.takeover.scenario_list import ScenarioList
from agents.scenario_factory.testplan import RuntimeRequestFactory
from agents.scenario_factory.value.service import BusinessMeasurementReader
from intergrax.collaborative_work.content_storage import ArtifactContentStore
from intergrax.collaborative_work.decision_binding_composition import build_collaborative_decision_binding_service
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.collaborative_work.repository import (
    ArtifactPublicationRepository,
    AssignmentRepository,
    CollaborativeDecisionBindingRepository,
    WorkArtifactRepository,
    WorkArtifactVersionRepository,
    WorkItemExecutionLinkRepository,
    WorkItemRepository,
    WorkspaceMembershipRepository,
)
from intergrax.contracts.execution_evidence.persistence_port import EvidencePersistencePort
from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.integrations.contracts.document_store import (
    ConditionalDocumentStore,
)
from intergrax.integrations.contracts.document_store_process_durability import (
    document_store_survives_process_restart,
)
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.platform.enterprise_audit.repo_identity import read_repo_identity
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.nexus.session.session_manager import SessionManager
from intergrax.runtime.replay.metrics import ExecutionMetricsEngine
from intergrax.runtime.replay.replay_engine import ReplayEngine
from intergrax.runtime.vendor_knowledge.tenant_connection_document_store import (
    DocumentStoreTenantConnectionRepository,
)
from intergrax.runtime.vendor_knowledge.tenant_connections import TenantConnectionRepository

from scenario_studio_application.host.customer_composition import CustomerHosting, with_customer_ports

#: The host writes the run record itself; no caller is its author.
RUN_RECORDER_PRINCIPAL_ID = "scenario-studio-sandbox-runner"


@dataclass(frozen=True)
class CollaborativeWorkResources:
    work_items: WorkItemRepository
    artifacts: WorkArtifactRepository
    versions: WorkArtifactVersionRepository
    publication: ArtifactPublicationRepository
    content: ArtifactContentStore
    decision_bindings: CollaborativeDecisionBindingRepository
    enforcement_gate: CollaborativeWorkEnforcementGate
    #: Without it no shared-scope operation is allowed.
    memberships: WorkspaceMembershipRepository | None = None


@dataclass(frozen=True)
class JobResources:
    documents: ConditionalDocumentStore
    checkpoints: TaskCheckpointPersistence
    assignments: AssignmentRepository
    execution_links: WorkItemExecutionLinkRepository
    retry_policy: RetryPolicy


@dataclass(frozen=True)
class SandboxResources:
    #: The runtime of one tenant for one delivered package.
    runtimes: Callable[[str, DeliveredPackage], SandboxRuntime]
    requests: RuntimeRequestFactory
    replay: ReplayEngine
    metrics: ExecutionMetricsEngine
    #: Trusted statement of the measured source revision; else the configured checkout states it.
    measurement: MeasurementShaSource | None = None


@dataclass(frozen=True)
class StudioResources:
    collaborative_work: CollaborativeWorkResources | None = None
    #: A factory where the storage is bound to the thread that created it.
    session_manager: SessionManager | Callable[[], SessionManager] | None = None
    jobs: JobResources | None = None
    sandbox: SandboxResources | None = None
    #: Persisted runtime events; a run report names them as evidence.
    run_events: EvidencePersistencePort | None = None
    business_measurements: BusinessMeasurementReader | None = None
    #: The capability catalog a blueprint resolves against.
    capability_catalog: CatalogSnapshotSource | None = None
    #: The scenarios that exist, as the checkout of this host lists them.
    scenario_list: ScenarioList | None = None
    #: Over the object storage of the scenario records.
    content_eraser: ContentEraser | None = None
    #: The platform decision mechanism; without it no approval is made or honoured.
    decisions: PlatformApprovalDecisions | None = None
    #: Used when no collaborative work (which carries its own) is composed.
    memberships: WorkspaceMembershipRepository | None = None
    #: The tenant's connection records of the platform; without them the register refuses as unbound.
    tenant_connections: TenantConnectionRepository | None = None
    #: What opening and closing a customer change, and the ledger the audit export reads.
    customer_access: CustomerAccess | None = None
    write_ledger: IdempotencyStore | None = None
    #: Deployed scenarios keep their storage here; a closing removes a customer's part and delivers beside it.
    runtime_root: Path | None = None
    export_root: Path | None = None


class CheckoutMeasurementSha:
    """The commit of the configured source checkout; a modified checkout states nothing."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def measurement_sha(self) -> str:
        try:
            identity = read_repo_identity(self._root)
        except (OSError, subprocess.CalledProcessError) as error:
            raise SfxError("sfx.run.measurement_unavailable", "the measured checkout cannot be read") from error
        if identity.dirty:
            raise SfxError("sfx.run.measurement_unavailable", "the measured checkout has uncommitted changes")
        return identity.head_sha


def compose_ports(
    resources: StudioResources,
    *,
    workspace_root: str | None,
    job_worker_principal_id: str | None,
    sandbox_budgets: str | None = None,
    sandbox_authority_level: str = "L2",
    measurement_repo_root: str | None = None,
    malware_scanner: MalwareScanner | None = None,
    discovery_model: LLMAdapter | None = None,
    host_tenant_id: str | None = None,
) -> SfxPorts:
    budgets = None if sandbox_budgets is None else SandboxBudgets.model_validate_json(sandbox_budgets)
    if sandbox_authority_level != "L1" and sandbox_authority_level != "L2":
        raise ValueError("the sandbox authority level is L1 or L2")
    # Refused at start: with such a root every engineering job would fail, one by one.
    root = None if workspace_root is None else require_outside_checkout(Path(workspace_root))
    safety = SafetyGateService()
    # Ports that need no scenario records stay bound when records are absent.
    base = SfxPorts(
        job_worker_principal_id=job_worker_principal_id,
        workspace_root=root,
        malware_scanner=malware_scanner,
        safety=safety,
        run_evidence=None if resources.run_events is None else PlatformEventEvidence(resources.run_events),
        business_measurements=resources.business_measurements,
        capability_catalog=resources.capability_catalog,
        scenario_list=resources.scenario_list,
        memberships=resources.memberships,
        sandbox_budgets=budgets,
        sandbox_authority_level=sandbox_authority_level,
        decision_approvals=resources.decisions,
        discovery_model=discovery_model,
    )
    work = resources.collaborative_work
    if work is None:
        return base
    records = SfxArtifactStore(
        work_items=work.work_items,
        artifacts=work.artifacts,
        versions=work.versions,
        publication=work.publication,
        content=work.content,
        decision_bindings=work.decision_bindings,
    )
    publisher = ResultPublisher(records=records, content=work.content, clock=lambda: datetime.now(UTC))
    approvals = ScenarioApprovalService(
        bindings=build_collaborative_decision_binding_service(
            work_item_repository=work.work_items,
            work_artifact_version_repository=work.versions,
            binding_repository=work.decision_bindings,
            enforcement_gate=work.enforcement_gate,
        ),
        artifact_versions=work.versions,
        authority=work.enforcement_gate,
        decisions=resources.decisions,
    )
    proposal_approvals = ProposalApprovalService(
        bindings=build_collaborative_decision_binding_service(
            work_item_repository=work.work_items,
            work_artifact_version_repository=work.versions,
            binding_repository=work.decision_bindings,
            enforcement_gate=work.enforcement_gate,
        ),
        artifact_versions=work.versions,
        authority=work.enforcement_gate,
        decisions=resources.decisions,
    )
    use_approvals = IntegrationUseApprovalService(
        bindings=build_collaborative_decision_binding_service(
            work_item_repository=work.work_items,
            work_artifact_version_repository=work.versions,
            binding_repository=work.decision_bindings,
            enforcement_gate=work.enforcement_gate,
        ),
        artifact_versions=work.versions,
        authority=work.enforcement_gate,
        decisions=resources.decisions,
    )
    approval_source = RecordedBlueprintApprovals(records, approvals)
    # A stop holds for the scenario worker that reads the same document store.
    suspensions = None
    if resources.jobs is not None and document_store_survives_process_restart(resources.jobs.documents):
        suspensions = SuspensionBoard(resources.jobs.documents)
    recorded_safety = RecordedSafetyGates(records)
    jobs = None
    agentic = None
    delegated = None
    sandbox_runs = None
    if resources.jobs is not None:
        sandbox_runs = SandboxRunClaims(
            ScenarioCheckpointStore(resources.jobs.checkpoints), DocumentStoreTaskQueue(resources.jobs.documents)
        )
        jobs = EngineeringJobService(
            records=records,
            checkpoints=ScenarioCheckpointStore(resources.jobs.checkpoints),
            queue=DocumentStoreTaskQueue(resources.jobs.documents),
            assignments=resources.jobs.assignments,
            execution_links=resources.jobs.execution_links,
            port=DeterministicScaffoldAdapter(approval_source),
            retry_policy=resources.jobs.retry_policy,
        )
        profiles = _sandbox_profiles(budgets, sandbox_authority_level)
        # Settings default to disabled; without configured budgets the gates reject.
        agentic = AgenticEngineeringAdapter(
            approvals=approval_source,
            ledger=DocumentStoreSubmissionLedger(resources.jobs.documents),
            gates=SafetyEngineeringGates(safety, profiles),
        )
        ledger = DocumentStoreSubmissionLedger(resources.jobs.documents)
        missions = MissionStore(records)

        def delegate(actor: PrincipalRef) -> DelegatedEngineeringAdapter:
            # Delegation stays off: OD-SFX-R2-01 is not signed.
            return DelegatedEngineeringAdapter(
                approvals=approval_source,
                ledger=ledger,
                missions=missions,
                actor=actor,
                delegation=DelegatedSubmitSettings(enabled=False),
                gates=SafetyEngineeringGates(safety, profiles),
            )

        delegated = delegate
    sandbox = None
    sandbox_runtime: Callable[[str, DeliveredPackage], SandboxRuntime] | None = None
    measurement = None if resources.sandbox is None else resources.sandbox.measurement
    if measurement is None and measurement_repo_root is not None:
        measurement = CheckoutMeasurementSha(Path(measurement_repo_root).resolve())
    if resources.sandbox is not None and measurement is not None:
        sandbox = SandboxScenarioRunner(
            approvals=approvals,
            safety_gates=recorded_safety,
            requests=resources.sandbox.requests,
            replay=resources.sandbox.replay,
            inputs=ReleasedFixtures(records, work.content),
            metrics=resources.sandbox.metrics,
            exclusive_runs=sandbox_runs,
            recorder=SandboxRunRecorder(
                records=records,
                clock=lambda: datetime.now(UTC),
                source=measurement,
                recorded_by=PrincipalRef(principal_id=RUN_RECORDER_PRINCIPAL_ID, actor_kind="SYSTEM"),
            ),
        )
        sandbox_runtime = resources.sandbox.runtimes

    mission_steps = None
    if resources.jobs is not None:
        # No activation is passed: BOUNDED_AUTONOMOUS stays off until OD-SFX-R2-01 is signed.
        grants = AutonomyGrantService(records=records, missions=MissionStore(records), approvals=approvals)
        drivers = None
        if sandbox is not None and delegated is not None:
            drivers = _mission_drivers(
                records=records,
                grants=grants,
                approvals=approval_source,
                delegate=delegated,
                ledger=DocumentStoreSubmissionLedger(resources.jobs.documents),
                safety=safety,
                recorded_safety=recorded_safety,
                sandbox=sandbox,
            )
        mission_steps = MissionStepService(
            records=records,
            grants=grants,
            queue=DocumentStoreTaskQueue(resources.jobs.documents),
            drivers=drivers,
        )

    connections = resources.tenant_connections
    if connections is None and resources.jobs is not None:
        connections = DocumentStoreTenantConnectionRepository(resources.jobs.documents)

    incidents = _incidents(resources.jobs, records, lambda: datetime.now(UTC))
    ports = replace(
        base,
        connections=connections,
        suspensions=suspensions,
        records=records,
        work_items=work.work_items,
        decision_bindings=work.decision_bindings,
        sessions=None
        if resources.session_manager is None
        else ScenarioSessionStore(resources.session_manager, records),
        approvals=approvals,
        proposal_approvals=proposal_approvals,
        jobs=jobs,
        mission_steps=mission_steps,
        recorded_safety=recorded_safety,
        sandbox=sandbox,
        sandbox_runs=sandbox_runs,
        sandbox_runtime=sandbox_runtime,
        evaluation=ScenarioEvaluationService(records),
        agentic=agentic,
        discovery_records=StoredDiscoveryRecords(records),
        delegated=delegated,
        content_store=work.content,
        content_eraser=resources.content_eraser,
        memberships=work.memberships,
        use_approvals=use_approvals,
        result_publisher=publisher,
        incidents=incidents,
    )
    return with_customer_ports(
        ports,
        CustomerHosting(
            host_tenant_id=host_tenant_id,
            access=resources.customer_access,
            write_ledger=resources.write_ledger,
            workspace_root=root,
            runtime_root=resources.runtime_root,
            export_root=resources.export_root,
        ),
        records=records,
        work_items=work.work_items,
        versions=work.versions,
        bindings=work.decision_bindings,
        gate=work.enforcement_gate,
        decisions=resources.decisions,
        content=work.content,
        scanner=malware_scanner,
        eraser=resources.content_eraser,
        incidents=incidents,
        clock=lambda: datetime.now(UTC),
    )


def with_rediagnosis_starter(ports: SfxPorts, starter: EventStarter | None) -> SfxPorts:
    """Bind the event start of the scenario worker: it exists only with jobs, a durable store and hosted
    packages, and without it a repeated diagnosis stays refused as unbound.
    """
    return ports if starter is None else replace(ports, rediagnosis_starter=starter)


def with_deployments(ports: SfxPorts, deployments: DeploymentService | None) -> SfxPorts:
    """Bind deploying: it exists only where the scenario worker composes a hosting."""
    return ports if deployments is None else replace(ports, deployments=deployments)


class _NoCandidateBuildRecords:
    """No composition records an external build of a mission candidate yet; every one is refused."""

    def submitted(
        self, scope: SfxScope, request: EngineeringHandoffRequest, job: SefJobRef, actor: PrincipalRef
    ) -> None:
        raise MissionRefused("builds_unavailable", "this host cannot record the build of a candidate")

    def settled(
        self,
        scope: SfxScope,
        request: EngineeringHandoffRequest,
        job: SefJobRef,
        output: EngineeringJobOutput | None,
        actor: PrincipalRef,
    ) -> object:
        raise MissionRefused("builds_unavailable", "this host cannot record the build of a candidate")


def _incidents(
    jobs: JobResources | None, records: SfxArtifactStore, clock: Callable[[], datetime]
) -> IncidentService | None:
    """The kill switch needs a store that keeps a stop across a restart; without one it refuses as unbound."""
    if jobs is None or not document_store_survives_process_restart(jobs.documents):
        return None
    return IncidentService(records=records, board=SuspensionBoard(jobs.documents), clock=clock)


def _mission_drivers(
    *,
    records: SfxArtifactStore,
    grants: AutonomyGrantService,
    approvals: RecordedBlueprintApprovals,
    delegate: Callable[[PrincipalRef], DelegatedEngineeringAdapter],
    ledger: DocumentStoreSubmissionLedger,
    safety: SafetyGateService,
    recorded_safety: RecordedSafetyGates,
    sandbox: SandboxScenarioRunner,
) -> Callable[[SfxScope, MissionOrder], MissionDriver]:
    """The driver of one order. No candidate tree source is composed, so nothing is judged or run."""

    def driver(scope: SfxScope, order: MissionOrder) -> MissionDriver:
        currency = grants.read(scope, order.scenario_id, order.mission_id).envelope.cost_budget.currency
        ref = order.blueprint_ref
        blueprint = records.get(scope, ref.artifact_id, ref.version, ScenarioBlueprint)
        if blueprint is None or blueprint.canonical_digest != ref.canonical_digest:
            raise MissionRefused("blueprint_unavailable", "the blueprint of the order is not in this scope")
        return MissionDriver(
            records=records,
            grants=grants,
            engineering=DelegatedCandidateEngineering(
                records=records,
                grants=grants,
                adapter=delegate(order.actor),
                ledger=ledger,
                currency=currency,
                builds=_NoCandidateBuildRecords(),
            ),
            gates=SafetyCandidateGates(service=safety, verdicts=recorded_safety),
            safety=recorded_safety,
            runner=SandboxCandidateRunner(
                records=records,
                grants=grants,
                approvals=approvals,
                runner=sandbox,
                contributors=blueprint_contributors(records, scope, blueprint),
                currency=currency,
            ),
        )

    return driver


def _sandbox_profiles(budgets: SandboxBudgets | None, authority_level: str) -> SandboxProfileSource:
    """The profile ``sfx.check_safety`` derives from an approved blueprint; none without budgets."""

    def profile(_tenant_id: str, blueprint: ScenarioBlueprint) -> SandboxL2Profile | None:
        if budgets is None:
            return None
        return compose_sandbox_profile(blueprint, budgets, authority_level=authority_level)

    return profile
