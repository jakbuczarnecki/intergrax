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

from agents.scenario_factory.blueprint import (
    SandboxBudgets,
    SandboxL2Profile,
    ScenarioApprovalService,
    compose_sandbox_profile,
)
from agents.scenario_factory.contracts import PrincipalRef, ScenarioBlueprint
from agents.scenario_factory.engineering import DeterministicScaffoldAdapter
from agents.scenario_factory.engineering.agentic import AgenticEngineeringAdapter
from agents.scenario_factory.engineering.agentic.ledger import DocumentStoreSubmissionLedger
from agents.scenario_factory.engineering.delegated import DelegatedEngineeringAdapter, DelegatedSubmitSettings
from agents.scenario_factory.evaluation import ScenarioEvaluationService
from agents.scenario_factory.execution import (
    MeasurementShaSource,
    SandboxRunRecorder,
    SandboxRuntime,
    SandboxScenarioRunner,
)
from agents.scenario_factory.jobs import EngineeringJobService
from agents.scenario_factory.persistence import (
    MissionStore,
    ScenarioCheckpointStore,
    ScenarioSessionStore,
    SfxArtifactStore,
)
from agents.scenario_factory.reporting import PlatformEventEvidence
from agents.scenario_factory.resolution.resolver import CatalogSnapshotSource
from agents.scenario_factory.safety import (
    RecordedSafetyGates,
    SafetyEngineeringGates,
    SafetyGateService,
    SandboxProfileSource,
)
from agents.scenario_factory.services.approvals import RecordedBlueprintApprovals
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.services.discovery_records import StoredDiscoveryRecords
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.testplan import RuntimeRequestFactory
from agents.scenario_factory.value.service import BusinessMeasurementReader
from intergrax.applications._shared.scenario_runtime_baseline import ScenarioRuntimeComposition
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
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.platform.enterprise_audit.repo_identity import read_repo_identity
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.nexus.session.session_manager import SessionManager
from intergrax.runtime.replay.metrics import ExecutionMetricsEngine
from intergrax.runtime.replay.replay_engine import ReplayEngine

from scenario_studio_application.host.sandbox import SandboxRuntimeBinding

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
    #: The scenario composition of one tenant.
    compositions: Callable[[str], ScenarioRuntimeComposition]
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
    #: The platform decision mechanism; without it no approval is made or honoured.
    decisions: PlatformApprovalDecisions | None = None
    #: Used when no collaborative work (which carries its own) is composed.
    memberships: WorkspaceMembershipRepository | None = None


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
) -> SfxPorts:
    budgets = None if sandbox_budgets is None else SandboxBudgets.model_validate_json(sandbox_budgets)
    if sandbox_authority_level != "L1" and sandbox_authority_level != "L2":
        raise ValueError("the sandbox authority level is L1 or L2")
    root = None if workspace_root is None else Path(workspace_root).resolve()
    safety = SafetyGateService()
    # Ports that need no scenario records stay bound when records are absent.
    base = SfxPorts(
        job_worker_principal_id=job_worker_principal_id,
        workspace_root=root,
        safety=safety,
        run_evidence=None if resources.run_events is None else PlatformEventEvidence(resources.run_events),
        business_measurements=resources.business_measurements,
        capability_catalog=resources.capability_catalog,
        memberships=resources.memberships,
        sandbox_budgets=budgets,
        sandbox_authority_level=sandbox_authority_level,
        decision_approvals=resources.decisions,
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
    approval_source = RecordedBlueprintApprovals(records, approvals)
    recorded_safety = RecordedSafetyGates(records)
    jobs = None
    agentic = None
    delegated = None
    if resources.jobs is not None:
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
    sandbox_runtime: Callable[[str], SandboxRuntime] | None = None
    measurement = None if resources.sandbox is None else resources.sandbox.measurement
    if measurement is None and measurement_repo_root is not None:
        measurement = CheckoutMeasurementSha(Path(measurement_repo_root).resolve())
    if resources.sandbox is not None and measurement is not None:
        compositions = resources.sandbox.compositions
        sandbox = SandboxScenarioRunner(
            approvals=approvals,
            safety_gates=recorded_safety,
            requests=resources.sandbox.requests,
            replay=resources.sandbox.replay,
            metrics=resources.sandbox.metrics,
            recorder=SandboxRunRecorder(
                records=records,
                clock=lambda: datetime.now(UTC),
                source=measurement,
                recorded_by=PrincipalRef(principal_id=RUN_RECORDER_PRINCIPAL_ID, actor_kind="SYSTEM"),
            ),
        )

        def bind(tenant_id: str) -> SandboxRuntime:
            return SandboxRuntimeBinding(compositions(tenant_id))

        sandbox_runtime = bind

    return replace(
        base,
        records=records,
        sessions=None
        if resources.session_manager is None
        else ScenarioSessionStore(resources.session_manager, records),
        approvals=approvals,
        jobs=jobs,
        recorded_safety=recorded_safety,
        sandbox=sandbox,
        sandbox_runtime=sandbox_runtime,
        evaluation=ScenarioEvaluationService(records),
        agentic=agentic,
        discovery_records=StoredDiscoveryRecords(records),
        delegated=delegated,
        content_store=work.content,
        memberships=work.memberships,
    )


def _sandbox_profiles(budgets: SandboxBudgets | None, authority_level: str) -> SandboxProfileSource:
    """The profile ``sfx.check_safety`` derives from an approved blueprint; none without budgets."""

    def profile(_tenant_id: str, blueprint: ScenarioBlueprint) -> SandboxL2Profile | None:
        if budgets is None:
            return None
        return compose_sandbox_profile(blueprint, budgets, authority_level=authority_level)

    return profile
