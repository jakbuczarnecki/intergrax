# © Artur Czarnecki. All rights reserved.

"""One host of one customer over in-memory platform stores, with a fuse that crashes between writes."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from intergrax.collaborative_work.authority import CollaborativeWorkAuthorityResolver
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore
from intergrax.collaborative_work.decision_binding_composition import build_collaborative_decision_binding_service
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAuthorityDelegationRepository,
    InMemoryCollaborativeDecisionBindingRepository,
    InMemoryCollaborativeOperationPolicyProfileRepository,
    InMemoryCollaborativePolicyRepository,
    InMemoryPrincipalAuthorityRepository,
    InMemoryWorkItemRepository,
    InMemoryWorkspaceMembershipRepository,
    open_in_memory_artifact_repositories,
)
from intergrax.collaborative_work.policy_source import CollaborativePolicyEvaluator
from intergrax.runtime.execution.in_memory_decision_finalization_persistence import (
    InMemoryDecisionFinalizationPersistence,
)
from intergrax.runtime.human.persistence_contract import InMemoryHumanDecisionPersistence
from intergrax.runtime.nexus.session.in_memory_session_storage import InMemorySessionStorage
from intergrax.runtime.nexus.session.session_manager import SessionManager
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore

from agents.scenario_factory import contracts as c
from agents.scenario_factory.audit_export import (
    AuditExportApprovalRef,
    AuditExportApprovalService,
    AuditExportService,
    CustomerAuditManifest,
)
from agents.scenario_factory.customer import (
    ClosingResult,
    CustomerAccess,
    CustomerClosing,
    CustomerClosureApprovalRef,
    CustomerClosureApprovalService,
    CustomerClosureRequest,
    CustomerLimits,
    CustomerMember,
    CustomerOpening,
    CustomerOrder,
    CustomerProfile,
)
from agents.scenario_factory.customer.records import scan
from agents.scenario_factory.execution.action_approval import ActionApprovalService
from agents.scenario_factory.intake import (
    CustomerDataPlane,
    CustomerDataProcessingRecord,
    IntakeScope,
    ObjectStorageContentEraser,
    ProcessingRef,
    SourceIntakeService,
)
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.tests.blueprint.support import evidence, principal
from agents.scenario_factory.tests.deployment.stop_support import incidents
from agents.scenario_factory.tests.deployment.support import PERSON, T0, World
from agents.scenario_factory.tests.intake.support import MarkerScannerDouble, upload
from agents.scenario_factory.tests.persistence.support import (
    SCENARIO,
    SCOPE,
    WORK_ITEM,
    Backend,
    DictObjectStorage,
    open_scenario,
)

TENANT = SCOPE.tenant_id
HOME = SCOPE
SECOND = SfxScope(TENANT, "workspace-b")
SCOPES = (HOME, SECOND)
MARKER = "Zofia-Testowa-7731"
ADMIN, APPROVER, VIEWER = "user-admin", "user-approver", "user-viewer"
MISSION = "mission-ref-1"


def person(principal_id: str) -> c.PrincipalRef:
    return c.PrincipalRef(principal_id=principal_id, actor_kind="HUMAN")


def order(**changes: Any) -> CustomerOrder:
    fields: dict[str, Any] = {
        "workspace_ids": (HOME.workspace_id, SECOND.workspace_id),
        "members": (
            CustomerMember(principal_id=ADMIN, role="admin", approves=True),
            CustomerMember(principal_id=APPROVER, role="member", approves=True),
            CustomerMember(principal_id=VIEWER, role="observer", approves=False),
        ),
        "limits": CustomerLimits(retention_days=90, max_processings=1),
    }
    return CustomerOrder(**{**fields, **changes})


class Crash(Exception):
    """The process stops here."""


class Fuse:
    def __init__(self) -> None:
        self.left: int | None = None
        self.writes = 0

    def burn(self) -> None:
        if self.left == 0:
            raise Crash
        if self.left is not None:
            self.left -= 1
        self.writes += 1


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


class _Memberships(InMemoryWorkspaceMembershipRepository):
    def __init__(self, fuse: Fuse) -> None:
        super().__init__()
        self.fuse = fuse
        #: Crash where the closing starts to revoke, which is after the export.
        self.stop_at_revoke = False

    def create(self, command):
        self.fuse.burn()
        return super().create(command)

    def update(self, command):
        if self.stop_at_revoke:
            raise Crash
        self.fuse.burn()
        return super().update(command)


class _Authority(InMemoryPrincipalAuthorityRepository):
    def __init__(self, fuse: Fuse) -> None:
        super().__init__()
        self.fuse = fuse

    def create(self, command):
        self.fuse.burn()
        return super().create(command)

    def update(self, command):
        self.fuse.burn()
        return super().update(command)


class _Store(SfxArtifactStore):
    fuse: Fuse

    def append_envelope(self, *args: Any, **kwargs: Any) -> Any:
        self.fuse.burn()
        return super().append_envelope(*args, **kwargs)

    def publish(self, *args: Any, **kwargs: Any) -> Any:
        self.fuse.burn()
        return super().publish(*args, **kwargs)


class _Eraser(ObjectStorageContentEraser):
    fuse: Fuse

    def erase(self, **kwargs: Any) -> None:
        self.fuse.burn()
        super().erase(**kwargs)


class _UnusedRuntimeEvaluator:
    def evaluate_meaningful_side_effect(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("runtime policy is not applicable here")


class Customer:
    def __init__(self, root: Path) -> None:
        self.fuse = Fuse()
        self.clock = Clock()
        memberships = self.memberships = _Memberships(self.fuse)
        authority = _Authority(self.fuse)
        profiles = InMemoryCollaborativeOperationPolicyProfileRepository()
        work_items = InMemoryWorkItemRepository()
        artifacts = open_in_memory_artifact_repositories()
        bindings = InMemoryCollaborativeDecisionBindingRepository()
        self.objects = DictObjectStorage()
        records = self.records = _Store(
            work_items=work_items,
            artifacts=artifacts.artifact,
            versions=artifacts.version,
            publication=artifacts.publication,
            content=ObjectStorageArtifactContentStore(self.objects),
            decision_bindings=bindings,
        )
        records.fuse = self.fuse
        gate = CollaborativeWorkEnforcementGate(
            profile_repository=profiles,
            authority_resolver=CollaborativeWorkAuthorityResolver(
                membership_repository=memberships,
                delegation_repository=InMemoryAuthorityDelegationRepository(),
                principal_authority_repository=authority,
                clock=self.clock,
            ),
            policy_evaluator=CollaborativePolicyEvaluator(InMemoryCollaborativePolicyRepository()),
            runtime_policy_evaluator=_UnusedRuntimeEvaluator(),
        )
        decisions = PlatformApprovalDecisions(
            human_records=InMemoryHumanDecisionPersistence(), finalizations=InMemoryDecisionFinalizationPersistence()
        )
        wiring: dict[str, Any] = {
            "bindings": build_collaborative_decision_binding_service(
                work_item_repository=work_items,
                work_artifact_version_repository=artifacts.version,
                binding_repository=bindings,
                enforcement_gate=gate,
                clock=self.clock,
            ),
            "artifact_versions": artifacts.version,
            "authority": gate,
            "decisions": decisions,
        }
        self.approvals = CustomerClosureApprovalService(**wiring)
        self.audit = AuditExportService(
            records=records,
            bindings=wiring["bindings"],
            action_approvals=ActionApprovalService(**wiring),
            rejections=decisions,
            ledger=InMemoryIdempotencyStore(),
            approvals=AuditExportApprovalService(**wiring),
            clock=self.clock,
        )
        self.eraser = _Eraser(self.objects)
        self.eraser.fuse = self.fuse
        self.access = CustomerAccess(memberships=memberships, authority=authority, profiles=profiles)
        self.intake = SourceIntakeService(
            content_store=ObjectStorageArtifactContentStore(self.objects), scanner=MarkerScannerDouble()
        )
        self.plane = CustomerDataPlane(records=records, intake=self.intake, eraser=self.eraser, clock=self.clock)
        self.opening = CustomerOpening(
            host_tenant_id=TENANT, records=records, access=self.access, plane=self.plane, clock=self.clock
        )
        open_scenario(records)
        self.root = root
        self.destination = root / "export"
        self.deployment: World | None = None

    def closing(self) -> CustomerClosing:
        assert self.deployment is not None
        return CustomerClosing(
            host_tenant_id=TENANT,
            records=self.records,
            access=self.access,
            approvals=self.approvals,
            incidents=incidents(self.deployment),
            audit=self.audit,
            plane=self.plane,
            eraser=self.eraser,
            clock=self.clock,
        )

    def open(self, **changes: Any) -> CustomerProfile:
        return self.opening.open(TENANT, order(**changes), opened_by=person(ADMIN))

    def processing(self, name: str = "processing:1", days: int = 30) -> tuple[ProcessingRef, Any]:
        ref = ProcessingRef(HOME, WORK_ITEM, SCENARIO, name)
        created = self.clock()
        record = CustomerDataProcessingRecord.sealed(
            tenant_id=TENANT,
            workspace_id=HOME.workspace_id,
            work_item_id=WORK_ITEM,
            scenario_id=SCENARIO,
            artifact_id=ref.artifact_id(),
            version=1,
            created_at=_stamp(created),
            created_by=person(ADMIN),
            processing_id=name,
            mission_id=MISSION,
            data_origin="SYNTHETIC",
            legal_basis="contract DPA-1",
            purpose="invoice reconciliation",
            environment_classes=("CUSTOMER_SANDBOX",),
            source_origins=("REF-1 synthetic generator",),
            retention_until=_stamp(created + timedelta(days=days)),
            sub_processors=(),
        )
        return ref, record

    def work(self) -> None:
        """The customer takes data in and deploys a scheduled scenario."""
        ref, record = self.processing()
        self.opening.register_processing(HOME, ref, record)
        self.plane.intake(
            ref,
            environment_class="CUSTOMER_SANDBOX",
            requested=IntakeScope(TENANT, HOME.workspace_id, MISSION),
            uploads=[upload(f"customer,amount\n{MARKER},10\n".encode())],
            principal=person(ADMIN),
        )
        self.deploy()

    def deploy(self) -> None:
        sessions = SessionManager(InMemorySessionStorage())
        backend = Backend(records=self.records, sessions=sessions, content=self.objects, bindings=None)
        self.deployment = World(self.root, backend)
        self.deployment.service.deploy(HOME, self.deployment.order(), deployed_by=PERSON)

    def request(self, reason_code: str = "contract-ended") -> CustomerClosureRequest:
        return self.closing().request(HOME, reason_code=reason_code, requested_by=person(ADMIN))

    def approve(
        self, request: CustomerClosureRequest, subject: str = APPROVER, **overrides: Any
    ) -> CustomerClosureApprovalRef:
        return self.approvals.approve_closure(
            request=request,
            reviewed_digest=request.canonical_digest,
            approver=evidence(subject, tenant_id=TENANT, **overrides),
            principal=principal(subject, tenant_id=TENANT),
        )

    def approve_export(self, manifest: CustomerAuditManifest) -> AuditExportApprovalRef:
        return self.audit.approve(
            HOME,
            manifest=manifest,
            reviewed_digest=manifest.canonical_digest,
            approver=evidence(APPROVER, tenant_id=TENANT),
            principal=principal(APPROVER, tenant_id=TENANT),
        )

    def close(self, approval: CustomerClosureApprovalRef) -> ClosingResult:
        """The two calls of a closing: the second one carries the approved export."""
        result = self.closing().close(HOME, approval=approval, destination=self.destination)
        if result.manifest is None:
            return result
        return self.closing().close(
            HOME,
            approval=approval,
            destination=self.destination,
            export_approval=self.approve_export(result.manifest),
        )

    def memberships_of(self, principals: tuple[str, ...]) -> list[tuple[str, str, str]]:
        return [
            (scope.workspace_id, member.principal_id, member.status.value)
            for scope in SCOPES
            for principal_id in principals
            for member in [
                self.memberships.get_for_principal(
                    tenant_id=TENANT, workspace_id=scope.workspace_id, principal_id=principal_id
                )
            ]
            if member is not None
        ]

    def readable_erasable(self) -> list[str]:
        return [
            item.version.artifact_id
            for item in scan(self.records, SCOPES)
            if item.erasable and item.version.body is not None
        ]

    def marker_copies(self) -> int:
        return sum(MARKER.encode() in item.body for item in self.objects.objects.values())


def _stamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
