# © Artur Czarnecki. All rights reserved.

"""Builds synthetic starting conditions for a rehearsal in an EMPTY directory.

It deploys one scenario in LAB with a test admission decision, leaves one person start queued and one
write attempt open and holds one synthetic customer file. The approval, the scanner and the runtime
builder are stand-ins and prove nothing. It raises no alert.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from agents.scenario_factory import contracts as c
from agents.scenario_factory.deployment import (
    AdmissionGate,
    DeploymentOrder,
    DeploymentService,
    DeploymentStarter,
    RollbackTarget,
    ScenarioComposer,
    ScheduleSpec,
    StartLedger,
    StartPlan,
    SuspensionBoard,
)
from agents.scenario_factory.deployment.partitions import suspension_partition
from agents.scenario_factory.engineering import generated_tree_digest
from agents.scenario_factory.intake import (
    CustomerDataPlane,
    CustomerDataProcessingRecord,
    IntakeScope,
    MalwareScanResult,
    MalwareVerdict,
    ObjectStorageContentEraser,
    ProcessingRef,
    SourceIntakeService,
    SourceUpload,
)
from agents.scenario_factory.measurement.contracts import MeasurementPeriod, MeasurementPlan, PlanTerms
from agents.scenario_factory.measurement.service import LaunchGate, MeasurementPlanService
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from ops_common import Stores, clock, open_stores, parser, person, run
from ops_deployment import DecisionFile, PackageDirectory
from rehearsal_parts import StandInBuilder

SCENARIO, WORK_ITEM, DEPLOYMENT, MISSION = "ref1", "work-item-ref1", "dep-1", "mission-ref-1"
OPERATOR, REVIEWER = person("user-setup"), person("user-reviewer")


class AnyApproval:
    """Stand-in: takes a reference that names the digest of the plan, with no binding behind it."""

    def require_valid(
        self,
        approval: c.ScenarioApprovalRef,
        artifact: c.SfxArtifactRecord,
        *,
        approval_kind: c.ApprovalKind,
        contributors: tuple[c.PrincipalRef, ...],
    ) -> None:
        if approval.approved_artifact_digest != artifact.canonical_digest:
            raise ValueError("sfx.approval.stale_digest: another version")


class CleanScanner:
    """Stand-in: no malware detection."""

    def scan(self, *, content: bytes, content_digest: str) -> MalwareScanResult:
        return MalwareScanResult(verdict=MalwareVerdict.CLEAN, content_digest=content_digest)


def _package(root: Path, version: str) -> c.PackageIdentity:
    tree = root / f"echo-scenario-{version}"
    tree.mkdir(parents=True)
    (tree / "scenario.json").write_text(json.dumps({"app_id": "echo_scenario", "version": version}), "utf-8")
    return c.PackageIdentity(
        package_id="echo-scenario", package_version=version, package_checksum=generated_tree_digest(tree)
    )


def _decision(stores: Stores, decision_id: str, package: c.PackageIdentity, now: datetime) -> dict[str, object]:
    return {
        "decision_id": decision_id,
        "kind": "TEST",
        "issued_by": {"principal_id": "test-admission-owner", "actor_kind": "HUMAN"},
        "tenant_id": stores.scope.tenant_id,
        "environment_class": "LAB",
        "package": package.model_dump(mode="json"),
        "issued_at": (now - timedelta(days=1)).isoformat(),
        "expires_at": (now + timedelta(days=30)).isoformat(),
        "revoked": False,
    }


def _approval(plan: MeasurementPlan, now: datetime) -> c.ScenarioApprovalRef:
    return c.ScenarioApprovalRef.sealed(
        tenant_id=plan.tenant_id,
        workspace_id=plan.workspace_id,
        work_item_id=plan.work_item_id,
        binding_id="binding-rehearsal",
        approval_kind="MEASUREMENT_PLAN_APPROVAL",
        work_artifact_version_ref=c.WorkArtifactVersionLocator(
            work_artifact_id=plan.artifact_id, work_artifact_version_id=f"{plan.artifact_id}:v{plan.version}"
        ),
        approved_artifact_digest=plan.canonical_digest,
        decision_proposal_ref=c.DecisionProposalLocator(decision_id="d-1", lineage_version="1", branch_id="main"),
        approver=c.HumanApprover(principal_id=REVIEWER.principal_id, actor_kind="HUMAN"),
        created_at=now.isoformat(),
    )


def _deploy(stores: Stores, root: Path) -> None:
    now = clock()
    old, new = _package(root / "packages", "1.0.0"), _package(root / "packages", "1.1.0")
    decisions = root / "decisions.json"
    entries = [_decision(stores, "decision-old", old, now), _decision(stores, "decision-new", new, now)]
    decisions.write_text(json.dumps(entries, indent=2), "utf-8")
    plan = MeasurementPlanService(records=stores.records, clock=clock).propose(
        stores.scope,
        work_item_id=WORK_ITEM,
        scenario_id=SCENARIO,
        terms=PlanTerms(
            metric="invoices matched without a person",
            unit="percent",
            baseline="41.5",
            period=MeasurementPeriod(start=now.isoformat(), end=(now + timedelta(days=30)).isoformat()),
            source="synthetic ledger export",
            calculation="matched / received * 100",
            owner=OPERATOR,
        ),
        created_by=OPERATOR,
    )
    board = SuspensionBoard(stores.documents)
    gate = AdmissionGate(source=DecisionFile(decisions), test_tenant_id=stores.scope.tenant_id)
    service = DeploymentService(
        records=stores.records,
        gate=gate,
        composer=ScenarioComposer(
            packages=PackageDirectory(root / "packages"),
            builder=StandInBuilder(),
            storage_root=root / "runtime",
            document_store=lambda _tenant: stores.documents,
        ),
        board=board,
        launch_gate=LaunchGate(records=stores.records, approvals=AnyApproval()),
        clock=clock,
    )
    schedule = ScheduleSpec(
        rule_id="minutely", interval_seconds=60, cron=None, timezone="UTC", start_at=now.isoformat()
    )
    order = DeploymentOrder(
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        deployment_id=DEPLOYMENT,
        environment_class="LAB",
        package=new,
        decision_id="decision-new",
        rollback=RollbackTarget(package=old, decision_id="decision-old"),
        start=StartPlan(schedule=schedule, event_types=("invoice.received",), person=True),
        plan_approval=_approval(plan, now),
    )
    service.deploy(stores.scope, order, deployed_by=OPERATOR)
    DeploymentStarter(
        records=stores.records,
        gate=gate,
        ledger=StartLedger(stores.documents),
        queue=DocumentStoreTaskQueue(stores.documents),
        board=board,
        clock=clock,
    ).person(stores.scope, SCENARIO, DEPLOYMENT, request_id="request-1", requested_by=OPERATOR)
    # A write whose process died: it was opened and never closed.
    board.begin_write(stores.scope, SCENARIO, key="sha256:" + "e" * 64)


def _hold_data(stores: Stores) -> None:
    now = clock()
    ref = ProcessingRef(stores.scope, WORK_ITEM, SCENARIO, "processing-1")
    plane = CustomerDataPlane(
        records=stores.records,
        intake=SourceIntakeService(content_store=stores.content, scanner=CleanScanner()),
        eraser=ObjectStorageContentEraser(stores.objects),
        clock=clock,
    )
    record = CustomerDataProcessingRecord.sealed(
        tenant_id=stores.scope.tenant_id,
        workspace_id=stores.scope.workspace_id,
        work_item_id=WORK_ITEM,
        scenario_id=SCENARIO,
        artifact_id=ref.artifact_id(),
        version=1,
        created_at=now,
        created_by=OPERATOR,
        processing_id=ref.processing_id,
        mission_id=MISSION,
        data_origin="SYNTHETIC",
        legal_basis="synthetic rehearsal",
        purpose="invoice reconciliation",
        environment_classes=("CUSTOMER_SANDBOX",),
        source_origins=("rehearsal generator",),
        retention_until=now + timedelta(days=30),
        sub_processors=(),
    )
    plane.register(ref, record)
    upload = SourceUpload(
        source_id="src-1",
        source_kind="TEXT",
        origin="rehearsal generator",
        data_classification="SYNTHETIC_LAB",
        allowed_use_scope="DISCOVERY_ONLY",
        content=b"customer,amount\nSynthetic Person One,10\n",
    )
    plane.intake(
        ref,
        environment_class="CUSTOMER_SANDBOX",
        requested=IntakeScope(stores.scope.tenant_id, stores.scope.workspace_id, MISSION),
        uploads=[upload],
        principal=OPERATOR,
    )


def _setup(arguments: argparse.Namespace) -> None:
    root: Path = arguments.data.resolve().parent
    if arguments.data.exists() or (root / "packages").exists():
        raise SystemExit(f"{root} is not empty; name a --data directory in a new folder")
    with open_stores(arguments, create=True) as stores:
        journal = SuspensionBoard(stores.documents).journal
        partition = suspension_partition(stores.scope, SCENARIO)
        if journal.accepted_rows(partition) or journal.write_rows(partition):
            raise SystemExit("the document store already holds a rehearsal of this scope; use a new cluster or schema")
        stores.records.open_scenario(stores.scope, work_item_id=WORK_ITEM, principal_id="user-setup", at=clock())
        _deploy(stores, root)
        _hold_data(stores)
    print(f"READY data={arguments.data.resolve()} decisions={root / 'decisions.json'} packages={root / 'packages'}")


def main() -> None:
    _setup(parser(__doc__ or "").parse_args())


if __name__ == "__main__":
    run(main)
