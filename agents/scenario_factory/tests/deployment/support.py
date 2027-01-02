# © Artur Czarnecki. All rights reserved.

"""Test doubles of the deployment tests: decision owner, package delivery, loader, clock and stores.

None of them is evidence of a real admission; the decisions here are test decisions.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentRecord, DocumentStore
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue

from agents.scenario_factory.contracts import PackageIdentity, PrincipalRef
from agents.scenario_factory.deployment import (
    AdmissionDecisionView,
    AdmissionGate,
    DeploymentOrder,
    DeploymentService,
    DeploymentStarter,
    RollbackTarget,
    ScenarioComposer,
    ScenarioRuntimeBuilder,
    ScheduleSpec,
    StartLedger,
    StartPlan,
    SuspensionBoard,
)
from agents.scenario_factory.engineering import generated_tree_digest
from agents.scenario_factory.measurement.contracts import MeasurementPlan
from agents.scenario_factory.measurement.service import LaunchGate, MeasurementPlanService
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.tests.measurement.support import AnyApproval, approval_of, terms
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, WORK_ITEM, Backend

DEPLOYMENT = "dep-1"
PERSON = PrincipalRef(principal_id="user-1", actor_kind="HUMAN")
T0 = datetime(2027, 3, 1, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def move(self, **delta: float) -> None:
        self.now = self.now + timedelta(**delta)


class Decisions:
    """The admission owner's side; the factory only reads it."""

    def __init__(self) -> None:
        self.held: dict[str, AdmissionDecisionView] = {}

    def current(self, decision_id: str) -> AdmissionDecisionView | None:
        return self.held.get(decision_id)

    def issue(self, decision_id: str, package: PackageIdentity, **changes: object) -> None:
        fields: dict[str, object] = {
            "decision_id": decision_id,
            "kind": "TEST",
            "issued_by": PrincipalRef(principal_id="test-admission-owner", actor_kind="HUMAN"),
            "tenant_id": SCOPE.tenant_id,
            "environment_class": "LAB",
            "package": package,
            "issued_at": T0 - timedelta(days=1),
            "expires_at": T0 + timedelta(days=30),
            "revoked": False,
        }
        self.held[decision_id] = AdmissionDecisionView.model_validate({**fields, **changes})


class Packages:
    """Delivered application trees by package id and version."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self.roots: dict[tuple[str, str], Path] = {}

    def deliver(self, version: str, package_id: str = "echo-scenario") -> PackageIdentity:
        tree = self._root / f"{package_id}-{version}"
        tree.mkdir(parents=True)
        (tree / "scenario.json").write_text(json.dumps({"app_id": "echo_scenario", "version": version}), "utf-8")
        self.roots[(package_id, version)] = tree
        return PackageIdentity(
            package_id=package_id, package_version=version, package_checksum=generated_tree_digest(tree)
        )

    def root(self, scope: SfxScope, package: PackageIdentity) -> Path | None:
        return self.roots.get((package.package_id, package.package_version))


@dataclass
class StubRuntime:
    tenant_id: str
    version: str
    closed: bool = False

    def close(self) -> None:
        self.closed = True


class Builder:
    """Reads the tree and composes nothing; the real runtime is proved at the Tier-3 host."""

    def __init__(self) -> None:
        self.loaded: list[str] = []

    def build(self, root: Path, *, tenant_id: str, storage: Path, document_store: DocumentStore) -> StubRuntime:
        version = json.loads((root / "scenario.json").read_text("utf-8"))["version"]
        self.loaded.append(version)
        return StubRuntime(tenant_id, version)


class DurableStore(InMemoryDocumentStore):
    """A document store journalled to a file: a new instance over the file holds the same rows."""

    @property
    def survives_process_restart(self) -> bool:
        return True

    def __init__(self, path: Path) -> None:
        super().__init__()
        self._path = path
        self._journal = threading.RLock()
        lines = path.read_text("utf-8").splitlines() if path.exists() else []
        for line in lines:
            operation, partition, row, data = json.loads(line)
            if operation == "put":
                super().put(DocumentRecord(partition_key=partition, row_key=row, data=data))
            else:
                super().delete(partition, row)

    def _log(self, operation: str, partition: str, row: str, data: object) -> None:
        with self._path.open("a", encoding="utf-8") as journal:
            journal.write(json.dumps([operation, partition, row, data]) + "\n")

    def put(self, document: DocumentRecord) -> None:
        with self._journal:
            super().put(document)
            self._log("put", document.partition_key, document.row_key, dict(document.data))

    def put_if_absent(self, document: DocumentRecord) -> bool:
        with self._journal:
            written = super().put_if_absent(document)
            if written:
                self._log("put", document.partition_key, document.row_key, dict(document.data))
            return written

    def replace_if_match(self, *, expected: DocumentRecord, replacement: DocumentRecord) -> bool:
        with self._journal:
            replaced = super().replace_if_match(expected=expected, replacement=replacement)
            if replaced:
                self._log("put", replacement.partition_key, replacement.row_key, dict(replacement.data))
            return replaced

    def delete(self, partition_key: str, row_key: str) -> None:
        with self._journal:
            super().delete(partition_key, row_key)
            self._log("delete", partition_key, row_key, None)

    def delete_if_match(self, *, expected: DocumentRecord) -> bool:
        with self._journal:
            deleted = super().delete_if_match(expected=expected)
            if deleted:
                self._log("delete", expected.partition_key, expected.row_key, None)
            return deleted


class Queue(DocumentStoreTaskQueue):
    """The platform queue; it notes the job ids and can fail as a dying process does."""

    def __init__(self, store: InMemoryDocumentStore) -> None:
        super().__init__(store)
        self.job_ids: set[str] = set()
        self.broken = False

    def enqueue(self, request: TaskRequest) -> TaskHandle:
        if self.broken:
            raise ConnectionError("the queue is gone")
        handle = super().enqueue(request)
        self.job_ids.add(handle.task_id)
        return handle


def plan(**changes: object) -> StartPlan:
    schedule = ScheduleSpec(rule_id="hourly", interval_seconds=3600, cron=None, timezone="UTC", start_at=T0.isoformat())
    fields: dict[str, object] = {"schedule": schedule, "event_types": ("invoice.received",), "person": True}
    return StartPlan.model_validate({**fields, **changes})


@dataclass
class World:
    """One process over the durable stores; ``restarted`` builds a new one over the same files."""

    tmp_path: Path
    backend: Backend
    clock: Clock = field(default_factory=Clock)
    decisions: Decisions = field(default_factory=Decisions)
    builder: ScenarioRuntimeBuilder = field(default_factory=Builder)
    packages: Packages = field(init=False)

    def __post_init__(self) -> None:
        self.packages = Packages(self.tmp_path / "packages")
        self.old = self.packages.deliver("1.0.0")
        self.new = self.packages.deliver("1.1.0")
        self.decisions.issue("decision-old", self.old)
        self.decisions.issue("decision-new", self.new)
        self.plan: MeasurementPlan = MeasurementPlanService(records=self.backend.records, clock=self.clock).propose(
            SCOPE, work_item_id=WORK_ITEM, scenario_id=SCENARIO, terms=terms(), created_by=PERSON
        )
        self.restart()

    def restart(self) -> None:
        self.documents = DurableStore(self.tmp_path / "documents.jsonl")
        self.queue = Queue(self.documents)
        self.gate = AdmissionGate(source=self.decisions, test_tenant_id=SCOPE.tenant_id)
        self.board = SuspensionBoard(self.documents)
        composer = self.composer = ScenarioComposer(
            packages=self.packages,
            builder=self.builder,
            storage_root=self.tmp_path / "runtime",
            document_store=lambda _tenant: InMemoryDocumentStore(),
        )
        self.service = DeploymentService(
            records=self.backend.records,
            gate=self.gate,
            composer=composer,
            board=self.board,
            launch_gate=LaunchGate(records=self.backend.records, approvals=AnyApproval()),
            clock=self.clock,
        )
        self.starter = self.new_starter()

    def new_starter(self, **options: object) -> DeploymentStarter:
        return DeploymentStarter(
            records=self.backend.records,
            gate=self.gate,
            ledger=StartLedger(self.documents),
            queue=self.queue,
            board=self.board,
            clock=self.clock,
            **options,  # type: ignore[arg-type]
        )

    def order(self, **changes: object) -> DeploymentOrder:
        fields: dict[str, object] = {
            "scenario_id": SCENARIO,
            "work_item_id": WORK_ITEM,
            "deployment_id": DEPLOYMENT,
            "environment_class": "LAB",
            "package": self.new,
            "decision_id": "decision-new",
            "plan_approval": approval_of(self.plan),
            "rollback": RollbackTarget(package=self.old, decision_id="decision-old"),
            "start": plan(),
        }
        return DeploymentOrder(**{**fields, **changes})  # type: ignore[arg-type]

    def composed_versions(self) -> list[str]:
        assert isinstance(self.builder, Builder)
        return self.builder.loaded

    def kinds(self) -> list[str]:
        return sorted(row["kind"] for row in self.starter.anomalies(SCOPE, SCENARIO, DEPLOYMENT))
