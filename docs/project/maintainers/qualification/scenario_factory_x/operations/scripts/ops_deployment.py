# © Artur Czarnecki. All rights reserved.

"""What the runbook scripts hand to the deployment services: decisions, packages and refusing stubs."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path

from agents.scenario_factory.contracts import (
    ApprovalKind,
    PackageIdentity,
    PrincipalRef,
    ScenarioApprovalRef,
    SfxArtifactRecord,
)
from agents.scenario_factory.deployment import (
    AdmissionDecisionView,
    AdmissionGate,
    DeploymentRecord,
    DeploymentService,
    IncidentService,
    ScenarioComposer,
    ScenarioRuntimeBuilder,
    SuspensionBoard,
)
from agents.scenario_factory.measurement.service import LaunchGate
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.persistence.scope import DEPLOYMENT_RECORD_KIND
from ops_common import Stores, clock


def kind_ids(stores: Stores, kind: str) -> list[str]:
    """Artifact ids of the workspace with this kind (``sfx:<scenario>:<kind>[:<key>]``)."""
    found = stores.records.workspace_artifact_ids(stores.scope)
    return sorted(item for item in found if item.split(":")[2:3] == [kind])


def deployments(stores: Stores) -> list[DeploymentRecord]:
    records = (
        stores.records.current(stores.scope, artifact_id, DeploymentRecord)
        for artifact_id in kind_ids(stores, DEPLOYMENT_RECORD_KIND)
    )
    return [record for record in records if record is not None]


def incident_service(stores: Stores) -> IncidentService:
    return IncidentService(records=stores.records, board=SuspensionBoard(stores.documents), clock=clock)


class DecisionFile:
    """The decisions the admission owner handed over, as a JSON list; the factory only reads them."""

    def __init__(self, path: Path) -> None:
        entries = json.loads(path.read_text("utf-8"))
        views = (AdmissionDecisionView.model_validate_json(json.dumps(entry)) for entry in entries)
        self._held = {view.decision_id: view for view in views}

    def current(self, decision_id: str) -> AdmissionDecisionView | None:
        return self._held.get(decision_id)


@dataclass(frozen=True, slots=True)
class PackageDirectory:
    """Delivered application trees as ``<root>/<package_id>-<package_version>``."""

    base: Path

    def root(self, scope: SfxScope, package: PackageIdentity) -> Path | None:
        tree = self.base / f"{package.package_id}-{package.package_version}"
        return tree if tree.is_dir() else None


class NoApprovals:
    """The rollback reads no measurement approval; anything that asks for one is refused."""

    def require_valid(
        self,
        approval: ScenarioApprovalRef,
        artifact: SfxArtifactRecord,
        *,
        approval_kind: ApprovalKind,
        contributors: tuple[PrincipalRef, ...],
    ) -> None:
        raise ValueError("sfx.approval.not_bound: this script verifies no approval")


def runtime_builder(spec: str) -> ScenarioRuntimeBuilder:
    """``module:function`` that returns the host's ``ScenarioRuntimeBuilder``."""
    module, _, name = spec.partition(":")
    members = vars(importlib.import_module(module))
    if name not in members:
        raise SystemExit(f"{spec} does not name a function; give module:function")
    return members[name]()


def deployment_service(
    stores: Stores, *, decisions: Path, packages: Path, builder: str, runtime_root: Path
) -> DeploymentService:
    composer = ScenarioComposer(
        packages=PackageDirectory(packages.resolve()),
        builder=runtime_builder(builder),
        storage_root=runtime_root.resolve(),
        document_store=lambda _tenant: stores.documents,
    )
    return DeploymentService(
        records=stores.records,
        gate=AdmissionGate(source=DecisionFile(decisions), test_tenant_id=stores.scope.tenant_id),
        composer=composer,
        board=SuspensionBoard(stores.documents),
        launch_gate=LaunchGate(records=stores.records, approvals=NoApprovals()),
        clock=clock,
    )
