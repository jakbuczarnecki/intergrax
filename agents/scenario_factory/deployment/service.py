# © Artur Czarnecki. All rights reserved.

"""Deploys one admitted version in a test tenant and records what runs where and how to go back."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from pydantic import ValidationError

from ..contracts import PackageIdentity, PrincipalRef, ScenarioApprovalRef
from ..measurement.service import LaunchGate
from ..persistence.artifacts import SfxArtifactStore
from ..persistence.scope import DEPLOYMENT_RECORD_KIND, SfxScope, sfx_artifact_id
from .admission import AdmissionGate
from .composition import ComposedScenario, ScenarioComposer
from .contracts import AdmissionUse, DeploymentEnvironment, DeploymentRecord, RollbackTarget, StartPlan
from .errors import DeploymentRefused
from .schedule import recurrence_rule
from .suspension import SuspensionBoard


@dataclass(frozen=True, slots=True)
class DeploymentOrder:
    scenario_id: str
    work_item_id: str
    deployment_id: str
    environment_class: DeploymentEnvironment
    package: PackageIdentity
    decision_id: str
    rollback: RollbackTarget
    start: StartPlan
    #: The human approval of the current measurement plan (SFP-S10-04).
    plan_approval: ScenarioApprovalRef | None = None


def read_deployment(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, deployment_id: str
) -> DeploymentRecord:
    artifact_id = sfx_artifact_id(scenario_id, DEPLOYMENT_RECORD_KIND, deployment_id)
    record = records.current(scope, artifact_id, DeploymentRecord)
    if record is None:
        raise DeploymentRefused(
            "sfx.deployment.unknown", f"deployment {deployment_id} of {scenario_id} has no record; deploy it first"
        )
    return record


class DeploymentService:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        gate: AdmissionGate,
        composer: ScenarioComposer,
        board: SuspensionBoard,
        launch_gate: LaunchGate,
        clock: Callable[[], datetime],
    ) -> None:
        self._records = records
        self._gate = gate
        self._composer = composer
        self._board = board
        self._launch_gate = launch_gate
        self._clock = clock

    def deploy(
        self, scope: SfxScope, order: DeploymentOrder, *, deployed_by: PrincipalRef
    ) -> tuple[DeploymentRecord, ComposedScenario]:
        """Both versions are admitted and present before anything is composed or recorded."""
        if order.start.schedule is not None:
            recurrence_rule(order.start.schedule, tenant_id=scope.tenant_id, deployment_id=order.deployment_id)
        at = self._clock()
        decision = self._gate.require(
            order.decision_id,
            tenant_id=scope.tenant_id,
            environment_class=order.environment_class,
            package=order.package,
            at=at,
        )
        self._admit(scope, order.rollback.decision_id, order.environment_class, order.rollback.package)
        self._composer.verified_root(scope, order.rollback.package)
        measurement_plan = self._launch_gate.require(scope, order.scenario_id, order.plan_approval)
        artifact_id = sfx_artifact_id(order.scenario_id, DEPLOYMENT_RECORD_KIND, order.deployment_id)
        number = self._records.current_version_number(scope, artifact_id)
        try:
            record = DeploymentRecord.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=order.work_item_id,
                scenario_id=order.scenario_id,
                artifact_id=artifact_id,
                version=number + 1,
                created_at=at.isoformat(),
                created_by=deployed_by,
                deployment_id=order.deployment_id,
                environment_class=order.environment_class,
                package=order.package,
                admission=AdmissionUse(
                    decision_id=decision.decision_id,
                    kind=decision.kind,
                    issued_by=decision.issued_by,
                    expires_at=decision.expires_at,
                ),
                rollback=order.rollback,
                start=order.start,
                measurement_plan=measurement_plan,
            )
        except ValidationError as error:
            first = error.errors()[0]
            where = "/".join(str(part) for part in first["loc"]) or "record"
            raise DeploymentRefused("sfx.deployment.invalid", f"{where}: {first['msg']}") from error
        composed = self._composer.compose(scope, order.package, deployment_id=order.deployment_id)
        current = self._records.current(scope, artifact_id, DeploymentRecord)
        stamp = {"version", "created_at", "canonical_digest"}
        if current is not None and current.model_dump(exclude=stamp) == record.model_dump(exclude=stamp):
            self._board.register(scope, order.scenario_id, order.deployment_id)
            return current, composed
        self._records.append_envelope(scope, record)
        self._board.register(scope, order.scenario_id, order.deployment_id)
        return record, composed

    def roll_back(
        self, scope: SfxScope, scenario_id: str, deployment_id: str, *, rolled_back_by: PrincipalRef
    ) -> tuple[DeploymentRecord, ComposedScenario]:
        """A person returns a suspended deployment to its named target; starting it needs a resume.

        The target is admitted again at this moment. The version left behind becomes the new target;
        its decision is read only if someone returns to it.
        """
        if rolled_back_by.actor_kind != "HUMAN":
            raise DeploymentRefused("sfx.deployment.not_a_person", "a rollback is asked for by a person")
        if self._board.holder(scope, scenario_id, deployment_id) is None:
            raise DeploymentRefused(
                "sfx.deployment.rollback_needs_suspension", f"suspend {deployment_id} before rolling it back"
            )
        previous = self.current(scope, scenario_id, deployment_id)
        target = previous.rollback
        at = self._clock()
        decision = self._gate.require(
            target.decision_id,
            tenant_id=scope.tenant_id,
            environment_class=previous.environment_class,
            package=target.package,
            at=at,
        )
        composed = self._composer.compose(scope, target.package, deployment_id=deployment_id)
        record = DeploymentRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=previous.work_item_id,
            scenario_id=scenario_id,
            artifact_id=previous.artifact_id,
            version=previous.version + 1,
            created_at=at.isoformat(),
            created_by=rolled_back_by,
            deployment_id=deployment_id,
            environment_class=previous.environment_class,
            package=target.package,
            admission=AdmissionUse(
                decision_id=decision.decision_id,
                kind=decision.kind,
                issued_by=decision.issued_by,
                expires_at=decision.expires_at,
            ),
            rollback=RollbackTarget(package=previous.package, decision_id=previous.admission.decision_id),
            start=previous.start,
        )
        self._records.append_envelope(scope, record)
        return record, composed

    def current(self, scope: SfxScope, scenario_id: str, deployment_id: str) -> DeploymentRecord:
        return read_deployment(self._records, scope, scenario_id, deployment_id)

    def compose_rollback(self, scope: SfxScope, scenario_id: str, deployment_id: str) -> ComposedScenario:
        """The rollback target of the record, admitted again at this moment."""
        record = self.current(scope, scenario_id, deployment_id)
        target = record.rollback
        self._admit(scope, target.decision_id, record.environment_class, target.package)
        return self._composer.compose(scope, target.package, deployment_id=deployment_id)

    def _admit(
        self, scope: SfxScope, decision_id: str, environment_class: DeploymentEnvironment, package: PackageIdentity
    ) -> None:
        self._gate.require(
            decision_id,
            tenant_id=scope.tenant_id,
            environment_class=environment_class,
            package=package,
            at=self._clock(),
        )
