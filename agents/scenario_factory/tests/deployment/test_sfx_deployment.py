# © Artur Czarnecki. All rights reserved.

"""SFP-S11-02: only the admitted version is composed, the record says what runs and how to go back."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.integrations.contracts.document_store import DocumentStore

from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.contracts import PackageIdentity
from agents.scenario_factory.deployment import (
    DeploymentRecord,
    DeploymentRefused,
    RollbackTarget,
    ScheduleSpec,
)
from agents.scenario_factory.measurement.errors import MeasurementRefused
from agents.scenario_factory.persistence import SfxScope, SfxScopeViolation, sfx_artifact_id
from agents.scenario_factory.tests.deployment.support import (
    DEPLOYMENT,
    PERSON,
    T0,
    Builder,
    StubRuntime,
    World,
    plan,
)
from agents.scenario_factory.tests.persistence.support import OTHER_TENANT, SCENARIO, SCOPE

pytestmark = pytest.mark.unit

OTHER_DIGEST = "sha256:" + "9" * 64


def refused(world: World, code: str, scope: SfxScope = SCOPE, **order: object) -> None:
    with pytest.raises(DeploymentRefused) as caught:
        world.service.deploy(scope, world.order(**order), deployed_by=PERSON)
    assert caught.value.code == code
    assert world.composed_versions() == []
    with pytest.raises(DeploymentRefused, match="sfx.deployment.unknown"):
        world.service.current(SCOPE, SCENARIO, DEPLOYMENT)


def test_the_admitted_version_is_composed_and_recorded(world: World) -> None:
    record, composed = world.service.deploy(SCOPE, world.order(), deployed_by=PERSON)

    assert world.composed_versions() == ["1.1.0"]
    assert composed.package == world.new
    assert composed.runtime.tenant_id == SCOPE.tenant_id
    assert record.package == world.new
    assert record.environment_class == "LAB"
    assert record.admission.decision_id == "decision-new"
    assert record.rollback.package.package_checksum == world.old.package_checksum
    assert world.service.current(SCOPE, SCENARIO, DEPLOYMENT) == record


def test_the_rollback_target_of_the_record_is_composed(deployed: World) -> None:
    composed = deployed.service.compose_rollback(SCOPE, SCENARIO, DEPLOYMENT)

    assert composed.package == deployed.old
    assert deployed.composed_versions() == ["1.1.0", "1.0.0"]


def test_a_tree_changed_while_it_is_composed_gives_no_runtime(world: World) -> None:
    built: list[StubRuntime] = []

    class Rewriting(Builder):
        def build(self, root: Path, *, tenant_id: str, storage: Path, document_store: DocumentStore) -> StubRuntime:
            built.append(super().build(root, tenant_id=tenant_id, storage=storage, document_store=document_store))
            (root / "late.py").write_text("x = 1\n", "utf-8")
            return built[-1]

    world.builder = Rewriting()
    world.restart()

    with pytest.raises(DeploymentRefused, match="sfx.deployment.digest_mismatch"):
        world.service.deploy(SCOPE, world.order(), deployed_by=PERSON)
    assert [runtime.closed for runtime in built] == [True]


def test_deploying_again_without_a_change_keeps_one_version(deployed: World) -> None:
    record, composed = deployed.service.deploy(SCOPE, deployed.order(), deployed_by=PERSON)
    composed.runtime.close()

    assert record.version == 1


def test_a_revoked_rollback_decision_composes_nothing(deployed: World) -> None:
    deployed.decisions.issue("decision-old", deployed.old, revoked=True)

    with pytest.raises(DeploymentRefused, match="sfx.deployment.decision_revoked"):
        deployed.service.compose_rollback(SCOPE, SCENARIO, DEPLOYMENT)
    assert deployed.composed_versions() == ["1.1.0"]


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"revoked": True}, "sfx.deployment.decision_revoked"),
        ({"expires_at": T0}, "sfx.deployment.decision_expired"),
        ({"issued_at": T0 + timedelta(seconds=1)}, "sfx.deployment.decision_expired"),
        ({"kind": "ADMISSION"}, "sfx.deployment.production_closed"),
        ({"tenant_id": OTHER_TENANT.tenant_id}, "sfx.deployment.decision_tenant"),
        ({"environment_class": "PILOT"}, "sfx.deployment.decision_environment"),
    ],
)
def test_a_decision_that_does_not_admit_composes_nothing(world: World, changes: dict[str, object], code: str) -> None:
    world.decisions.issue("decision-new", world.new, **changes)

    refused(world, code)


def test_an_unknown_decision_is_a_refusal(world: World) -> None:
    refused(world, "sfx.deployment.decision_unknown", decision_id="decision-none")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"package_id": "other"}, "sfx.deployment.decision_package"),
        ({"package_version": "9.0.0"}, "sfx.deployment.decision_version"),
        ({"package_checksum": OTHER_DIGEST}, "sfx.deployment.decision_digest"),
    ],
)
def test_only_the_version_the_decision_names_is_composed(world: World, change: dict[str, str], code: str) -> None:
    refused(world, code, package=world.new.model_copy(update=change))


def test_a_test_decision_is_refused_for_another_tenant(world: World) -> None:
    world.decisions.issue("decision-new", world.new, tenant_id=OTHER_TENANT.tenant_id)

    refused(world, "sfx.deployment.test_decision_scope", scope=OTHER_TENANT)


@pytest.mark.parametrize("environment", ["CUSTOMER_SANDBOX", "SHADOW", "PILOT", "PRODUCTION"])
def test_a_test_decision_is_refused_for_every_other_environment(world: World, environment: str) -> None:
    world.decisions.issue("decision-new", world.new, environment_class=environment)

    refused(world, "sfx.deployment.test_decision_scope", environment_class=environment)


def test_a_tree_with_other_content_is_not_composed(world: World) -> None:
    (world.packages.roots[("echo-scenario", "1.1.0")] / "extra.py").write_text("x = 1\n", "utf-8")

    refused(world, "sfx.deployment.digest_mismatch")


def test_compiled_code_in_the_tree_is_refused(world: World) -> None:
    (world.packages.roots[("echo-scenario", "1.1.0")] / "extra.pyc").write_bytes(b"x")

    refused(world, "sfx.deployment.package_tree")


def test_a_rollback_target_that_cannot_be_started_is_not_recorded(world: World) -> None:
    gone = PackageIdentity(package_id="echo-scenario", package_version="0.9.0", package_checksum=OTHER_DIGEST)
    world.decisions.issue("decision-gone", gone)

    refused(
        world,
        "sfx.deployment.package_missing",
        rollback=RollbackTarget(package=gone, decision_id="decision-gone"),
    )


def test_a_rollback_target_without_admission_is_refused(world: World) -> None:
    refused(
        world,
        "sfx.deployment.decision_unknown",
        rollback=RollbackTarget(package=world.old, decision_id="decision-none"),
    )


def test_the_rollback_target_is_another_version(world: World) -> None:
    refused(
        world,
        "sfx.deployment.invalid",
        rollback=RollbackTarget(package=world.new, decision_id="decision-new"),
    )


def test_a_schedule_that_never_occurs_is_refused(world: World) -> None:
    schedule = ScheduleSpec(
        rule_id="never", interval_seconds=None, cron="0 0 30 2 *", timezone="UTC", start_at=T0.isoformat()
    )

    refused(world, "sfx.deployment.schedule_invalid", start=plan(schedule=schedule))


def test_the_record_is_written_by_the_deployment_service_only(deployed: World) -> None:
    record = deployed.service.current(SCOPE, SCENARIO, DEPLOYMENT)
    assert record.artifact_id == sfx_artifact_id(SCENARIO, "deployment-record", DEPLOYMENT)
    forged = DeploymentRecord.sealed(**{**record.model_dump(exclude={"canonical_digest"}), "version": 2})

    with pytest.raises(SfxScopeViolation, match="reserved"):
        deployed.backend.records.append(SCOPE, forged)


def test_nothing_is_deployed_or_composed_without_the_approved_measurement_plan(world: World) -> None:
    with pytest.raises(MeasurementRefused) as caught:
        world.service.deploy(SCOPE, world.order(plan_approval=None), deployed_by=PERSON)

    assert caught.value.code == "sfx.measurement.approval_missing"
    assert world.composed_versions() == []
    with pytest.raises(DeploymentRefused):
        world.service.current(SCOPE, SCENARIO, DEPLOYMENT)


def test_the_record_names_the_plan_version_of_the_launch(world: World) -> None:
    record, _ = world.service.deploy(SCOPE, world.order(), deployed_by=PERSON)

    assert record.measurement_plan == world.plan.artifact_ref()
    assert b"measurement_plan" not in canonical_json_bytes(record.model_copy(update={"measurement_plan": None}))
