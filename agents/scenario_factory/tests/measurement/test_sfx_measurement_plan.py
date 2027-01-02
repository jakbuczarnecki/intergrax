# © Artur Czarnecki. All rights reserved.

"""SFP-S10-04: no launch without an approved plan; a change is a recorded decision, both versions stay.

The approval service and the decision records are the real ones over in-memory platform repositories.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkItemRepository
from intergrax.contracts.collaborative_work import WorkArtifactVersionRef

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint.approval import ScenarioApprovalService
from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.measurement.contracts import MeasurementPlan
from agents.scenario_factory.measurement.errors import MeasurementRefused
from agents.scenario_factory.measurement.service import LaunchGate, MeasurementPlanService
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, SfxScopeViolation, version_id
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.tests.blueprint.support import (
    APPROVER,
    TENANT,
    WORK_ITEM,
    WORKSPACE,
    Harness,
    evidence,
    principal,
)
from agents.scenario_factory.tests.measurement.support import OWNER, terms
from agents.scenario_factory.tests.persistence.support import DictObjectStorage
from agents.scenario_factory.tests.resolution.support import NOW

pytestmark = pytest.mark.unit

SCOPE = SfxScope(TENANT, WORKSPACE)
SCENARIO = "ref1"
AUTHOR = c.PrincipalRef(principal_id="user-author", actor_kind="HUMAN")


class World:
    def __init__(self) -> None:
        self.harness = Harness()
        repositories = self.harness.artifacts
        self.records = SfxArtifactStore(
            work_items=InMemoryWorkItemRepository(),
            artifacts=repositories.artifact,
            versions=repositories.version,
            publication=repositories.publication,
            content=ObjectStorageArtifactContentStore(DictObjectStorage()),
            decision_bindings=self.harness.bindings,
        )
        self.records.open_scenario(SCOPE, work_item_id=WORK_ITEM, principal_id=AUTHOR.principal_id, at=NOW)
        self.approvals = ScenarioApprovalService(
            bindings=self.harness.service._bindings,
            artifact_versions=repositories.version,
            authority=self.harness.gate,
            decisions=PlatformApprovalDecisions(
                human_records=self.harness.human_records, finalizations=self.harness.finalizations
            ),
        )
        self.plans = MeasurementPlanService(records=self.records, clock=lambda: NOW)
        self.gate = LaunchGate(records=self.records, approvals=self.approvals)

    def propose(self, **changes: Any) -> MeasurementPlan:
        return self.plans.propose(
            SCOPE, work_item_id=WORK_ITEM, scenario_id=SCENARIO, terms=terms(**changes), created_by=AUTHOR
        )

    def approve(self, plan: MeasurementPlan, subject: str = APPROVER) -> c.ScenarioApprovalRef:
        version_ref = WorkArtifactVersionRef(
            tenant_id=plan.tenant_id,
            workspace_id=plan.workspace_id,
            work_item_id=plan.work_item_id,
            work_artifact_id=plan.artifact_id,
            work_artifact_version_id=version_id(plan.artifact_id, plan.version),
        )
        # The platform decision recorder owns an event loop, so it runs beside the test's loop.
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                self.approvals.approve,
                approval_kind="MEASUREMENT_PLAN_APPROVAL",
                artifact=plan,
                reviewed_digest=plan.canonical_digest,
                version_ref=version_ref,
                approver=evidence(subject),
                principal=principal(subject),
                contributors=(),
                reason="success is defined",
            ).result()


def refused(world: World, approval: c.ScenarioApprovalRef | None) -> str:
    with pytest.raises(MeasurementRefused) as caught:
        world.gate.require(SCOPE, SCENARIO, approval)
    return caught.value.code


def test_no_launch_without_a_plan() -> None:
    assert refused(World(), None) == "sfx.measurement.plan_missing"


def test_no_launch_without_the_approval_of_the_plan() -> None:
    world = World()
    plan = world.propose()
    assert refused(world, None) == "sfx.measurement.approval_missing"
    assert world.gate.require(SCOPE, SCENARIO, world.approve(plan)) == plan.artifact_ref()


def test_an_approval_of_an_earlier_version_launches_no_changed_plan() -> None:
    world = World()
    first = world.approve(world.propose())
    changed = world.plans.change(
        SCOPE, scenario_id=SCENARIO, terms=terms(baseline="39"), reason="the ledger was re-read", created_by=AUTHOR
    )
    assert refused(world, first) == "sfx.measurement.approval_invalid"
    assert world.gate.require(SCOPE, SCENARIO, world.approve(changed)) == changed.artifact_ref()


def test_the_approval_without_a_stored_binding_is_refused() -> None:
    world, other = World(), World()
    world.propose()
    foreign = other.approve(other.propose())
    assert refused(world, foreign) == "sfx.measurement.approval_invalid"


def test_the_author_of_a_plan_does_not_approve_it() -> None:
    world = World()
    plan = world.propose()
    with pytest.raises(ApprovalError) as caught:
        world.approve(plan, AUTHOR.principal_id)
    assert caught.value.code == "sfx.approval.self_approval"


def test_a_change_is_a_recorded_decision_and_both_versions_stay_visible() -> None:
    world = World()
    first = world.propose()
    approved = world.approve(first)
    second = world.plans.change(
        SCOPE, scenario_id=SCENARIO, terms=terms(unit="share"), reason="the unit was wrong", created_by=AUTHOR
    )
    decided = world.approve(second)

    views = world.plans.history(SCOPE, SCENARIO, (approved, decided))

    assert [(view.plan.version, view.plan.terms.unit) for view in views] == [(1, "percent"), (2, "share")]
    assert [view.approval for view in views] == [approved, decided]
    assert (views[1].plan.change_reason, views[1].plan.previous_ref) == ("the unit was wrong", first.artifact_ref())
    assert [view.approval for view in world.plans.history(SCOPE, SCENARIO, ())] == [None, None]


@pytest.mark.parametrize(
    ("reason", "changes", "code"),
    [
        ("  ", {"unit": "share"}, "sfx.measurement.reason_missing"),
        ("why", {}, "sfx.measurement.no_change"),
    ],
)
def test_a_change_without_a_reason_or_without_a_difference_is_refused(
    reason: str, changes: dict[str, Any], code: str
) -> None:
    world = World()
    world.propose()
    with pytest.raises(MeasurementRefused) as caught:
        world.plans.change(SCOPE, scenario_id=SCENARIO, terms=terms(**changes), reason=reason, created_by=AUTHOR)
    assert caught.value.code == code
    assert len(world.plans.history(SCOPE, SCENARIO, ())) == 1


def test_a_plan_is_stated_once_and_written_only_by_its_service() -> None:
    world = World()
    plan = world.propose()
    with pytest.raises(MeasurementRefused) as caught:
        world.propose()
    assert caught.value.code == "sfx.measurement.plan_exists"
    with pytest.raises(SfxScopeViolation):
        world.records.append(SCOPE, plan)


@pytest.mark.parametrize(
    "changes",
    [
        {"baseline": "a lot"},
        {"baseline": "nan"},
        {"source": ""},
        {"owner": c.PrincipalRef(principal_id="agent-1", actor_kind="AGENT")},
    ],
)
def test_a_malformed_plan_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        World().propose(**changes)


def test_the_period_ends_after_it_starts() -> None:
    with pytest.raises(ValueError, match="sfx.measurement.period"):
        terms(period={"start": "2027-04-01T00:00:00+00:00", "end": "2027-04-01T00:00:00+00:00"})


def test_the_plan_keeps_its_digest_through_the_store() -> None:
    world = World()
    plan = world.propose(owner=OWNER)
    stored = world.plans.history(SCOPE, SCENARIO, ())[0].plan
    assert canonical_json_bytes(stored) == canonical_json_bytes(plan)
    assert stored.verify_digest().canonical_digest == plan.canonical_digest
