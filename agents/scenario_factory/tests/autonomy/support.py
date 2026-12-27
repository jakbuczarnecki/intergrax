# © Artur Czarnecki. All rights reserved.

"""REF-1 grant fixtures over the real approval service and platform stores (tests only)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.autonomy import (
    AutonomyActivation,
    AutonomyEnvelope,
    AutonomyGrantService,
    GrantRequest,
    SfxGrantRecord,
    UseRequest,
)
from agents.scenario_factory.persistence import (
    MissionRecord,
    MissionStore,
    SfxScope,
    sfx_artifact_id,
)
from agents.scenario_factory.tests.blueprint.support import (
    APPROVER,
    TENANT,
    WORK_ITEM,
    WORKSPACE,
    Harness,
    composed,
    evidence,
    principal,
    proposal,
)
from agents.scenario_factory.tests.persistence.support import Backend, Platform

SCOPE = SfxScope(TENANT, WORKSPACE)
OTHER_TENANT = SfxScope("tenant-other", WORKSPACE)
OTHER_WORKSPACE = SfxScope(TENANT, "ws-other")
SCENARIO = "ref1"
MISSION = "mission-1"
GOAL = "sha256:" + "a" * 64
ASSET = "asset:ref1/blueprint"
START = datetime(2026, 1, 1, tzinfo=UTC)
AUTHOR = c.PrincipalRef(principal_id="user-author", actor_kind="HUMAN")
AGENT = c.PrincipalRef(principal_id="agent-sfx", actor_kind="AGENT")


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now


class World:
    """One approved blueprint, one mission and a grant service over one backend."""

    def __init__(self, kind: str, root: Path, *, enabled: bool = True) -> None:
        self.clock = Clock()
        self.platform = Platform(kind, root)
        self.backend: Backend = self.platform.open()
        records = self.backend.records
        records.open_scenario(SCOPE, work_item_id=WORK_ITEM, principal_id=AUTHOR.principal_id, at=START)
        self.missions = MissionStore(records)
        self.missions.append_mission(
            SCOPE,
            MissionRecord.sealed(
                tenant_id=TENANT,
                workspace_id=WORKSPACE,
                scenario_id=SCENARIO,
                mission_id=MISSION,
                lifecycle_phase="ITERATING",
                execution_mode="ASSISTED",
                goal_digest=GOAL,
                acceptance_suite_digest="sha256:" + "b" * 64,
                created_at=START,
                created_by=AUTHOR.principal_id,
            ),
            work_item_id=WORK_ITEM,
            expected_version=0,
        )
        fields = dict(composed().blueprint)
        del fields["canonical_digest"]
        fields.update(artifact_id=sfx_artifact_id(SCENARIO, "blueprint"), scenario_id=SCENARIO, version=1)
        self.blueprint = c.ScenarioBlueprint.sealed(**fields)
        records.append(SCOPE, self.blueprint)

        harness = Harness()
        self.approval = harness.service.approve(
            approval_kind="BLUEPRINT_APPROVAL",
            artifact=self.blueprint,
            reviewed_digest=self.blueprint.canonical_digest,
            version_ref=harness.publish(self.blueprint),
            decision_proposal=proposal(),
            approver=evidence(),
            principal=principal(),
            contributors=(AUTHOR,),
        )
        self.approvals = harness.service
        self.service = self.new_service(enabled=enabled)

    def new_service(self, *, enabled: bool = True) -> AutonomyGrantService:
        return AutonomyGrantService(
            records=self.backend.records,
            missions=self.missions,
            approvals=self.approvals,
            activation=AutonomyActivation(bounded_autonomous_enabled=enabled),
            clock=self.clock,
        )

    def envelope(self, **changes: Any) -> AutonomyEnvelope:
        fields: dict[str, Any] = {
            "tenant_id": TENANT,
            "mission_id": MISSION,
            "goal_digest": GOAL,
            "blueprint_digest_pin": self.blueprint.canonical_digest,
            "approval_ref": self.approval.binding_id,
            "max_iterations": 3,
            "max_parallel_candidates": 2,
            "cost_budget": {"currency": "PLN", "max_amount": 100},
            "mission_deadline": START + timedelta(hours=8),
            "allowed_asset_refs": [ASSET],
            "allowed_effect_classes": ["SANDBOX_RUN", "SEF_JOB_SANDBOX"],
            "deny_egress": True,
            "stop_on_stagnation_rounds": 2,
        }
        fields.update(changes)
        return AutonomyEnvelope.sealed(**fields)

    def request(self, envelope: AutonomyEnvelope | None = None, **changes: Any) -> GrantRequest:
        fields: dict[str, Any] = {
            "tenant_id": TENANT,
            "scenario_id": SCENARIO,
            "envelope": envelope or self.envelope(),
            "approval": self.approval,
            "blueprint_ref": self.blueprint.artifact_ref(),
            "proposed_by": AGENT,
            "expires_at": START + timedelta(hours=4),
        }
        fields.update(changes)
        return GrantRequest.sealed(**fields)

    def grant(self, envelope: AutonomyEnvelope | None = None, **changes: Any) -> SfxGrantRecord:
        return self.service.record(
            SCOPE,
            self.request(envelope, **changes),
            approver=evidence(),
            principal=principal(),
            contributors=(AUTHOR,),
        )

    def use(self, number: int = 1, **changes: Any) -> UseRequest:
        fields: dict[str, Any] = {
            "scenario_id": SCENARIO,
            "mission_id": MISSION,
            "use_id": f"use-{number}",
            "iteration_id": f"iteration-{number}",
            "candidate_id": "candidate-1",
            "effect_class": "SANDBOX_RUN",
            "asset_refs": [ASSET],
            "goal_digest": GOAL,
            "blueprint_digest": self.blueprint.canonical_digest,
            "currency": "PLN",
            "estimated_cost": 10,
        }
        fields.update(changes)
        return UseRequest.model_validate(fields)

    def revoke(self, reason: str = "stop") -> SfxGrantRecord:
        return self.service.revoke(
            SCOPE, SCENARIO, MISSION, reason=reason, approver=evidence(APPROVER), principal=principal()
        )

    def close(self) -> None:
        self.platform.close()
