# © Artur Czarnecki. All rights reserved.

"""REF-1 delegation fixtures over the real grant service, mission store and ledger (tests only).

``Capability`` answers positively only inside tests; it is not product behaviour and stands for
neither OD-SEF-R2 nor OD-SFX-R2-01. ``Approvals`` and ``Verifier`` double the approval owner.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore

from agents.scenario_factory import contracts as c
from agents.scenario_factory.autonomy import (
    AutonomyActivation,
    AutonomyEnvelope,
    AutonomyGrantService,
    GrantRequest,
)
from agents.scenario_factory.engineering.agentic import (
    AgenticEngineeringSettings,
    DocumentStoreSubmissionLedger,
    SubmissionRecord,
)
from agents.scenario_factory.engineering.delegated import (
    DelegatedEngineeringAdapter,
    DelegatedSubmitSettings,
    DelegatedUse,
    SefGrantAcceptance,
)
from agents.scenario_factory.persistence import (
    CandidateIteration,
    MissionRecord,
    MissionStore,
    SfxScope,
    sfx_artifact_id,
)
from agents.scenario_factory.tests.engineering.agentic import support as s
from agents.scenario_factory.tests.persistence.support import Platform

MISSION = "mission-1"
CANDIDATE = "candidate-1"
ASSET = "asset:ref1/blueprint"
GOAL = "sha256:" + "a" * 64
START = datetime(2026, 1, 1, tzinfo=UTC)
AUTHOR = c.PrincipalRef(principal_id="user-author", actor_kind="HUMAN")
AGENT = c.PrincipalRef(principal_id="agent-sfx", actor_kind="AGENT")


def specification() -> c.BusinessScenarioSpecification:
    # A storable id, so a door that reads the record from the store can resolve it.
    return s.specification(artifact_id=sfx_artifact_id(s.blueprint().scenario_id, "specification"))


def blueprint() -> c.ScenarioBlueprint:
    scenario_id = s.blueprint().scenario_id
    return s.blueprint(
        artifact_id=sfx_artifact_id(scenario_id, "blueprint"),
        version=1,
        specification_ref=specification().artifact_ref(),
    )


def approval() -> c.ScenarioApprovalRef:
    return s.approval(approved_artifact_digest=blueprint().canonical_digest)


def test_plan() -> c.ScenarioTestPlan:
    return s.test_plan(
        artifact_id=sfx_artifact_id(blueprint().scenario_id, "test-plan"), blueprint_ref=blueprint().artifact_ref()
    )


def request(draft: c.SefIntentDraft) -> c.EngineeringHandoffRequest:
    bp = blueprint()
    return s.request(draft, blueprint_ref=bp.artifact_ref(), blueprint_digest=bp.canonical_digest)


def scope(tenant_id: str = s.TENANT) -> SfxScope:
    return SfxScope(tenant_id, blueprint().workspace_id)


class Approvals:
    def resolve_approval(self, *, tenant_id: str, workspace_id: str, approval_ref: str) -> c.ScenarioApprovalRef | None:
        return approval() if (tenant_id, approval_ref) == (s.TENANT, "approval-1") else None


class Verifier:
    def require_valid(self, approval: c.ScenarioApprovalRef, artifact: object, **_: object) -> None:
        return None


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now


class CrashingLedger(DocumentStoreSubmissionLedger):
    """Loses the next job write, as a process that dies after the send would."""

    lose_next_record = False

    def record_job(self, *, tenant_id: str, intent_id: str, job: c.SefJobRef) -> SubmissionRecord:
        if self.lose_next_record:
            self.lose_next_record = False
            raise ConnectionError("crash before the job was recorded")
        return super().record_job(tenant_id=tenant_id, intent_id=intent_id, job=job)


class Capability:
    """``on_ask`` runs while SEF-X is asked, which is between the derivation and the reservation."""

    def __init__(self) -> None:
        self.accepts = True
        self.on_ask: Any = None

    def accept_delegated(
        self, *, tenant_id: str, mission_id: str, grant_ref: str, envelope_digest: str, intent: c.SefIntentDraft
    ) -> SefGrantAcceptance | None:
        if self.on_ask is not None:
            self.on_ask()
        if not self.accepts:
            return None
        return SefGrantAcceptance(
            tenant_id=tenant_id,
            mission_id=mission_id,
            grant_ref=grant_ref,
            envelope_digest=envelope_digest,
            intent_id=intent.intent_id,
            owner_record_ref="test-record",
        )


class World:
    def __init__(
        self,
        root: Path,
        *,
        enabled: bool = True,
        activated: bool = True,
        with_capability: bool = True,
        with_grant: bool = True,
        mission: dict[str, Any] | None = None,
        envelope: dict[str, Any] | None = None,
        hypothesis: str | None = None,
    ) -> None:
        bp = blueprint()
        self.clock = Clock()
        records = Platform("memory", root).open().records
        records.open_scenario(scope(), work_item_id=bp.work_item_id, principal_id=AUTHOR.principal_id, at=START)
        records.append(scope(), bp)
        self.missions = MissionStore(records)
        mission_fields: dict[str, Any] = {
            "tenant_id": s.TENANT,
            "workspace_id": bp.workspace_id,
            "scenario_id": bp.scenario_id,
            "mission_id": MISSION,
            "lifecycle_phase": "ITERATING",
            "execution_mode": "BOUNDED_AUTONOMOUS",
            "goal_digest": GOAL,
            "acceptance_suite_digest": GOAL,
            "created_at": START,
            "created_by": AUTHOR.principal_id,
            **(mission or {}),
        }
        self.missions.append_mission(
            scope(), MissionRecord.sealed(**mission_fields), work_item_id=bp.work_item_id, expected_version=0
        )
        self.iterate(1, hypothesis=hypothesis)
        self.grants = AutonomyGrantService(
            records=records,
            missions=self.missions,
            approvals=Verifier(),
            activation=AutonomyActivation(bounded_autonomous_enabled=activated),
            clock=self.clock,
        )
        if with_grant:
            self.record_grant(**(envelope or {}))
        self.ledger = CrashingLedger(InMemoryDocumentStore())
        self.client = s.SefClient()
        self.capability = Capability()
        self.adapter = DelegatedEngineeringAdapter(
            approvals=Approvals(),
            ledger=self.ledger,
            missions=self.missions,
            actor=AGENT,
            grants=self.grants,
            sef_grant_validation=self.capability if with_capability else None,
            delegation=DelegatedSubmitSettings(enabled=enabled),
            settings=AgenticEngineeringSettings(enabled=True),
            client=self.client,
            gates=s.Gates(),
            clock=self.clock,
        )

    def iterate(self, revision: int, *, phase: str = "PLAN", hypothesis: str | None = None) -> None:
        bp = blueprint()
        self.missions.append_iteration(
            scope(),
            CandidateIteration.sealed(
                mission_id=MISSION,
                candidate_id=CANDIDATE,
                candidate_revision=revision,
                phase=phase,
                improvement_hypothesis=hypothesis,
                goal_digest=GOAL,
                blueprint_digest=bp.canonical_digest,
            ),
            scenario_id=bp.scenario_id,
            work_item_id=bp.work_item_id,
            principal_id=AUTHOR.principal_id,
            at=START + timedelta(minutes=revision),
        )

    def record_grant(self, **changes: Any) -> None:
        bp = blueprint()
        fields: dict[str, Any] = {
            "tenant_id": s.TENANT,
            "mission_id": MISSION,
            "goal_digest": GOAL,
            "blueprint_digest_pin": bp.canonical_digest,
            "approval_ref": approval().binding_id,
            "delegation_grant_ref": "grant-1",
            "max_iterations": 3,
            "max_parallel_candidates": 2,
            "cost_budget": {"currency": "PLN", "max_amount": 100},
            "mission_deadline": START + timedelta(hours=8),
            "allowed_asset_refs": [ASSET],
            "allowed_effect_classes": ["SEF_JOB_SANDBOX"],
            "deny_egress": True,
            "stop_on_stagnation_rounds": 2,
            **changes,
        }
        human = s.evidence()
        self.grants.record(
            scope(),
            GrantRequest.sealed(
                tenant_id=s.TENANT,
                scenario_id=bp.scenario_id,
                envelope=AutonomyEnvelope.sealed(**fields),
                approval=approval(),
                blueprint_ref=bp.artifact_ref(),
                proposed_by=AGENT,
                expires_at=START + timedelta(hours=4),
            ),
            approver=human.approver,
            principal=human.principal,
            contributors=(AUTHOR,),
        )

    def revoke(self) -> None:
        human = s.evidence()
        self.grants.revoke(
            scope(),
            blueprint().scenario_id,
            MISSION,
            reason="test",
            approver=human.approver,
            principal=human.principal,
        )

    def uses(self) -> list[str]:
        record = self.grants.read(scope(), blueprint().scenario_id, MISSION)
        return [use.state for use in record.uses]

    def draft(self, **overrides: Any) -> c.SefIntentDraft:
        return self.adapter.prepare_delegated_draft(**{**self._records(), "approval_ref": "approval-1", **overrides})

    def submit(self, draft: c.SefIntentDraft, **overrides: Any) -> c.SefJobRef:
        use = DelegatedUse(iteration_id="iteration-1", asset_refs=(ASSET,), currency="PLN", estimated_cost=10)
        return self.adapter.submit_delegated(**{**self._records(), "request": request(draft), "use": use, **overrides})

    @staticmethod
    def _records() -> dict[str, Any]:
        return {
            "tenant_id": s.TENANT,
            "mission_id": MISSION,
            "candidate_id": CANDIDATE,
            "blueprint": blueprint(),
            "specification": specification(),
            "test_plan": test_plan(),
        }
