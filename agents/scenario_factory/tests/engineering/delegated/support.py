# © Artur Czarnecki. All rights reserved.

"""Test doubles of the grant owner, the SEF-X grant validation and the mission records.

``Grants`` and ``Capability`` answer positively only inside tests; neither is product behaviour
and neither stands for OD-SEF-R2 or OD-SFX-R2-01.
"""

from __future__ import annotations

import threading
from typing import Any

from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore

from agents.scenario_factory import contracts as c
from agents.scenario_factory.engineering.agentic import (
    AgenticEngineeringSettings,
    DocumentStoreSubmissionLedger,
    SubmissionRecord,
)
from agents.scenario_factory.engineering.delegated import (
    DelegatedEngineeringAdapter,
    DelegatedSubmitSettings,
    DelegationGrantView,
    GrantConsumption,
    GrantOutcome,
    SefGrantAcceptance,
)
from agents.scenario_factory.persistence import CandidateIteration, MissionRecord, SfxScope
from agents.scenario_factory.tests.engineering.agentic import support as s

GRANT = "grant-1"
MISSION = "mission-1"
CANDIDATE = "candidate-1"
GOAL = "sha256:" + "a" * 64


def grant_view(**overrides: Any) -> DelegationGrantView:
    fields: dict[str, Any] = {
        "grant_ref": GRANT,
        "grant_digest": "sha256:" + "b" * 64,
        "tenant_id": s.TENANT,
        "issuer_operator_id": s.approval().approver.principal_id,
        "mission_id": MISSION,
        "goal_digest": GOAL,
        "blueprint_digest": s.blueprint().canonical_digest,
        "allowed_workspace_roots": ("applications",),
        "allowed_modes": ("AGENTIC_ENGINEERING",),
        "deny_egress": True,
        "expires_at": "2099-01-01T00:00:00.000000Z",
        **overrides,
    }
    return DelegationGrantView(**fields)


def mission(**overrides: Any) -> MissionRecord:
    blueprint = s.blueprint()
    return MissionRecord.sealed(
        **{
            "tenant_id": blueprint.tenant_id,
            "workspace_id": blueprint.workspace_id,
            "scenario_id": blueprint.scenario_id,
            "mission_id": MISSION,
            "lifecycle_phase": "ITERATING",
            "execution_mode": "BOUNDED_AUTONOMOUS",
            "goal_digest": GOAL,
            "acceptance_suite_digest": GOAL,
            "created_at": "2026-01-01T00:00:00.000000Z",
            "created_by": "user-operator",
            **overrides,
        }
    )


def iteration(revision: int = 1, **overrides: Any) -> CandidateIteration:
    return CandidateIteration.sealed(
        **{
            "mission_id": MISSION,
            "candidate_id": CANDIDATE,
            "candidate_revision": revision,
            "phase": "PLAN",
            "goal_digest": GOAL,
            "blueprint_digest": s.blueprint().canonical_digest,
            **overrides,
        }
    )


class Missions:
    def __init__(self) -> None:
        self.record: MissionRecord = mission()
        self.history: tuple[CandidateIteration, ...] = (iteration(),)

    def mission(self, scope: SfxScope, scenario_id: str, mission_id: str) -> MissionRecord | None:
        if (scope.tenant_id, mission_id) != (s.TENANT, MISSION):
            return None
        return self.record

    def candidate_history(
        self, scope: SfxScope, scenario_id: str, mission_id: str, candidate_id: str
    ) -> tuple[CandidateIteration, ...]:
        return self.history if (scope.tenant_id, candidate_id) == (s.TENANT, CANDIDATE) else ()


class Grants:
    """Counts one intent once; ``defect`` and ``revoke_after_reads`` simulate the owner."""

    def __init__(self, *, budget: int = 1) -> None:
        self.view: DelegationGrantView | None = grant_view()
        self.defect: GrantOutcome | None = None
        self.budget = budget
        self.consumed: set[tuple[str, str, str]] = set()
        self.calls = 0
        self.reads = 0
        self.revoke_after_reads: int | None = None
        self._lock = threading.Lock()

    def read_grant(self, *, tenant_id: str, grant_ref: str) -> DelegationGrantView | None:
        self.reads += 1
        if self.revoke_after_reads is not None and self.reads > self.revoke_after_reads:
            return None
        return self.view

    def consume(
        self, *, tenant_id: str, grant_ref: str, grant_digest: str, intent_id: str, draft_digest: str
    ) -> GrantConsumption:
        with self._lock:
            self.calls += 1
            key = (tenant_id, grant_ref, intent_id)
            outcome = self.defect
            if outcome is None and key not in self.consumed and len(self.consumed) >= self.budget:
                outcome = "EXHAUSTED"
            if outcome is None:
                self.consumed.add(key)
            return GrantConsumption(
                outcome=outcome or "GRANTED",
                tenant_id=tenant_id,
                grant_ref=grant_ref,
                intent_id=intent_id,
                draft_digest=draft_digest,
            )


class CrashingLedger(DocumentStoreSubmissionLedger):
    """Loses the next job write, as a process that dies after the send would."""

    lose_next_record = False

    def record_job(self, *, tenant_id: str, intent_id: str, job: c.SefJobRef) -> SubmissionRecord:
        if self.lose_next_record:
            self.lose_next_record = False
            raise ConnectionError("crash before the job was recorded")
        return super().record_job(tenant_id=tenant_id, intent_id=intent_id, job=job)


class Capability:
    def __init__(self) -> None:
        self.accepts = True

    def accept_delegated(
        self, *, tenant_id: str, grant_ref: str, grant_digest: str, intent: c.SefIntentDraft
    ) -> SefGrantAcceptance | None:
        if not self.accepts:
            return None
        return SefGrantAcceptance(
            tenant_id=tenant_id,
            grant_ref=grant_ref,
            grant_digest=grant_digest,
            intent_id=intent.intent_id,
            owner_record_ref="test-record",
        )


class Harness:
    def __init__(self, *, enabled: bool = True, with_capability: bool = True) -> None:
        self.ledger = CrashingLedger(InMemoryDocumentStore())
        self.client = s.SefClient()
        self.missions = Missions()
        self.grants = Grants()
        self.capability = Capability()
        self.adapter = DelegatedEngineeringAdapter(
            approvals=s.Approvals(),
            ledger=self.ledger,
            missions=self.missions,
            grants=self.grants,
            sef_grant_validation=self.capability if with_capability else None,
            delegation=DelegatedSubmitSettings(enabled=enabled),
            settings=AgenticEngineeringSettings(enabled=True),
            client=self.client,
            gates=s.Gates(),
        )

    def draft(self, **overrides: Any) -> c.SefIntentDraft:
        return self.adapter.prepare_delegated_draft(**{**self._records(), "approval_ref": "approval-1", **overrides})

    def submit(self, draft: c.SefIntentDraft, **overrides: Any) -> c.SefJobRef:
        return self.adapter.submit_delegated(**{**self._records(), "request": s.request(draft), **overrides})

    @staticmethod
    def _records() -> dict[str, Any]:
        return {
            "tenant_id": s.TENANT,
            "grant_ref": GRANT,
            "mission_id": MISSION,
            "candidate_id": CANDIDATE,
            "blueprint": s.blueprint(),
            "specification": s.specification(),
            "test_plan": s.test_plan(),
        }
