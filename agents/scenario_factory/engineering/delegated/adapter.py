# © Artur Czarnecki. All rights reserved.

"""Delegated submit under a grant, on the adapter of the human path; off unless enabled.

It adds no port, client or ledger: ``hand_off``, ``verify_delivery`` (HO-1..HO-7) and the human
``submit`` are inherited unchanged, and the send is the shared one of the base adapter. The
SEF-X capability and the grant are asked immediately before every send.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import (
    BusinessScenarioSpecification,
    EngineeringHandoffRequest,
    ScenarioBlueprint,
    ScenarioTestPlan,
    SefIntentDraft,
    SefJobRef,
)
from agents.scenario_factory.contracts.base import SfxContractModel
from agents.scenario_factory.persistence import CandidateIteration, MissionRecord, SfxScope

from ..agentic.adapter import AgenticEngineeringAdapter, AgenticEngineeringSettings
from ..agentic.boundaries import EngineeringGates, SubmissionLedger
from ..agentic.errors import DraftRefused
from ..agentic.sef import SefEngineeringClient
from ..errors import TenantMismatch
from ..port import BlueprintApprovalSource
from .derivation import derive_delegated_intent, require_sendable
from .errors import DelegationDisabled, DelegationScopeRefused, GrantRefused, SefGrantValidationMissing
from .grant import (
    DelegationGrantAuthority,
    DelegationGrantView,
    GrantConsumption,
    SefGrantValidationCapability,
)


class DelegatedSubmitSettings(SfxContractModel):
    enabled: bool = False


class MissionReader(Protocol):
    """Authoritative, scoped read; satisfied by ``persistence.MissionStore``."""

    def mission(self, scope: SfxScope, scenario_id: str, mission_id: str) -> MissionRecord | None: ...

    def candidate_history(
        self, scope: SfxScope, scenario_id: str, mission_id: str, candidate_id: str
    ) -> tuple[CandidateIteration, ...]: ...


class DelegatedEngineeringAdapter(AgenticEngineeringAdapter):
    def __init__(
        self,
        *,
        approvals: BlueprintApprovalSource,
        ledger: SubmissionLedger,
        missions: MissionReader,
        grants: DelegationGrantAuthority | None = None,
        sef_grant_validation: SefGrantValidationCapability | None = None,
        delegation: DelegatedSubmitSettings | None = None,
        settings: AgenticEngineeringSettings | None = None,
        client: SefEngineeringClient | None = None,
        gates: EngineeringGates | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        super().__init__(approvals=approvals, ledger=ledger, settings=settings, client=client, gates=gates)
        self._missions = missions
        self._grants = grants
        self._sef_grant_validation = sef_grant_validation
        self._delegation = delegation or DelegatedSubmitSettings()
        self._clock = clock

    def prepare_delegated_draft(
        self,
        *,
        tenant_id: str,
        grant_ref: str,
        mission_id: str,
        candidate_id: str,
        approval_ref: str,
        blueprint: ScenarioBlueprint,
        specification: BusinessScenarioSpecification,
        test_plan: ScenarioTestPlan,
    ) -> SefIntentDraft:
        """Derive the intent of the current candidate iteration; nothing is sent or consumed."""
        self._require_enabled()
        self._require_delegation()
        if not tenant_id or blueprint.tenant_id != tenant_id:
            raise TenantMismatch("the blueprint must belong to the calling tenant")
        grant = self._grant(tenant_id, grant_ref)
        mission, history = self._candidate(tenant_id, blueprint, mission_id, candidate_id)
        approval = self._require_approval(tenant_id, approval_ref, blueprint)
        return derive_delegated_intent(
            tenant_id=tenant_id,
            grant=grant,
            mission=mission,
            history=history,
            blueprint=blueprint,
            specification=specification,
            test_plan=test_plan,
            approval=approval,
            now=self._clock(),
        )

    def submit_delegated(
        self,
        *,
        tenant_id: str,
        grant_ref: str,
        mission_id: str,
        candidate_id: str,
        request: EngineeringHandoffRequest,
        blueprint: ScenarioBlueprint,
        specification: BusinessScenarioSpecification,
        test_plan: ScenarioTestPlan,
    ) -> SefJobRef:
        """Submit the derived intent under ``grant_ref``; repeating it returns the same job."""
        client = self._require_enabled()
        capability = self._require_delegation()
        draft = self._check_request(tenant_id, request, blueprint)
        expected = self.prepare_delegated_draft(
            tenant_id=tenant_id,
            grant_ref=grant_ref,
            mission_id=mission_id,
            candidate_id=candidate_id,
            approval_ref=request.approval_ref,
            blueprint=blueprint,
            specification=specification,
            test_plan=test_plan,
        )
        if draft != expected:
            raise DraftRefused("the draft is not the one derived from the approved records and the grant")

        def authorize_send() -> None:
            # Everything that may have changed since the derivation is read again.
            fresh = self.prepare_delegated_draft(
                tenant_id=tenant_id,
                grant_ref=grant_ref,
                mission_id=mission_id,
                candidate_id=candidate_id,
                approval_ref=request.approval_ref,
                blueprint=blueprint,
                specification=specification,
                test_plan=test_plan,
            )
            if fresh != draft:
                raise DraftRefused("the grant or the records changed after the derivation")
            require_sendable(*self._candidate(tenant_id, blueprint, mission_id, candidate_id))
            grant = self._grant(tenant_id, grant_ref)
            _require_sef_acceptance(capability, grant, draft)
            # Last, so that a refusal above spends nothing of the grant.
            self._consume(grant, draft)

        return self._send_once(client, tenant_id, draft, draft.operator_id, before_send=authorize_send)

    def _require_delegation(self) -> SefGrantValidationCapability:
        if not self._delegation.enabled:
            raise DelegationDisabled("delegated submit is off")
        if self._sef_grant_validation is None:
            raise SefGrantValidationMissing("SEF-X publishes no grant validation; only a human submits")
        return self._sef_grant_validation

    def _grant(self, tenant_id: str, grant_ref: str) -> DelegationGrantView:
        if self._grants is None:
            raise GrantRefused("no grant owner is wired")
        if not grant_ref:
            raise GrantRefused("a delegated submit names its grant")
        try:
            grant = self._grants.read_grant(tenant_id=tenant_id, grant_ref=grant_ref)
        except Exception as exc:
            raise GrantRefused("the grant cannot be verified") from exc
        if grant is None:
            raise GrantRefused("no valid grant for this reference")
        if (grant.tenant_id, grant.grant_ref) != (tenant_id, grant_ref):
            raise GrantRefused("the grant owner answered with a foreign grant")
        return grant

    def _consume(self, grant: DelegationGrantView, draft: SefIntentDraft) -> None:
        assert self._grants is not None  # ``_grant`` answered just before
        asked = {
            "tenant_id": grant.tenant_id,
            "grant_ref": grant.grant_ref,
            "intent_id": draft.intent_id,
            "draft_digest": canonical_digest(draft),
        }
        try:
            answer = self._grants.consume(grant_digest=grant.grant_digest, **asked)
        except Exception as exc:
            raise GrantRefused("the consumption of the grant cannot be verified") from exc
        if not isinstance(answer, GrantConsumption) or answer != GrantConsumption(outcome="GRANTED", **asked):
            outcome = answer.outcome if isinstance(answer, GrantConsumption) else "UNVERIFIABLE"
            raise GrantRefused(f"the grant does not authorize this submit ({outcome})")

    def _candidate(
        self, tenant_id: str, blueprint: ScenarioBlueprint, mission_id: str, candidate_id: str
    ) -> tuple[MissionRecord, tuple[CandidateIteration, ...]]:
        scope = SfxScope(tenant_id=tenant_id, workspace_id=blueprint.workspace_id)
        mission = self._missions.mission(scope, blueprint.scenario_id, mission_id)
        if mission is None or mission.mission_id != mission_id:
            raise DelegationScopeRefused("no such mission in this scope")
        history = self._missions.candidate_history(scope, blueprint.scenario_id, mission_id, candidate_id)
        if not history or any(record.candidate_id != candidate_id for record in history):
            raise DelegationScopeRefused("no such candidate in this mission")
        return mission, history


def _require_sef_acceptance(
    capability: SefGrantValidationCapability, grant: DelegationGrantView, draft: SefIntentDraft
) -> None:
    try:
        answer = capability.accept_delegated(
            tenant_id=grant.tenant_id, grant_ref=grant.grant_ref, grant_digest=grant.grant_digest, intent=draft
        )
    except Exception as exc:
        raise SefGrantValidationMissing("the SEF-X answer cannot be verified") from exc
    if answer is None or (answer.tenant_id, answer.grant_ref, answer.grant_digest, answer.intent_id) != (
        grant.tenant_id,
        grant.grant_ref,
        grant.grant_digest,
        draft.intent_id,
    ):
        raise SefGrantValidationMissing("SEF-X does not accept this delegated submit")
