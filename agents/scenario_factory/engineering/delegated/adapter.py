# © Artur Czarnecki. All rights reserved.

"""Delegated submit under a grant, on the adapter of the human path; off unless enabled.

It adds no port, client or ledger: ``hand_off``, ``verify_delivery`` (HO-1..HO-7) and the human
``submit`` are inherited unchanged, and the send is the shared one of the base adapter. The
SEF-X capability and the grant are asked immediately before every send: the grant owner checks
and reserves in one write. A use is admitted once, so an unknown send outcome is never sent
again under the grant; ``hand_off`` recovers the job. One blueprint is submitted on one path
only, and the record names the actor and the grant, so HO-2 never passes for this path.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Protocol

from agents.scenario_factory.autonomy import AutonomyRefused, SfxGrantRecord, UseRequest
from agents.scenario_factory.contracts import (
    BusinessScenarioSpecification,
    CurrencyCode,
    EngineeringHandoffRequest,
    PrincipalRef,
    ScenarioBlueprint,
    ScenarioTestPlan,
    SefIntentDraft,
    SefJobRef,
)
from agents.scenario_factory.contracts.base import (
    ArrayOf,
    Identifier,
    NonNegativeInt,
    SfxContractModel,
    sorted_set,
)
from agents.scenario_factory.persistence import CandidateIteration, MissionRecord, SfxScope

from ..agentic.adapter import AgenticEngineeringAdapter, AgenticEngineeringSettings
from ..agentic.boundaries import EngineeringGates, SubmissionLedger
from ..agentic.errors import DraftRefused
from ..agentic.sef import SefEngineeringClient
from ..errors import TenantMismatch
from ..port import BlueprintApprovalSource
from .derivation import derive_delegated_intent, require_sendable
from .errors import DelegationDisabled, DelegationScopeRefused, GrantRefused, SefGrantValidationMissing
from .grant import DelegationGrants, SefGrantValidationCapability


class DelegatedSubmitSettings(SfxContractModel):
    enabled: bool = False


class MissionReader(Protocol):
    """Authoritative, scoped read; satisfied by ``persistence.MissionStore``."""

    def mission(self, scope: SfxScope, scenario_id: str, mission_id: str) -> MissionRecord | None: ...

    def candidate_history(
        self, scope: SfxScope, scenario_id: str, mission_id: str, candidate_id: str
    ) -> tuple[CandidateIteration, ...]: ...


class DelegatedUse(SfxContractModel):
    """What one delegated submit asks of the budget; the grant owner judges every value."""

    iteration_id: Identifier
    asset_refs: Annotated[ArrayOf[Identifier], sorted_set()]
    currency: CurrencyCode
    #: Upper bound of the job cost; ``None`` is unknown and is refused.
    estimated_cost: NonNegativeInt | None


class DelegatedEngineeringAdapter(AgenticEngineeringAdapter):
    def __init__(
        self,
        *,
        approvals: BlueprintApprovalSource,
        ledger: SubmissionLedger,
        missions: MissionReader,
        actor: PrincipalRef,
        grants: DelegationGrants | None = None,
        sef_grant_validation: SefGrantValidationCapability | None = None,
        delegation: DelegatedSubmitSettings | None = None,
        settings: AgenticEngineeringSettings | None = None,
        client: SefEngineeringClient | None = None,
        gates: EngineeringGates | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        super().__init__(approvals=approvals, ledger=ledger, settings=settings, client=client, gates=gates)
        self._missions = missions
        self._actor = actor
        self._grants = grants
        self._sef_grant_validation = sef_grant_validation
        self._delegation = delegation or DelegatedSubmitSettings()
        self._clock = clock

    def prepare_delegated_draft(
        self,
        *,
        tenant_id: str,
        mission_id: str,
        candidate_id: str,
        approval_ref: str,
        blueprint: ScenarioBlueprint,
        specification: BusinessScenarioSpecification,
        test_plan: ScenarioTestPlan,
    ) -> SefIntentDraft:
        """Derive the intent of the current candidate iteration; nothing is sent or reserved."""
        self._require_enabled()
        self._require_delegation()
        if not tenant_id or blueprint.tenant_id != tenant_id:
            raise TenantMismatch("the blueprint must belong to the calling tenant")
        grant = self._grant(tenant_id, blueprint, mission_id)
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
        mission_id: str,
        candidate_id: str,
        request: EngineeringHandoffRequest,
        blueprint: ScenarioBlueprint,
        specification: BusinessScenarioSpecification,
        test_plan: ScenarioTestPlan,
        use: DelegatedUse,
    ) -> SefJobRef:
        """Submit the derived intent under the mission grant; repeating it returns the same job."""
        client = self._require_enabled()
        capability = self._require_delegation()
        draft = self._check_request(tenant_id, request, blueprint)

        def derive() -> SefIntentDraft:
            return self.prepare_delegated_draft(
                tenant_id=tenant_id,
                mission_id=mission_id,
                candidate_id=candidate_id,
                approval_ref=request.approval_ref,
                blueprint=blueprint,
                specification=specification,
                test_plan=test_plan,
            )

        if draft != derive():
            raise DraftRefused("the draft is not the one derived from the approved records and the grant")
        use_id = delegated_use_id(draft.intent_id)
        envelope = self._grant(tenant_id, blueprint, mission_id).envelope
        reserved = False

        def authorize_send() -> None:
            nonlocal reserved
            # Everything that may have changed since the derivation is read again.
            if derive() != draft:
                raise DraftRefused("the grant or the records changed after the derivation")
            require_sendable(*self._candidate(tenant_id, blueprint, mission_id, candidate_id))
            grant = self._grant(tenant_id, blueprint, mission_id)
            _require_sef_acceptance(capability, grant, draft)
            # Last, so that a refusal above reserves nothing of the grant.
            self._reserve(
                grant,
                UseRequest(
                    scenario_id=blueprint.scenario_id,
                    mission_id=mission_id,
                    use_id=use_id,
                    iteration_id=use.iteration_id,
                    candidate_id=candidate_id,
                    effect_class="SEF_JOB_SANDBOX",
                    asset_refs=use.asset_refs,
                    goal_digest=grant.envelope.goal_digest,
                    blueprint_digest=blueprint.canonical_digest,
                    currency=use.currency,
                    estimated_cost=use.estimated_cost,
                ),
            )
            reserved = True

        try:
            return self._send_once(
                client,
                tenant_id,
                draft,
                self._actor.principal_id,
                path="DELEGATED",
                blueprint=blueprint,
                grant_ref=envelope.delegation_grant_ref,
                envelope_digest=envelope.canonical_digest,
                before_send=authorize_send,
            )
        except Exception:
            if reserved:
                # The job may or may not run: unmeasured consumption blocks every further use.
                self.settle_delegated(
                    tenant_id=tenant_id,
                    workspace_id=blueprint.workspace_id,
                    scenario_id=blueprint.scenario_id,
                    mission_id=mission_id,
                    intent_id=draft.intent_id,
                    measured_cost=None,
                )
            raise

    def settle_delegated(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        scenario_id: str,
        mission_id: str,
        intent_id: str,
        measured_cost: int | None,
    ) -> None:
        """Close the use of a delegated job with its metered cost.

        SEF-X publishes no job cost yet, so nothing calls this with a value; until then the use
        stays open with its reservation.
        """
        if self._grants is None:
            raise GrantRefused("no grant owner is wired")
        self._grants.settle(
            SfxScope(tenant_id=tenant_id, workspace_id=workspace_id),
            scenario_id,
            mission_id,
            delegated_use_id(intent_id),
            measured_cost=measured_cost,
            actor=self._actor,
        )

    def _require_delegation(self) -> SefGrantValidationCapability:
        if not self._delegation.enabled:
            raise DelegationDisabled("delegated submit is off")
        if self._sef_grant_validation is None:
            raise SefGrantValidationMissing("SEF-X publishes no grant validation; only a human submits")
        return self._sef_grant_validation

    def _grant(self, tenant_id: str, blueprint: ScenarioBlueprint, mission_id: str) -> SfxGrantRecord:
        if self._grants is None:
            raise GrantRefused("no grant owner is wired")
        scope = SfxScope(tenant_id=tenant_id, workspace_id=blueprint.workspace_id)
        try:
            grant = self._grants.read(scope, blueprint.scenario_id, mission_id)
            grant.verify_digest()
            grant.envelope.verify_digest()
        except Exception as exc:
            raise GrantRefused("no verifiable grant for this mission") from exc
        if (grant.tenant_id, grant.mission_id) != (tenant_id, mission_id):
            raise GrantRefused("the grant owner answered with a foreign grant")
        return grant

    def _reserve(self, grant: SfxGrantRecord, request: UseRequest) -> None:
        assert self._grants is not None  # ``_grant`` answered just before
        scope = SfxScope(tenant_id=grant.tenant_id, workspace_id=grant.workspace_id)
        try:
            permit = self._grants.authorize(scope, request, actor=self._actor)
        except AutonomyRefused as exc:
            raise GrantRefused(f"the grant does not authorize this submit ({exc.reason})", reason=exc.reason) from exc
        except Exception as exc:
            raise GrantRefused("the reservation under the grant cannot be verified") from exc
        if (permit.tenant_id, permit.mission_id, permit.use_id, permit.envelope_digest) != (
            grant.tenant_id,
            grant.mission_id,
            request.use_id,
            grant.envelope.canonical_digest,
        ):
            raise GrantRefused("the permit answers another use")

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


def delegated_use_id(intent_id: str) -> str:
    """The one use of a grant that a delegated intent may take."""
    return "delegated-" + intent_id


def _require_sef_acceptance(
    capability: SefGrantValidationCapability, grant: SfxGrantRecord, draft: SefIntentDraft
) -> None:
    grant_ref = grant.envelope.delegation_grant_ref
    assert grant_ref is not None  # ``require_grant_scope`` refused a grant without it
    asked = (grant.tenant_id, grant.mission_id, grant_ref, grant.envelope.canonical_digest)
    try:
        answer = capability.accept_delegated(
            tenant_id=grant.tenant_id,
            mission_id=grant.mission_id,
            grant_ref=grant_ref,
            envelope_digest=grant.envelope.canonical_digest,
            intent=draft,
        )
    except Exception as exc:
        raise SefGrantValidationMissing("the SEF-X answer cannot be verified") from exc
    if answer is None or (
        answer.tenant_id,
        answer.mission_id,
        answer.grant_ref,
        answer.envelope_digest,
        answer.intent_id,
    ) != (*asked, draft.intent_id):
        raise SefGrantValidationMissing("SEF-X does not accept this delegated submit")
