# © Artur Czarnecki. All rights reserved.

"""Pause, stop, resume and revoke of one mission.

Pause and revoke only restrict. Stop is final and resume continues, so both need an
authenticated human. No operation changes the champion or widens a grant.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import CollaborativePrincipal, PrincipalKind
from intergrax.contracts.human_approver import HumanApproverAuthMode, HumanApproverEvidence

from ..autonomy import AutonomyGrantService
from ..contracts import PrincipalRef
from ..persistence import MissionRecord, MissionStore, SfxArtifactStore, SfxScope
from .errors import MissionRefused
from .interventions import MissionIntervention, mission_interventions
from .ports import DelegationAcceptance, UnsignedDelegation
from .state import MissionStatus, change_status, decode_status
from .stops import StopCode

_FINAL = frozenset({"STOPPED", "BOUND_REACHED", "ESCALATED", "ACCEPTANCE_MET"})


@dataclass(frozen=True, slots=True)
class MissionAddress:
    scenario_id: str
    mission_id: str
    work_item_id: str


def require_human(scope: SfxScope, evidence: HumanApproverEvidence, principal: CollaborativePrincipal) -> PrincipalRef:
    """OD-SFX-17: an identity-provider human of this tenant; never a key, service or agent."""
    if (
        evidence.auth_mode is not HumanApproverAuthMode.IDENTITY_PROVIDER
        or evidence.principal_type is not PrincipalType.USER
        or principal.principal_kind is not PrincipalKind.HUMAN
        or principal.principal_id != evidence.auth_subject
    ):
        raise MissionRefused("not_human", "only an authenticated human may do this")
    if evidence.tenant_id != scope.tenant_id or principal.tenant_id != scope.tenant_id:
        raise MissionRefused("tenant", "the principal belongs to another tenant")
    return PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN")


class MissionControlService:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        grants: AutonomyGrantService,
        delegation: DelegationAcceptance | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._missions = MissionStore(records)
        self._grants = grants
        self._delegation: DelegationAcceptance = delegation or UnsignedDelegation()
        self._clock = clock

    def status(self, scope: SfxScope, address: MissionAddress) -> MissionStatus:
        mission = self._missions.mission(scope, address.scenario_id, address.mission_id)
        if mission is None:
            raise MissionRefused("unknown", "no such mission in this scope")
        status = decode_status(mission.state_projection)
        if status is None:
            raise MissionRefused("state_unreadable", "the mission state cannot be read")
        return status

    def interventions(self, scope: SfxScope, address: MissionAddress) -> tuple[MissionIntervention, ...]:
        return mission_interventions(self._missions.mission_history(scope, address.scenario_id, address.mission_id))

    def pause(self, scope: SfxScope, address: MissionAddress, *, reason: str, by: PrincipalRef) -> MissionStatus:
        """Refuses new effects from the next check on; admitted work is not undone."""
        return self._change(scope, address, MissionStatus("PAUSED", None, reason), by, from_states=("ACTIVE",))

    def stop(
        self,
        scope: SfxScope,
        address: MissionAddress,
        *,
        reason: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
    ) -> MissionStatus:
        actor = require_human(scope, approver, principal)
        return self._change(
            scope, address, MissionStatus("STOPPED", None, reason), actor, from_states=("ACTIVE", "PAUSED")
        )

    def resume(
        self,
        scope: SfxScope,
        address: MissionAddress,
        *,
        reason: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
    ) -> MissionStatus:
        """Only a paused mission with a grant that still holds; a stop is never undone."""
        actor = require_human(scope, approver, principal)
        if self.status(scope, address).state != "PAUSED":
            raise MissionRefused("not_paused", "only a paused mission is resumed")
        grant = self._grants.read(scope, address.scenario_id, address.mission_id)
        view = self._grants.status(scope, address.scenario_id, address.mission_id)
        if view.state != "ACTIVE" or not view.activated:
            raise MissionRefused("grant_not_active", "the grant does not allow the mission to continue")
        if self._delegation.missing(scope, grant.envelope.delegation_grant_ref):
            raise MissionRefused("delegation_not_accepted", "the delegation is not accepted")
        resumed = self._change(scope, address, MissionStatus("ACTIVE", None, reason), actor, from_states=("PAUSED",))
        if resumed.state != "ACTIVE":
            raise MissionRefused("not_paused", "the mission changed while it was resumed")
        return resumed

    def revoke(
        self,
        scope: SfxScope,
        address: MissionAddress,
        *,
        reason: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
    ) -> MissionStatus:
        """STOP-REVOKE: revoke the grant first, then pause; a lost pause is made by the driver."""
        actor = require_human(scope, approver, principal)
        self._grants.revoke(
            scope,
            address.scenario_id,
            address.mission_id,
            reason=reason,
            approver=approver,
            principal=principal,
        )
        paused = MissionStatus("PAUSED", StopCode.REVOKE.value, "grant_revoked")
        return self._change(scope, address, paused, actor, from_states=("ACTIVE",))

    def _change(
        self,
        scope: SfxScope,
        address: MissionAddress,
        target: MissionStatus,
        by: PrincipalRef,
        *,
        from_states: tuple[str, ...],
    ) -> MissionStatus:
        def decide(current: MissionStatus | None, record: MissionRecord) -> tuple[MissionStatus, str] | None:
            if current is None:
                raise MissionRefused("state_unreadable", "the mission state cannot be read")
            if current.state in _FINAL or current.state not in from_states:
                return None
            return target, record.lifecycle_phase

        status = change_status(
            self._missions,
            scope,
            address.scenario_id,
            address.mission_id,
            work_item_id=address.work_item_id,
            decide=decide,
            by=by.principal_id,
            now=self._clock(),
        )
        if status is None:
            raise MissionRefused("state_unreadable", "the mission state cannot be read")
        return status
