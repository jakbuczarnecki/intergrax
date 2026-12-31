# © Artur Czarnecki. All rights reserved.

"""Recording and enforcing a human grant (SFS-W3-02).

SFX records and enforces a grant; it never issues, widens or renews one. A mission has at
most one grant for its lifetime. Every change is the next artifact version, published with
the compare-and-swap of the platform stores, so concurrent writers cannot pass a limit and
a revocation cannot be overwritten. SFX keeps no store of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Final, Protocol

from intergrax.contracts.collaborative_work import CollaborativePrincipal
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..blueprint.approval import require_human_approver
from ..blueprint.errors import ApprovalError, BlueprintError
from ..canonical import CanonicalizationError
from ..contracts import (
    ApprovalKind,
    PrincipalRef,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    SfxArtifactRecord,
)
from ..persistence import (
    MissionRecord,
    MissionStore,
    SfxArtifactStore,
    SfxConflict,
    SfxScope,
    sfx_artifact_id,
)
from ..persistence.scope import AUTONOMY_GRANT_KIND
from .contracts import (
    GrantPermit,
    GrantRequest,
    GrantStatus,
    GrantUse,
    SfxGrantRecord,
    UseRequest,
)
from .enforcement import (
    AutonomyActivation,
    charged_cost,
    check_use,
    consumption_known,
    iterations_used,
    open_candidates,
    time_state,
)
from .errors import AutonomyRefused

GRANT_KIND: Final = AUTONOMY_GRANT_KIND
#: Lost compare-and-swap rounds before a change is refused.
MAX_ATTEMPTS: Final = 64


class ApprovalVerifier(Protocol):
    """Satisfied by ``ScenarioApprovalService``; raises when the approval does not hold."""

    def require_valid(
        self,
        approval: ScenarioApprovalRef,
        artifact: SfxArtifactRecord,
        *,
        approval_kind: ApprovalKind,
        contributors: tuple[PrincipalRef, ...],
    ) -> None: ...


def _human(tenant_id: str, evidence: HumanApproverEvidence, principal: CollaborativePrincipal) -> PrincipalRef:
    """OD-SFX-17 by the approval owner's rule, as a refusal of this package."""
    try:
        require_human_approver(evidence, principal, tenant_id)
    except ApprovalError as error:
        if error.code == "sfx.approval.tenant":
            raise AutonomyRefused("tenant", "the principal belongs to another tenant") from error
        raise AutonomyRefused("not_human", "only an authenticated human acts on a grant") from error
    return PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN")


class AutonomyGrantService:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        missions: MissionStore,
        approvals: ApprovalVerifier,
        activation: AutonomyActivation | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._records = records
        self._missions = missions
        self._approvals = approvals
        self._activation = activation or AutonomyActivation()
        self._clock = clock

    @property
    def activated(self) -> bool:
        """Whether this composition switched ``BOUNDED_AUTONOMOUS`` on; no grant does."""
        return self._activation.bounded_autonomous_enabled

    def record(
        self,
        scope: SfxScope,
        request: GrantRequest,
        *,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        contributors: tuple[PrincipalRef, ...],
    ) -> SfxGrantRecord:
        """Record the grant a human issued.

        ``approver``, ``principal`` and ``contributors`` come from the door's authenticated
        request and the composition, never from the payload. The recorder is the human of
        the CON-13 approval, did not author the blueprint and, by the stored history, did not
        open the mission. ``proposed_by`` is a declaration of the caller: it can only add a
        person to the refused ones, never clear one.
        """
        self._verify(request.verify_digest, request.envelope.verify_digest, request.approval.verify_digest)
        envelope, approval = request.envelope, request.approval
        if request.tenant_id != scope.tenant_id or envelope.tenant_id != scope.tenant_id:
            raise AutonomyRefused("tenant", "the grant belongs to another tenant")
        recorder = _human(scope.tenant_id, approver, principal)
        if (approval.tenant_id, approval.workspace_id) != (scope.tenant_id, scope.workspace_id):
            raise AutonomyRefused("tenant", "the approval belongs to another scope")
        authors = {request.proposed_by.principal_id, *(item.principal_id for item in contributors)}
        if {recorder.principal_id, approver.user_id} & authors:
            raise AutonomyRefused("self_approval", "self-approval is forbidden")
        if recorder.principal_id != approval.approver.principal_id:
            raise AutonomyRefused("approver", "the grant is recorded by the human who approved")
        if envelope.approval_ref != approval.binding_id or approval.approval_kind != "BLUEPRINT_APPROVAL":
            raise AutonomyRefused("approval", "the envelope is not bound to this approval")
        if envelope.blueprint_digest_pin != approval.approved_artifact_digest:
            raise AutonomyRefused("approval", "the approval covers another blueprint")

        ref = request.blueprint_ref
        self._records.require_reference(scope, request.scenario_id, ref)
        blueprint = self._records.get(scope, ref.artifact_id, ref.version, ScenarioBlueprint)
        if blueprint is None or blueprint.canonical_digest != envelope.blueprint_digest_pin:
            raise AutonomyRefused("approval", "the pinned blueprint is not in this scope")
        try:
            self._approvals.require_valid(
                approval, blueprint, approval_kind="BLUEPRINT_APPROVAL", contributors=contributors
            )
        except (BlueprintError, CanonicalizationError) as error:
            raise AutonomyRefused("approval", "the approval record does not hold") from error
        self._require_mission(scope, request.scenario_id, envelope.mission_id, envelope.goal_digest)
        opener = self._missions.mission_history(scope, request.scenario_id, envelope.mission_id)[0].created_by
        if opener in {recorder.principal_id, approver.user_id}:
            raise AutonomyRefused("self_approval", "the human who opened the mission cannot grant its autonomy")

        now = self._now()
        if now >= datetime.fromisoformat(request.expires_at):
            raise AutonomyRefused("expired", "the grant is already expired")
        if now >= datetime.fromisoformat(envelope.mission_deadline):
            raise AutonomyRefused("deadline_passed", "the mission deadline is already past")

        existing = self._read(scope, request.scenario_id, envelope.mission_id)
        if existing is None:
            granted = SfxGrantRecord.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=approval.work_item_id,
                scenario_id=request.scenario_id,
                mission_id=envelope.mission_id,
                envelope=envelope,
                approval_digest=approval.canonical_digest,
                proposed_by=request.proposed_by,
                recorded_by=recorder,
                recorded_at=now,
                expires_at=request.expires_at,
                changed_at=now,
                state="ACTIVE",
                revoked_by=None,
                revoked_at=None,
                revocation_reason=None,
                uses=(),
            )
            try:
                self._publish(scope, granted, version=1, by=recorder)
                return granted
            except SfxConflict:
                existing = self._require_grant(scope, request.scenario_id, envelope.mission_id)[0]
        # An exact replay is answered; anything else would widen or renew the grant.
        if (
            existing.envelope.canonical_digest,
            existing.approval_digest,
            existing.expires_at,
            existing.recorded_by,
        ) != (envelope.canonical_digest, approval.canonical_digest, request.expires_at, recorder):
            raise AutonomyRefused("grant_exists", "a grant is never widened or renewed")
        return existing

    def read(self, scope: SfxScope, scenario_id: str, mission_id: str) -> SfxGrantRecord:
        return self._require_grant(scope, scenario_id, mission_id)[0]

    def status(self, scope: SfxScope, scenario_id: str, mission_id: str) -> GrantStatus:
        record = self.read(scope, scenario_id, mission_id)
        now = self._now()
        return GrantStatus.sealed(
            tenant_id=record.tenant_id,
            scenario_id=record.scenario_id,
            mission_id=record.mission_id,
            envelope_digest=record.envelope.canonical_digest,
            at=now,
            state=time_state(record, now),
            activated=self._activation.bounded_autonomous_enabled,
            consumption_known=consumption_known(record),
            iterations_used=iterations_used(record),
            cost_charged=charged_cost(record),
            open_candidates=len(open_candidates(record)),
        )

    def revoke(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        *,
        reason: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
    ) -> SfxGrantRecord:
        """Final. Already admitted work is not undone; the next check refuses."""
        actor = _human(scope.tenant_id, approver, principal)

        def apply(record: SfxGrantRecord, now: datetime) -> dict[str, Any] | None:
            if record.state == "REVOKED":
                return None
            return {"state": "REVOKED", "revoked_by": actor, "revoked_at": now, "revocation_reason": reason}

        return self._change(scope, scenario_id, mission_id, apply, by=actor)[0]

    def authorize(self, scope: SfxScope, request: UseRequest, *, actor: PrincipalRef) -> GrantPermit:
        """Check and reserve in one write; call before every submit or run under the grant."""
        self._require_mission(scope, request.scenario_id, request.mission_id, request.goal_digest)

        def apply(record: SfxGrantRecord, now: datetime) -> dict[str, Any]:
            cost = check_use(record, request, now=now, activation=self._activation)
            use = GrantUse(
                use_id=request.use_id,
                iteration_id=request.iteration_id,
                candidate_id=request.candidate_id,
                effect_class=request.effect_class,
                reserved_cost=cost,
                measured_cost=None,
                state="OPEN",
            )
            return {"uses": (*record.uses, use)}

        record, version = self._change(scope, request.scenario_id, request.mission_id, apply, by=actor)
        return GrantPermit(
            tenant_id=record.tenant_id,
            mission_id=record.mission_id,
            use_id=request.use_id,
            envelope_digest=record.envelope.canonical_digest,
            grant_revision=version,
        )

    def settle(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        use_id: str,
        *,
        measured_cost: int | None,
        actor: PrincipalRef,
    ) -> SfxGrantRecord:
        """Close an admitted use with its metered cost; ``None`` blocks every further use.

        For the trusted accounting of the runner or engineering adapter, not a door operation.
        Allowed after revocation and expiry.
        """
        if measured_cost is not None and measured_cost < 0:
            raise AutonomyRefused("cost_unknown", "a measured cost is never negative")

        def apply(record: SfxGrantRecord, now: datetime) -> dict[str, Any] | None:
            current = next((use for use in record.uses if use.use_id == use_id), None)
            if current is None:
                raise AutonomyRefused("use_unknown", "no such admitted use")
            state = "UNMEASURED" if measured_cost is None else "SETTLED"
            if (current.state, current.measured_cost) == (state, measured_cost):
                return None
            if current.state == "SETTLED":
                raise AutonomyRefused("use_settled", "a measured use is final")
            closed = GrantUse.model_validate({**current.model_dump(), "state": state, "measured_cost": measured_cost})
            return {"uses": tuple(closed if use.use_id == use_id else use for use in record.uses)}

        return self._change(scope, scenario_id, mission_id, apply, by=actor)[0]

    # Internals.

    def _change(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        apply: Callable[[SfxGrantRecord, datetime], dict[str, Any] | None],
        *,
        by: PrincipalRef,
    ) -> tuple[SfxGrantRecord, int]:
        """Read, decide and publish the next version; a lost race decides again."""
        for _ in range(MAX_ATTEMPTS):
            record, version = self._require_grant(scope, scenario_id, mission_id)
            now = self._now()
            changes = apply(record, now)
            if changes is None:
                return record, version
            fields = dict(record)
            del fields["canonical_digest"]
            # The stores refuse an older timestamp; a skewed clock must not stop a revocation.
            fields.update(changes, changed_at=max(now, datetime.fromisoformat(record.changed_at)))
            updated = SfxGrantRecord.sealed(**fields)
            try:
                self._publish(scope, updated, version=version + 1, by=by)
            except SfxConflict:
                continue
            return updated, version + 1
        raise AutonomyRefused("contended", "the grant changes too fast; nothing was admitted")

    def _publish(self, scope: SfxScope, record: SfxGrantRecord, *, version: int, by: PrincipalRef) -> None:
        self._records.publish(
            scope,
            record,
            work_item_id=record.work_item_id,
            artifact_id=sfx_artifact_id(record.scenario_id, GRANT_KIND, record.mission_id),
            version=version,
            at=datetime.fromisoformat(record.changed_at),
            principal_id=by.principal_id,
        )

    def _read(self, scope: SfxScope, scenario_id: str, mission_id: str) -> SfxGrantRecord | None:
        artifact_id = sfx_artifact_id(scenario_id, GRANT_KIND, mission_id)
        record = self._records.current(scope, artifact_id, SfxGrantRecord)
        if record is not None:
            scope.require(tenant_id=record.tenant_id, workspace_id=record.workspace_id)
        return record

    def _require_grant(self, scope: SfxScope, scenario_id: str, mission_id: str) -> tuple[SfxGrantRecord, int]:
        artifact_id = sfx_artifact_id(scenario_id, GRANT_KIND, mission_id)
        # The version first, then that exact version: the pair cannot drift apart.
        version = self._records.current_version_number(scope, artifact_id)
        record = None if version == 0 else self._records.get(scope, artifact_id, version, SfxGrantRecord)
        if record is None:
            raise AutonomyRefused("no_grant", "the mission has no grant in this scope")
        scope.require(tenant_id=record.tenant_id, workspace_id=record.workspace_id)
        if (record.scenario_id, record.mission_id) != (scenario_id, mission_id):
            raise AutonomyRefused("mission", "the stored grant belongs to another mission")
        return record, version

    def _require_mission(self, scope: SfxScope, scenario_id: str, mission_id: str, goal_digest: str) -> MissionRecord:
        mission = self._missions.mission(scope, scenario_id, mission_id)
        if mission is None or mission.mission_id != mission_id:
            raise AutonomyRefused("mission", "no such mission in this scope")
        if mission.lifecycle_phase == "CLOSED":
            raise AutonomyRefused("mission", "the mission is closed")
        if mission.goal_digest != goal_digest:
            raise AutonomyRefused("scope", "the mission goal is not the granted one")
        return mission

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise AutonomyRefused("clock", "the clock must be timezone aware")
        return now.astimezone(UTC)

    @staticmethod
    def _verify(*checks: Callable[[], object]) -> None:
        try:
            for check in checks:
                check()
        except CanonicalizationError as error:
            raise AutonomyRefused("digest", "a record does not match its digest") from error
