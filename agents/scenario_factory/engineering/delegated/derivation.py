# © Artur Czarnecki. All rights reserved.

"""The engineering intent of a candidate under a grant: derived, deterministic, never wider.

The intent is the one of the human path plus a ``delegation`` block. Its id binds the approved
records, the mission and the candidate, not the grant or a later revision: a second grant or a
phase change never turns one build into two jobs, it conflicts in the ledger instead.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import ValidationError

from agents.scenario_factory.autonomy import SfxGrantRecord
from agents.scenario_factory.autonomy.enforcement import time_state
from agents.scenario_factory.canonical import (
    CanonicalizationError,
    canonical_digest,
    canonical_json_bytes,
    parse_json_strict,
)
from agents.scenario_factory.contracts import (
    BusinessScenarioSpecification,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    ScenarioTestPlan,
    SefIntentDraft,
)
from agents.scenario_factory.persistence import CandidateIteration, MissionRecord

from ..agentic.draft import build_intent_draft
from ..errors import BlueprintRefused, TenantMismatch
from .errors import DelegationScopeRefused, GrantRefused

_INTENT_PREFIX = "sfx-intent-d-"
_SENDABLE_MISSION = frozenset({"ENVELOPE_APPROVED", "ITERATING"})
_SENDABLE_ITERATION = frozenset({"PLAN", "HANDOFF_PENDING"})


def require_grant_scope(
    *,
    tenant_id: str,
    grant: SfxGrantRecord,
    mission: MissionRecord,
    history: tuple[CandidateIteration, ...],
    blueprint: ScenarioBlueprint,
    approval: ScenarioApprovalRef,
    now: datetime,
) -> CandidateIteration:
    """Return the revision that planned this blueprint; refuse anything the grant does not cover."""
    if grant.tenant_id != tenant_id or mission.tenant_id != tenant_id or blueprint.tenant_id != tenant_id:
        raise TenantMismatch("grant, mission and blueprint must belong to the calling tenant")
    state = time_state(grant, now)
    if state != "ACTIVE":
        raise GrantRefused(f"the grant is {state}", reason=state.lower())
    envelope = grant.envelope
    if envelope.delegation_grant_ref is None:
        raise GrantRefused("the grant names no delegation grant that SEF-X could verify")
    scope = (blueprint.workspace_id, blueprint.scenario_id)
    if (grant.workspace_id, grant.scenario_id) != scope or (mission.workspace_id, mission.scenario_id) != scope:
        raise DelegationScopeRefused("grant or mission belongs to another workspace or scenario")
    if mission.mission_id != grant.mission_id:
        raise DelegationScopeRefused("the grant was issued for another mission")
    if mission.goal_digest != envelope.goal_digest:
        raise DelegationScopeRefused("the grant covers another goal")
    if blueprint.canonical_digest != envelope.blueprint_digest_pin:
        raise DelegationScopeRefused("the grant pins another blueprint")
    if "SEF_JOB_SANDBOX" not in envelope.allowed_effect_classes:
        raise DelegationScopeRefused("the grant does not allow an engineering job")
    if (envelope.approval_ref, grant.approval_digest) != (approval.binding_id, approval.canonical_digest):
        raise DelegationScopeRefused("the grant is bound to another approval")
    # A grant never submits on an approval that another person gave.
    if approval.approver.principal_id != grant.recorded_by.principal_id:
        raise DelegationScopeRefused("the grant issuer is not the approver of this blueprint")
    for record in history:
        if record.mission_id != grant.mission_id or record.goal_digest != envelope.goal_digest:
            raise DelegationScopeRefused("the candidate belongs to another mission or goal")
    if not history or history[-1].blueprint_digest != blueprint.canonical_digest:
        raise DelegationScopeRefused("the current candidate iteration does not build this blueprint")
    return next(record for record in history if record.blueprint_digest == blueprint.canonical_digest)


def require_sendable(mission: MissionRecord, history: tuple[CandidateIteration, ...]) -> None:
    """A new job starts only for a bounded mission and an iteration that waits for its build."""
    if mission.execution_mode != "BOUNDED_AUTONOMOUS" or mission.lifecycle_phase not in _SENDABLE_MISSION:
        raise DelegationScopeRefused("the mission does not run bounded autonomous iterations")
    if not history or history[-1].phase not in _SENDABLE_ITERATION:
        raise DelegationScopeRefused("the candidate iteration does not wait for a build")


def derive_delegated_intent(
    *,
    tenant_id: str,
    grant: SfxGrantRecord,
    mission: MissionRecord,
    history: tuple[CandidateIteration, ...],
    blueprint: ScenarioBlueprint,
    specification: BusinessScenarioSpecification,
    test_plan: ScenarioTestPlan,
    approval: ScenarioApprovalRef,
    now: datetime,
) -> SefIntentDraft:
    """The same records and grant give the same draft; nothing is sent."""
    planned = require_grant_scope(
        tenant_id=tenant_id,
        grant=grant,
        mission=mission,
        history=history,
        blueprint=blueprint,
        approval=approval,
        now=now,
    )
    base = build_intent_draft(blueprint=blueprint, specification=specification, test_plan=test_plan, approval=approval)
    body = parse_json_strict(base.text_untrusted.encode("utf-8"))
    body["delegation"] = {
        "grant_ref": grant.envelope.delegation_grant_ref,
        "envelope_digest": grant.envelope.canonical_digest,
        "mission_id": mission.mission_id,
        "goal_digest": grant.envelope.goal_digest,
        "candidate_id": planned.candidate_id,
        "candidate_revision": planned.candidate_revision,
        "iteration_digest": planned.canonical_digest,
        "blueprint_digest": blueprint.canonical_digest,
        #: Free text of the iteration, so as untrusted as the rest of the intent text.
        "improvement_hypothesis": planned.improvement_hypothesis,
    }
    identity = [base.intent_id, mission.mission_id, planned.candidate_id]
    try:
        return SefIntentDraft(
            intent_id=_INTENT_PREFIX + canonical_digest(identity).removeprefix("sha256:"),
            text_untrusted=canonical_json_bytes(body).decode("utf-8"),
            operator_id=base.operator_id,
            created_at=base.created_at,
        )
    except (CanonicalizationError, ValidationError) as exc:
        raise BlueprintRefused("the records do not fit an engineering intent") from exc


def _inside(path: str, root: str) -> bool:
    prefix = root.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")
