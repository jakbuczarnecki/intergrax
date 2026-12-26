# © Artur Czarnecki. All rights reserved.

"""AHE-W6-01..06: governed promotion, evidence completeness, activation, rollback and isolation."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.adaptive.agent_design_search import promotion_evidence
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive, InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.events import AgentDesignEvent
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.promotion_bridge import AgentCandidatePromotionBridge
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
    NoPromotionEvidence,
    PromotionApprovalError,
    PromotionConflictError,
    PromotionEvidenceAttestation,
    PromotionEvidenceError,
    PromotionEvidenceKind,
    PromotionOperation,
    PromotionOperationState,
    PromotionStage,
    RollbackTrigger,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import (
    InMemoryPromotionOperationJournal,
    PromotionOperationJournal,
    SQLitePromotionOperationJournal,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_registration import (
    AgentRegistrationStore,
    InMemoryAgentRegistrationStore,
    SQLiteAgentRegistrationStore,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.control_plane_governance import (
    AhiGovernanceBlockedError,
    DirectAhiTenantScopeResolver,
)
from intergrax.runtime.adaptive.profile_mutation_store import (
    InMemoryAdaptiveProfileMutationStore,
    SQLiteAdaptiveProfileMutationStore,
)
from intergrax.runtime.adaptive.profile_pointer_store import (
    InMemoryProfileActivePointerStore,
    ProfileActivePointerStore,
    SQLiteProfileActivePointerStore,
    effective_active_pointer,
)
from intergrax.runtime.adaptive.profile_promotion import (
    ProfileEvidenceItem,
    ProfilePromotionStage,
    attested_evidence_for_stage,
)
from intergrax.runtime.adaptive.profile_version_store import (
    InMemoryProfileVersionStore,
    ProfileVersionStore,
    SQLiteProfileVersionStore,
)
from intergrax.runtime.governance.contracts.stage_approval import StageApprovalError, StageApprovalScope
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.governance.sqlite_stage_approval_store import SQLiteStageApprovalStore
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_admission, lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    AdasLabBudgetLedger,
    FinalResponseLabRootPort,
    sample_w1_objective,
    seed_baseline_profile,
)

pytestmark = pytest.mark.unit

_PRINCIPAL = RequestIdentity(tenant_id="tenant-a", user_id="operator-a")
_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}


class _Policy:
    def __init__(self) -> None:
        self.action = PolicyAction.ALLOW

    def evaluate(self, request: object) -> PolicyDecision:
        return PolicyDecision(action=self.action, reason="test", policy_rule_id="test")


@dataclass
class _Approvals:
    """The real Governance durable stage approval store on a temporary database."""

    directory: tempfile.TemporaryDirectory[str] = field(default_factory=tempfile.TemporaryDirectory)
    granted: dict[str, tuple[str, StageApprovalScope]] = field(default_factory=dict)

    @property
    def store(self) -> SQLiteStageApprovalStore:
        return SQLiteStageApprovalStore(str(Path(self.directory.name) / "approvals.db"))

    def revoke(self, operation_id: str) -> None:
        reference, scope = self.granted[operation_id]
        self.store.revoke(reference, scope)


@dataclass
class _Events:
    emitted: list[AgentDesignEvent] = field(default_factory=list)

    def emit(self, event: AgentDesignEvent) -> None:
        self.emitted.append(event)


@dataclass
class _Evidence:
    stages: dict[PromotionStage, str] = field(default_factory=dict)
    changes: dict[PromotionEvidenceKind, dict[str, object]] = field(default_factory=dict)
    omit: set[PromotionEvidenceKind] = field(default_factory=set)

    def attestations_for(self, request: AgentCandidatePromotionRequest) -> Sequence[PromotionEvidenceAttestation]:
        stage_of = {
            PromotionEvidenceKind.SECURITY_ADVERSARIAL: None,
            PromotionEvidenceKind.SHADOW_EVALUATION: PromotionStage.SHADOW,
            PromotionEvidenceKind.CANARY_EVALUATION: PromotionStage.CANARY,
        }
        items = []
        for kind, stage in stage_of.items():
            if kind in self.omit:
                continue
            values: dict[str, object] = {
                "kind": kind,
                "tenant_id": request.tenant_id,
                "workspace_id": request.workspace_id,
                "candidate_id": request.candidate_id,
                "evidence_bundle_digest": request.evidence_bundle_digest,
                "stage_operation_id": self.stages.get(stage) if stage else None,
                "passed": True,
                "external_effects_observed": 0,
                "evidence_ref": f"ref-{kind.value}",
                "issued_by": "evaluation-owner",
            }
            items.append(PromotionEvidenceAttestation(**{**values, **self.changes.get(kind, {})}))
        return items


@dataclass
class _World:
    bridge: AgentCandidatePromotionBridge
    versions: ProfileVersionStore
    pointers: ProfileActivePointerStore
    approvals: _Approvals
    events: _Events
    evidence: _Evidence
    policy: _Policy
    candidate_id: str

    def request(self, stage: PromotionStage) -> AgentCandidatePromotionRequest:
        return self.bridge.prepare(
            stage=stage,
            candidate_id=self.candidate_id,
            requested_by="operator-a",
            canary_traffic_percent=50.0 if stage is PromotionStage.CANARY else 0.0,
            canary_tenant_allowlist=("tenant-a",) if stage is PromotionStage.CANARY else (),
            change_ticket_ref="CHG-1",
            **_SCOPE,
        )

    def grant(
        self,
        request: AgentCandidatePromotionRequest,
        *,
        approver_id: str = "approver-a",
        scope_changes: dict[str, object] | None = None,
        now: datetime | None = None,
    ) -> str:
        scope = self.bridge.approval_scope(request, prior_operations=dict(self.evidence.stages))
        scope = scope.model_copy(update=scope_changes or {})
        grant = self.approvals.store.grant(
            scope,
            approver_id=approver_id,
            requested_by=request.requested_by,
            timeout=timedelta(hours=1),
            now=now,
        )
        self.approvals.granted[request.operation_id] = (grant.reference, scope)
        return grant.reference

    def promote(self, stage: PromotionStage) -> PromotionOperation:
        request = self.request(stage)
        operation = self.bridge.promote(
            _PRINCIPAL,
            request,
            approval_reference=self.grant(request),
            prior_operations=dict(self.evidence.stages),
        )
        self.evidence.stages[stage] = operation.operation_id
        return operation

    def active(self) -> str:
        pointer = effective_active_pointer(
            self.pointers,
            task_class="merge-lab",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            **_SCOPE,
        )
        assert pointer is not None
        return pointer.active_version_id

    def rollback(self, activation: PromotionOperation, **changes: object) -> PromotionOperation:
        arguments: dict[str, object] = {
            **_SCOPE,
            "activation_operation_id": activation.operation_id,
            "trigger": RollbackTrigger.OPERATOR_REJECTION,
            "evidence_ref": "incident-1",
        }
        return self.bridge.rollback(_PRINCIPAL, **{**arguments, **changes})


async def _world(tmp_path: Path | None = None) -> _World:
    archive: AgentDesignArchive
    versions: ProfileVersionStore
    pointers: ProfileActivePointerStore
    journal: PromotionOperationJournal
    registrations: AgentRegistrationStore
    if tmp_path is None:
        archive = InMemoryAgentDesignArchive()
        versions = InMemoryProfileVersionStore()
        pointers = InMemoryProfileActivePointerStore()
        journal = InMemoryPromotionOperationJournal()
        registrations = InMemoryAgentRegistrationStore()
        mutations = InMemoryAdaptiveProfileMutationStore(version_store=versions, pointer_store=pointers)
    else:
        archive = SQLiteAgentDesignArchive(tmp_path / "archive.db")
        mutations = SQLiteAdaptiveProfileMutationStore(tmp_path / "profiles.db")
        versions = SQLiteProfileVersionStore(tmp_path / "profiles.db")
        pointers = SQLiteProfileActivePointerStore(tmp_path / "profiles.db")
        journal = SQLitePromotionOperationJournal(tmp_path / "journal.db")
        registrations = SQLiteAgentRegistrationStore(tmp_path / "registrations.db")
    baseline = seed_baseline_profile(versions)
    pointers.swap_active(
        tenant_id="tenant-a",
        task_class="merge-lab",
        artifact_type=ProfileArtifactType.ORCHESTRATION,
        new_active_version_id=baseline.baseline_version_id,
        expected_active_version_id=None,
    )
    objective = sample_w1_objective(baseline=baseline)
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=archive,
        static_gate=AgentStaticGate(versions),
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(FinalResponseLabRootPort()),
        evaluator=lab_evaluator(),
        policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
        task_input="lab-task",
        baseline_merge_strategy=_baseline_merge(versions),
        admission_context=lab_admission(),
    )
    run = await controller.run(objective)
    (candidate_id,) = run.generated_candidate_ids
    approvals, events, evidence, policy = _Approvals(), _Events(), _Evidence(), _Policy()
    bridge = AgentCandidatePromotionBridge(
        archive=archive,
        profile_store=versions,
        pointer_store=pointers,
        mutation_store=mutations,
        journal=journal,
        control_plane=ControlPlaneMutationAuthorizationBoundary(evaluator=policy),
        tenant_resolver=DirectAhiTenantScopeResolver(),
        registrations=registrations,
        approvals=approvals.store,
        events=events,
        evidence=evidence,
    )
    return _World(bridge, versions, pointers, approvals, events, evidence, policy, candidate_id)


def _baseline_merge(versions: ProfileVersionStore) -> MergeStrategy:
    record = versions.get("baseline-v1")
    assert record is not None
    return MergeStrategy(record.artifact_payload["merge_strategy"])


def _activate(world: _World) -> PromotionOperation:
    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    return world.promote(PromotionStage.PRODUCTION)


def _status(world: _World, request: AgentCandidatePromotionRequest) -> ProfileVersionStatus | None:
    record = world.versions.get(request.target_version_id)
    return None if record is None else record.status


async def test_full_promotion_and_rollback_preserve_lineage() -> None:
    world = await _world()
    activation = _activate(world)
    target = activation.request.target_version_id
    assert world.active() == target
    assert activation.approver_id == "approver-a"
    record = world.versions.get(target)
    assert record is not None and record.parent_version_id == "baseline-v1"
    assert record.created_by == activation.request.evidence_bundle_digest

    rolled = world.rollback(activation)
    assert world.active() == "baseline-v1"
    assert (rolled.rollback_of, rolled.approval_id) == (activation.operation_id, activation.approval_id)
    assert world.rollback(activation) == rolled  # replay does not flip the pointer back
    assert world.active() == "baseline-v1"
    with pytest.raises(PromotionConflictError, match="rolled back"):
        world.promote(PromotionStage.PRODUCTION)


async def test_default_ports_grant_nothing() -> None:
    world = await _world()
    bridge = replace(world.bridge, evidence=NoPromotionEvidence())
    request = world.request(PromotionStage.SHADOW)
    reference = world.grant(request)
    with pytest.raises(PromotionEvidenceError):
        bridge.promote(_PRINCIPAL, request, approval_reference=reference)
    with pytest.raises(PromotionApprovalError):
        replace(world.bridge, approvals=None).promote(_PRINCIPAL, request, approval_reference=reference)
    for unknown in ("", "unknown-reference"):
        with pytest.raises(PromotionApprovalError):
            world.bridge.promote(_PRINCIPAL, request, approval_reference=unknown)
    assert _status(world, request) is None


@pytest.mark.parametrize(
    ("scope_changes", "expired"),
    [
        ({"artifact_id": "orchestration:other"}, False),
        ({"version_id": "other"}, False),
        ({"workspace_id": "ws-b"}, False),
        ({"tenant_id": "tenant-b"}, False),
        ({"stage": PromotionStage.CANARY}, False),
        ({}, True),
    ],
)
async def test_approval_must_bind_the_exact_request(scope_changes: dict[str, object], expired: bool) -> None:
    world = await _world()
    request = world.request(PromotionStage.SHADOW)
    reference = world.grant(
        request, scope_changes=scope_changes, now=datetime(2020, 1, 1, tzinfo=UTC) if expired else None
    )
    with pytest.raises(PromotionApprovalError):
        world.bridge.promote(_PRINCIPAL, request, approval_reference=reference)
    assert _status(world, request) is None


@pytest.mark.parametrize(
    ("kind", "changes", "gap"),
    [
        (PromotionEvidenceKind.SECURITY_ADVERSARIAL, {"passed": False}, "failed"),
        (PromotionEvidenceKind.SECURITY_ADVERSARIAL, {"candidate_id": "other"}, "missing"),
        (PromotionEvidenceKind.SECURITY_ADVERSARIAL, {"evidence_bundle_digest": "0" * 64}, "missing"),
        (PromotionEvidenceKind.SECURITY_ADVERSARIAL, {"tenant_id": "tenant-b"}, "missing"),
        (PromotionEvidenceKind.SECURITY_ADVERSARIAL, {"issued_by": "operator-a"}, "self_attested"),
        (PromotionEvidenceKind.SHADOW_EVALUATION, {"stage_operation_id": "stale"}, "missing"),
        (PromotionEvidenceKind.SHADOW_EVALUATION, {"external_effects_observed": 1}, "external_effects"),
        (PromotionEvidenceKind.SHADOW_EVALUATION, {"external_effects_observed": None}, "external_effects"),
    ],
)
async def test_missing_or_poisoned_evidence_fails_closed(
    kind: PromotionEvidenceKind, changes: dict[str, object], gap: str
) -> None:
    world = await _world()
    stage = PromotionStage.SHADOW
    if kind is PromotionEvidenceKind.SHADOW_EVALUATION:
        world.promote(PromotionStage.SHADOW)
        stage = PromotionStage.CANARY
    world.evidence.changes = {kind: changes}
    with pytest.raises(PromotionEvidenceError) as error:
        world.promote(stage)
    assert error.value.gaps == (f"{kind.value}:{gap}",)
    assert _status(world, world.request(stage)) is not ProfileVersionStatus.CANARY


async def test_stages_cannot_be_skipped() -> None:
    world = await _world()
    with pytest.raises(PromotionEvidenceError):
        world.promote(PromotionStage.PRODUCTION)
    assert world.active() == "baseline-v1"


async def test_foreign_scope_policy_denial_and_tampering_are_rejected() -> None:
    world = await _world()
    request = world.request(PromotionStage.SHADOW)
    with pytest.raises(PromotionEvidenceError):
        world.bridge.prepare(
            stage=PromotionStage.SHADOW,
            tenant_id="tenant-b",
            workspace_id="ws-a",
            candidate_id=world.candidate_id,
            requested_by="intruder",
        )
    with pytest.raises(AhiGovernanceBlockedError):
        world.bridge.promote(RequestIdentity(tenant_id="tenant-b", user_id="intruder"), request)
    reference = world.grant(request)
    with pytest.raises(PromotionConflictError):
        world.bridge.promote(
            _PRINCIPAL,
            request.model_copy(update={"target_version_id": "baseline-v1"}),
            approval_reference=reference,
        )
    world.policy.action = PolicyAction.REQUIRE_HUMAN
    with pytest.raises(AhiGovernanceBlockedError):
        world.bridge.promote(_PRINCIPAL, request, approval_reference=reference)
    assert _status(world, request) is None


async def test_planted_candidate_version_is_never_reconciled_as_promoted() -> None:
    world = await _world()
    request = world.request(PromotionStage.SHADOW)
    world.versions.create_from_draft(
        ProfileVersionDraft(
            version_id=request.target_version_id,
            artifact_type=request.artifact_type,
            artifact_payload={"merge_strategy": "poisoned"},
            parent_version_id=request.baseline_version_id,
            created_by=request.evidence_bundle_digest,
            status=ProfileVersionStatus.SHADOW,
        ),
        tenant_id=request.tenant_id,
        task_class=request.task_class,
    )
    for _ in range(2):  # the replay finds a pending operation and must not accept the planted version
        with pytest.raises(PromotionConflictError, match="lineage"):
            world.promote(PromotionStage.SHADOW)


async def test_requester_is_bound_to_the_authenticated_principal() -> None:
    world = await _world()
    request = world.request(PromotionStage.SHADOW)  # claims requested_by="operator-a"
    approver = RequestIdentity(tenant_id="tenant-a", user_id="approver-a")
    aliased = RequestIdentity(tenant_id="tenant-a", user_id="approver-a", auth_subject="operator-a")
    anonymous = RequestIdentity(tenant_id="tenant-a")
    for principal in (approver, aliased, anonymous):
        with pytest.raises(PromotionApprovalError):
            world.bridge.promote(principal, request)
    assert _status(world, request) is None


@pytest.mark.parametrize("durable", [False, True])
async def test_refused_second_operation_is_never_reported_committed(tmp_path: Path, durable: bool) -> None:
    world = await _world(tmp_path if durable else None)
    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    second = world.bridge.prepare(
        stage=PromotionStage.CANARY,
        candidate_id=world.candidate_id,
        requested_by="operator-a",
        canary_traffic_percent=10.0,
        canary_tenant_allowlist=("tenant-a",),
        change_ticket_ref="CHG-1",
        **_SCOPE,
    )
    for _ in range(2):
        with pytest.raises(PromotionConflictError):
            world.bridge.promote(_PRINCIPAL, second, prior_operations=dict(world.evidence.stages))
    assert world.bridge.journal.get(second.operation_id, **_SCOPE) is None


@pytest.mark.parametrize("durable", [False, True])
async def test_journal_gives_one_effect_to_one_operation(tmp_path: Path, durable: bool) -> None:
    world = await _world(tmp_path if durable else None)
    first = world.promote(PromotionStage.SHADOW)
    other = first.model_copy(update={"operation_id": "other", "state": PromotionOperationState.PENDING})
    with pytest.raises(PromotionConflictError, match="owns this effect"):
        world.bridge.journal.begin(other)
    stale = first.model_copy(update={"state": PromotionOperationState.PENDING})
    assert world.bridge.journal.begin(stale).state is PromotionOperationState.COMMITTED


async def test_stale_baseline_blocks_activation() -> None:
    world = await _world()
    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    world.pointers.swap_active(
        tenant_id="tenant-a",
        task_class="merge-lab",
        artifact_type=ProfileArtifactType.ORCHESTRATION,
        new_active_version_id="someone-else",
        expected_active_version_id="baseline-v1",
    )
    with pytest.raises(PromotionConflictError, match="baseline"):
        world.promote(PromotionStage.PRODUCTION)
    assert world.active() == "someone-else"


async def test_canary_routes_one_version_and_stops_on_revocation() -> None:
    world = await _world()
    world.promote(PromotionStage.SHADOW)
    canary = world.promote(PromotionStage.CANARY)

    def routed() -> set[str]:
        return {
            world.bridge.route_canary(canary_operation_id=canary.operation_id, routing_key=str(key), **_SCOPE)
            for key in range(40)
        }

    assert routed() == {"baseline-v1", canary.request.target_version_id}
    world.approvals.revoke(canary.operation_id)
    assert routed() == {"baseline-v1"}


class _CrashingJournal(SQLitePromotionOperationJournal):
    def commit(self, operation_id: str, *, tenant_id: str, workspace_id: str) -> PromotionOperation:
        raise OSError("process died before the journal commit")


async def test_restart_reconciles_without_repeating_the_effect(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    request = world.request(PromotionStage.PRODUCTION)
    healthy = world.bridge.journal
    crashing = replace(world.bridge, journal=_CrashingJournal(tmp_path / "journal.db"))
    with pytest.raises(OSError):
        crashing.promote(
            _PRINCIPAL,
            request,
            approval_reference=world.grant(request),
            prior_operations=dict(world.evidence.stages),
        )
    pending = healthy.get(request.operation_id, **_SCOPE)
    assert pending is not None and pending.state is PromotionOperationState.PENDING
    assert world.active() == request.target_version_id

    restarted = replace(
        world.bridge,
        journal=SQLitePromotionOperationJournal(tmp_path / "journal.db"),
        mutation_store=SQLiteAdaptiveProfileMutationStore(tmp_path / "profiles.db"),
        approvals=None,  # reconciling an applied effect needs no new authority
    )
    reconciled = restarted.promote(_PRINCIPAL, request, prior_operations=dict(world.evidence.stages))
    assert reconciled.state is PromotionOperationState.COMMITTED
    assert reconciled.approval_id == pending.approval_id
    assert world.rollback(reconciled).state is PromotionOperationState.COMMITTED
    assert world.active() == "baseline-v1"


async def test_rollback_needs_scope_authorization_evidence_and_lineage() -> None:
    world = await _world()
    activation = _activate(world)
    with pytest.raises(PromotionEvidenceError):
        world.rollback(activation, evidence_ref=" ")
    with pytest.raises(PromotionConflictError):
        world.rollback(activation, workspace_id="ws-b")
    world.policy.action = PolicyAction.DENY
    with pytest.raises(AhiGovernanceBlockedError):
        world.rollback(activation)
    assert world.active() == activation.request.target_version_id


_PRIOR_STAGES = {
    PromotionStage.SHADOW: (),
    PromotionStage.CANARY: (PromotionStage.SHADOW,),
    PromotionStage.PRODUCTION: (PromotionStage.SHADOW, PromotionStage.CANARY),
}


@pytest.mark.parametrize("stage", list(PromotionStage))
async def test_adas_requires_exactly_the_ahi_port_list_per_stage(stage: PromotionStage) -> None:
    world = await _world()
    with pytest.raises(PromotionEvidenceError) as error:
        promotion_evidence.require_complete_attestations(world.request(stage), [], stage_operation_ids={})
    expected = attested_evidence_for_stage(ProfilePromotionStage(stage.value))
    assert error.value.gaps == tuple(f"{item.value}:missing" for item in expected)


@pytest.mark.parametrize(
    ("stage", "kind"),
    [
        (stage, ProfileEvidenceItem(item.value))
        for stage in PromotionStage
        for item in attested_evidence_for_stage(ProfilePromotionStage(stage.value))
    ],
)
async def test_production_path_refuses_each_missing_mandatory_item_and_passes_when_complete(
    stage: PromotionStage, kind: ProfileEvidenceItem
) -> None:
    world = await _world()
    for prior in _PRIOR_STAGES[stage]:
        world.promote(prior)
    world.evidence.omit = {PromotionEvidenceKind(kind.value)}
    with pytest.raises(PromotionEvidenceError) as error:
        world.promote(stage)
    assert error.value.gaps == (f"{kind.value}:missing",)
    assert _status(world, world.request(stage)) is not ProfileVersionStatus.ACTIVE
    world.evidence.omit = set()
    assert world.promote(stage).state is PromotionOperationState.COMMITTED


async def test_owner_requirement_adas_cannot_attest_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    world = await _world()
    world.promote(PromotionStage.SHADOW)
    monkeypatch.setattr(
        promotion_evidence,
        "attested_evidence_for_stage",
        lambda stage: (ProfileEvidenceItem.SECURITY_ADVERSARIAL, ProfileEvidenceItem.ROLLBACK_PLAN),
    )
    with pytest.raises(PromotionEvidenceError) as error:
        world.promote(PromotionStage.CANARY)
    assert error.value.gaps == ("rollback_plan:unsupported",)
    assert _status(world, world.request(PromotionStage.CANARY)) is not ProfileVersionStatus.CANARY


# --- ECS-S5-42-P33 R-PROMO-APPROVER-EQ: the self-approval check folds identities ---------------------------------


@pytest.mark.parametrize("variant", [" OPERATOR-A ", "Operator-A", "operator-a\t", "ｏperator-a"])
async def test_self_approval_by_a_case_whitespace_or_compatibility_variant_is_refused(variant: str) -> None:
    world = await _world()
    request = world.request(PromotionStage.SHADOW)
    with pytest.raises(StageApprovalError, match="self-approval"):
        world.grant(request, approver_id=variant)
    assert _status(world, request) is None


async def test_a_really_different_approver_still_passes_the_folded_self_approval_check() -> None:
    world = await _world()
    request = world.request(PromotionStage.SHADOW)
    operation = world.bridge.promote(
        _PRINCIPAL, request, approval_reference=world.grant(request, approver_id=" Approver-B ")
    )
    assert operation.approver_id == " Approver-B "


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("alice", "alice"),
        (" ALICE ", "alice"),
        ("Straße", "STRASSE"),
        ("Ａlice", "alice"),
        ("alice", "alicia"),
        ("alice", "alice smith"),
        ("", " "),
    ],
)
def test_the_local_same_person_helper_behaves_like_the_approval_store_helper(first: str, second: str) -> None:
    from intergrax.runtime.adaptive.promotion_authority import _same_person as bridge_same_person
    from intergrax.runtime.governance.sqlite_stage_approval_store import _same_person as store_same_person

    assert bridge_same_person(first, second) is store_same_person(first, second)
    assert bridge_same_person(second, first) is store_same_person(second, first)
