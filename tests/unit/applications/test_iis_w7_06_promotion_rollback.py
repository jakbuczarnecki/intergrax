# © Artur Czarnecki. All rights reserved.

"""IIS-W7-06 — shadow, canary, independent approval, promotion and rollback over the AHI owners."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.applications._shared.controlled_promotion_wiring import (
    BaseEvidence,
    ControlledPromotion,
    ControlledPromotionRefusedError,
    PromotionRefusal,
    PromotionTrial,
    QualityBound,
    StageMeasurement,
    wire_controlled_promotion,
)
from intergrax.experiments.models import ExperimentDecision
from intergrax.experiments.workflow import ExperimentSession
from intergrax.runtime.adaptive.adaptation_executor import AdaptationExecutor
from intergrax.runtime.adaptive.adaptation_models import (
    AdaptationEngineRunResult,
    AdaptationProposalCandidate,
    AdaptationProposalPackage,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import AdasDomainBinding
from intergrax.runtime.adaptive.contracts import (
    ProfileArtifactType,
    ProfileVersionDraft,
    ProfileVersionStatus,
)
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import SQLiteAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import SQLiteProfileActivePointerStore
from intergrax.runtime.adaptive.profile_promotion import InMemoryProfileEvidenceStore
from intergrax.runtime.adaptive.profile_version_store import SQLiteProfileVersionStore
from intergrax.runtime.adaptive.promotion_authority import ProposalStoreIssuedLedger
from intergrax.runtime.adaptive.proposal_store import SQLiteProposalStore
from intergrax.runtime.architecture.adaptive_governance import (
    AdaptiveAuthorityLevel,
    AdaptiveLoopEnvelope,
    AdaptiveLoopGateResult,
    AdaptiveLoopKind,
    AdaptiveLoopProposal,
)
from intergrax.runtime.governance.contracts.stage_approval import (
    StageApprovalScope,
    StageApprovalStage,
)
from intergrax.runtime.governance.sqlite_stage_approval_store import SQLiteStageApprovalStore
from tests.unit.runtime.adaptive.promotion_support import EVIDENCE

pytestmark = [pytest.mark.unit]

_SCOPE = AdasDomainBinding(tenant_id="tenant_a", workspace_id="ws-1", task_class="echo.basic")
_ARTIFACT = ProfileArtifactType.RAG
_ENGINE = "policy_engine"
_PRODUCER = "experiment:runner"
_APPROVER = "owner:alice"
_EXCLUDED = frozenset({"held-out-7"})
_GOOD = {"quality": 0.9}
_BAD = {"quality": 0.1}
_BOUNDS = {"quality": QualityBound(minimum=0.5)}


def _package(proposal_id: str, version_id: str, *, human: bool = True) -> AdaptationProposalPackage:
    envelope = AdaptiveLoopEnvelope(
        loop_id=f"loop-{proposal_id}",
        kind=AdaptiveLoopKind.POLICY_LEARNING if human else AdaptiveLoopKind.ROUTING_TUNING,
        max_iterations=5,
        max_delta_percent=10.0,
        authority=AdaptiveAuthorityLevel.RECOMMEND,
        requires_human_approval=human,
        cooldown_seconds=3600,
    )
    return AdaptationProposalPackage(
        proposal_id=proposal_id,
        candidate=AdaptationProposalCandidate(
            loop_id=envelope.loop_id,
            source_engine=_ENGINE,
            proposal=AdaptiveLoopProposal(
                envelope=envelope,
                proposed_change_summary="s",
                human_approver_id=_APPROVER,
            ),
            profile_draft=ProfileVersionDraft(
                version_id=version_id,
                artifact_type=_ARTIFACT,
                artifact_payload={"v": version_id},
            ),
        ),
        envelope_gate=AdaptiveLoopGateResult(loop_id=envelope.loop_id, passed=True),
        passed_all_gates=True,
        capability_gate_passed=True,
        golden_scenario_gate_passed=True,
    )


class _Host:
    """Durable stores over files; every instance stands for one process lifetime."""

    def __init__(self, root: Path) -> None:
        self.approvals = SQLiteStageApprovalStore(str(root / "approvals.db"))
        self.proposals = SQLiteProposalStore(root / "proposals.db")
        self.versions = SQLiteProfileVersionStore(root / "profiles.db")
        self.pointers = SQLiteProfileActivePointerStore(root / "profiles.db")
        self.mutations = SQLiteAdaptiveProfileMutationStore(root / "profiles.db")
        self.experiments = ExperimentSession(
            experiments_db=root / "experiments.db",
            tenant_id=_SCOPE.tenant_id,
            workspace_id=_SCOPE.workspace_id,
        )

    def wire(self) -> ControlledPromotion:
        return wire_controlled_promotion(
            scope=_SCOPE,
            experiments=self.experiments,
            approval_store=self.approvals,
            proposal_store=self.proposals,
            profile_version_store=self.versions,
            pointer_store=self.pointers,
            mutation_store=self.mutations,
            shadow_bounds=_BOUNDS,
            canary_bounds=_BOUNDS,
            production_bounds=_BOUNDS,
            excluded_identifiers=_EXCLUDED,
        )

    def plain_executor(self, evidence: object = EVIDENCE) -> AdaptationExecutor:
        """AHI executor outside the flow: seeds the baseline and probes a restart."""
        return AdaptationExecutor(
            profile_store=self.versions,
            pointer_store=self.pointers,
            lifecycle_manager=ProfileVersionLifecycleManager(self.versions),
            mutation_store=self.mutations,
            approval_store=_AlwaysApproved(),
            issued_ledger=ProposalStoreIssuedLedger(self.proposals),
            evidence_store=evidence,
        )

    def issue(self, package: AdaptationProposalPackage) -> AdaptationProposalPackage:
        self.proposals.append_run(
            AdaptationEngineRunResult(tenant_id=_SCOPE.tenant_id, task_class=_SCOPE.task_class, packages=[package])
        )
        return package

    def seed_baseline(self) -> None:
        """Activate the accepted version ``v0`` through the AHI executor."""
        package = self.issue(_package("p0", "v0"))
        executor = self.plain_executor()
        executor.shadow(package, tenant_id=_SCOPE.tenant_id, task_class=_SCOPE.task_class)
        executor.apply(
            package,
            tenant_id=_SCOPE.tenant_id,
            task_class=_SCOPE.task_class,
            version_id="v0",
            expected_active_version_id=None,
        )


class _AlwaysApproved:
    """Used outside the flow only; the flow under test uses Governance approvals."""

    def is_approved(self, proposal_id: str, *, tenant_id: str) -> bool:
        return True

    def record_approval(self, proposal_id: str, *, tenant_id: str, approver_id: str) -> None:
        return None

    def clear(self) -> None:
        return None


def _measure(metrics: dict[str, float], name: str = "run-1", **changes: object) -> StageMeasurement:
    measurement = StageMeasurement(
        scope=_SCOPE,
        run_ids=(name,),
        case_ids=("case-1",),
        metrics=metrics,
        report_ref=f"report/{name}",
    )
    return replace(measurement, **changes)


def _start(promotion: ControlledPromotion, package: AdaptationProposalPackage) -> PromotionTrial:
    return promotion.start(
        package,
        evidence=BaseEvidence(
            evaluation_report_refs=("eval/base",),
            rollback_plan_ref="plan/rollback",
            change_ticket_ref="change/1",
            security_adversarial_ref="security/1",
        ),
        hypothesis="the candidate improves quality",
        producer_id=_PRODUCER,
    )


def _through_canary(host: _Host) -> tuple[ControlledPromotion, PromotionTrial]:
    host.seed_baseline()
    promotion = host.wire()
    trial = _start(promotion, host.issue(_package("p1", "v1")))
    trial.record_shadow(_measure(_GOOD, "shadow-1"))
    trial.start_canary()
    trial.record_canary(_measure(_GOOD, "canary-1"))
    return promotion, trial


def _grant(host: _Host, *, approver_id: str = _APPROVER, **changes: object) -> str:
    values: dict[str, object] = {
        "tenant_id": _SCOPE.tenant_id,
        "workspace_id": _SCOPE.workspace_id,
        "artifact_id": _ARTIFACT.value,
        "version_id": "v1",
        "stage": StageApprovalStage.PRODUCTION,
    }
    values.update(changes)
    return host.approvals.grant(
        StageApprovalScope.model_validate(values),
        approver_id=approver_id,
        requested_by="owner:bob",
    ).reference


def _refused(reason: PromotionRefusal, action: object) -> None:
    with pytest.raises(ControlledPromotionRefusedError) as caught:
        action()
    assert caught.value.reason is reason


def test_promotion_then_induced_regression_restores_the_prior_version(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    promotion, trial = _through_canary(host)
    assert promotion.active_version_id(_ARTIFACT) == "v0"

    receipt = trial.promote(_grant(host))
    assert promotion.active_version_id(_ARTIFACT) == "v1"
    assert (
        promotion.rollback_on_regression(
            _measure(_GOOD, "prod-1"), artifact_type=_ARTIFACT, version_id="v1", restore_version_id="v0"
        )
        is None
    )

    reopened = _Host(tmp_path)
    restored = reopened.wire().rollback_on_regression(
        _measure(_BAD, "prod-2"),
        artifact_type=_ARTIFACT,
        version_id="v1",
        restore_version_id=receipt.restore_version_id,
        experiment_id=receipt.experiment_id,
    )

    assert restored is not None
    assert restored.restored_version_id == "v0"
    assert _Host(tmp_path).wire().active_version_id(_ARTIFACT) == "v0"
    record = reopened.experiments.experiment_store.get(receipt.experiment_id, tenant_id=_SCOPE.tenant_id)
    assert record.decision is ExperimentDecision.PAUSE
    assert record.notes == "regression in quality; restored v0"


def test_skipped_shadow_or_canary_is_refused(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.seed_baseline()
    promotion = host.wire()
    trial = _start(promotion, host.issue(_package("p1", "v1")))

    _refused(PromotionRefusal.SHADOW_SKIPPED, trial.start_canary)
    _refused(PromotionRefusal.SHADOW_SKIPPED, lambda: trial.promote(_grant(host)))
    _refused(PromotionRefusal.CANARY_SKIPPED, lambda: trial.record_canary(_measure(_GOOD)))
    trial.record_shadow(_measure(_GOOD))
    _refused(PromotionRefusal.CANARY_SKIPPED, lambda: trial.promote(_grant(host)))
    assert promotion.active_version_id(_ARTIFACT) == "v0"


def test_failed_and_missing_quality_gate_are_refused(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.seed_baseline()
    promotion = host.wire()
    trial = _start(promotion, host.issue(_package("p1", "v1")))

    _refused(PromotionRefusal.QUALITY_GATE_MISSING, lambda: trial.record_shadow(_measure({})))
    _refused(PromotionRefusal.QUALITY_GATE_FAILED, lambda: trial.record_shadow(_measure(_BAD)))
    _refused(PromotionRefusal.TRIAL_CLOSED, lambda: trial.promote(_grant(host)))
    record = host.versions.get("v1")
    assert record is not None and record.status is ProfileVersionStatus.DRAFT
    assert promotion.active_version_id(_ARTIFACT) == "v0"


@pytest.mark.parametrize(
    "changes",
    [{"case_ids": ("case-1", "held-out-7")}, {"run_ids": ("held-out-7",)}],
)
def test_contaminated_experiment_data_is_refused(tmp_path: Path, changes: dict[str, object]) -> None:
    host = _Host(tmp_path)
    host.seed_baseline()
    trial = _start(host.wire(), host.issue(_package("p1", "v1")))

    _refused(PromotionRefusal.CONTAMINATED_DATA, lambda: trial.record_shadow(_measure(_GOOD, **changes)))
    _refused(PromotionRefusal.TRIAL_CLOSED, trial.start_canary)


@pytest.mark.parametrize(
    "changes",
    [{"tenant_id": "tenant_b"}, {"workspace_id": "ws-2"}, {"task_class": "other"}],
)
def test_measurement_of_another_scope_is_refused(tmp_path: Path, changes: dict[str, str]) -> None:
    host = _Host(tmp_path)
    host.seed_baseline()
    trial = _start(host.wire(), host.issue(_package("p1", "v1")))
    foreign = _measure(_GOOD, scope=_SCOPE.model_copy(update=changes))

    _refused(PromotionRefusal.SCOPE_MISMATCH, lambda: trial.record_shadow(foreign))


@pytest.mark.parametrize("human", [True, False])
def test_missing_forged_and_foreign_approval_are_refused(tmp_path: Path, human: bool) -> None:
    host = _Host(tmp_path)
    host.seed_baseline()
    promotion = host.wire()
    trial = _start(promotion, host.issue(_package("p1", "v1", human=human)))
    trial.record_shadow(_measure(_GOOD))
    trial.start_canary()
    trial.record_canary(_measure(_GOOD))

    _refused(PromotionRefusal.APPROVAL_MISSING, lambda: trial.promote(" "))
    _refused(PromotionRefusal.APPROVAL_REFUSED, lambda: trial.promote("forged"))
    _refused(PromotionRefusal.APPROVAL_REFUSED, lambda: trial.promote(_grant(host, workspace_id="ws-2")))
    assert promotion.active_version_id(_ARTIFACT) == "v0"


@pytest.mark.parametrize("approver", [_ENGINE, _PRODUCER])
def test_self_approval_is_refused(tmp_path: Path, approver: str) -> None:
    host = _Host(tmp_path)
    promotion, trial = _through_canary(host)

    _refused(PromotionRefusal.SELF_APPROVAL, lambda: trial.promote(_grant(host, approver_id=approver)))
    assert promotion.active_version_id(_ARTIFACT) == "v0"


def test_unissued_and_changed_proposals_are_refused(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.seed_baseline()
    promotion = host.wire()
    issued = host.issue(_package("p1", "v1"))

    _refused(PromotionRefusal.NOT_ISSUED, lambda: _start(promotion, _package("p9", "v9")))
    _refused(PromotionRefusal.NOT_ISSUED, lambda: _start(promotion, issued.model_copy(update={"gate_reasons": ["x"]})))


def test_production_changed_outside_the_flow_is_refused(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    promotion, trial = _through_canary(host)
    host.pointers.swap_active(
        tenant_id=_SCOPE.tenant_id,
        task_class=_SCOPE.task_class,
        artifact_type=_ARTIFACT,
        new_active_version_id="v-other",
        expected_active_version_id="v0",
    )

    _refused(PromotionRefusal.ACTIVE_VERSION_CHANGED, lambda: trial.promote(_grant(host)))
    assert promotion.active_version_id(_ARTIFACT) == "v-other"


def test_trial_cannot_be_applied_after_restart(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    _through_canary(host)
    reopened = _Host(tmp_path)
    package = ProposalStoreIssuedLedger(reopened.proposals).get_issued(
        "p1", tenant_id=_SCOPE.tenant_id, task_class=_SCOPE.task_class
    )
    assert package is not None

    _refused(PromotionRefusal.ALREADY_STARTED, lambda: _start(reopened.wire(), package))
    with pytest.raises(ValueError, match="evidence"):
        reopened.plain_executor(InMemoryProfileEvidenceStore()).apply(
            package,
            tenant_id=_SCOPE.tenant_id,
            task_class=_SCOPE.task_class,
            version_id="v1",
            expected_active_version_id="v0",
        )


def test_canary_traffic_only_while_the_canary_is_open(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.seed_baseline()
    trial = _start(host.wire(), host.issue(_package("p1", "v1")))

    def routed() -> bool:
        return trial.routes_to_candidate(routing_key="k", canary_tenant_allowlist=[], canary_traffic_percent=100.0)

    assert not routed()
    trial.record_shadow(_measure(_GOOD))
    trial.start_canary()
    assert routed()
    _refused(PromotionRefusal.QUALITY_GATE_FAILED, lambda: trial.record_canary(_measure(_BAD)))
    assert not routed()
