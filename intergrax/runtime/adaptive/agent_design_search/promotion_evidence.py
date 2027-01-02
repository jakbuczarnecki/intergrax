# © Artur Czarnecki. All rights reserved.

"""Stage-aware mandatory evidence completeness for ADAS promotion (AHE-W6-02).

Everything is re-derived from the sealed archive bundle; owner attestations are matched to the
exact candidate, bundle digest and prior stage. Anything absent or unknown is a gap.
"""

from __future__ import annotations

from collections.abc import Sequence

from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvidenceBundle,
    SearchSelectionOutcome,
    W1TerminalEvidenceOutcome,
    adas_golden_floor,
    adas_json_to_plain,
    adas_static_gate_verdict,
    evidence_bundle_id_for_candidate,
    validate_sealed_terminal_evidence_bundle,
    verify_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
    PromotionEvidenceAttestation,
    PromotionEvidenceError,
    PromotionEvidenceKind,
    PromotionStage,
)
from intergrax.runtime.adaptive.contracts import ProfileVersionStatus
from intergrax.runtime.adaptive.profile_promotion import (
    ProfilePromotionEvidenceBundle,
    ProfilePromotionStage,
    attested_evidence_for_stage,
)


def _mandatory_attestations(stage: PromotionStage) -> tuple[str, ...]:
    """Mandatory attestation kinds of a stage, taken from the AHI owner's public port."""
    items = attested_evidence_for_stage(ProfilePromotionStage(stage.value))
    return tuple(item.value for item in items)


_STAGE_OF_EVALUATION = {
    PromotionEvidenceKind.SHADOW_EVALUATION: PromotionStage.SHADOW,
    PromotionEvidenceKind.CANARY_EVALUATION: PromotionStage.CANARY,
}


def load_promotable_bundle(
    archive: AgentDesignArchive, *, candidate_id: str, tenant_id: str, workspace_id: str
) -> AgentCandidateEvidenceBundle:
    """Return the sealed, selected, fully evaluated bundle of a candidate or raise."""
    bundle = archive.get_sealed_evidence_bundle(
        evidence_bundle_id_for_candidate(candidate_id), tenant_id=tenant_id, workspace_id=workspace_id
    )
    if bundle is None or not bundle.sealed or bundle.candidate_id != candidate_id:
        raise PromotionEvidenceError(("sealed_bundle",))
    if bundle.tenant_id != tenant_id or bundle.workspace_id != workspace_id:
        raise PromotionEvidenceError(("sealed_bundle_scope",))
    try:
        verify_evidence_bundle_digest(bundle)
        validate_sealed_terminal_evidence_bundle(bundle)
    except ValueError as exc:
        raise PromotionEvidenceError(("sealed_bundle_integrity",)) from exc
    gaps = _bundle_gaps(bundle)
    if gaps:
        raise PromotionEvidenceError(gaps)
    return bundle


def _bundle_gaps(bundle: AgentCandidateEvidenceBundle) -> list[str]:
    gaps: list[str] = []
    if bundle.terminal_evidence_outcome is not W1TerminalEvidenceOutcome.EVALUATION_COMPLETE:
        gaps.append("evaluation_incomplete")
    if bundle.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE:
        gaps.append("candidate_not_selected")
    gate = bundle.static_gate_result
    if gate is None or not adas_static_gate_verdict(adas_json_to_plain(gate)):
        gaps.append("static_gate")
    for name, value in (
        ("objective", bundle.objective),
        ("baseline_eval_run", bundle.baseline_eval_run),
        ("candidate_eval_run", bundle.candidate_eval_run),
        ("baseline_scenario_outputs", bundle.baseline_scenario_outputs),
        ("candidate_scenario_outputs", bundle.candidate_scenario_outputs),
        ("cost_report", bundle.cost_report),
    ):
        if value is None:
            gaps.append(name)
    # A verdict reached under a lower golden floor is LAB evidence and is never promoted.
    if adas_golden_floor(bundle.eval_thresholds) < 1.0:
        gaps.append("golden_floor")
    evaluation = bundle.evaluation_result
    if evaluation is None or not evaluation.passed:
        gaps.append("evaluation_passed")
    return gaps


def require_complete_attestations(
    request: AgentCandidatePromotionRequest,
    attestations: Sequence[PromotionEvidenceAttestation],
    *,
    stage_operation_ids: dict[PromotionStage, str],
) -> dict[PromotionEvidenceKind, str]:
    """Fail closed unless every mandatory attestation for the stage passed and none failed.

    ``stage_operation_ids`` holds the committed earlier stages of this candidate. Returns the
    evidence references of each mandatory attestation, in a stable order.
    """
    bound = [
        item
        for item in attestations
        if (item.tenant_id, item.workspace_id, item.candidate_id, item.evidence_bundle_digest)
        == (request.tenant_id, request.workspace_id, request.candidate_id, request.evidence_bundle_digest)
    ]
    gaps: list[str] = []
    references: dict[PromotionEvidenceKind, str] = {}
    known = {kind.value: kind for kind in PromotionEvidenceKind}
    for name in _mandatory_attestations(request.stage):
        kind = known.get(name)
        if kind is None:
            gaps.append(f"{name}:unsupported")
            continue
        matching = [item for item in bound if item.kind is kind]
        stage = _STAGE_OF_EVALUATION.get(kind)
        if stage is not None:
            operation_id = stage_operation_ids.get(stage)
            matching = [item for item in matching if operation_id and item.stage_operation_id == operation_id]
        if not matching:
            gaps.append(f"{kind.value}:missing")
        elif any(not item.passed for item in matching):
            gaps.append(f"{kind.value}:failed")
        elif any(item.issued_by == request.requested_by for item in matching):
            gaps.append(f"{kind.value}:self_attested")
        elif kind is PromotionEvidenceKind.SHADOW_EVALUATION and any(
            item.external_effects_observed != 0 for item in matching
        ):
            gaps.append(f"{kind.value}:external_effects")
        references[kind] = ",".join(sorted({item.evidence_ref for item in matching}))
    if gaps:
        raise PromotionEvidenceError(gaps)
    return references


_VERSION_STATUSES = {
    PromotionStage.SHADOW: (ProfileVersionStatus.DRAFT, ProfileVersionStatus.SHADOW),
    PromotionStage.CANARY: (ProfileVersionStatus.SHADOW, ProfileVersionStatus.CANARY),
    PromotionStage.PRODUCTION: (ProfileVersionStatus.CANARY, ProfileVersionStatus.ACTIVE),
}


def stage_evidence_bundle(
    request: AgentCandidatePromotionRequest,
    attestations: Sequence[PromotionEvidenceAttestation],
    *,
    stage_operation_ids: dict[PromotionStage, str],
) -> ProfilePromotionEvidenceBundle:
    """The complete AHI evidence bundle of one stage, or a refusal before anything is submitted."""
    references = require_complete_attestations(request, attestations, stage_operation_ids=stage_operation_ids)
    if not request.change_ticket_ref.strip():
        raise PromotionEvidenceError(("change_ticket_ref",))
    source, target = _VERSION_STATUSES[request.stage]
    return ProfilePromotionEvidenceBundle(
        version_id=request.target_version_id,
        source_status=source,
        target_status=target,
        evaluation_report_refs=[f"evidence-bundle:{request.evidence_bundle_id}:{request.evidence_bundle_digest}"],
        rollback_plan_ref=f"profile-version:{request.baseline_version_id}",
        change_ticket_ref=request.change_ticket_ref,
        security_adversarial_ref=references.get(PromotionEvidenceKind.SECURITY_ADVERSARIAL, ""),
        shadow_evaluation_ref=references.get(PromotionEvidenceKind.SHADOW_EVALUATION, ""),
        canary_evaluation_ref=references.get(PromotionEvidenceKind.CANARY_EVALUATION, ""),
    )
