# © Artur Czarnecki. All rights reserved.

"""ADAS experience identity (AHE-W4-01) and the consumed publication authority port.

Experience is a set of references over sealed ADAS evidence, not a second knowledge store:
Memory owns the retained record, the ADAS archive owns lineage. Experience never grants
execution permission.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, StrEnum
from typing import Protocol

from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.contracts.evaluation_contracts import EvalRun, EvaluatorOutcomeStatus
from intergrax.memory.contracts.enterprise_memory_record import MemoryRecordTrust
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    W2_SURFACE_CHANGE_SCOPE,
    AdasChangeScope,
    AgentCandidateEvidenceBundle,
    SearchSelectionOutcome,
    W1TerminalEvidenceOutcome,
    W2CompositeConfigurationDelta,
    W2MultiSurfaceConfigurationDelta,
    evidence_bundle_id_for_candidate,
    verify_evidence_bundle_digest,
)


class ExperienceError(ValueError):
    """Base error of the ADAS experience boundary."""


class ExperienceQualificationError(ExperienceError):
    """The archive does not hold evidence that qualifies as experience."""


class ExperiencePublicationDenied(ExperienceError):
    """No authority consented to publish this experience as trusted knowledge."""


class ExperiencePublicationFailed(ExperiencePublicationDenied):
    """Memory did not complete the write; the experience must not be assumed to be stored."""


class ExperienceOutcome(StrEnum):
    VERIFIED_IMPROVEMENT = "verified_improvement"
    COUNTEREXAMPLE = "counterexample"


@dataclass(frozen=True, slots=True)
class ExperienceDelta:
    """Configuration change an experience speaks about."""

    surface: str
    prior_value: str | int | None
    replacement_value: str | int | None


@dataclass(frozen=True, slots=True)
class AdasExperienceReference:
    """Scoped identity of one experience: provenance, lineage, outcome and evidence references."""

    tenant_id: str
    workspace_id: str
    task_class: str
    domain: str
    objective_id: str
    objective_digest: str
    search_run_id: str
    candidate_id: str
    lineage_id: str
    parent_candidate_id: str | None
    baseline_version_id: str
    baseline_configuration_digest: str
    candidate_configuration_digest: str
    delta: ExperienceDelta
    change_scope: AdasChangeScope
    outcome: ExperienceOutcome
    evidence_bundle_id: str
    evidence_bundle_digest: str
    baseline_evaluation_digest: str
    candidate_evaluation_digest: str
    observed_at: datetime
    # Read for counterexamples only; unknown is harmful. Derived from the sealed evidence, so it is not
    # part of the identity and a record published before it keeps its id.
    harmful: bool = True

    @property
    def experience_id(self) -> str:
        payload = {
            "tenant_id": self.tenant_id,
            "workspace_id": self.workspace_id,
            "task_class": self.task_class,
            "domain": self.domain,
            "objective_id": self.objective_id,
            "objective_digest": self.objective_digest,
            "search_run_id": self.search_run_id,
            "candidate_id": self.candidate_id,
            "lineage_id": self.lineage_id,
            "parent_candidate_id": self.parent_candidate_id,
            "baseline_version_id": self.baseline_version_id,
            "baseline_configuration_digest": self.baseline_configuration_digest,
            "candidate_configuration_digest": self.candidate_configuration_digest,
            "delta": [self.delta.surface, self.delta.prior_value, self.delta.replacement_value],
            "change_scope": self.change_scope.value,
            "outcome": self.outcome.value,
            "evidence_bundle_id": self.evidence_bundle_id,
            "evidence_bundle_digest": self.evidence_bundle_digest,
            "baseline_evaluation_digest": self.baseline_evaluation_digest,
            "candidate_evaluation_digest": self.candidate_evaluation_digest,
            "observed_at": self.observed_at.isoformat(),
        }
        return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


@dataclass(frozen=True, slots=True)
class ExperiencePublicationGrant:
    """Authority consent: the canonical Memory source and trust the record is published with."""

    source_memory_id: str
    source_memory_revision: int
    trust: MemoryRecordTrust


class ExperienceAuthorityPort(Protocol):
    """Consumed from the Memory owner. ADAS never decides that knowledge is trusted."""

    def authorize_publication(self, reference: AdasExperienceReference) -> ExperiencePublicationGrant | None: ...

    def is_publication_valid(self, *, experience_id: str, source_memory_id: str) -> bool: ...


class DenyingExperienceAuthority:
    """Fail-closed default while no owner-provided authority is wired."""

    def authorize_publication(self, reference: AdasExperienceReference) -> ExperiencePublicationGrant | None:
        return None

    def is_publication_valid(self, *, experience_id: str, source_memory_id: str) -> bool:
        return False


def shows_no_regression(bundle: AgentCandidateEvidenceBundle) -> bool:
    """True only when the sealed runs prove the candidate failed nothing the baseline passed.

    Every evaluator verdict counts (safety, golden, negative and adversarial). A missing or pending
    verdict, or a robustness policy whose held-out and repeat runs are not sealed, proves nothing.
    """
    if "robustness" in (bundle.selection_policy or {}):
        return False
    baseline, candidate = _verdicts(bundle.baseline_eval_run), _verdicts(bundle.candidate_eval_run)
    if baseline is None or candidate is None or baseline.keys() != candidate.keys():
        return False
    return not any(
        status is EvaluatorOutcomeStatus.PASSED and candidate[key] is not EvaluatorOutcomeStatus.PASSED
        for key, status in baseline.items()
    )


def _verdicts(run: EvalRun | None) -> dict[tuple[str, str], EvaluatorOutcomeStatus] | None:
    """Verdict per evaluator and scenario; None when the run does not settle every one exactly once."""
    if run is None:
        return None
    verdicts = {(item.evaluator_id, item.scenario_id): item.status for item in run.outcomes}
    if not verdicts or len(verdicts) != len(run.outcomes) or EvaluatorOutcomeStatus.PENDING in verdicts.values():
        return None
    return verdicts


def derive_experience_reference(
    archive: AgentDesignArchive,
    *,
    candidate_id: str,
    tenant_id: str,
    workspace_id: str,
    task_class: str,
    domain: str,
) -> AdasExperienceReference:
    """Re-derive an experience from sealed archive evidence; raise when it does not qualify.

    ``task_class`` and ``domain`` are claims: the evidence only holds the objective digest, so
    callers bind them to the objective (publication) or to the authority consent (recall).
    """
    bundle = archive.get_sealed_evidence_bundle(
        evidence_bundle_id_for_candidate(candidate_id), tenant_id=tenant_id, workspace_id=workspace_id
    )
    if bundle is None or not bundle.sealed or bundle.candidate_id != candidate_id:
        raise ExperienceQualificationError("no sealed evidence bundle in this scope")
    try:
        verify_evidence_bundle_digest(bundle)
    except ValueError as exc:
        raise ExperienceQualificationError("evidence bundle digest does not verify") from exc
    if bundle.terminal_evidence_outcome is not W1TerminalEvidenceOutcome.EVALUATION_COMPLETE:
        raise ExperienceQualificationError("evaluation did not complete")
    if bundle.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE:
        outcome = ExperienceOutcome.VERIFIED_IMPROVEMENT
    elif bundle.selection_outcome is SearchSelectionOutcome.RETAIN_BASELINE:
        outcome = ExperienceOutcome.COUNTEREXAMPLE
    else:
        raise ExperienceQualificationError("abstention is not experience")
    record = bundle.candidate_record
    delta = record.configuration_delta
    if isinstance(delta, (W2CompositeConfigurationDelta, W2MultiSurfaceConfigurationDelta)):
        raise ExperienceQualificationError("experience records a single surface change")
    change_scope = W2_SURFACE_CHANGE_SCOPE.get(delta.admitted_field)
    if change_scope is None:
        raise ExperienceQualificationError("delta is outside the admitted surfaces")
    if bundle.baseline_eval_run is None or bundle.candidate_eval_run is None or bundle.objective_digest is None:
        raise ExperienceQualificationError("evaluation or objective references are missing")
    assert bundle.bundle_digest is not None  # verified above
    return AdasExperienceReference(
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        task_class=task_class,
        domain=domain,
        objective_id=bundle.objective_id,
        objective_digest=bundle.objective_digest,
        search_run_id=record.search_run_id,
        candidate_id=record.candidate_id,
        lineage_id=record.lineage_id,
        parent_candidate_id=record.parent_candidate_id,
        baseline_version_id=record.baseline.baseline_version_id,
        baseline_configuration_digest=bundle.baseline_configuration_digest,
        candidate_configuration_digest=bundle.candidate_configuration_digest,
        delta=ExperienceDelta(
            surface=delta.admitted_field,
            prior_value=_plain(delta.prior_value),
            replacement_value=_plain(delta.replacement_value),
        ),
        change_scope=change_scope,
        outcome=outcome,
        harmful=outcome is ExperienceOutcome.COUNTEREXAMPLE and not shows_no_regression(bundle),
        evidence_bundle_id=bundle.bundle_id,
        evidence_bundle_digest=bundle.bundle_digest,
        baseline_evaluation_digest=bundle.baseline_eval_run.result_digest,
        candidate_evaluation_digest=bundle.candidate_eval_run.result_digest,
        observed_at=bundle.assembled_at,
    )


def _plain(value: object) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, StrEnum) or isinstance(value, str):
        return str(value.value if isinstance(value, Enum) else value)
    if type(value) is int:
        return value
    raise ExperienceQualificationError("unsupported configuration value type")
