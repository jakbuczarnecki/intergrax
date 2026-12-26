# © Artur Czarnecki. All rights reserved.

"""Feedback of evaluated search outcomes onto the experience a search used (AHS-W4-04).

The outcome is read from sealed archive evidence, never from a caller's claim. A regression of a
candidate demotes the experience that supported its proposal through the Memory owner; ADAS keeps
no demotion state. Blocking (counterexample) experience constrained a proposal and is not "used".
Nothing here selects, activates or changes a configuration.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from intergrax.memory.contracts.experience_quality import ExperienceDemotion, ExperienceQualityPort
from intergrax.memory.contracts.trusted_experience import ExperienceScope
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateStatus,
    SearchSelectionOutcome,
    W1TerminalEvidenceOutcome,
    W2AgentDesignObjective,
    evidence_bundle_id_for_candidate,
    verify_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.experience_usage import ExperienceUsageJournal

REGRESSION_REASON_CODE = "adas_later_regression"

_CONCLUSIVE = frozenset({SearchSelectionOutcome.SELECT_CANDIDATE, SearchSelectionOutcome.RETAIN_BASELINE})


@dataclass(frozen=True, slots=True)
class ArmRates:
    """Measured values of one evaluated arm."""

    utility: float
    golden: float
    negative: float
    adversarial: float


@dataclass(frozen=True, slots=True)
class EvaluatedCandidate:
    """A candidate whose comparison with its baseline completed with a decision."""

    candidate_id: str
    objective_id: str
    search_run_id: str
    evidence_ref: str
    dataset_digest: str
    baseline_configuration_digest: str
    selected: bool
    baseline: ArmRates
    candidate: ArmRates

    @property
    def regressions(self) -> tuple[str, ...]:
        """Criteria on which the candidate is worse than its own baseline."""
        return tuple(
            name
            for name in ("utility", "golden", "negative", "adversarial")
            if getattr(self.candidate, name) < getattr(self.baseline, name)
        )


class SearchOutcomeReader(Protocol):
    def candidate_ids(
        self, *, tenant_id: str, workspace_id: str, objective_id: str, search_run_id: str
    ) -> tuple[str, ...]: ...

    def evaluated(self, *, tenant_id: str, workspace_id: str, candidate_id: str) -> EvaluatedCandidate | None:
        """None when the candidate was not evaluated or its evaluation decided nothing."""
        ...


class ArchiveSearchOutcomeReader:
    """Reads outcomes from the sealed evidence bundles of the ADAS archive."""

    def __init__(self, archive: AgentDesignArchive) -> None:
        self._archive = archive

    def candidate_ids(
        self, *, tenant_id: str, workspace_id: str, objective_id: str, search_run_id: str
    ) -> tuple[str, ...]:
        records = self._archive.list_candidates_for_objective(
            objective_id, tenant_id=tenant_id, workspace_id=workspace_id
        )
        # A candidate the static gate refused was never dispatched, so it has no outcome to wait for.
        return tuple(
            r.candidate_id
            for r in records
            if r.search_run_id == search_run_id and r.status is not AgentCandidateStatus.STATIC_GATE_FAILED
        )

    def evaluated(self, *, tenant_id: str, workspace_id: str, candidate_id: str) -> EvaluatedCandidate | None:
        bundle = self._archive.get_sealed_evidence_bundle(
            evidence_bundle_id_for_candidate(candidate_id), tenant_id=tenant_id, workspace_id=workspace_id
        )
        if bundle is None or not bundle.sealed or bundle.candidate_id != candidate_id:
            return None
        try:
            verify_evidence_bundle_digest(bundle)
        except ValueError:
            return None
        outcome = bundle.selection_outcome
        if bundle.terminal_evidence_outcome is not W1TerminalEvidenceOutcome.EVALUATION_COMPLETE:
            return None
        # A W2 search seals an outranked candidate as ABSTAIN although its evaluation is complete.
        outranked = isinstance(bundle.objective, W2AgentDesignObjective) and outcome is SearchSelectionOutcome.ABSTAIN
        if (outcome not in _CONCLUSIVE and not outranked) or bundle.dataset_content_digest is None:
            return None
        rates: list[ArmRates] = []
        for result in (bundle.baseline_evaluation_result, bundle.evaluation_result):
            if result is None or not result.evidence_complete:
                return None
            utility = result.utility_score
            golden = result.golden_pass_rate
            negative = result.negative_pass_rate
            adversarial = result.adversarial_pass_rate
            if utility is None or golden is None or negative is None or adversarial is None:
                return None
            rates.append(ArmRates(utility, golden, negative, adversarial))
        return EvaluatedCandidate(
            candidate_id=candidate_id,
            objective_id=bundle.objective_id,
            search_run_id=bundle.candidate_record.search_run_id,
            evidence_ref=f"adas-evidence-bundle:{bundle.bundle_id}:{bundle.bundle_digest}",
            dataset_digest=bundle.dataset_content_digest,
            baseline_configuration_digest=bundle.baseline_configuration_digest,
            selected=outcome is SearchSelectionOutcome.SELECT_CANDIDATE,
            baseline=rates[0],
            candidate=rates[1],
        )


class FeedbackAction(StrEnum):
    DEMOTED = "demoted"
    #: Memory already caps the record at or below the ceiling: a repeat changes nothing.
    ALREADY_DEMOTED = "already_demoted"
    NO_REGRESSION = "no_regression"
    NOT_EVALUATED = "not_evaluated"
    #: Memory holds no such record in this scope (deleted, compacted or foreign).
    UNKNOWN_EXPERIENCE = "unknown_experience"


@dataclass(frozen=True, slots=True)
class ExperienceFeedbackEntry:
    experience_id: str
    candidate_id: str
    action: FeedbackAction
    regressions: tuple[str, ...] = ()
    evidence_ref: str = ""


@dataclass(frozen=True, slots=True)
class ExperienceFeedbackReport:
    tenant_id: str
    workspace_id: str
    search_run_id: str
    entries: tuple[ExperienceFeedbackEntry, ...]

    @property
    def demoted_ids(self) -> tuple[str, ...]:
        return tuple(e.experience_id for e in self.entries if e.action is FeedbackAction.DEMOTED)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ExperienceFeedback:
    """Attribute the outcome of one finished search to the experience it used.

    A failed Memory write raises ``ExperienceWriteFailed``; applying the search again is safe.
    """

    def __init__(
        self,
        *,
        journal: ExperienceUsageJournal,
        outcomes: SearchOutcomeReader,
        quality: ExperienceQualityPort,
        confidence_ceiling: float = 0.0,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._journal = journal
        self._outcomes = outcomes
        self._quality = quality
        self._ceiling = confidence_ceiling
        self._clock = clock

    def apply(self, *, tenant_id: str, workspace_id: str, search_run_id: str) -> ExperienceFeedbackReport:
        scope = ExperienceScope(tenant_id, workspace_id)
        entries: dict[tuple[str, str], ExperienceFeedbackEntry] = {}
        for usage in self._journal.for_search(
            tenant_id=tenant_id, workspace_id=workspace_id, search_run_id=search_run_id
        ):
            candidate_id = usage.candidate_id
            if candidate_id is None or not usage.used_experience_ids:
                continue
            outcome = self._outcomes.evaluated(
                tenant_id=tenant_id, workspace_id=workspace_id, candidate_id=candidate_id
            )
            if outcome is not None and (outcome.search_run_id, outcome.objective_id) != (
                search_run_id,
                usage.objective_id,
            ):
                outcome = None  # evidence of another search never counts against this usage
            for experience_id in usage.used_experience_ids:
                key = (experience_id, candidate_id)
                if key not in entries:
                    entries[key] = self._apply_one(scope, experience_id, candidate_id, outcome)
        return ExperienceFeedbackReport(tenant_id, workspace_id, search_run_id, tuple(entries.values()))

    def _apply_one(
        self,
        scope: ExperienceScope,
        experience_id: str,
        candidate_id: str,
        outcome: EvaluatedCandidate | None,
    ) -> ExperienceFeedbackEntry:
        if outcome is None:
            return ExperienceFeedbackEntry(experience_id, candidate_id, FeedbackAction.NOT_EVALUATED)
        regressions = outcome.regressions
        if not regressions:
            return ExperienceFeedbackEntry(
                experience_id, candidate_id, FeedbackAction.NO_REGRESSION, evidence_ref=outcome.evidence_ref
            )
        ceiling = self._quality.quality_of(scope, experience_id).confidence_ceiling
        if ceiling is not None and ceiling <= self._ceiling:
            action = FeedbackAction.ALREADY_DEMOTED
        else:
            demotion = ExperienceDemotion(
                reason_code=REGRESSION_REASON_CODE,
                evidence_ref=outcome.evidence_ref,
                at=self._clock(),
                confidence_ceiling=self._ceiling,
            )
            applied = self._quality.demote(scope, experience_id, demotion)
            action = FeedbackAction.DEMOTED if applied else FeedbackAction.UNKNOWN_EXPERIENCE
        return ExperienceFeedbackEntry(experience_id, candidate_id, action, regressions, outcome.evidence_ref)
