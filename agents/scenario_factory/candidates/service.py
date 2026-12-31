# © Artur Czarnecki. All rights reserved.

"""Declare the metrics, compare the candidates and record the champion, all append-only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.persistence import (
    MissionRecord,
    MissionStore,
    MissionViews,
    SfxArtifactStore,
    SfxConflict,
    SfxScope,
    sfx_artifact_id,
)
from agents.scenario_factory.persistence.scope import (
    CANDIDATE_COMPARISON_KIND,
    CANDIDATE_COMPARISON_REPORT_KIND,
    METRIC_DECLARATION_KIND,
)

from .contracts import (
    CandidateComparison,
    CandidateComparisonReport,
    ComparedCandidate,
    MetricDeclaration,
    MetricRule,
)
from .errors import CandidateDeclarationError, CandidateInputError
from .evidence import MissionEvidence, evaluation_recorded, read_mission_evidence, require_locked
from .selection import AssessedCandidate, assess, select_champion

_BEFORE_RUN_PHASES = frozenset({"PLAN", "HANDOFF_PENDING"})


def _artifact_id(scenario_id: str, kind: str, *parts: str) -> str:
    """The ids are hashed because they may contain ':'."""
    return sfx_artifact_id(scenario_id, kind, canonical_digest(list(parts)).removeprefix("sha256:"))


@dataclass(frozen=True, slots=True)
class ComparisonRequest:
    """``declaration_digest`` pins the declaration the caller expects to be compared on."""

    scenario_id: str
    mission_id: str
    work_item_id: str
    comparison_id: str
    declaration_digest: str
    compared_at: str
    compared_by: PrincipalRef


@dataclass(frozen=True, slots=True)
class ComparisonOutcome:
    comparison: CandidateComparison
    report: CandidateComparisonReport


def _require_comparable(declaration: MetricDeclaration, evidence: MissionEvidence) -> None:
    """The champion is open, and the metrics were declared for this goal before any evaluation."""
    mission = evidence.mission
    if mission.lifecycle_phase in ("CHAMPION_FROZEN", "CLOSED"):
        raise CandidateInputError("sfx.candidates.champion_frozen", "the champion of this mission is final")
    if (declaration.goal_digest, declaration.acceptance_suite_digest) != require_locked(mission):
        raise CandidateDeclarationError("sfx.candidates.declaration_stale", "goal or suite changed since")
    for item in evidence.candidates:
        if item.report is not None and item.report.created_at < declaration.created_at:
            raise CandidateDeclarationError(
                "sfx.candidates.declaration_late", "metrics were declared after an evaluation"
            )


class CandidateComparisonService:
    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records
        self._missions = MissionStore(records)

    def declare_metrics(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        *,
        work_item_id: str,
        rules: Sequence[MetricRule],
        declared_at: str,
        declared_by: PrincipalRef,
    ) -> MetricDeclaration:
        """Declare once, before any candidate of the mission was built or evaluated.

        ``declared_at`` proves no order: it is the caller's. The order comes from the store.
        Version 1 is written first and version 2 confirms it only when the store then holds no
        evaluation of the mission, so an evaluation committed before the declaration is always
        seen. ``compare`` accepts a confirmed declaration only.
        """
        views = MissionViews(self._missions)
        goal, suite = require_locked(views.mission(scope, scenario_id, mission_id).current)
        declaration = MetricDeclaration.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=work_item_id,
            scenario_id=scenario_id,
            artifact_id=_artifact_id(scenario_id, METRIC_DECLARATION_KIND, mission_id),
            version=1,
            created_at=declared_at,
            created_by=declared_by,
            mission_id=mission_id,
            goal_digest=goal,
            acceptance_suite_digest=suite,
            rules=tuple(rules),
        )
        versions = self._records.current_version_number(scope, declaration.artifact_id)
        if versions:
            stored = self._records.get(scope, declaration.artifact_id, 1, MetricDeclaration)
            if stored is None or stored.rules != declaration.rules:
                raise CandidateDeclarationError("sfx.candidates.declaration_changed", "metrics are already declared")
            if versions > 1:
                return stored
            declaration = stored
        for view in views.iterations(scope, scenario_id, mission_id, work_item_id=work_item_id):
            if any(item.phase not in _BEFORE_RUN_PHASES or item.verdict_ref for item in view.revisions):
                raise CandidateDeclarationError("sfx.candidates.declaration_late", "a candidate already ran")
        self._require_not_evaluated(scope, scenario_id, mission_id)
        if not versions:
            self._records.append_envelope(scope, declaration)
        self._require_not_evaluated(scope, scenario_id, mission_id)
        self._confirm(scope, declaration)
        return declaration

    def _require_not_evaluated(self, scope: SfxScope, scenario_id: str, mission_id: str) -> None:
        if evaluation_recorded(self._records, scope, scenario_id, mission_id):
            raise CandidateDeclarationError("sfx.candidates.declaration_late", "an evaluation is already recorded")

    def _confirm(self, scope: SfxScope, declaration: MetricDeclaration) -> None:
        fields = declaration.model_dump(exclude={"canonical_digest"})
        fields["version"] = 2
        try:
            self._records.append_envelope(scope, MetricDeclaration.sealed(**fields))
        except SfxConflict:
            # A concurrent declaration of the same rules confirmed it first.
            if self._records.current_version_number(scope, declaration.artifact_id) < 2:
                raise

    def compare(self, scope: SfxScope, request: ComparisonRequest) -> ComparisonOutcome:
        """Compare every evaluated candidate and keep or replace the champion.

        The same request again, after a lost answer or a crash between the writes, returns the stored
        comparison and completes what is missing, also when more candidates were judged since. The id
        with another request is a conflict.
        """
        declaration = self._declaration(scope, request)
        evidence = read_mission_evidence(
            self._records,
            scope,
            request.scenario_id,
            request.mission_id,
            work_item_id=request.work_item_id,
        )
        mission = evidence.mission
        try:
            _require_comparable(declaration, evidence)
        except (CandidateDeclarationError, CandidateInputError):
            # The mission moved on after this very comparison was stored: its answer is still the answer.
            recorded = self._recorded(scope, request, declaration)
            if recorded is None:
                raise
            return recorded

        assessed: dict[str, AssessedCandidate] = {}
        refs: dict[str, str] = {}
        for item in evidence.candidates:
            if item.evaluated is None or item.evaluated.verdict_ref is None:
                continue
            assessed[item.candidate_id] = assess(item, declaration.rules)
            refs[item.candidate_id] = item.evaluated.verdict_ref
        if not assessed:
            raise CandidateInputError("sfx.candidates.nothing_to_compare", "no candidate has a recorded verdict")

        comparison_key = (request.mission_id, request.comparison_id)
        comparison_id = _artifact_id(request.scenario_id, CANDIDATE_COMPARISON_KIND, *comparison_key)
        report_id = _artifact_id(request.scenario_id, CANDIDATE_COMPARISON_REPORT_KIND, *comparison_key)
        stored = self._records.current(scope, report_id, CandidateComparisonReport)
        champion = mission.champion_candidate_id if stored is None else stored.champion_before
        selection = select_champion(assessed, champion, declaration.rules)
        compared = []
        for candidate_id, item in assessed.items():
            sources = (item.finding.evaluation_report_ref, item.finding.safety_report_ref)
            compared.append(
                ComparedCandidate(
                    candidate_id=candidate_id,
                    verdict_ref=refs[candidate_id],
                    security_regression_ref=report_id if item.regressed else None,
                    business_metrics=item.metrics,
                    evidence_refs=tuple(ref.artifact_id for ref in sources if ref is not None),
                )
            )
        comparison = CandidateComparison.sealed(
            mission_id=mission.mission_id,
            goal_digest=declaration.goal_digest,
            acceptance_suite_digest=declaration.acceptance_suite_digest,
            candidates=compared,
            selected_champion_candidate_id=selection.champion_after,
            selection_rationale=selection.rationale[:2000],
            evidence_refs=(declaration.artifact_id, report_id),
        )
        report = CandidateComparisonReport.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=request.work_item_id,
            scenario_id=request.scenario_id,
            artifact_id=report_id,
            version=1,
            created_at=request.compared_at if stored is None else stored.created_at,
            created_by=request.compared_by,
            mission_id=mission.mission_id,
            comparison_id=request.comparison_id,
            comparison_digest=comparison.canonical_digest,
            declaration_ref=declaration.artifact_ref(),
            champion_before=champion,
            champion_after=selection.champion_after,
            decision=selection.decision,
            findings=tuple(item.finding for item in assessed.values()),
            not_evaluated=tuple(item.candidate_id for item in evidence.candidates if item.candidate_id not in assessed),
        )
        # Report and comparison first: a champion never changes without its explanation.
        # A comparison id reused for other content is a conflict here, before the mission is touched.
        if stored is None:
            self._records.append_envelope(scope, report)
        elif stored != report:
            recorded = self._recorded(scope, request, declaration)
            if recorded is None or _champion_pending(mission, stored):
                raise SfxConflict("this comparison id already names another comparison")
            return recorded
        if self._records.current(scope, comparison_id, CandidateComparison) is None:
            self._records.publish(
                scope,
                comparison,
                work_item_id=request.work_item_id,
                artifact_id=comparison_id,
                version=1,
                at=datetime.fromisoformat(report.created_at),
                principal_id=report.created_by.principal_id,
            )
        if _champion_pending(mission, report) or (stored is None and selection.champion_after != champion):
            self._record_champion(scope, mission, evidence.mission_version, selection.champion_after, request)
        return ComparisonOutcome(comparison=comparison, report=report)

    def comparison(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        comparison_id: str,
    ) -> ComparisonOutcome | None:
        key = (mission_id, comparison_id)
        comparison = self._records.current(
            scope, _artifact_id(scenario_id, CANDIDATE_COMPARISON_KIND, *key), CandidateComparison
        )
        report = self._records.current(
            scope, _artifact_id(scenario_id, CANDIDATE_COMPARISON_REPORT_KIND, *key), CandidateComparisonReport
        )
        if comparison is None or report is None:
            return None
        return ComparisonOutcome(comparison=comparison, report=report)

    def _recorded(
        self, scope: SfxScope, request: ComparisonRequest, declaration: MetricDeclaration
    ) -> ComparisonOutcome | None:
        """The stored outcome of the same request by the same person; anything else is not a repeat."""
        outcome = self.comparison(scope, request.scenario_id, request.mission_id, request.comparison_id)
        if outcome is None:
            return None
        report = outcome.report
        same = (report.declaration_ref, report.created_by, report.work_item_id) == (
            declaration.artifact_ref(),
            request.compared_by,
            request.work_item_id,
        )
        return outcome if same else None

    def _declaration(self, scope: SfxScope, request: ComparisonRequest) -> MetricDeclaration:
        artifact_id = _artifact_id(request.scenario_id, METRIC_DECLARATION_KIND, request.mission_id)
        versions = self._records.current_version_number(scope, artifact_id)
        if versions == 0:
            raise CandidateDeclarationError("sfx.candidates.declaration_missing", "no metrics were declared")
        if versions == 1:
            raise CandidateDeclarationError(
                "sfx.candidates.declaration_unconfirmed", "the store does not show the metrics came before evaluation"
            )
        declaration = self._records.get(scope, artifact_id, 1, MetricDeclaration)
        confirmation = self._records.get(scope, artifact_id, 2, MetricDeclaration)
        if (
            versions != 2
            or declaration is None
            or confirmation is None
            or declaration.canonical_digest != request.declaration_digest
            or confirmation.model_dump(exclude={"version", "canonical_digest"})
            != declaration.model_dump(exclude={"version", "canonical_digest"})
        ):
            raise CandidateDeclarationError("sfx.candidates.declaration_changed", "the declaration was changed")
        if (declaration.scenario_id, declaration.mission_id) != (request.scenario_id, request.mission_id):
            raise CandidateDeclarationError("sfx.candidates.declaration_changed", "declaration of another mission")
        return declaration

    def _record_champion(
        self,
        scope: SfxScope,
        mission: MissionRecord,
        version: int,
        champion: str | None,
        request: ComparisonRequest,
    ) -> None:
        """Next mission revision, compare-and-swap; earlier champions stay in the history."""
        fields = mission.model_dump(exclude={"canonical_digest", "created_at", "created_by"})
        fields.update(
            champion_candidate_id=champion,
            created_at=request.compared_at,
            created_by=request.compared_by.principal_id,
        )
        self._missions.append_mission(
            scope,
            MissionRecord.sealed(**fields),
            work_item_id=request.work_item_id,
            expected_version=version,
        )


def _champion_pending(mission: MissionRecord, report: CandidateComparisonReport) -> bool:
    """True when the comparison names a new champion that no mission revision has taken over yet.

    A mission revision later than the comparison already took it into account.
    """
    return (
        report.champion_after != report.champion_before
        and mission.champion_candidate_id == report.champion_before
        and datetime.fromisoformat(mission.created_at) <= datetime.fromisoformat(report.created_at)
    )
