# © Artur Czarnecki. All rights reserved.

"""Mission, iteration, evaluation and comparison projections.

Nothing is stored here: every call replays the append-only records of ``MissionStore``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import CandidateIteration, MissionRecord
from .errors import SfxNotFound
from .missions import MissionStore
from .scope import SfxScope


@dataclass(frozen=True, slots=True)
class MissionView:
    current: MissionRecord
    history: tuple[MissionRecord, ...]


@dataclass(frozen=True, slots=True)
class IterationView:
    candidate_id: str
    revisions: tuple[CandidateIteration, ...]

    @property
    def latest(self) -> CandidateIteration:
        return self.revisions[-1]


@dataclass(frozen=True, slots=True)
class EvaluationEntry:
    candidate_id: str
    candidate_revision: int
    evaluation_suite_digest: str | None
    verdict_ref: str | None


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    """Latest facts of one candidate; the view ranks nothing and declares no winner."""

    latest: CandidateIteration
    latest_evaluation: EvaluationEntry | None
    is_champion: bool


class MissionViews:
    def __init__(self, missions: MissionStore) -> None:
        self._missions = missions

    def mission(self, scope: SfxScope, scenario_id: str, mission_id: str) -> MissionView:
        history = self._missions.mission_history(scope, scenario_id, mission_id)
        if not history:
            raise SfxNotFound("mission does not exist in the caller scope")
        return MissionView(current=history[-1], history=history)

    def iterations(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        *,
        work_item_id: str,
    ) -> tuple[IterationView, ...]:
        self.mission(scope, scenario_id, mission_id)
        candidates = self._missions.candidate_ids(scope, scenario_id, mission_id, work_item_id=work_item_id)
        return tuple(
            IterationView(
                candidate_id=candidate_id,
                revisions=self._missions.candidate_history(scope, scenario_id, mission_id, candidate_id),
            )
            for candidate_id in candidates
        )

    def evaluations(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        *,
        work_item_id: str,
    ) -> tuple[EvaluationEntry, ...]:
        return tuple(
            _evaluation(record)
            for view in self.iterations(scope, scenario_id, mission_id, work_item_id=work_item_id)
            for record in view.revisions
            if record.phase == "EVALUATED"
        )

    def comparison(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        *,
        work_item_id: str,
    ) -> tuple[ComparisonRow, ...]:
        champion = self.mission(scope, scenario_id, mission_id).current.champion_candidate_id
        rows = []
        for view in self.iterations(scope, scenario_id, mission_id, work_item_id=work_item_id):
            evaluated = [record for record in view.revisions if record.phase == "EVALUATED"]
            rows.append(
                ComparisonRow(
                    latest=view.latest,
                    latest_evaluation=_evaluation(evaluated[-1]) if evaluated else None,
                    is_champion=view.candidate_id == champion,
                )
            )
        return tuple(rows)


def _evaluation(record: CandidateIteration) -> EvaluationEntry:
    return EvaluationEntry(
        candidate_id=record.candidate_id,
        candidate_revision=record.candidate_revision,
        evaluation_suite_digest=record.evaluation_suite_digest,
        verdict_ref=record.verdict_ref,
    )
