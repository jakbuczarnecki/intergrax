# © Artur Czarnecki. All rights reserved.

"""Improvement hypotheses and next candidates as a pure projection of recorded evaluations.

It writes, submits and runs nothing and calls no model. Turning a proposal into a candidate
revision or an engineering job is a separate, authorised step of another task.
"""

from __future__ import annotations

from typing import Annotated

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts.base import (
    ArrayOf,
    Identifier,
    PositiveInt,
    SfxContractModel,
    bounded,
    sorted_set,
)
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope

from .errors import CandidateInputError
from .evidence import CandidateEvidence, MissionEvidence, read_mission_evidence


class CandidateProposal(SfxContractModel):
    candidate_id: Identifier
    parent_candidate_id: Identifier
    criterion_id: Identifier
    improvement_hypothesis: Annotated[str, bounded(2000)]
    target_test_ids: Annotated[ArrayOf[Identifier], sorted_set()]
    evidence_refs: Annotated[ArrayOf[Identifier], sorted_set()]


class CandidatePlan(SfxContractModel):
    mission_id: Identifier
    base_candidate_id: Identifier | None
    proposals: ArrayOf[CandidateProposal]


def _base(evidence: MissionEvidence) -> CandidateEvidence | None:
    """The evaluated champion, else the evaluated candidate with the most passing cases."""
    evaluated = [item for item in evidence.candidates if item.report is not None]
    champion = evidence.mission.champion_candidate_id
    held = next((item for item in evaluated if item.candidate_id == champion), None)
    if held is not None or not evaluated:
        return held
    return min(
        evaluated,
        key=lambda item: (
            -sum(case.result == "PASS" for case in item.report.cases) if item.report else 0,
            item.candidate_id,
        ),
    )


def project_candidates(evidence: MissionEvidence, *, limit: int) -> CandidatePlan:
    """At most ``limit`` proposals, one per criterion of the base candidate that did not pass.

    Environment blocks are not weaknesses of the candidate. A hypothesis already recorded
    on any candidate, failed ones included, is not proposed again.
    """
    if limit < 1:
        raise CandidateInputError("sfx.candidates.limit_invalid", "at least one proposal must be allowed")
    mission_id = evidence.mission.mission_id
    base = _base(evidence)
    proposals: list[CandidateProposal] = []
    if base is not None and base.report is not None:
        tried = {revision.improvement_hypothesis for item in evidence.candidates for revision in item.view.revisions}
        known = {item.candidate_id for item in evidence.candidates}
        weak = [case for case in base.report.cases if case.result not in ("PASS", "BLOCKED_ENVIRONMENT")]
        for criterion_id in sorted({case.criterion_id for case in weak}):
            cases = [case for case in weak if case.criterion_id == criterion_id]
            observed = ", ".join(f"{case.test_id}={case.result} ({case.reason})" for case in cases)
            text = f"Change the candidate so that criterion {criterion_id} passes; recorded: {observed}."[:2000]
            candidate_id = "cand-" + canonical_digest([mission_id, base.candidate_id, text])[7:23]
            if text in tried or candidate_id in known:
                continue
            proposals.append(
                CandidateProposal(
                    candidate_id=candidate_id,
                    parent_candidate_id=base.candidate_id,
                    criterion_id=criterion_id,
                    improvement_hypothesis=text,
                    target_test_ids=tuple(case.test_id for case in cases),
                    evidence_refs=tuple({ref for case in cases for ref in case.evidence_refs}),
                )
            )
    return CandidatePlan(
        mission_id=mission_id,
        base_candidate_id=None if base is None else base.candidate_id,
        proposals=tuple(proposals[:limit]),
    )


class CandidatePlanner:
    """Reads the mission records and projects them; it has no write path."""

    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records

    def plan(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        *,
        work_item_id: str,
        limit: PositiveInt,
    ) -> CandidatePlan:
        evidence = read_mission_evidence(self._records, scope, scenario_id, mission_id, work_item_id=work_item_id)
        return project_candidates(evidence, limit=limit)
