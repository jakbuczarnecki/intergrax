# © Artur Czarnecki. All rights reserved.

"""Runner of the discovery evaluation report [SFX-P6-01].

The completeness target belongs to OD-SFX-07, which is not decided. It is a required policy
input without a default; with no target the report says ``TARGET_NOT_SET`` and never passes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from agents.scenario_factory.contracts import (
    BasisPoints,
    BusinessProblemStatement,
    Digest,
    DiscoveryRecord,
    GitSha,
    Identifier,
    NonNegativeInt,
    SfxContractModel,
)
from agents.scenario_factory.persistence import SfxScope

from .completeness import completeness_bp
from .errors import DiscoveryError, require_records

Verdict = Literal["PASS", "FAIL", "TARGET_NOT_SET"]


class DiscoveryCompletenessPolicy(SfxContractModel):
    """``target_bp`` must be stated, also when it is ``None`` (not set)."""

    target_bp: BasisPoints | None
    target_decision_ref: str | None


class DiscoveryCaseResult(SfxContractModel):
    case_id: Identifier
    problem_digest: Digest
    discovery_digest: Digest
    completeness_bp: BasisPoints
    recorded_value_matches: bool
    turn_count: NonNegativeInt
    open_question_count: NonNegativeInt


class DiscoveryEvaluationReport(SfxContractModel):
    measurement_sha: GitSha
    environment: str = Field(min_length=1)
    target_bp: BasisPoints | None
    target_decision_ref: str | None
    cases: tuple[DiscoveryCaseResult, ...]
    min_completeness_bp: BasisPoints
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class DiscoveryEvaluationCase:
    case_id: str
    problem: BusinessProblemStatement
    record: DiscoveryRecord


def run_discovery_evaluation(
    scope: SfxScope,
    cases: Sequence[DiscoveryEvaluationCase],
    *,
    policy: DiscoveryCompletenessPolicy,
    measurement_sha: str,
    environment: str,
) -> DiscoveryEvaluationReport:
    """Recompute completeness per case; every case must reach the target."""
    if not cases:
        raise DiscoveryError("sfx.discovery.no_evaluation_cases", "a report needs at least one case")
    if policy.target_bp is not None and not policy.target_decision_ref:
        raise DiscoveryError("sfx.discovery.target_without_decision", "a target needs the decision that set it")
    results = []
    for case in cases:
        require_records(scope, case.problem, case.record)
        if case.record.problem_statement_ref != case.problem.artifact_ref():
            raise DiscoveryError(
                "sfx.discovery.problem_mismatch", "a case pairs a record with another problem statement"
            )
        value = completeness_bp(case.problem, case.record.inferred_facts)
        results.append(
            DiscoveryCaseResult(
                case_id=case.case_id,
                problem_digest=case.problem.canonical_digest,
                discovery_digest=case.record.canonical_digest,
                completeness_bp=value,
                recorded_value_matches=value == case.record.completeness_bp,
                turn_count=len(case.record.turns),
                open_question_count=len(case.record.open_questions),
            )
        )
    lowest = min(result.completeness_bp for result in results)
    consistent = all(result.recorded_value_matches for result in results)
    verdict: Verdict
    if not consistent:
        verdict = "FAIL"
    elif policy.target_bp is None:
        verdict = "TARGET_NOT_SET"
    else:
        verdict = "PASS" if lowest >= policy.target_bp else "FAIL"
    return DiscoveryEvaluationReport(
        measurement_sha=measurement_sha,
        environment=environment,
        target_bp=policy.target_bp,
        target_decision_ref=policy.target_decision_ref,
        cases=tuple(results),
        min_completeness_bp=lowest,
        verdict=verdict,
    )
