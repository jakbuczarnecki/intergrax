# © Artur Czarnecki. All rights reserved.

"""Candidate planning, comparison and champion selection (SFS-W3-01)."""

from .contracts import (
    BusinessMetrics,
    CandidateComparison,
    CandidateComparisonReport,
    CandidateFinding,
    ComparedCandidate,
    MetricDeclaration,
    MetricRule,
    SafetyEvidence,
)
from .errors import (
    CandidateDeclarationError,
    CandidateError,
    CandidateInputError,
    CandidateMismatchError,
)
from .evidence import CandidateEvidence, MissionEvidence, read_mission_evidence
from .planner import CandidatePlan, CandidatePlanner, CandidateProposal, project_candidates
from .selection import Selection, assess, select_champion
from .service import CandidateComparisonService, ComparisonOutcome, ComparisonRequest

__all__ = [
    "BusinessMetrics",
    "CandidateComparison",
    "CandidateComparisonReport",
    "CandidateComparisonService",
    "CandidateDeclarationError",
    "CandidateError",
    "CandidateEvidence",
    "CandidateFinding",
    "CandidateInputError",
    "CandidateMismatchError",
    "CandidatePlan",
    "CandidatePlanner",
    "CandidateProposal",
    "ComparedCandidate",
    "ComparisonOutcome",
    "ComparisonRequest",
    "MetricDeclaration",
    "MetricRule",
    "MissionEvidence",
    "SafetyEvidence",
    "Selection",
    "assess",
    "project_candidates",
    "read_mission_evidence",
    "select_champion",
]
