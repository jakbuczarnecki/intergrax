# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Blind evaluator view of an agent execution artifact (IIS-W6-07)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.decision_record import CandidateDecision

# Keys under which a producer names itself or judges its own work.
_PRODUCER_KEYS = frozenset(
    {
        "agent_id",
        "claimed_confidence",
        "confidence",
        "model",
        "producer",
        "producer_id",
        "profile_id",
        "provider",
        "run_id",
        "self_assessment",
        "self_evaluation",
        "status",
    }
)


def _blind(value: object) -> object:
    if isinstance(value, dict):
        return {key: _blind(item) for key, item in value.items() if str(key).casefold() not in _PRODUCER_KEYS}
    if isinstance(value, (list, tuple)):
        return [_blind(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class BlindAgentExecutionContentProvider:
    """Artifact and evidence only, without the producer's identity, status or confidence.

    Free text in ``summary`` or in values is passed as written; the judge frames the whole
    payload as untrusted data.
    """

    def extract(self, candidate: CandidateDecision[AgentExecutionResult]) -> str:
        result = candidate.artifact.content
        view = {
            "summary": result.summary.strip(),
            "structured_data": _blind(result.structured_data),
            "artifacts": _blind(result.artifacts),
            "evidence": _blind(result.evidence),
        }
        present = {key: value for key, value in view.items() if value}
        if not present:
            return ""
        return json.dumps(present, ensure_ascii=False, sort_keys=True, default=str)
