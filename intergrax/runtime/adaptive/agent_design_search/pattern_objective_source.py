# © Artur Czarnecki. All rights reserved.

"""``ProcessPatternMiner`` results as typed search objective proposals (AHS-W4-04).

A proposal is draft input for whoever authors a search objective: it starts no search, grants no
budget and changes no configuration.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from intergrax.runtime.adaptive.contracts import ProcessPatternAction
from intergrax.runtime.adaptive.process_pattern_miner import ProcessPatternMinerResult


class PatternObjectiveProposal(BaseModel):
    """Draft objective with the mined pattern and its run evidence as provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    authorizes_execution: Literal[False] = False
    source: Literal["process_pattern_miner"] = "process_pattern_miner"
    tenant_id: str = Field(min_length=1)
    pattern_id: str = Field(min_length=1)
    suggested_action: ProcessPatternAction
    goal_summary: str = Field(min_length=1)
    evidence_run_ids: tuple[str, ...] = Field(min_length=1)
    support_count: int = Field(ge=1)
    scanned_run_count: int = Field(ge=1)
    #: None when no run of the pattern had a measured utility.
    avg_utility: float | None = None


def objective_proposals_from_patterns(
    result: ProcessPatternMinerResult, *, tenant_id: str
) -> tuple[PatternObjectiveProposal, ...]:
    """``tenant_id`` is the tenant the result was mined for. A pattern without evidence is dropped."""
    if not tenant_id.strip():
        raise ValueError("tenant_id is required")
    return tuple(
        PatternObjectiveProposal(
            tenant_id=tenant_id,
            pattern_id=pattern.pattern_id,
            suggested_action=pattern.suggested_action,
            goal_summary=f"{pattern.suggested_action.value}: {pattern.description}",
            evidence_run_ids=tuple(pattern.evidence_run_ids),
            support_count=pattern.support_count,
            scanned_run_count=result.scanned_run_count,
            avg_utility=pattern.avg_utility,
        )
        for pattern in result.proposals
        if pattern.evidence_run_ids and pattern.support_count > 0
    )
