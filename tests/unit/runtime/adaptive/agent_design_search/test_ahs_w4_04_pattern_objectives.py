# © Artur Czarnecki. All rights reserved.

"""AHS-W4-04: mined process patterns become draft objective proposals with provenance."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.agent_design_search.pattern_objective_source import (
    objective_proposals_from_patterns,
)
from intergrax.runtime.adaptive.contracts import ProcessPatternAction, ProcessPatternProposal
from intergrax.runtime.adaptive.process_pattern_miner import ProcessPatternMinerResult

pytestmark = pytest.mark.unit


def _pattern(pattern_id: str, runs: list[str]) -> ProcessPatternProposal:
    return ProcessPatternProposal(
        pattern_id=pattern_id,
        description="task=tc agents=a tools=no-tool hitl=False",
        suggested_action=ProcessPatternAction.TUNE_ROUTING,
        evidence_run_ids=runs,
        support_count=len(runs),
    )


def test_proposals_keep_provenance_and_authorize_nothing() -> None:
    result = ProcessPatternMinerResult(
        proposals=[_pattern("pat_1", ["r1", "r2"]), _pattern("pat_2", [])], scanned_run_count=4
    )
    (proposal,) = objective_proposals_from_patterns(result, tenant_id="t")
    assert (proposal.pattern_id, proposal.evidence_run_ids) == ("pat_1", ("r1", "r2"))
    assert proposal.authorizes_execution is False
    assert proposal.avg_utility is None


def test_blank_tenant_is_refused_and_an_empty_result_yields_nothing() -> None:
    with pytest.raises(ValueError):
        objective_proposals_from_patterns(ProcessPatternMinerResult(), tenant_id=" ")
    assert objective_proposals_from_patterns(ProcessPatternMinerResult(), tenant_id="t") == ()
