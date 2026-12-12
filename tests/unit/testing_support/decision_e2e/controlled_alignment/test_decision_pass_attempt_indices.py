# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import pytest
from testing_support.decision_e2e.controlled_alignment.evidence import RepairQualificationStatus, decision_pass_indices
from testing_support.decision_e2e.controlled_alignment.runner import run_model_overcommit_controlled_qualification

pytestmark = pytest.mark.unit

_PASS0 = {"pass_index": 0, "revision_disposition": "allowed", "challenges": [{"requirement_code": "x"}]}
_PASS1 = {"pass_index": 1, "revision_disposition": None, "challenges": []}


def test_indices_follow_present_records_only() -> None:
    assert decision_pass_indices((_PASS0, _PASS1)) == (0, 1)
    assert decision_pass_indices((_PASS1,)) == (1,)
    assert decision_pass_indices((_PASS0,)) == (0,)
    assert decision_pass_indices(()) == ()


def test_unchallenged_or_disallowed_first_pass_is_not_a_repair_pass() -> None:
    assert decision_pass_indices(({**_PASS0, "challenges": []}, _PASS1)) == (1,)
    assert decision_pass_indices(({**_PASS0, "revision_disposition": "exhausted"}, _PASS1)) == (1,)


async def _status_with_records(records: tuple[dict[str, object], ...]) -> RepairQualificationStatus:
    import dataclasses

    from testing_support.decision_e2e.controlled_alignment import evidence

    result = await run_model_overcommit_controlled_qualification()
    assert result.repair_evidence.repair_status is RepairQualificationStatus.PASS
    assert decision_pass_indices(result.execution.decision_pass_records) == (0, 1)
    execution = dataclasses.replace(result.execution, decision_pass_records=records)
    repair = evidence.extract_repair_evidence(
        trace_events=result.trace_events,
        execution=execution,
        revision_system_contents=result.revision_system_contents,
        expected_direction=result.scenario.expected_direction,
    )
    return repair.repair_status


@pytest.mark.asyncio
async def test_missing_pass_zero_record_fails() -> None:
    assert await _status_with_records((_PASS1,)) is RepairQualificationStatus.FAIL


@pytest.mark.asyncio
async def test_missing_pass_one_record_fails() -> None:
    assert await _status_with_records((_PASS0,)) is RepairQualificationStatus.FAIL


@pytest.mark.asyncio
async def test_both_records_pass() -> None:
    assert await _status_with_records((_PASS0, _PASS1)) is RepairQualificationStatus.PASS
