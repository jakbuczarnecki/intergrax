# © Artur Czarnecki. All rights reserved.

"""AHS-W3-04: every controller search with W3 selection emits its per-run report."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.adaptive.agent_design_search.selection_report import SelectionReport
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    FinalResponseLabRootPort,
    _lab_search,
)

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_search_emits_a_sealed_report_and_records_its_digest() -> None:
    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    sunk: list[tuple[str, SelectionReport]] = []
    controller._selection = AdasSelectionSettings(
        policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
        blinding_salt=b"lab-blinding-salt-0123456789",
        report_sink=lambda run_id, report: sunk.append((run_id, report)),
    )
    result = await controller.run(objective)
    assert result.status == "completed"
    ((run_id, report),) = sunk
    assert run_id == report.search_run_id
    assert {e.role for e in report.entries} == {"baseline", "candidate"}
    assert all(e.reasons for e in report.entries)
    assert report.decision_digest in result.stop_reason
    assert report.authorizes_promotion is False
