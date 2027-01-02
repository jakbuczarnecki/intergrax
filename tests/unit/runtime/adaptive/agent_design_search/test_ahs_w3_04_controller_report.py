# © Artur Czarnecki. All rights reserved.

"""AHS-W3-04: every controller search emits and persists its per-run report."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.agent_design_search.contracts import evidence_bundle_id_for_candidate
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    InMemorySelectionReportStore,
    SelectionReport,
)
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessPolicy
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    FinalResponseLabRootPort,
    _lab_search,
)

pytestmark = pytest.mark.unit

_POLICY = SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),))
_SALT = b"lab-blinding-salt-0123456789"


@pytest.mark.asyncio
async def test_default_search_without_settings_persists_a_report() -> None:
    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    result = await controller.run(objective)
    assert result.status == "completed"
    report = controller.selection_reports.get(result.tenant_id, result.workspace_id, result.search_run_id)
    assert report is not None and report.basis == "w1_comparison"
    assert report.search_outcome is result.selection_outcome
    assert {e.role for e in report.entries} == {"baseline", "candidate"}
    assert all(e.reasons for e in report.entries)
    assert all({r.scenario_class for r in e.scenario_results} == {"negative", "adversarial"} for e in report.entries)
    assert report.authorizes_promotion is False


@pytest.mark.asyncio
async def test_injected_store_replaces_the_default() -> None:
    controller, objective, _, _ = _lab_search(FinalResponseLabRootPort())
    store = InMemorySelectionReportStore()
    controller._report_store = store
    result = await controller.run(objective)
    assert store.get(result.tenant_id, result.workspace_id, result.search_run_id) is not None
    assert controller.selection_reports is store


@pytest.mark.asyncio
async def test_w3_report_is_sealed_in_the_bundle_and_persisted_after_sealing() -> None:
    controller, objective, _, archive = _lab_search(FinalResponseLabRootPort())
    sunk: list[tuple[str, SelectionReport, int]] = []
    controller._selection = AdasSelectionSettings(
        policy=_POLICY,
        blinding_salt=_SALT,
        robustness=RobustnessPolicy(require_validation=False, require_variance=False, require_leakage_check=False),
        report_sink=lambda run_id, report: sunk.append((run_id, report, len(archive.sealed_appends))),
    )
    result = await controller.run(objective)
    assert result.status == "completed"
    ((run_id, report, sealed_before_sink),) = sunk
    assert run_id == report.search_run_id == result.search_run_id
    assert sealed_before_sink == 1  # the report is persisted only once the evidence is sealed
    assert report.basis == "w3_selection" and report.search_outcome is result.selection_outcome
    assert report.decision_digest in result.stop_reason
    bundle = archive.get_sealed_evidence_bundle(
        evidence_bundle_id_for_candidate(result.generated_candidate_ids[0]),
        tenant_id=result.tenant_id,
        workspace_id=result.workspace_id,
    )
    assert bundle.selection_policy is not None
    assert bundle.selection_policy["selection_report_digest"] == report.report_digest
    assert bundle.selection_policy["robustness"]["require_validation"] is False
