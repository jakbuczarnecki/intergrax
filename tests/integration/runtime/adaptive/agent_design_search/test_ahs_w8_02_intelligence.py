# © Artur Czarnecki. All rights reserved.

"""AHS-W8-02: an Intelligence scenario that reaches ADAS only through ``public_contract``.

The scenario stands where the Intelligence consumer will stand; no such consumer is wired yet. The
composition root (controller, archive, memory) is test-owned and built by the lab helpers, never by
the scenario. No measured W7 evidence exists: every W7 reference below is a TEST-ONLY placeholder.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.public_contract import (
    AdasExperienceRequest,
    AdasSearchRequest,
    AdasSearchResult,
    AdasSelectionOutcome,
    ConsumerContractError,
    ConsumerEvidenceClass,
    EvidenceSupply,
    IntelligenceEvidenceMap,
    IntelligencePackage,
    W7EvidenceReference,
    from_w2_result,
    map_intelligence_evidence,
    retrieve_experience,
    to_w2_objective,
)
from tests.unit.runtime.adaptive.agent_design_search import test_experience as experience_lab
from tests.unit.runtime.adaptive.agent_design_search import test_w2_search as search_lab
from tests.unit.runtime.adaptive.agent_design_search import w2_experience_chain as chain
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import LAB_DATASET_DIGEST

pytestmark = pytest.mark.integration

_TENANT = "tenant-a"
_WORKSPACE = "ws-a"
_W7_GAP = "w7_measured_evidence_under_approved_protocol"


def _test_w7_reference(
    *, evidence_class: ConsumerEvidenceClass, protocol_approved: bool, tenant_id: str = _TENANT
) -> W7EvidenceReference:
    """A labelled placeholder, not a W7 dossier: nothing was measured."""
    return W7EvidenceReference(
        tenant_id=tenant_id,
        protocol_digest="TEST-ONLY-no-approved-protocol",
        evidence_digest="TEST-ONLY-no-measured-evidence",
        evidence_class=evidence_class,
        protocol_approved=protocol_approved,
    )


def _search_request() -> AdasSearchRequest:
    now = datetime.now(UTC)
    return AdasSearchRequest(
        objective_id="obj-w2-lab",
        tenant_id=_TENANT,
        workspace_id=_WORKSPACE,
        task_class="merge-lab",
        target_capability="orchestration.profile",
        goal_summary="Intelligence scenario",
        success_metric="utility",
        dataset_id="ds-1",
        dataset_content_digest=LAB_DATASET_DIGEST,
        acceptance_criteria_ref="crit-1",
        baseline_version_id="baseline-w2",
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=now + timedelta(hours=1),
        created_by="intelligence-scenario",
        created_at=now,
    )


async def _admitted_search(tmp_path: Path, request: AdasSearchRequest) -> AdasSearchResult:
    """The only place that builds a controller: the composition root admits and runs the request."""
    lab = search_lab._lab(tmp_path, search_lab._Port())
    objective = to_w2_objective(request, envelope=lab.objective.envelope, baseline=lab.objective.baseline)
    return from_w2_result(await lab.controller.run(objective))


@pytest.mark.asyncio
async def test_search_request_in_search_result_out(tmp_path: Path) -> None:
    request = _search_request()

    result = await _admitted_search(tmp_path, request)

    assert (result.tenant_id, result.workspace_id, result.objective_id) == (_TENANT, _WORKSPACE, request.objective_id)
    assert result.status == "completed"
    assert result.selection_outcome is AdasSelectionOutcome.SELECT_CANDIDATE
    assert result.selected_candidate_id in {item.candidate_id for item in result.candidates}
    assert result.execution_ids
    assert result.authorizes_promotion is False


@pytest.mark.parametrize(
    ("evidence_class", "protocol_approved"),
    [
        (ConsumerEvidenceClass.SYNTHETIC, False),
        (ConsumerEvidenceClass.SYNTHETIC, True),
        (ConsumerEvidenceClass.MEASURED, False),
    ],
)
@pytest.mark.asyncio
async def test_experience_and_evidence_map_report_every_unmeasured_row_as_a_gap(
    evidence_class: ConsumerEvidenceClass, protocol_approved: bool, tmp_path: Path
) -> None:
    # Owner side: one composed W2 chain seals the evidence and publishes the verified outcome.
    world = chain.compose(tmp_path, publish=True)
    await chain.run_w2_async(tmp_path, world)
    w7 = _test_w7_reference(evidence_class=evidence_class, protocol_approved=protocol_approved)
    assert w7.measured is False

    request = AdasExperienceRequest(
        tenant_id=_TENANT,
        workspace_id=_WORKSPACE,
        task_class="merge-lab",
        domain="orchestration.profile",
        reference_time=datetime.now(UTC) + timedelta(seconds=1),
    )
    experience = retrieve_experience(world.experience.recaller, chain.IDENTITY, request)
    assert experience.items
    assert experience.authorizes_execution is False

    evidence: IntelligenceEvidenceMap = map_intelligence_evidence(
        archive=world.archive,
        tenant_id=_TENANT,
        workspace_id=_WORKSPACE,
        candidate_ids=tuple(item.candidate_id for item in experience.items),
        experience=experience,  # the retrieved result is cited; Memory is not recalled twice
        w7=w7,
    )

    rows = {row.package: row for row in evidence.packages}
    assert len(evidence.packages) == len(rows)
    assert set(rows) == set(IntelligencePackage)
    cited = (f"w7_dossier:{w7.protocol_digest}:{w7.evidence_digest}",)
    for row in rows.values():
        assert row.w7_evidence == cited
        assert _W7_GAP in row.gaps
        assert row.supply is not EvidenceSupply.SUPPLIED
    for package in (IntelligencePackage.II_W7_01, IntelligencePackage.II_W7_03):
        assert (rows[package].supply, rows[package].gaps) == (EvidenceSupply.PARTIAL, (_W7_GAP,))
    for package in (IntelligencePackage.II_W7_04, IntelligencePackage.II_W7_05):
        assert rows[package].supply is EvidenceSupply.MISSING
    assert rows[IntelligencePackage.II_W7_02].gaps == ("composition_evidence_not_mapped", _W7_GAP)
    assert rows[IntelligencePackage.II_W7_06].gaps == ("promotion_evidence", "rollback_evidence", _W7_GAP)
    assert evidence.closes_intelligence_packages is False


def test_the_map_refuses_a_w7_reference_of_another_tenant() -> None:
    foreign = _test_w7_reference(
        evidence_class=ConsumerEvidenceClass.SYNTHETIC, protocol_approved=False, tenant_id="tenant-b"
    )
    with pytest.raises(ConsumerContractError):
        map_intelligence_evidence(
            archive=experience_lab._world().archive, tenant_id=_TENANT, workspace_id=_WORKSPACE, w7=foreign
        )
