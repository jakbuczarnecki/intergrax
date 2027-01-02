# © Artur Czarnecki. All rights reserved.

"""SFP-S8-08: one package from stored records, each statement with its proof level and source."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.scenario_factory.discovery.finding_service import FindingDraft
from agents.scenario_factory.intake.masking import MASK
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import PROPOSAL_PACKAGE_KIND
from agents.scenario_factory.proof_level import ProofLevelRefused, require_proven
from agents.scenario_factory.proposal import ProposalPackage, render_proposal_package
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE
from agents.scenario_factory.tests.proposal.support import Proposal, build_proposal

pytestmark = pytest.mark.unit


@pytest.fixture
def proposal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Proposal:
    return build_proposal(tmp_path, monkeypatch)


def stored(proposal: Proposal) -> int:
    artifact_id = sfx_artifact_id(SCENARIO, PROPOSAL_PACKAGE_KIND)
    return proposal.world.backend.records.current_version_number(SCOPE, artifact_id)


def test_every_statement_says_its_proof_level_and_its_source(proposal: Proposal) -> None:
    proposal.all_parts()

    package = proposal.compose()

    assert [part.present for part in package.parts] == [True] * 4
    assert {item.part for item in package.statements} == {
        "FINDINGS",
        "ASSESSMENT",
        "ALTERNATIVES",
        "EVALUATION_PLAN",
    }
    document = package.model_dump(mode="json")
    assert all("proof_level" in item and item["source_ref"]["canonical_digest"] for item in document["statements"])
    fact, *others = package.statements
    assert fact.proof_level == "TECHNICAL"
    assert fact.evidence_refs[0].startswith("sfx-record:sfx.sandbox_run_result.v1:sha256:")
    assert {item.proof_level for item in others} == {None}
    assert {"recomputed_amount": "15.00", "currency": "EUR"}.items() <= {
        detail.name: detail.value for detail in fact.details
    }.items()
    (finding,) = proposal.world.service.findings(SCOPE, scenario_id=SCENARIO, run_id=package.run_id or "")
    assert fact.source_ref == finding.artifact_ref() and fact.text == finding.statement


def test_the_text_of_each_statement_is_the_text_of_its_record(proposal: Proposal) -> None:
    proposal.all_parts()

    texts = {item.source_member: item.text for item in proposal.compose().statements}

    assert texts["/options/0/title"] == "Check the unit price against the order before payment"
    assert texts["/terms/metric"] == "invoices matched without a person"
    assert texts["/criteria/0/statement"] == "Solves the stated cause"


def test_the_readable_text_shows_level_and_source_of_every_statement(proposal: Proposal) -> None:
    proposal.all_parts()
    package = proposal.compose()

    rendered = render_proposal_package(package)

    assert rendered.count("proof level: ") == len(package.statements) == rendered.count("    source: ")
    assert "proof level: none (stated, not shown by a run)" in rendered
    assert "not_measured: cost, effort, risk" in rendered
    assert "commits no price, service level or return" in rendered


def test_a_missing_part_says_so(proposal: Proposal) -> None:
    proposal.findings()

    package = proposal.compose()

    missing = {part.part: part.note for part in package.parts if not part.present}
    assert set(missing) == {"ASSESSMENT", "ALTERNATIVES", "EVALUATION_PLAN"}
    assert all(note.startswith("not stated: ") for note in missing.values())
    assert "not stated: no measurement plan is recorded" in render_proposal_package(package)


def test_without_a_run_there_are_no_findings_and_that_is_said(proposal: Proposal) -> None:
    package = proposal.compose(run_id=None)

    assert package.statements == () and package.environment_class is None
    assert package.parts[0].note == "not stated: no diagnostic run was named"


def test_a_hypothesis_has_no_proof_level(proposal: Proposal) -> None:
    proposal.world.record(FindingDraft(finding_id="h-1", statement="Maybe paid twice", confidence="LOW", owner="ap"))

    (statement,) = proposal.compose().statements

    assert statement.proof_level is None and statement.evidence_refs == ()


def test_the_same_records_give_the_same_package(proposal: Proposal) -> None:
    proposal.all_parts()

    first = proposal.compose(minute=20)
    second = proposal.compose(minute=30)

    assert second == first and stored(proposal) == 1


def test_a_commitment_in_a_source_record_stops_the_package(proposal: Proposal) -> None:
    proposal.findings()
    proposal.alternatives(summary="We guarantee the invoices are right")

    with pytest.raises(SfxError) as refused:
        proposal.compose()

    assert refused.value.code == "sfx.proposal.commitment"
    assert "ALTERNATIVES/sfx:ref1:strategy-comparison/options/" in refused.value.pointer
    assert stored(proposal) == 0


def test_a_commitment_in_an_option_title_is_named_by_its_record(proposal: Proposal) -> None:
    proposal.assessment(title="Implementation for 20 000 PLN")

    with pytest.raises(SfxError) as refused:
        proposal.compose()

    assert "sfx:ref1:opportunity-assessment/options/0/title" in refused.value.pointer


def test_a_personal_value_in_a_record_text_is_masked(proposal: Proposal) -> None:
    proposal.alternatives(summary="Ask anna.kowalska@example.com to check each invoice")

    package = proposal.compose()

    assert "anna.kowalska" not in render_proposal_package(package)
    assert MASK in render_proposal_package(package)


def test_records_of_another_tenant_are_not_read(proposal: Proposal) -> None:
    proposal.all_parts()

    content = proposal.packages.content(SfxScope("tenant-b", SCOPE.workspace_id), SCENARIO, None)

    assert content.statements == ()


def test_the_validator_refuses_a_package_document_that_hides_a_level(proposal: Proposal) -> None:
    proposal.all_parts()
    document = proposal.compose().model_dump(mode="json")

    del document["statements"][1]["proof_level"]
    with pytest.raises(ProofLevelRefused, match="sfx.proof.document"):
        require_proven(ProposalPackage.SCHEMA_ID, document)


def test_the_validator_refuses_a_level_without_evidence(proposal: Proposal) -> None:
    proposal.all_parts()
    document = proposal.compose().model_dump(mode="json")

    document["statements"][1]["proof_level"] = "BUSINESS"
    with pytest.raises(ProofLevelRefused, match="sfx.proof.evidence_missing"):
        require_proven(ProposalPackage.SCHEMA_ID, document)
