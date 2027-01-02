# © Artur Czarnecki. All rights reserved.

"""SFP-S8-08: the package leaves only with a person's approval of exactly what the records say."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.intake.masking import Masker, masking
from agents.scenario_factory.proposal import ProposalExport
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.tests.persistence.support import SCOPE
from agents.scenario_factory.tests.proposal.support import Proposal, build_proposal

pytestmark = pytest.mark.unit


@pytest.fixture
def proposal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Proposal:
    built = build_proposal(tmp_path, monkeypatch)
    built.all_parts()
    return built


def test_the_approved_package_is_exported_with_reproducible_bytes(proposal: Proposal, tmp_path: Path) -> None:
    package = proposal.compose()
    approval = proposal.approve(package)

    first = proposal.exports.export(SCOPE, package=package, approval=approval)
    second = proposal.exports.export(SCOPE, package=package, approval=approval)

    assert first.files == second.files
    assert [name for name, _ in first.files] == ["approval.json", "package.json", "proposal.txt"]
    first.write(tmp_path / "out")
    assert (tmp_path / "out" / "proposal.txt").read_bytes() == dict(first.files)["proposal.txt"]
    with pytest.raises(FileExistsError):
        first.write(tmp_path / "out")


def test_without_an_approval_nothing_leaves(proposal: Proposal) -> None:
    with pytest.raises(ApprovalError) as refused:
        proposal.exports.export(SCOPE, package=proposal.compose(), approval=None)

    assert refused.value.code == "sfx.approval.missing"


def test_an_author_of_a_source_record_does_not_approve(proposal: Proposal) -> None:
    with pytest.raises(ApprovalError) as refused:
        proposal.approve(proposal.compose(), subject="user-1")

    assert refused.value.code == "sfx.approval.self_approval"


def test_a_package_that_no_longer_matches_its_records_is_not_exported(proposal: Proposal) -> None:
    package = proposal.compose()
    approval = proposal.approve(package)
    proposal.findings(statement="Invoiced far above the agreed price")

    with pytest.raises(SfxError) as refused:
        proposal.exports.export(SCOPE, package=package, approval=approval)

    assert refused.value.code == "sfx.proposal.stale"


def test_a_replaced_package_is_not_exported(proposal: Proposal) -> None:
    package = proposal.compose()
    approval = proposal.approve(package)
    proposal.findings(statement="Invoiced far above the agreed price")
    proposal.compose(minute=30)

    with pytest.raises(SfxError) as refused:
        proposal.exports.export(SCOPE, package=package, approval=approval)

    assert refused.value.code == "sfx.proposal.superseded"


def test_a_package_that_was_altered_after_approval_is_refused(proposal: Proposal) -> None:
    package = proposal.compose()
    approval = proposal.approve(package)
    forged = type(package).sealed(**{**package.model_dump(mode="python", exclude={"canonical_digest"}), "run_id": None})

    with pytest.raises(SfxError) as refused:
        proposal.exports.export(SCOPE, package=forged, approval=approval)

    assert refused.value.code == "sfx.proposal.superseded"


def test_a_field_the_bound_masker_withholds_stops_the_export(proposal: Proposal) -> None:
    package = proposal.compose()
    approval = proposal.approve(package)

    with masking(Masker(withheld={"REPORT": ("manual check",)})), pytest.raises(SfxError) as refused:
        proposal.exports.export(SCOPE, package=package, approval=approval)

    assert refused.value.code in {"sfx.proposal.personal_data", "sfx.proposal.stale"}


def test_an_export_object_checks_the_commitment_itself(proposal: Proposal) -> None:
    package = proposal.compose()
    exported = proposal.exports.export(SCOPE, package=package, approval=proposal.approve(package))
    forged = package.model_copy(update={"commitment_notice": "We guarantee a return of 30%"})

    with pytest.raises(SfxError) as refused:
        replace(exported, package=forged)

    assert refused.value.code == "sfx.proposal.commitment"
    assert isinstance(exported, ProposalExport)
