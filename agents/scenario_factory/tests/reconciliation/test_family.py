# © Artur Czarnecki. All rights reserved.

"""SFP-S12-02: two scenarios really share something, on the same versions, and the share is counted."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.scenario_factory.catalog.family_assets import FamilyAssetCatalog
from agents.scenario_factory.catalog.family_records import AssetProvenance
from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.reconciliation import (
    ReconciliationError,
    reconciliation_family,
    rule_pack_asset,
    rule_pack_digest,
    run_member,
)
from agents.scenario_factory.reconciliation.case import CASE_FILES
from agents.scenario_factory.reconciliation.model import FILE_ENTITIES, domain_entities, fields_of
from agents.scenario_factory.reconciliation.shared_part import reached
from agents.scenario_factory.tests.persistence.support import SCOPE, Platform, at
from agents.scenario_factory.tests.reconciliation.support import (
    INVOICE,
    TIME,
    bill,
    entry,
    invoices,
    work,
    write_case,
)

pytestmark = pytest.mark.unit


def test_both_scenarios_run_on_the_same_versions_of_model_and_pack(tmp_path: Path) -> None:
    family = reconciliation_family()
    first = run_member(family, "ref_1", write_case(tmp_path / "a", INVOICE, invoices(bill("A", price="11"))))
    second = run_member(family, "time_and_contract", write_case(tmp_path / "b", TIME, work([entry("E1", "2")])))
    assert (first.rule_pack_version, first.rule_pack_digest) == (second.rule_pack_version, second.rule_pack_digest)
    assert (first.domain_model_version, first.domain_model_digest) == (
        second.domain_model_version,
        second.domain_model_digest,
    )
    assert family.rule_pack_digest == rule_pack_digest()
    assert [item.kind for item in first.outcome.losses] == ["OVERPRICED"]
    assert [item.kind for item in second.outcome.losses] == ["UNBILLED_WORK"]


@pytest.mark.parametrize("pinned", ["rule_pack_digest", "domain_model_digest"])
def test_a_member_does_not_run_on_other_content_than_the_pinned_one(tmp_path: Path, pinned: str) -> None:
    family = reconciliation_family().model_copy(update={pinned: "sha256:" + "0" * 64})
    with pytest.raises(ReconciliationError) as caught:
        run_member(family, "ref_1", write_case(tmp_path, INVOICE, invoices(bill("A"))))
    assert caught.value.code == "sfx.reconciliation.pin_changed"


def test_an_unknown_member_and_a_case_of_the_other_kind_are_refused(tmp_path: Path) -> None:
    folder = write_case(tmp_path, INVOICE, invoices(bill("A")))
    family = reconciliation_family()
    for member, code in (("other", "no_member"), ("time_and_contract", "wrong_case")):
        with pytest.raises(ReconciliationError) as caught:
            run_member(family, member, folder)
        assert caught.value.code == f"sfx.reconciliation.{code}"


def test_every_column_of_both_cases_is_one_field_of_the_shared_model() -> None:
    assert set(FILE_ENTITIES) == {name for files in CASE_FILES.values() for name in files}
    assert {entity.entity_id for entity in domain_entities()} == set(FILE_ENTITIES.values())
    assert fields_of(INVOICE) and fields_of(TIME)


def test_the_shared_part_is_counted_from_columns_and_code() -> None:
    shared = reconciliation_family().shared
    assert set(shared.shared_fields) == fields_of(INVOICE) & fields_of(TIME)
    assert shared.all_fields == len(fields_of(INVOICE) | fields_of(TIME))
    assert "billed_line.quantity" in shared.shared_fields
    assert "billed_line.supplier_id" not in shared.shared_fields
    assert 0 < shared.shared_code_lines < shared.all_code_lines
    assert 0 < shared.code_share < 1 and 0 < shared.field_share < 1


def test_the_count_follows_what_the_code_names_and_skips_comments_and_docstrings() -> None:
    sources = {
        "one.py": 'from .two import helper\n\ndef entry():\n    """Text."""\n    # note\n\n    return helper()\n',
        "two.py": "def helper():\n    return 1\n\n\ndef unused():\n    return 2\n",
    }
    assert reached((("one.py", "entry"),), sources.__getitem__) == {("one.py", "entry"): 2, ("two.py", "helper"): 2}


def test_the_rule_pack_enters_the_catalog_as_a_family_asset(tmp_path: Path) -> None:
    person = PrincipalRef(principal_id="delivery-engineer", actor_kind="HUMAN")
    provenance = AssetProvenance(
        origin="FACTORY_SYNTHETIC",
        customer_ref=None,
        source_scenario_id="ref1",
        source_refs=("reconciliation:1",),
        produced_by=person,
        produced_at="2026-01-01T00:00:00Z",
    )
    submission = rule_pack_asset(provenance=provenance, attested_by=person)
    catalog = FamilyAssetCatalog(Platform("in_memory", tmp_path).open().records)
    entry_ = catalog.register(SCOPE, submission, actor=person, at=at(1))
    assert (entry_.asset_kind, entry_.family_id) == ("RULE_PACK", "reconciliation")
    assert "modules" in json.loads(submission.content)
