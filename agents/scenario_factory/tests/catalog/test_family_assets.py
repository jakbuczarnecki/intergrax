# © Artur Czarnecki. All rights reserved.

"""SFP-S12-01: family assets are metadata, carry provenance, hold no customer data, and need a right."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.scenario_factory.catalog.errors import CatalogError
from agents.scenario_factory.catalog.family_assets import AssetSubmission, FamilyAssetCatalog
from agents.scenario_factory.catalog.family_records import AssetProvenance, FamilyAssetEntry, ReuseRight
from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.intake.dataset import (
    CellValue,
    Column,
    DataRecord,
    DataSet,
    DataTable,
    SourcePointer,
)
from agents.scenario_factory.persistence import SfxScope, SfxScopeViolation
from agents.scenario_factory.specification.semantic_mapping import propose_mapping
from agents.scenario_factory.tests.persistence.support import FOREIGN_SCOPES, SCOPE, Platform, at
from agents.scenario_factory.tests.specification.test_sfx_semantic_mapping import _data, _model

pytestmark = pytest.mark.unit

PERSON = PrincipalRef(principal_id="delivery-engineer", actor_kind="HUMAN")
AGENT = PrincipalRef(principal_id="factory", actor_kind="AGENT")
RULES = json.dumps({"rules": [{"rule_id": "R1", "when": "amount differs", "since": "2026-01-01T10:00:00Z"}]}).encode()


def _provenance(customer: str | None = "customer-a") -> AssetProvenance:
    return AssetProvenance(
        origin="FACTORY_SYNTHETIC" if customer is None else "CUSTOMER_DELIVERY",
        customer_ref=customer,
        source_scenario_id="ref1",
        source_refs=("delivery:1",),
        produced_by=PERSON,
        produced_at="2026-01-01T00:00:00Z",
    )


def _asset(**changes: object) -> AssetSubmission:
    base = AssetSubmission(
        family_id="reconciliation",
        asset_id="amount_rules",
        asset_kind="RULE_PACK",
        title="Amount rules",
        summary="Rules that compare amounts",
        content=RULES,
        content_ref="repo:rules/amount.json",
        provenance=_provenance(),
        attested_by=PERSON,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def _source_data(payer: str) -> DataSet:
    pointer = SourcePointer(source_id="s1", content_digest="sha256:" + "a" * 64, row=1)
    table = DataTable(
        name="payments",
        columns=(Column(name="payer", column_type="TEXT"),),
        records=(DataRecord(pointer=pointer, values=(CellValue(payer),)),),
    )
    return DataSet(
        tenant_id=SCOPE.tenant_id,
        workspace_id=SCOPE.workspace_id,
        mission_id="mission-1",
        tables=(table,),
        totals=(),
        digest="sha256:" + "b" * 64,
    )


@pytest.fixture
def catalog(tmp_path: Path) -> FamilyAssetCatalog:
    return FamilyAssetCatalog(Platform("memory", tmp_path).open().records)


def _register(catalog: FamilyAssetCatalog, submission: AssetSubmission, minute: int = 1) -> FamilyAssetEntry:
    return catalog.register(SCOPE, submission, actor=PERSON, at=at(minute))


def _grant(catalog: FamilyAssetCatalog, entry: FamilyAssetEntry, customer: str, by: PrincipalRef = PERSON) -> None:
    catalog.grant_reuse(
        SCOPE,
        family_id=entry.family_id,
        asset_kind=entry.asset_kind,
        asset_id=entry.asset_id,
        content_digest=entry.content_digest,
        right=ReuseRight(
            customer_ref=customer, granted_by=by, basis_ref="contract:7", granted_at="2026-01-01T00:05:00Z"
        ),
    )


def _offered(catalog: FamilyAssetCatalog, customer: str) -> list[str]:
    return [item.asset_id for item in catalog.offered(SCOPE, customer)]


def test_the_entry_holds_metadata_only(catalog: FamilyAssetCatalog) -> None:
    entry = _register(catalog, _asset())

    assert "amount differs" not in entry.model_dump_json()
    assert entry.source_values_check == "NOT_MEASURED"
    assert _register(catalog, _asset(), minute=2) == entry


def test_an_asset_without_provenance_is_refused(catalog: FamilyAssetCatalog) -> None:
    with pytest.raises(CatalogError, match="asset_no_provenance"):
        _register(catalog, _asset(provenance=None))
    assert catalog.entries(SCOPE) == ()


@pytest.mark.parametrize(
    "changes",
    [
        {"source_refs": ()},
        {"customer_ref": None},
        {"origin": "FACTORY_SYNTHETIC"},
        {"source_scenario_id": ""},
    ],
)
def test_incomplete_provenance_cannot_be_stated(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AssetProvenance.model_validate({**dict(_provenance()), **changes})


@pytest.mark.parametrize(
    "content",
    [
        {"example": "jan.kowalski@example.com"},
        {"example": "PL61109010140000071219812874"},
        {"example": "61 1090 1014 0000 0712 1981 2874"},
        {"example": 900101123456},
        {"jan@example.org": 1},
        {"note": "password = hunter2x9"},
    ],
)
def test_an_asset_with_customer_data_is_refused(catalog: FamilyAssetCatalog, content: dict[str, object]) -> None:
    with pytest.raises(CatalogError, match="asset_customer_data|asset_screening"):
        _register(catalog, _asset(content=json.dumps(content).encode()))
    assert catalog.entries(SCOPE) == ()


def test_customer_data_in_the_title_is_refused(catalog: FamilyAssetCatalog) -> None:
    with pytest.raises(CatalogError, match="asset_customer_data"):
        _register(catalog, _asset(title="Rules of anna@example.com"))


def test_a_value_of_the_source_data_is_refused_without_showing_it(catalog: FamilyAssetCatalog) -> None:
    data = _source_data("Jan Kowalski")
    content = json.dumps({"case": "payment of jan kowalski"}).encode()

    with pytest.raises(CatalogError, match="asset_customer_data") as caught:
        _register(catalog, _asset(content=content, source_data=data))

    assert "kowalski" not in str(caught.value).casefold()
    assert _register(catalog, _asset(source_data=data)).source_values_check == "COMPARED"


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (b"not json", "asset_format"),
        (b'{"a": 1, "a": 2}', "asset_format"),
        (b" " * (1024 * 1024 + 1), "asset_too_large"),
    ],
    ids=["not-json", "duplicate-member", "too-large"],
)
def test_malformed_content_is_refused(catalog: FamilyAssetCatalog, content: bytes, code: str) -> None:
    with pytest.raises(CatalogError, match=code):
        _register(catalog, _asset(content=content))


def test_a_mapping_asset_must_be_an_unchanged_mapping_record(catalog: FamilyAssetCatalog) -> None:
    with pytest.raises(CatalogError, match="asset_format"):
        _register(catalog, _asset(asset_kind="SEMANTIC_MAPPING"))


def test_an_unchanged_mapping_record_of_the_scenario_is_registered(tmp_path: Path) -> None:
    mapping = propose_mapping(_model(), _data(), version=1, created_at="2027-01-01T00:00:00Z", created_by=PERSON)
    catalog = FamilyAssetCatalog(Platform("memory", tmp_path).open().records)
    scope = SfxScope(mapping.tenant_id, mapping.workspace_id)
    provenance = _provenance().model_copy(update={"source_scenario_id": mapping.scenario_id})
    submission = _asset(
        asset_kind="SEMANTIC_MAPPING", content=mapping.model_dump_json().encode(), provenance=provenance
    )

    assert catalog.register(scope, submission, actor=PERSON, at=at(1)).asset_kind == "SEMANTIC_MAPPING"
    with pytest.raises(CatalogError, match="asset_provenance_mismatch"):
        catalog.register(scope, replace(submission, provenance=_provenance()), actor=PERSON, at=at(2))


def test_an_agent_cannot_attest_the_asset(catalog: FamilyAssetCatalog) -> None:
    with pytest.raises(CatalogError, match="asset_invalid"):
        _register(catalog, _asset(attested_by=AGENT))


def test_an_asset_of_one_customer_is_offered_to_another_only_after_a_recorded_right(
    catalog: FamilyAssetCatalog,
) -> None:
    entry = _register(catalog, _asset())
    assert _offered(catalog, "customer-a") == ["amount_rules"]
    assert _offered(catalog, "customer-b") == []
    with pytest.raises(CatalogError, match="asset_no_right"):
        catalog.require_offer(
            SCOPE, "customer-b", family_id="reconciliation", asset_kind="RULE_PACK", asset_id="amount_rules"
        )

    _grant(catalog, entry, "customer-b")

    assert _offered(catalog, "customer-b") == ["amount_rules"]
    assert _offered(catalog, "customer-c") == []
    assert catalog.entries(SCOPE)[0].reuse_rights[0].basis_ref == "contract:7"


def test_a_right_does_not_carry_over_to_new_content(catalog: FamilyAssetCatalog) -> None:
    entry = _register(catalog, _asset())
    _grant(catalog, entry, "customer-b")

    changed = _register(catalog, _asset(content=b'{"rules": []}'), minute=6)

    assert changed.reuse_rights == () and _offered(catalog, "customer-b") == []
    with pytest.raises(CatalogError, match="asset_changed"):
        _grant(catalog, entry, "customer-b")


@pytest.mark.parametrize(("customer", "by"), [("customer-b", AGENT), ("customer-a", PERSON)])
def test_a_right_is_given_by_a_person_to_another_customer(
    catalog: FamilyAssetCatalog, customer: str, by: PrincipalRef
) -> None:
    entry = _register(catalog, _asset())

    with pytest.raises(CatalogError, match="asset_right"):
        _grant(catalog, entry, customer, by)


@pytest.mark.parametrize(
    "other",
    [
        {"provenance": _provenance("customer-b")},
        {"provenance": _provenance(None)},
        {"provenance": _provenance("customer-b"), "asset_id": "copied_rules"},
        {"provenance": _provenance(None), "asset_id": "copied_rules"},
    ],
)
def test_another_owner_cannot_take_the_asset_over(catalog: FamilyAssetCatalog, other: dict[str, object]) -> None:
    _register(catalog, _asset())

    with pytest.raises(CatalogError, match="asset_other_owner"):
        _register(catalog, _asset(**other), minute=2)


def test_a_synthetic_asset_of_the_factory_is_offered_to_every_customer(catalog: FamilyAssetCatalog) -> None:
    _register(catalog, _asset(provenance=_provenance(None)))

    assert _offered(catalog, "customer-z") == ["amount_rules"]
    with pytest.raises(CatalogError, match="asset_no_customer"):
        catalog.offered(SCOPE, " ")


def test_another_tenant_or_workspace_sees_nothing(catalog: FamilyAssetCatalog) -> None:
    _register(catalog, _asset())

    assert all(catalog.entries(scope) == () for scope in FOREIGN_SCOPES)


def test_the_generic_append_cannot_add_a_right(catalog: FamilyAssetCatalog, tmp_path: Path) -> None:
    entry = _register(catalog, _asset())
    records = Platform("memory", tmp_path).open().records

    with pytest.raises(SfxScopeViolation, match="reserved"):
        records.append(SCOPE, entry)
