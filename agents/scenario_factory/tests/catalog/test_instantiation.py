# © Artur Czarnecki. All rights reserved.

"""SFP-S12-03: a second scenario starts from the family assets; reuse is counted and recounted."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest
from intergrax.contracts.collaborative_work import WorkArtifactVersionRef

from agents.scenario_factory import contracts as c
from agents.scenario_factory.catalog import CatalogError, ScenarioCatalog
from agents.scenario_factory.catalog.family_assets import AssetSubmission, FamilyAssetCatalog
from agents.scenario_factory.catalog.family_records import AssetProvenance
from agents.scenario_factory.catalog.instantiation import FamilyInstantiationService, FamilyOrder
from agents.scenario_factory.catalog.instantiation_counting import AssetUse
from agents.scenario_factory.catalog.instantiation_records import FamilyInstantiation, FamilyReuseRecord
from agents.scenario_factory.persistence import LifecycleStore, sfx_artifact_id
from agents.scenario_factory.tests.blueprint.support import Harness, evidence, principal
from agents.scenario_factory.tests.catalog import support
from agents.scenario_factory.tests.catalog.support import ACTOR, FOREIGN, SCOPE, World, later
from agents.scenario_factory.tests.catalog.test_catalog import list_ref1
from agents.scenario_factory.tests.ref1_fixtures import build

pytestmark = pytest.mark.unit

COPY = "ref1-copy"
COPY_WORK_ITEM = "wi-copy"
RULES = json.dumps({"rules": [{"rule_id": "R1", "when": "amount differs"}]}).encode()
MAPPING_LIKE = json.dumps({"fields": ["amount", "currency"]}).encode()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    """The catalog world; its approval services have authority in the work item of the second scenario."""
    monkeypatch.setattr(support, "Harness", lambda: Harness(work_item=COPY_WORK_ITEM))
    built = World()
    list_ref1(built, built.chain())
    return built


def assets(world: World) -> FamilyAssetCatalog:
    return FamilyAssetCatalog(world.records)


def register(world: World, asset_id: str, kind: str, content: bytes, customer: str | None = None) -> None:
    provenance = AssetProvenance(
        origin="FACTORY_SYNTHETIC" if customer is None else "CUSTOMER_DELIVERY",
        customer_ref=customer,
        source_scenario_id="ref1",
        source_refs=("delivery:1",),
        produced_by=ACTOR,
        produced_at="2026-01-01T00:00:00Z",
    )
    submission = AssetSubmission(
        family_id="reconciliation",
        asset_id=asset_id,
        asset_kind=kind,  # type: ignore[arg-type]
        title=asset_id,
        summary="shared by the family",
        content=content,
        content_ref=f"repo:{asset_id}",
        provenance=provenance,
        attested_by=ACTOR,
    )
    assets(world).register(SCOPE, submission, actor=ACTOR, at=later(2))


def service(world: World) -> FamilyInstantiationService:
    return FamilyInstantiationService(
        records=world.records,
        catalog=ScenarioCatalog(world.records),
        assets=assets(world),
        approvals=world.harness.service,
    )


def order(world: World, **changes: Any) -> FamilyOrder:
    entry = ScenarioCatalog(world.records).entries(SCOPE)[0]
    base = FamilyOrder(
        family_id="reconciliation",
        customer_ref="customer-b",
        package_id=entry.package_id,
        package_version=entry.package_version,
        scenario_id=COPY,
        work_item_id=COPY_WORK_ITEM,
        door="STUDIO",
    )
    return replace(base, **changes)


def start(world: World, **changes: Any) -> FamilyInstantiation:
    return service(world).instantiate(SCOPE, order(world, **changes), actor=ACTOR, at=later(3))


def family(world: World) -> None:
    register(world, "amount_rules", "RULE_PACK", RULES)
    register(world, "cases", "EVALUATION_SET", MAPPING_LIKE)


def put(world: World, contract: type[Any], kind: str, **fields: Any) -> Any:
    envelope = {"scenario_id": COPY, "work_item_id": COPY_WORK_ITEM, "artifact_id": sfx_artifact_id(COPY, kind)}
    return world.put(build(contract, **{**envelope, **fields}))


def bindings(*resolutions: str) -> list[dict[str, Any]]:
    return [
        {
            "binding_id": f"b{index}",
            "requirement_id": f"r{index}",
            "capability_id": f"cap{index}",
            "resolution": resolution,
            "configuration_ref": None,
        }
        for index, resolution in enumerate(resolutions, start=1)
    ]


def blueprint_of_copy(world: World, *resolutions: str) -> c.ScenarioBlueprint:
    specification = put(world, c.BusinessScenarioSpecification, "specification")
    return put(
        world,
        c.ScenarioBlueprint,
        "blueprint",
        specification_ref=specification.artifact_ref(),
        capability_bindings=bindings(*resolutions),
    )


def approve(world: World, blueprint: c.ScenarioBlueprint) -> c.ScenarioApprovalRef:
    stored = world.records.require_reference(SCOPE, COPY, blueprint.artifact_ref())
    return world.harness.service.approve(
        approval_kind="BLUEPRINT_APPROVAL",
        artifact=blueprint,
        reviewed_digest=blueprint.canonical_digest,
        version_ref=WorkArtifactVersionRef(
            tenant_id=SCOPE.tenant_id,
            workspace_id=SCOPE.workspace_id,
            work_item_id=stored.work_item_id,
            work_artifact_id=stored.work_artifact_id,
            work_artifact_version_id=stored.work_artifact_version_id,
        ),
        approver=evidence(),
        principal=principal(),
        contributors=(),
    )


def measure(world: World, blueprint: c.ScenarioBlueprint, approval: Any, *uses: AssetUse) -> FamilyReuseRecord:
    return service(world).measure(
        SCOPE,
        scenario_id=COPY,
        blueprint_ref=blueprint.artifact_ref(),
        approval=approval,
        uses=uses,
        measured_by=ACTOR,
        at=later(5),
    )


SAME = AssetUse("RULE_PACK", "amount_rules", RULES)


def refusal(call: Any) -> str:
    with pytest.raises(CatalogError) as caught:
        call()
    return caught.value.code


def test_a_second_scenario_is_cloned_from_the_catalog_with_the_family_assets(world: World) -> None:
    family(world)
    record = start(world)
    assert [item.asset_id for item in record.assets] == ["cases", "amount_rules"]
    assert record.source_scenario_id == "ref1" and record.scenario_id == COPY
    assert LifecycleStore(world.records).history(SCOPE, COPY)[-1].to == "DRAFT"
    assert record.lineage_ref.artifact_id == sfx_artifact_id(COPY, "clone-lineage")
    assert start(world) == record


def test_the_ratio_is_g1_with_its_method_and_the_list_of_what_had_to_change(world: World) -> None:
    family(world)
    start(world)
    blueprint = blueprint_of_copy(world, "REUSE_AS_IS", "REUSE_WITH_CONFIGURATION", "EXTEND", "NEW_REQUIRED")
    record = measure(
        world,
        blueprint,
        approve(world, blueprint),
        AssetUse("RULE_PACK", "amount_rules", RULES + b" ", reason="another rounding"),
        AssetUse("SEMANTIC_MAPPING", "orders", b"{}", reason="another system"),
    )
    assert (record.reused_bindings, record.total_bindings, record.ratio_basis_points) == (2, 4, 5000)
    assert "G-1" in record.method and "REUSE_WITH_CONFIGURATION" in record.method
    assert [item.status for item in record.bindings] == ["UNCHANGED", "CONFIGURED", "CHANGED", "NEW"]
    assert {(item.asset_id, item.status) for item in record.assets} == {
        ("cases", "NOT_USED"),
        ("amount_rules", "CHANGED"),
        ("orders", "NEW"),
    }
    assert record.had_to_change == (
        "asset:EVALUATION_SET/cases",
        "asset:RULE_PACK/amount_rules",
        "asset:SEMANTIC_MAPPING/orders",
        "binding:cap2",
        "binding:cap3",
        "binding:cap4",
    )
    assert service(world).read(SCOPE, COPY) == record


def test_the_reader_counts_again_and_refuses_a_record_that_does_not_hold(world: World) -> None:
    family(world)
    start(world)
    blueprint = blueprint_of_copy(world, "REUSE_AS_IS", "NEW_REQUIRED")
    record = measure(world, blueprint, approve(world, blueprint), SAME)
    assert service(world).read(SCOPE, COPY).ratio_basis_points == 5000
    fields = dict(record)
    del fields["canonical_digest"]
    world.put(FamilyReuseRecord.sealed(**{**fields, "version": 2, "ratio_basis_points": 10000}))
    assert refusal(lambda: service(world).read(SCOPE, COPY)) == "sfx.catalog.reuse_mismatch"


def test_nothing_approved_for_the_first_scenario_counts_for_the_second(world: World) -> None:
    family(world)
    start(world)
    blueprint = blueprint_of_copy(world, "REUSE_AS_IS")
    own = approve(world, blueprint)
    source = world.records.current(SCOPE, sfx_artifact_id("ref1", "blueprint"), c.ScenarioBlueprint)
    assert source is not None
    assert refusal(lambda: measure(world, source, own)) == "sfx.catalog.blueprint_unknown"
    fields = dict(own)
    del fields["canonical_digest"]
    borrowed = c.ScenarioApprovalRef.sealed(
        **{**fields, "work_item_id": source.work_item_id, "approved_artifact_digest": source.canonical_digest}
    )
    assert refusal(lambda: measure(world, blueprint, borrowed)) == "sfx.catalog.not_approved"
    assert refusal(lambda: service(world).read(SCOPE, COPY)) == "sfx.catalog.not_measured"


def test_an_approval_without_a_stored_decision_is_refused(world: World) -> None:
    family(world)
    start(world)
    blueprint = blueprint_of_copy(world, "REUSE_AS_IS")
    fields = dict(approve(world, blueprint))
    del fields["canonical_digest"]
    forged = c.ScenarioApprovalRef.sealed(**{**fields, "binding_id": "binding-forged"})
    assert refusal(lambda: measure(world, blueprint, forged)) == "sfx.catalog.not_approved"


@pytest.mark.parametrize(
    ("use", "code"),
    [
        (AssetUse("RULE_PACK", "amount_rules", b"{}"), "sfx.catalog.reuse_no_reason"),
        (AssetUse("RULE_PACK", "other_rules", b"{}", reason="  "), "sfx.catalog.reuse_no_reason"),
        (AssetUse("RULE_PACK", "amount_rules", b""), "sfx.catalog.reuse_invalid"),
        (AssetUse("RULE_PACK", "Not A Slug", b"{}", reason="x"), "sfx.catalog.reuse_invalid"),
        (AssetUse("RULE_PACK", "other_rules", b"{}", reason="x" * 2000), "sfx.catalog.reuse_invalid"),
    ],
)
def test_a_use_that_cannot_be_counted_is_refused(world: World, use: AssetUse, code: str) -> None:
    family(world)
    start(world)
    blueprint = blueprint_of_copy(world, "REUSE_AS_IS")
    approval = approve(world, blueprint)
    assert refusal(lambda: measure(world, blueprint, approval, use)) == code


def test_an_asset_named_twice_is_refused(world: World) -> None:
    family(world)
    start(world)
    blueprint = blueprint_of_copy(world, "REUSE_AS_IS")
    approval = approve(world, blueprint)
    assert refusal(lambda: measure(world, blueprint, approval, SAME, SAME)) == "sfx.catalog.reuse_invalid"


def test_only_a_family_with_assets_offered_to_the_customer_starts_a_scenario(world: World) -> None:
    assert refusal(lambda: start(world)) == "sfx.catalog.family_empty"
    register(world, "amount_rules", "RULE_PACK", RULES, customer="customer-a")
    assert refusal(lambda: start(world)) == "sfx.catalog.family_empty"
    assert refusal(lambda: start(world, package_id="unknown.package")) == "sfx.catalog.not_found"
    assert LifecycleStore(world.records).history(SCOPE, COPY) == ()


def test_a_package_of_no_scenario_of_the_family_starts_nothing(world: World) -> None:
    submission = AssetSubmission(
        family_id="reconciliation",
        asset_id="amount_rules",
        asset_kind="RULE_PACK",
        title="t",
        summary="s",
        content=RULES,
        content_ref="repo:r",
        provenance=AssetProvenance(
            origin="FACTORY_SYNTHETIC",
            customer_ref=None,
            source_scenario_id="elsewhere",
            source_refs=("delivery:1",),
            produced_by=ACTOR,
            produced_at="2026-01-01T00:00:00Z",
        ),
        attested_by=ACTOR,
    )
    assets(world).register(SCOPE, submission, actor=ACTOR, at=later(2))
    assert refusal(lambda: start(world)) == "sfx.catalog.not_of_family"


def test_another_tenant_sees_no_instantiation(world: World) -> None:
    family(world)
    start(world)
    with pytest.raises(CatalogError, match="not_found"):
        service(world).instantiate(FOREIGN, order(world), actor=ACTOR, at=later(4))
    assert refusal(lambda: service(world).read(FOREIGN, COPY)) == "sfx.catalog.not_measured"
