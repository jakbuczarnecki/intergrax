# © Artur Czarnecki. All rights reserved.

"""SFP-S7-05: only an approved mapping is used, source changes stop the run, old versions stay readable."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import ApprovalError
from agents.scenario_factory.intake import DataSet, IntakeScope
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.specification.domain_model import (
    DOMAIN_MODEL_KIND,
    DomainEntity,
    DomainField,
    FamilyDomainModel,
)
from agents.scenario_factory.specification.mapping_use import (
    MappingRefusalCode,
    MappingRefused,
    Money,
    apply_mapping,
)
from agents.scenario_factory.specification.semantic_mapping import SemanticMapping, propose_mapping
from agents.scenario_factory.tests.blueprint.support import (
    TENANT,
    WORK_ITEM,
    WORKSPACE,
    Harness,
    evidence,
    principal,
)
from agents.scenario_factory.tests.intake.export_samples import run, source
from agents.scenario_factory.tests.intake.support import content_store
from agents.scenario_factory.tests.resolution.support import NOW
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryCollaborativeDecisionBindingRepository,
    InMemoryWorkItemRepository,
    open_in_memory_artifact_repositories,
)
from intergrax.contracts.collaborative_work import PrincipalKind

pytestmark = pytest.mark.unit

_SCENARIO = "scn-1"
_AT = "2027-01-01T00:00:00Z"
_FACTORY = c.PrincipalRef(principal_id="sfx-factory", actor_kind="SYSTEM")
_CSV = b"order_id,order_date,amount,currency\nA-1,2027-01-05,10.10,PLN\nA-2,2027-01-06,0.20,PLN\n"


def _field(field_id: str, field_type: str, **extra: Any) -> DomainField:
    return DomainField(field_id=field_id, meaning=field_id, field_type=field_type, **{"required": True, **extra})  # type: ignore[arg-type]


def _model(version: int = 1, *fields: DomainField) -> FamilyDomainModel:
    chosen = fields or (
        _field("order_id", "IDENTIFIER"),
        _field("ordered_on", "DATE", aliases=("order date",)),
        _field("amount", "MONEY"),
    )
    return FamilyDomainModel.sealed(
        tenant_id=TENANT,
        workspace_id=WORKSPACE,
        work_item_id=WORK_ITEM,
        scenario_id=_SCENARIO,
        artifact_id=sfx_artifact_id(_SCENARIO, DOMAIN_MODEL_KIND),
        version=version,
        created_at=_AT,
        created_by=_FACTORY,
        family_id="orders",
        entities=(DomainEntity(entity_id="order", meaning="a customer order", fields=chosen),),
    )


def _data(content: bytes = _CSV) -> DataSet:
    scope = IntakeScope(tenant_id=TENANT, workspace_id=WORKSPACE, mission_id="mission-1")
    return run(source(content, "CSV"), scope=scope).data


def _propose(model: FamilyDomainModel, data: DataSet, version: int = 1) -> SemanticMapping:
    return propose_mapping(model, data, version=version, created_at=_AT, created_by=_FACTORY)


def _approve(harness: Harness, mapping: SemanticMapping, **overrides: Any) -> c.ScenarioApprovalRef:
    arguments: dict[str, Any] = {
        "approval_kind": "SEMANTIC_MAPPING_APPROVAL",
        "artifact": mapping,
        "reviewed_digest": mapping.canonical_digest,
        "approver": evidence(),
        "principal": principal(),
        "contributors": (),
        **overrides,
    }
    arguments.setdefault("version_ref", harness.publish(mapping))
    return harness.service.approve(**arguments)


def _approved() -> tuple[Harness, FamilyDomainModel, SemanticMapping, c.ScenarioApprovalRef]:
    harness, model = Harness(), _model()
    mapping = _propose(model, _data())
    return harness, model, mapping, _approve(harness, mapping)


def _refusal(code: MappingRefusalCode, *arguments: Any, **options: Any) -> MappingRefused:
    with pytest.raises(MappingRefused) as refused:
        apply_mapping(*arguments, **options)
    assert refused.value.code is code, str(refused.value)
    return refused.value


def test_the_factory_proposes_by_name_and_alias_with_a_stated_currency() -> None:
    mapping = _propose(_model(), _data())

    assert {item.field_id: item.column for item in mapping.field_mappings} == {
        "order_id": "order_id",
        "ordered_on": "order_date",
        "amount": "amount",
    }
    money = next(item for item in mapping.field_mappings if item.field_id == "amount")
    assert (money.unit_column, money.accepted_units) == ("currency", ("PLN",))
    assert mapping.unmapped_fields == ()


def test_data_of_another_scope_gets_no_proposal() -> None:
    scope = IntakeScope(tenant_id="tenant-other", workspace_id=WORKSPACE, mission_id="mission-1")

    with pytest.raises(MappingRefused) as refused:
        _propose(_model(), run(source(_CSV, "CSV"), scope=scope).data)

    assert refused.value.code is MappingRefusalCode.MODEL_MISMATCH


def test_money_without_a_stated_currency_is_not_proposed() -> None:
    mapping = _propose(_model(), _data(b"order_id,order_date,amount\nA-1,2027-01-05,10\n"))

    assert mapping.unmapped_fields == ("order.amount",)


def test_an_approved_mapping_gives_typed_records_with_money_as_decimal() -> None:
    harness, model, mapping, approval = _approved()

    mapped = apply_mapping(_data(), mapping, model, approval=approval, approvals=harness.service)

    first = dict(mapped.entities[0][1][0].values)
    assert first["amount"] == Money(Decimal("10.10"), "PLN")
    assert first["ordered_on"] == date(2027, 1, 5)


def test_an_unapproved_mapping_is_never_used() -> None:
    harness, model, mapping, approval = _approved()
    data = _data()
    _refusal(MappingRefusalCode.UNAPPROVED, data, mapping, model, approval=None, approvals=harness.service)

    changed = _propose(model, data, version=2)
    _refusal(MappingRefusalCode.UNAPPROVED, data, changed, model, approval=approval, approvals=harness.service)
    # A view that no decision binding backs is no approval either.
    _refusal(MappingRefusalCode.UNAPPROVED, data, mapping, model, approval=approval, approvals=Harness().service)


def test_only_a_person_who_did_not_write_the_mapping_approves_it() -> None:
    mapping = _propose(_model(), _data())

    with pytest.raises(ApprovalError) as agent:
        _approve(Harness(), mapping, principal=principal(kind=PrincipalKind.AGENT))
    assert agent.value.code == "sfx.approval.not_human"

    with pytest.raises(ApprovalError) as author:
        _approve(
            Harness(members=("sfx-factory",)),
            mapping,
            approver=evidence("sfx-factory"),
            principal=principal("sfx-factory"),
        )
    assert author.value.code == "sfx.approval.self_approval"


@pytest.mark.parametrize(
    ("content", "difference"),
    [
        (b"order_id,order_date,value,currency\nA-1,2027-01-05,1,PLN\n", "column 'amount' is gone"),
        (b"order_id,order_date,amount,currency,note\nA-1,2027-01-05,1,PLN,x\n", "column 'note' is new"),
        (b"order_id,order_date,amount,currency\nA-1,2027-01-05,ten,PLN\n", "type was DECIMAL, is TEXT"),
        (b"order_id,order_date,amount,currency\nA-1,2027-01-05,1,EUR\n", "unit 'EUR' is not approved"),
        (b"order_id,order_date,amount [EUR],currency\nA-1,2027-01-05,1,PLN\n", "unit was [], is ['EUR']"),
    ],
)
def test_a_changed_source_stops_the_run_with_the_difference(content: bytes, difference: str) -> None:
    harness, model, mapping, approval = _approved()

    refused = _refusal(
        MappingRefusalCode.SCHEMA_DRIFT, _data(content), mapping, model, approval=approval, approvals=harness.service
    )

    assert any(difference in item for item in refused.differences), refused.differences


def test_another_domain_model_and_an_unmapped_required_field_are_refused() -> None:
    harness, _, mapping, approval = _approved()
    later = _model(version=2)
    _refusal(MappingRefusalCode.MODEL_MISMATCH, _data(), mapping, later, approval=approval, approvals=harness.service)

    model = _model(1, _field("order_id", "IDENTIFIER"), _field("vat_number", "TEXT"))
    incomplete = _propose(model, _data())
    harness = Harness()
    refused = _refusal(
        MappingRefusalCode.INCOMPLETE,
        _data(),
        incomplete,
        model,
        approval=_approve(harness, incomplete),
        approvals=harness.service,
    )
    assert refused.differences == ("order.vat_number",)


def test_a_value_that_does_not_fit_the_field_is_refused_with_its_place() -> None:
    model = _model(1, _field("order_id", "DATE"))
    mapping = _propose(model, _data())
    harness = Harness()

    refused = _refusal(
        MappingRefusalCode.VALUE_INVALID,
        _data(),
        mapping,
        model,
        approval=_approve(harness, mapping),
        approvals=harness.service,
    )

    assert "row 2" in str(refused)


def test_an_older_version_stays_readable() -> None:
    artifacts = open_in_memory_artifact_repositories()
    store = SfxArtifactStore(
        work_items=InMemoryWorkItemRepository(),
        artifacts=artifacts.artifact,
        versions=artifacts.version,
        publication=artifacts.publication,
        content=content_store(),
        decision_bindings=InMemoryCollaborativeDecisionBindingRepository(),
    )
    scope = SfxScope(TENANT, WORKSPACE)
    store.open_scenario(scope, work_item_id=WORK_ITEM, principal_id="user-author", at=NOW)
    first = _model()
    second = _model(2, _field("order_id", "TEXT"))
    old_mapping = _propose(first, _data())
    new_mapping = _propose(second, _data(), version=2)
    for record in (first, old_mapping, second, new_mapping):
        store.append(scope, record)

    assert store.get(scope, first.artifact_id, 1, FamilyDomainModel) == first
    assert store.get(scope, old_mapping.artifact_id, 1, SemanticMapping) == old_mapping
