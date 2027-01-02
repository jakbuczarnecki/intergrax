# © Artur Czarnecki. All rights reserved.

"""SFP-S16-03: one definition per shared object, conflicts decided by a person, nothing without a need."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.human_approver import HumanApproverAuthMode

from agents.scenario_factory.blueprint import ApprovalError
from agents.scenario_factory.customer_model import CustomerDomainModel, CustomerModelRefused, CustomerModelService
from agents.scenario_factory.persistence import SfxScopeViolation
from agents.scenario_factory.register import live_scenarios
from agents.scenario_factory.tests.blueprint.support import evidence, principal
from agents.scenario_factory.tests.customer_model.support import AUTHOR, GROSS, NET, ORDER_ID, Models
from agents.scenario_factory.tests.register.support import AT, FOREIGN, SCOPE

pytestmark = pytest.mark.unit


@pytest.fixture
def models(tmp_path: Path) -> Iterator[Models]:
    built = Models(tmp_path)
    yield built
    built.close()


def _refused(code: str, action: Any, *arguments: Any, **options: Any) -> CustomerModelRefused:
    with pytest.raises(CustomerModelRefused) as refused:
        action(*arguments, **options)
    assert refused.value.code == code, str(refused.value)
    return refused.value


def _conflict(models: Models) -> None:
    models.contribute("scn-a", ORDER_ID, GROSS)
    models.contribute("scn-b", ORDER_ID, NET)


def test_two_scenarios_use_one_definition_of_a_shared_object(models: Models) -> None:
    models.contribute("scn-a", ORDER_ID, GROSS)
    model = models.contribute("scn-b", ("order_id", "the  number of the order", "IDENTIFIER", None))

    key = next(item for item in model.terms if item.term_id == "order.order_id")

    assert len(key.definitions) == 1 and key.is_key
    assert [need.scenario_id for need in key.needs] == ["scn-a", "scn-b"]
    definition = models.service.definition_of(SCOPE, "order.order_id")
    for scenario_id in ("scn-a", "scn-b"):
        assert ("order.order_id", definition) in models.service.definitions_for(SCOPE, scenario_id)


def test_nothing_enters_without_a_scenario_that_needs_it(models: Models) -> None:
    first = models.contribute("scn-a", ORDER_ID, GROSS, unmapped=("customer_note",))

    assert [item.term_id for item in first.terms] == ["order.amount", "order.order_id"]
    smaller = models.contribute("scn-a", ORDER_ID)

    assert [item.term_id for item in smaller.terms] == ["order.order_id"]
    _refused("sfx.customer_model.unknown_term", models.service.definition_of, SCOPE, "order.amount")
    _refused("sfx.customer_model.not_contributed", models.service.definitions_for, SCOPE, "scn-z")


@pytest.mark.parametrize(
    "other",
    [NET, ("amount", "the gross amount", "MONEY", "EUR"), ("amount", "the gross amount", "DECIMAL", "PLN")],
)
def test_a_different_meaning_type_or_unit_is_an_open_conflict(models: Models, other: Any) -> None:
    models.contribute("scn-a", ORDER_ID, GROSS)
    models.contribute("scn-b", other)

    (conflict,) = models.service.conflicts(SCOPE)

    assert conflict.term_id == "order.amount" and len(conflict.definitions) == 2
    assert [need.scenario_id for need in conflict.needs] == ["scn-a", "scn-b"]
    _refused("sfx.customer_model.conflict_open", models.service.definition_of, SCOPE, "order.amount")
    for scenario_id in ("scn-a", "scn-b"):
        _refused("sfx.customer_model.conflict_open", models.service.definitions_for, SCOPE, scenario_id)


def test_a_person_decides_with_a_reason_and_both_get_that_definition(models: Models) -> None:
    _conflict(models)

    decided = models.decide("order.amount", "the net amount")

    term = next(item for item in decided.terms if item.term_id == "order.amount")
    assert term.decision is not None and term.decision.reason == "finance reports use it"
    assert models.service.conflicts(SCOPE) == ()
    assert models.service.definition_of(SCOPE, "order.amount").meaning == "the net amount"


def test_who_may_not_decide(models: Models) -> None:
    _conflict(models)

    _refused("sfx.customer_model.no_reason", models.decide, "order.amount", "the net amount", reason="  ")
    with pytest.raises(ApprovalError) as machine:
        models.decide("order.amount", "the net amount", approver=evidence(auth_mode=HumanApproverAuthMode.API_KEY))
    with pytest.raises(ApprovalError) as author:
        models.decide(
            "order.amount",
            "the net amount",
            approver=evidence(AUTHOR.principal_id),
            principal=principal(AUTHOR.principal_id),
        )

    assert machine.value.code == "sfx.approval.not_attributable"
    assert author.value.code == "sfx.approval.self_approval"
    assert len(models.service.conflicts(SCOPE)) == 1


def test_only_the_reviewed_version_and_an_open_conflict_are_decided(models: Models) -> None:
    _conflict(models)
    before = models.service.current(SCOPE)
    assert before is not None
    models.contribute("scn-c", ORDER_ID)

    _refused(
        "sfx.customer_model.stale_model",
        models.decide,
        "order.amount",
        "the net amount",
        model_ref=before.artifact_ref(),
    )
    _refused("sfx.customer_model.no_conflict", models.decide, "order.order_id", "the number of the order")
    _refused(
        "sfx.customer_model.unknown_definition",
        models.decide,
        "order.amount",
        "the net amount",
        definition_digest="sha256:" + "0" * 64,
    )


def test_a_later_scenario_that_means_otherwise_reopens_the_conflict(models: Models) -> None:
    _conflict(models)
    models.decide("order.amount", "the net amount")

    models.contribute("scn-c", NET)
    assert models.service.conflicts(SCOPE) == ()
    models.contribute("scn-d", GROSS)

    assert [item.term_id for item in models.service.conflicts(SCOPE)] == ["order.amount"]


def test_a_decision_without_its_binding_is_not_used(models: Models) -> None:
    _conflict(models)
    models.decide("order.amount", "the net amount")
    service = models.without_bindings()

    with pytest.raises(ApprovalError) as refused:
        service.definition_of(SCOPE, "order.amount")

    assert refused.value.code == "sfx.approval.no_binding"


def test_only_an_approved_mapping_of_this_customer_enters(models: Models) -> None:
    approved, _ = models.mapping("scn-a", ORDER_ID)
    approval = models.approval(approved)
    newer, model = models.mapping("scn-a", ORDER_ID, GROSS)
    arguments: dict[str, Any] = {"scenario_id": "scn-a", "domain_model": model, "actor": AUTHOR, "at": AT}

    with pytest.raises(ApprovalError):
        models.service.contribute(SCOPE, mapping=newer, approval=approval, **arguments)
    foreign, foreign_model = models.mapping("scn-f", ORDER_ID, scope=FOREIGN)
    _refused(
        "sfx.customer_model.unknown_scenario",
        models.service.contribute,
        SCOPE,
        scenario_id="scn-f",
        mapping=foreign,
        domain_model=foreign_model,
        approval=approval,
        actor=AUTHOR,
        at=AT,
    )
    assert models.service.current(SCOPE) is None


def test_the_model_grows_in_versions_and_is_not_a_scenario(models: Models) -> None:
    first = models.contribute("scn-a", ORDER_ID)
    second = models.contribute("scn-b", ORDER_ID, GROSS)

    assert (first.version, second.version) == (1, 2)
    assert models.records.history(SCOPE, second.artifact_id, CustomerDomainModel)[0] == first
    assert live_scenarios(models.records, SCOPE) == ("scn-a", "scn-b")
    assert CustomerModelService(records=models.records, approvals=models.approvals).current(FOREIGN) is None
    with pytest.raises(SfxScopeViolation):
        models.records.append(SCOPE, second)
