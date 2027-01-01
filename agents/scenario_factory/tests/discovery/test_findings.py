# © Artur Czarnecki. All rights reserved.

"""SFP-S8-02: every stated loss can be checked, and is counted once."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from agents.scenario_factory.discovery.errors import DiscoveryError
from agents.scenario_factory.discovery.finding_report import DiagnosticFindingsReport, render_findings_report
from agents.scenario_factory.discovery.finding_service import FindingDraft
from agents.scenario_factory.discovery.findings import DiagnosticFinding, Loss
from agents.scenario_factory.persistence import SfxScopeViolation
from agents.scenario_factory.persistence.scope import DIAGNOSTIC_FINDING_KIND, RESERVED_KINDS
from agents.scenario_factory.proof_level import ProofLevelRefused, require_proven
from agents.scenario_factory.tests.discovery.finding_support import (
    BANK_LAYOUT,
    ERP,
    ERP_LAYOUT,
    RUN_ID,
    World,
    add_run,
    build_world,
    draft,
    overcharge,
    ref,
    term,
)
from agents.scenario_factory.tests.persistence.support import OTHER_TENANT, SCENARIO, SCOPE
from pydantic import ValidationError

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> World:
    return build_world(tmp_path)


def refused(world: World, item: FindingDraft, code: str, run_id: str = RUN_ID) -> str:
    with pytest.raises(DiscoveryError) as caught:
        world.record(item, run_id=run_id)
    assert caught.value.code == f"sfx.finding.{code}"
    assert world.service.findings(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID) == ()
    return str(caught.value)


def report(world: World) -> DiagnosticFindingsReport:
    return world.service.report(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID)


def totals(found: DiagnosticFindingsReport) -> dict[str, str]:
    return {item.currency: item.amount for item in found.totals}


# 1. Every amount is recomputed by the factory from the referenced records.


def test_the_amount_is_recomputed_exactly(world: World) -> None:
    item = draft("f1", "15.3", {"l1": overcharge("E1"), "l2": overcharge("E2")})

    finding = world.record(item)

    assert finding.standing == "FACT"
    assert finding.loss is not None and finding.loss.amount == "15.3"
    assert totals(report(world)) == {"EUR": "15.3"}


def test_a_difference_of_one_cent_is_refused(world: World) -> None:
    message = refused(world, draft("f1", "15.31", {"l1": overcharge("E1"), "l2": overcharge("E2")}), "amount_mismatch")

    assert "states 15.31 EUR and the records give 15.3;" in message


def test_a_missing_record_is_refused(world: World) -> None:
    gone = ref("erp", "E1").model_copy(update={"record_key": "E77"})
    item = draft("f1", "15", {"l1": (term("erp", "E77", "qty", "price"),)}, refs=(gone,))

    refused(world, item, "record_missing")


def test_a_changed_record_is_refused(world: World) -> None:
    changed = ref("erp", "E1", {"erp": ERP.replace("E1,INV-100,10,", "E1,INV-100,11,").encode()})
    item = draft("f1", "15", {"l1": overcharge("E1")}, refs=(changed,))

    refused(world, item, "record_changed")


def test_a_source_changed_after_the_run_is_refused(world: World) -> None:
    world.fixtures.content["erp"] = ERP.replace("12.50", "13.50").encode()

    refused(world, draft("f1", "15", {"l1": overcharge("E1")}), "source_changed")


def test_a_report_refuses_a_finding_whose_source_changed_later(world: World) -> None:
    world.record(draft("f1", "15", {"l1": overcharge("E1")}))
    world.fixtures.content["erp"] = ERP.replace("12.50", "13.50").encode()

    with pytest.raises(DiscoveryError) as caught:
        report(world)
    assert caught.value.code == "sfx.finding.source_changed"


def test_a_record_of_a_source_the_run_did_not_receive_is_refused(world: World) -> None:
    other = ref("erp", "E1").model_copy(update={"source": "other"})
    layout = ERP_LAYOUT.model_copy(update={"source": "other"})
    item = draft("f1", "15", {"l1": (term("other", "E1", "qty", "price"),)}, refs=(other,), layouts=(layout,))

    refused(world, item, "outside_run")


@pytest.mark.parametrize(
    ("item", "code"),
    [
        (lambda: draft("f1", "1", {"l1": (term("erp", "E6", "qty", "price"),)}), "not_a_number"),
        (lambda: draft("f1", "75", {"l1": (term("bank", "B3", "amount"),)}), "no_currency"),
        (lambda: draft("f1", "80", {"l1": (term("erp", "E5", "qty", "price"),)}), "currency_mismatch"),
        (
            lambda: draft("f1", "1", {"l1": (term("erp", "E1", "qty", "price"), term("erp", "E5", "qty", "price"))}),
            "currency_mismatch",
        ),
        (lambda: draft("f1", "1", {"l1": (term("erp", "E1", "nothing"),)}), "column_missing"),
        (
            lambda: draft(
                "f1",
                "1",
                {"l1": (term("erp", "E1", "qty", "agreed_price"), term("erp", "E2", "qty", "price", sign="MINUS"))},
            ),
            "no_loss",
        ),
    ],
)
def test_data_that_cannot_give_the_amount_is_refused(world: World, item: Callable[[], FindingDraft], code: str) -> None:
    refused(world, item(), code)


def test_currencies_are_totalled_apart(world: World) -> None:
    world.record(draft("f1", "15", {"l1": overcharge("E1")}))
    world.record(draft("f2", "20", {"l1": overcharge("E5")}, currency="USD"))

    assert totals(report(world)) == {"EUR": "15", "USD": "20"}


def test_large_and_small_decimals_are_not_rounded(tmp_path: Path) -> None:
    body = "line_id,invoice_no,qty,price,currency\nE1,INV-1,3,123456789012345678901234567.000000000000000001,EUR\n"
    content = {"erp": body.encode()}
    world = build_world(tmp_path, content=content)
    stored = (ref("erp", "E1", content),)
    terms = {"l1": (term("erp", "E1", "qty", "price"),)}

    refused(world, draft("f1", "370370367037037036703703701", terms, refs=stored), "amount_mismatch")
    world.record(draft("f1", "370370367037037036703703701.000000000000000003", terms, refs=stored))

    assert totals(report(world)) == {"EUR": "370370367037037036703703701.000000000000000003"}


def test_more_places_than_an_amount_can_state_are_refused(tmp_path: Path) -> None:
    body = "line_id,invoice_no,qty,price,currency\nE1,INV-1,0.000000000000001,0.000000000000001,EUR\n"
    content = {"erp": body.encode()}
    world = build_world(tmp_path, content=content)
    item = draft("f1", "1", {"l1": (term("erp", "E1", "qty", "price"),)}, refs=(ref("erp", "E1", content),))

    refused(world, item, "too_precise")


def test_only_a_passed_diagnostic_run_produces_findings(tmp_path: Path) -> None:
    item = draft("f1", "15", {"l1": overcharge("E1")})

    refused(build_world(tmp_path / "a", scenario_type=None), item, "not_diagnostic")
    refused(build_world(tmp_path / "b", verdict="FAILED"), item, "run_not_passed")
    refused(build_world(tmp_path / "c"), item, "no_run", run_id="never-ran")


def test_another_tenant_sees_no_run(world: World) -> None:
    with pytest.raises(DiscoveryError) as caught:
        world.service.report(OTHER_TENANT, scenario_id=SCENARIO, run_id=RUN_ID)

    assert caught.value.code == "sfx.finding.no_run"


def test_findings_are_written_only_by_their_service(world: World) -> None:
    finding = world.record(draft("f1", "15", {"l1": overcharge("E1")}))

    assert DIAGNOSTIC_FINDING_KIND in RESERVED_KINDS
    with pytest.raises(SfxScopeViolation):
        world.backend.records.append(SCOPE, finding)


# 2. Without evidence there is only a hypothesis, and it has no amount.


def test_the_contract_allows_no_amount_without_evidence(world: World) -> None:
    fact = world.record(draft("f1", "15", {"l1": overcharge("E1")})).model_dump(exclude={"canonical_digest"})

    for broken in ({"standing": "HYPOTHESIS"}, {"loss": None}, {"record_refs": ()}):
        with pytest.raises(ValidationError):
            DiagnosticFinding.sealed(**{**fact, **broken})
    with pytest.raises(ValidationError):
        Loss(amount="15", currency="EUR", lines=())


def test_a_hypothesis_is_listed_and_never_added(world: World) -> None:
    world.record(draft("f1", "15", {"l1": overcharge("E1")}))
    guess = FindingDraft(finding_id="h1", statement="Discounts seem lost", confidence="LOW", owner="role:sales")

    stored = world.record(guess)
    found = report(world)

    assert stored.standing == "HYPOTHESIS" and stored.loss is None
    assert [item.finding_id for item in found.findings] == ["f1", "h1"]
    assert {line.finding_id for line in found.lines} == {"f1"}
    assert totals(found) == {"EUR": "15"}
    assert "Hypothesis (no amount) h1" in render_findings_report(found)


def test_records_a_hypothesis_names_are_checked_too(world: World) -> None:
    changed = ref("erp", "E1").model_copy(update={"record_key": "E77"})
    guess = FindingDraft(
        finding_id="h1",
        statement="Maybe",
        confidence="LOW",
        owner="role:sales",
        layouts=(ERP_LAYOUT,),
        record_refs=(changed,),
    )

    refused(world, guess, "record_missing")


# Masking, versions, proof level.


def test_record_values_in_a_statement_are_masked(world: World) -> None:
    text = "Invoice INV-100 of jan.kowalski@example.com was 12.50"
    finding = world.record(draft("f1", "15", {"l1": overcharge("E1")}, statement=text))

    for value in ("INV-100", "example.com", "12.50"):
        assert value not in finding.statement
        assert value not in render_findings_report(report(world))


def test_a_personal_key_column_is_refused(world: World) -> None:
    layout = BANK_LAYOUT.model_copy(update={"key_column": "name"})
    anna = ref("bank", "B1").model_copy(update={"record_key": "Anna"})
    item = draft("f1", "500", {"l1": (term("bank", "Anna", "amount"),)}, refs=(anna,), layouts=(layout,))

    refused(world, item, "personal_key")


def test_the_same_content_is_one_version(world: World) -> None:
    item = draft("f1", "15", {"l1": overcharge("E1")})

    first = world.record(item)

    assert world.record(item, minute=9) == first
    assert world.record(replace(item, confidence="LOW"), minute=10).version == 2


def test_findings_of_another_run_are_not_in_the_report(world: World) -> None:
    add_run(world.backend, run_id="diagnostic-run-2", plan_id="sfx:ref1:test-plan-2")
    world.record(draft("f1", "15", {"l1": overcharge("E1")}), run_id="diagnostic-run-2")

    assert report(world).findings == ()


def test_the_report_claims_no_value_and_cannot_claim_more_than_technical(world: World) -> None:
    world.record(draft("f1", "15", {"l1": overcharge("E1")}))
    found = report(world)
    document = found.model_dump(mode="json")

    assert found.proof_level == "TECHNICAL" and found.environment_class == "LAB"
    assert "neither a value estimate nor realized value" in render_findings_report(found)
    require_proven(found.SCHEMA_ID, document)
    for broken in ({"proof_level": "REALIZED_VALUE"}, {"proof_level": "VALUE_ESTIMATE"}, {"evidence_refs": []}):
        with pytest.raises(ProofLevelRefused):
            require_proven(found.SCHEMA_ID, {**document, **broken})
