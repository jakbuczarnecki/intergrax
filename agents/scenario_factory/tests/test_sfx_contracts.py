# © Artur Czarnecki. All rights reserved.

"""SFX-CON-01..17: round trip, digest determinism and rejection of invalid input."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agents.scenario_factory import contracts as c
from agents.scenario_factory.canonical import (
    CanonicalizationError,
    canonical_digest,
    canonical_json_bytes,
    parse_json_strict,
)
from agents.scenario_factory.tests.ref1_fixtures import AGENT, DIGEST, HUMAN, build, payloads

pytestmark = pytest.mark.unit

_GOLDEN_DIGESTS = {
    "sfx.business_problem_statement.v1": "4dc6636339fd179de1d9f824b9e362e5cbb4509ac19295c053b51c1a5b7720f7",
    "sfx.discovery_record.v1": "f03036588a6ae42d6b19500eac1f8758d91441bce7dba09373f747679046d7c4",
    "sfx.business_scenario_specification.v1": "29904065e71ab6c3abdd57b5e494a532c56904b7e3346fcefca5069c1342e51c",
    "sfx.capability_resolution_report.v1": "01b9974e67163ce02ec41fa6fc591517351146ddb846b8555c936fd06ce70b7e",
    "sfx.scenario_blueprint.v1": "d98c03f68e79aa7e96cc56e14a08affd915427c2a40bd566c84a6266c0ddfa41",
    "sfx.integration_setup_plan.v1": "dc4968203409dfca1366b07753d79ff7c2acbe18a2d0e116ab2d3970f36e962c",
    "sfx.scenario_test_plan.v1": "d9dd62347b9d3ae5b399282a496369fe8a3c63e038533564770b5f244ad9b0f8",
    "sfx.engineering_handoff_request.v1": "3c7b41f4591c47ce00b2bc7e941afa464115c361faf5b918e8f5d7ba9ff5a702",
    "sfx.scenario_run_report.v1": "e58709fda3476e4b001ba9430081b15900e721e3d1790009f5cde2bf5c96d968",
    "sfx.scenario_value_report.v1": "94e55d3dd91f0e5ded8bc0d066079b0809058ae7298573fff98570f453ca2fdd",
    "sfx.scenario_catalog_entry.v1": "e74f9d51d69908e28a14fee13208b787edd9278497b755581a8a3c8a88df86a7",
    "sfx.sfx_session_state.v1": "9041c875ac7644ca0c546434c0b16f1806c1cd3eabb4e17556e7f6102cd97f6c",
    "sfx.scenario_approval_ref.v1": "4c5c90ccc105f209a6d0214e190c83b975cfbbedc229ae349ce8514c281f8660",
    "sfx.scenario_lifecycle_record.v1": "3b5015b0d49f69d87f66825892b914c9439c9d4d984c19452c6a68ef57a624bc",
    "sfx.engineering_job_record.v1": "ec35d37768adf1821bb2b0188c43eedeeb828a343a4798466e3b04894488a9f9",
    "sfx.scenario_qualification_record.v1": "4df71e635c3a881b28a1cd9e3d6341a928ce12112a2ca08178676bc1b2551c53",
    "sfx.scenario_admission_dossier.v1": "21dab04a425e0ddee3cf34ffef25aeb10f795a4fdb3b9c95a3b9847d73d62be3",
}


def _ids(contract: type[c.SfxRecord]) -> str:
    return contract.__name__


def _rejected(contract: type[c.SfxRecord], **overrides: Any) -> None:
    with pytest.raises(ValidationError):
        build(contract, **overrides)


def test_every_contract_has_a_fixture_and_a_unique_schema_id() -> None:
    assert set(payloads()) == set(c.CONTRACTS)
    assert len(c.CONTRACTS_BY_SCHEMA_ID) == len(c.CONTRACTS) == 17


@pytest.mark.parametrize("contract", c.CONTRACTS, ids=_ids)
def test_json_and_canonical_round_trip(contract: type[c.SfxRecord]) -> None:
    record = build(contract)

    from_json = contract.model_validate_json(record.model_dump_json())
    stored = parse_json_strict(canonical_json_bytes(record))
    from_canonical = contract.model_validate({**stored, "canonical_digest": record.canonical_digest})

    assert from_json == record == from_canonical
    assert canonical_json_bytes(from_json) == canonical_json_bytes(record)
    assert from_canonical.verify_digest() is from_canonical


@pytest.mark.parametrize("contract", c.CONTRACTS, ids=_ids)
def test_digest_is_pinned_and_independent_of_member_order(contract: type[c.SfxRecord]) -> None:
    record = build(contract)
    reordered = dict(reversed(list(record.model_dump(mode="json").items())))

    assert record.canonical_digest == "sha256:" + _GOLDEN_DIGESTS[contract.SCHEMA_ID]
    assert canonical_digest(reordered) == record.canonical_digest
    assert canonical_digest(record) == record.canonical_digest


@pytest.mark.parametrize("contract", c.CONTRACTS, ids=_ids)
def test_invalid_input_is_rejected(contract: type[c.SfxRecord]) -> None:
    record = build(contract)
    data = record.model_dump(mode="json")

    for invalid in (
        {**data, "unexpected": 1},
        {**data, "tenant_id": 7},
        {**data, "tenant_id": " leading-space"},
        {**data, "schema_version": "sfx.other.v1"},
        {**data, "canonical_digest": "sha256:ABC"},
        {key: value for key, value in data.items() if key != "schema_version"},
    ):
        with pytest.raises(ValidationError):
            contract.model_validate(invalid)
    with pytest.raises(ValidationError):
        record.tenant_id = "other"  # type: ignore[misc]


@pytest.mark.parametrize("contract", c.CONTRACTS, ids=_ids)
def test_tampered_content_fails_closed(contract: type[c.SfxRecord]) -> None:
    tampered = build(contract).model_copy(update={"tenant_id": "tenant-other"})

    with pytest.raises(CanonicalizationError) as raised:
        tampered.verify_digest()

    assert raised.value.code == "sfx.canonical.digest_mismatch"


def test_nfd_and_nfc_input_give_one_digest() -> None:
    composed = build(c.BusinessProblemStatement, domain="\u017c\u00f3\u0142w")
    decomposed = build(c.BusinessProblemStatement, domain="z\u0307o\u0301\u0142w")

    assert composed == decomposed


def test_lone_surrogate_is_rejected() -> None:
    _rejected(c.BusinessProblemStatement, domain="\ud800")


def test_timestamps_are_normalized_to_utc_microseconds() -> None:
    record = build(c.BusinessProblemStatement, created_at="2026-01-15T10:30:00+01:00")

    assert record.created_at == "2026-01-15T09:30:00.000000Z"
    _rejected(c.BusinessProblemStatement, created_at="2026-01-15T09:30:00")


def test_integers_are_bounded_and_floats_rejected() -> None:
    build(c.DiscoveryRecord, completeness_bp=8750)
    build(c.BusinessProblemStatement, version=2**53 - 1)
    _rejected(c.DiscoveryRecord, completeness_bp=87.5)
    _rejected(c.BusinessProblemStatement, version=2**53)


def test_set_arrays_ignore_order_and_reject_duplicates() -> None:
    first = {"binding_id": "b-1", "requirement_id": "r-1", "capability_id": "c-1"}
    second = {"binding_id": "b-2", "requirement_id": "r-2", "capability_id": "c-2"}
    rows = [{**row, "resolution": "REUSE_AS_IS", "configuration_ref": None} for row in (first, second)]

    forward = build(c.ScenarioBlueprint, capability_bindings=rows)
    backward = build(c.ScenarioBlueprint, capability_bindings=rows[::-1])

    assert forward == backward
    _rejected(c.ScenarioBlueprint, capability_bindings=[rows[0], rows[0]])
    _rejected(c.ScenarioBlueprint, capability_bindings=[])


def test_secrets_and_live_vendor_rules() -> None:
    integration = payloads()[c.IntegrationSetupPlan]["integrations"][0]

    for change in (
        {"settings": {"api_key": "x"}},
        {"settings": {"db_pwd": "x"}},
        {"settings": {"mail_passwd": "x"}},
        {"settings": {"ratio": 0.5}},
        {"kind": "LIVE_VENDOR", "prod_q_required": False},
        {"network_egress": {"mode": "DENY_ALL", "allowlist": ["example.test"]}},
    ):
        _rejected(c.IntegrationSetupPlan, integrations=[{**integration, **change}])


def test_resolution_report_counts_unresolved_rows() -> None:
    _rejected(c.CapabilityResolutionReport, unresolved_count=0)


def test_handoff_intent_draft_follows_mode() -> None:
    _rejected(c.EngineeringHandoffRequest, sef_intent_draft=None)
    _rejected(c.EngineeringHandoffRequest, mode="DETERMINISTIC_SCAFFOLD")
    _rejected(c.EngineeringHandoffRequest, blueprint_digest="sha256:" + "c" * 64)


def test_job_references_follow_mode() -> None:
    sef_job = {"job_id": "j-1", "intent_id": "i-1", "execution_record_digest": None}

    _rejected(c.EngineeringJobRecord, sef_job_ref=sef_job)
    _rejected(c.EngineeringJobRecord, mode="AGENTIC_ENGINEERING")


def test_gated_transition_needs_human_decision() -> None:
    gated = {"from": "BLUEPRINTED", "to": "APPROVED", "decision_binding_ref": "binding-1"}

    build(c.ScenarioLifecycleRecord, **gated)
    _rejected(c.ScenarioLifecycleRecord, **{**gated, "decision_binding_ref": None})
    _rejected(c.ScenarioLifecycleRecord, **gated, actor=AGENT)
    build(c.ScenarioLifecycleRecord, **{"from": "BUILDING", "to": "APPROVED"}, actor=AGENT)


def test_lifecycle_rejects_unknown_transition_and_sequence_gap() -> None:
    _rejected(c.ScenarioLifecycleRecord, **{"from": "DRAFT", "to": "APPROVED"})
    _rejected(c.ScenarioLifecycleRecord, sequence=2)
    _rejected(c.ScenarioLifecycleRecord, event_kind="ARTIFACT_REVISION")
    subject = {
        "schema_id": "sfx.scenario_blueprint.v1",
        "artifact_id": "bp-1",
        "version": 2,
        "canonical_digest": DIGEST,
    }
    build(
        c.ScenarioLifecycleRecord,
        event_kind="ARTIFACT_REVISION",
        subject_artifact_ref=subject,
        **{"from": "DRAFT", "to": "DRAFT"},
    )


def test_approval_needs_a_human_approver() -> None:
    _rejected(c.ScenarioApprovalRef, approver=AGENT)
    assert c.APPROVER_ACTOR_KIND == "HUMAN"
    assert c.SELF_APPROVAL_ALLOWED is False


def test_certification_needs_an_independent_verifier() -> None:
    _rejected(c.ScenarioQualificationRecord, verifier=None)
    _rejected(c.ScenarioQualificationRecord, verifier=AGENT)
    _rejected(c.ScenarioQualificationRecord, implementer=HUMAN)
    _rejected(c.ScenarioQualificationRecord, certifies_production=True)


def test_dossier_is_never_an_admission() -> None:
    _rejected(c.ScenarioAdmissionDossier, is_admission=True)


def test_specification_requires_measurable_acceptance() -> None:
    _rejected(c.BusinessScenarioSpecification, acceptance_criteria=[])
    _rejected(
        c.BusinessScenarioSpecification,
        acceptance_criteria=[{"criterion_id": "a", "statement": "b"}],
    )
