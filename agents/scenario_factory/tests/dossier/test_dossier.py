# © Artur Czarnecki. All rights reserved.

"""Dossier completeness, each missing part, tampering, export approval and tenant isolation."""

from __future__ import annotations

from typing import Any

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import ApprovalError, ScenarioApprovalService
from agents.scenario_factory.dossier import (
    NOT_ADMISSION_STATEMENT,
    DossierAssembler,
    DossierAssembly,
    DossierError,
    DossierExportService,
    DossierRequest,
)
from agents.scenario_factory.intake.masking import Masker, masking
from agents.scenario_factory.tests.blueprint.support import APPROVER, evidence, principal
from agents.scenario_factory.tests.catalog.support import (
    ACTOR,
    FOREIGN,
    RUN,
    SCENARIO,
    SCOPE,
    Chain,
    World,
    later,
)
from agents.scenario_factory.tests.ref1_fixtures import build


def request(chain: Chain, **overrides: Any) -> DossierRequest:
    fields: dict[str, Any] = {
        "tenant_id": SCOPE.tenant_id,
        "workspace_id": SCOPE.workspace_id,
        "scenario_id": SCENARIO,
        "engineering_job_ref": chain.ref("job"),
        "integration_plan_ref": chain.ref("plan"),
        "qualification_record_refs": (chain.ref("qualification"),),
        "mission_id": RUN[0],
        "candidate_id": RUN[1],
        "run_id": RUN[2],
        "report_refs": (),
        "adversarial_result_refs": (),
    }
    fields.update(overrides)
    return DossierRequest.sealed(**fields)


def mission(world: World, champion: str | None = None) -> None:
    from agents.scenario_factory.persistence import MissionRecord, MissionStore

    record = MissionRecord.sealed(
        tenant_id=SCOPE.tenant_id,
        workspace_id=SCOPE.workspace_id,
        scenario_id=SCENARIO,
        mission_id=RUN[0],
        lifecycle_phase="DRAFT",
        execution_mode="MANUAL",
        champion_candidate_id=champion,
        created_at="2026-01-20T00:00:00.000000Z",
        created_by="user-author",
    )
    MissionStore(world.records).append_mission(SCOPE, record, work_item_id="wi-1", expected_version=0)


def assembled(world: World, chain: Chain, **overrides: Any) -> DossierAssembly:
    return DossierAssembler(world.records).assemble(request(chain, **overrides), actor=ACTOR, at=later(5))


def complete(world: World | None = None, **chain_options: Any) -> tuple[World, Chain, c.ScenarioAdmissionDossier]:
    world = world or World()
    chain = world.chain(**chain_options)
    mission(world)
    result = assembled(world, chain)
    assert result.complete, result.missing
    assert result.dossier is not None
    return world, chain, result.dossier


def test_a_complete_dossier_is_not_an_admission_and_names_what_is_absent() -> None:
    _, chain, dossier = complete()
    assert dossier.is_admission is False and dossier.admission_owner_ref is None
    assert NOT_ADMISSION_STATEMENT in dossier.known_limitations
    assert any("Adversarial" in item for item in dossier.known_limitations)
    assert chain.ref("blueprint") in dossier.canonical_artifacts
    assert [item.prod_q_status for item in dossier.required_integrations_for_prod_q] == ["NOT_QUALIFIED"]
    assert {item.status for item in dossier.security_gate_results} == {"PASS"}


def _run_report(world: World, chain: Chain, artifact: str = "run-report-1", **overrides: Any) -> c.ScenarioRunReport:
    fields = {"artifact_id": f"sfx:{SCENARIO}:{artifact}", "package": chain.records["job"].output.package, **overrides}
    record = build(c.ScenarioRunReport, **fields)
    world.put(record)
    return record


def _with_reports(world: World, chain: Chain, *records: c.SfxArtifactRecord) -> DossierAssembly:
    mission(world)
    return assembled(world, chain, report_refs=tuple(record.artifact_ref() for record in records))


def test_the_reports_of_the_exported_package_are_included() -> None:
    world = World()
    chain = world.chain()
    run = _run_report(world, chain)
    value = build(
        c.ScenarioValueReport, artifact_id=f"sfx:{SCENARIO}:value-report-1", run_report_refs=[run.artifact_ref()]
    )
    world.put(value)

    dossier = _with_reports(world, chain, value).dossier

    assert dossier is not None
    assert all(ref in dossier.canonical_artifacts for ref in (run.artifact_ref(), value.artifact_ref()))
    assert not any("reports are not included" in item for item in dossier.known_limitations)
    assert any("estimate, not a measured result" in item for item in dossier.known_limitations)


def test_a_run_that_did_not_pass_is_stated_as_a_limitation() -> None:
    world = World()
    chain = world.chain()
    failed = [{"test_id": "t-duplicate", "status": "FAIL", "evidence_ref": None}]

    dossier = _with_reports(world, chain, _run_report(world, chain, outcome="PARTIAL", test_results=failed)).dossier

    assert dossier is not None
    stated = [item for item in dossier.known_limitations if "did not pass completely" in item]
    assert len(stated) == 1 and "PARTIAL" in stated[0] and "1 of 1 tests" in stated[0]


def test_another_record_does_not_stand_for_a_scenario_report() -> None:
    world = World()
    chain = world.chain()

    result = _with_reports(world, chain, chain.records["blueprint"])

    assert result.dossier is None
    assert {item.part for item in result.missing} == {"scenario_report"}


def test_the_run_report_of_another_package_is_refused() -> None:
    world = World()
    chain = world.chain()
    other = chain.records["job"].output.package.model_copy(update={"package_checksum": "sha256:" + "1" * 64})

    result = _with_reports(world, chain, _run_report(world, chain, package=other))

    assert result.dossier is None
    assert [item.reason for item in result.missing] == ["the run report is of another package"]


@pytest.mark.parametrize("name", ["blueprint", "qualification"])
def test_no_record_is_accepted_as_adversarial_test_results(name: str) -> None:
    world = World()
    chain = world.chain()
    mission(world)

    result = assembled(world, chain, adversarial_result_refs=(chain.ref(name),))

    assert result.dossier is None
    assert {item.part for item in result.missing} == {"adversarial_result"}


def test_reassembly_of_unchanged_records_keeps_the_version() -> None:
    world, chain, dossier = complete()
    assert assembled(world, chain).dossier == dossier


@pytest.mark.parametrize(
    ("chain_options", "overrides", "part"),
    [
        ({"bundle": None}, {}, "engineering_evidence_bundle"),
        ({"gates_pass": False}, {}, "security_gate_results"),
        ({"verdict": "FAIL"}, {}, "evaluation_verdict"),
        ({"certified": False}, {}, "sandbox_certification"),
        ({}, {"engineering_job_ref": None}, "engineering_job"),
        ({}, {"integration_plan_ref": None}, "integration_plan"),
        ({}, {"qualification_record_refs": ()}, "qualification_record"),
        ({}, {"run_id": None}, "evaluation_verdict"),
    ],
)
def test_each_missing_part_refuses_completeness(
    chain_options: dict[str, Any], overrides: dict[str, Any], part: str
) -> None:
    world = World()
    chain = world.chain(**chain_options)
    mission(world)
    result = assembled(world, chain, **overrides)
    assert result.dossier is None and not result.complete
    assert part in {item.part for item in result.missing}


def test_a_part_below_a_superseded_one_is_named_as_not_checked() -> None:
    world = World()
    chain = world.chain()
    mission(world)
    content = chain.records["spec"].model_dump(exclude={"canonical_digest"})
    newer = {**content, "version": 2, "created_at": "2026-02-01T00:00:00.000000Z"}
    world.records.append(SCOPE, c.BusinessScenarioSpecification.sealed(**newer))

    reasons = {item.part: item.reason for item in assembled(world, chain).missing}

    assert reasons == {
        "specification": "superseded by a newer version",
        "discovery_record": "not checked, because the part that names it is missing: specification",
        "problem_statement": "not checked, because the part that names it is missing: discovery_record",
    }


def test_a_candidate_other_than_the_champion_is_not_exported() -> None:
    world = World()
    chain = world.chain()
    mission(world, champion="cand-2")
    assert "champion" in {item.part for item in assembled(world, chain).missing}


def test_a_tampered_digest_is_refused() -> None:
    world = World()
    chain = world.chain()
    mission(world)
    forged = chain.ref("job").model_copy(update={"canonical_digest": "sha256:" + "0" * 64})
    with pytest.raises(DossierError, match="integrity"):
        assembled(world, chain, engineering_job_ref=forged)


def test_another_tenant_gets_no_dossier() -> None:
    world, chain, _ = complete()
    result = assembled(world, chain, tenant_id=FOREIGN.tenant_id)
    assert result.dossier is None


def service(world: World) -> tuple[DossierExportService, ScenarioApprovalService]:
    return DossierExportService(world.records, world.harness.service), world.harness.service


def approve(exports: DossierExportService, dossier: c.ScenarioAdmissionDossier, **overrides: Any):
    arguments: dict[str, Any] = {
        "scenario_id": SCENARIO,
        "dossier_ref": dossier.artifact_ref(),
        "reviewed_digest": dossier.canonical_digest,
        "approver": evidence(),
        "principal": principal(),
        **overrides,
    }
    return exports.approve_export(SCOPE, **arguments)


def test_export_takes_its_own_human_decision_bound_to_the_digest() -> None:
    world, _, dossier = complete()
    exports, _ = service(world)
    approval = approve(exports, dossier)
    assert approval.approval_kind == "DOSSIER_EXPORT"
    assert approval.approved_artifact_digest == dossier.canonical_digest
    exported = exports.export(SCOPE, scenario_id=SCENARIO, dossier_ref=dossier.artifact_ref(), approval=approval)
    assert exported.content


def test_an_approval_of_another_kind_or_digest_is_refused() -> None:
    world, _, dossier = complete()
    exports, _ = service(world)
    approval = approve(exports, dossier)
    for forged in (
        c.ScenarioApprovalRef.sealed(
            **{
                **approval.model_dump(exclude={"canonical_digest"}),
                "approval_kind": "SANDBOX_CERTIFICATION",
            }
        ),
        c.ScenarioApprovalRef.sealed(
            **{**approval.model_dump(exclude={"canonical_digest"}), "approved_artifact_digest": "sha256:" + "1" * 64}
        ),
        c.ScenarioApprovalRef.sealed(
            **{**approval.model_dump(exclude={"canonical_digest"}), "binding_id": "binding-unknown"}
        ),
    ):
        with pytest.raises(ApprovalError):
            exports.export(SCOPE, scenario_id=SCENARIO, dossier_ref=dossier.artifact_ref(), approval=forged)


@pytest.mark.parametrize("author", ["user-operator", "user-requester"])
def test_authors_of_the_dossier_cannot_approve_it(author: str) -> None:
    world, _, dossier = complete()
    exports, _ = service(world)
    with pytest.raises(ApprovalError, match="self-approval"):
        approve(exports, dossier, approver=evidence(author), principal=principal(author))
    assert author != APPROVER


@pytest.mark.parametrize(
    "written",
    [
        {"authors": {"problem": APPROVER}},
        {"authors": {"spec": APPROVER}},
        {"first_spec_author": APPROVER},
        {"authors": {"resolution": APPROVER}},
        {"authors": {"blueprint": APPROVER}},
        {"authors": {"plan": APPROVER}},
        {"authors": {"test_plan": APPROVER}},
    ],
)
def test_who_wrote_any_exported_record_cannot_approve_the_export(written: dict[str, Any]) -> None:
    world, _, dossier = complete(**written)
    exports, _ = service(world)
    with pytest.raises(ApprovalError, match="self-approval"):
        approve(exports, dossier)


def test_a_foreign_tenant_cannot_export() -> None:
    world, _, dossier = complete()
    exports, _ = service(world)
    approval = approve(exports, dossier)
    with pytest.raises(DossierError, match="unverifiable"):
        exports.export(FOREIGN, scenario_id=SCENARIO, dossier_ref=dossier.artifact_ref(), approval=approval)


def test_a_newer_source_version_makes_the_dossier_stale() -> None:
    world, chain, dossier = complete()
    exports, _ = service(world)
    approval = approve(exports, dossier)
    world.records.append(
        SCOPE,
        c.ScenarioTestPlan.sealed(
            **{
                **chain.records["test_plan"].model_dump(exclude={"canonical_digest"}),
                "version": 2,
                "created_at": "2026-02-01T00:00:00.000000Z",
            }
        ),
    )
    with pytest.raises(DossierError, match="stale"):
        exports.export(SCOPE, scenario_id=SCENARIO, dossier_ref=dossier.artifact_ref(), approval=approval)


def test_an_export_that_holds_a_personal_value_is_refused() -> None:
    world, _, dossier = complete()
    exports, _ = service(world)
    approval = approve(exports, dossier)
    hidden = Masker(withheld={"REPORT": (SCENARIO,)})

    with masking(hidden), pytest.raises(DossierError) as refused:
        exports.export(SCOPE, scenario_id=SCENARIO, dossier_ref=dossier.artifact_ref(), approval=approval)

    assert refused.value.code == "sfx.dossier.personal_data"
