# © Artur Czarnecki. All rights reserved.

"""Golden REF-1 run report, traceability refusals and scope (SFS-W2-11)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.execution import RecordedSandboxRuns
from agents.scenario_factory.intake.masking import MASK, Masker, masking
from agents.scenario_factory.persistence import SfxScopeViolation
from agents.scenario_factory.reporting import (
    RecordedRunEvidence,
    ReportInputRefused,
    ScenarioRunReporter,
    UntraceableFact,
    record_source,
    render_markdown,
    run_record_ref,
)
from agents.scenario_factory.services.commands import RunReportCommand
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.services.mission_run import _run_report
from agents.scenario_factory.services.policy import SfxRequestContext
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.ref1_fixtures import NOW, PACKAGE, SHA
from agents.scenario_factory.tests.reporting.support import (
    CANDIDATE_ID,
    MISSION_ID,
    OTHER_TENANT,
    RUN_ID,
    SCOPE,
    SHA_REF,
    TIMING_REF,
    WRONG_CASE,
    World,
    case_ref,
    run_facts,
    world,
)
from agents.scenario_factory.tests.testplan.support import REF1_ORACLES

# Derived by hand from the support module: nine planned cases (eight oracles and one
# adversarial case of REF1-O-01), sorted by test id.
CASES = sorted([f"{key}:oracle" for key in REF1_ORACLES] + [WRONG_CASE])


@pytest.fixture
def ref1(tmp_path: Path) -> World:
    return world(tmp_path)


def test_golden_run_report(ref1: World) -> None:
    built = ref1.report()
    record = built.run_report.verify_digest()

    # Technical: the code verdict is PASSED, so the run outcome is SUCCEEDED.
    assert record.outcome == "SUCCEEDED"
    # Business: one wrong output gives one FAIL, its criterion FAIL and overall FAIL.
    assert built.verdict.overall == "FAIL"
    assert [(item.test_id, item.status) for item in record.test_results] == [
        (test_id, "FAIL" if test_id == WRONG_CASE else "PASS") for test_id in CASES
    ]
    assert [item.evidence_ref for item in record.test_results] == [case_ref(test_id) for test_id in CASES]
    assert record.package.model_dump(mode="json") == PACKAGE
    assert (record.run_id, record.measurement_sha) == (RUN_ID, SHA)
    assert (record.started_at, record.finished_at) == (NOW, "2026-01-15T09:31:00.000000Z")
    assert record.measurements == run_facts().measurements
    assert record.proof_artifact_path == ".tmp/proof/sfx/sfx-run-1/"
    # Nine case references, timing, measurement SHA, and the five records the facts rest on.
    records = {
        record_source(item)
        for item in (built.blueprint, built.test_plan, built.run_result, built.evaluation_report, built.verdict)
    }
    assert set(record.evidence_refs) == records | {case_ref(test_id) for test_id in CASES} | {TIMING_REF, SHA_REF}
    assert built.result_label == "SCAFFOLD_NOT_A_POC"


def test_every_fact_names_its_sources(ref1: World) -> None:
    built = ref1.report()
    assert all(fact.sources and set(fact.sources) <= set(built.run_report.evidence_refs) for fact in built.facts)


def test_rendering_keeps_labels_and_separates_results(ref1: World) -> None:
    text = render_markdown(ref1.report())
    assert text.startswith("# NOT PRODUCTION\n")
    assert "SCAFFOLD_NOT_A_POC" in text
    assert "Overall: **FAIL**" in text
    assert "Code verdict: **PASSED**" in text
    assert "latency_p50_ms: not measured" in text


@pytest.mark.parametrize("ref", [case_ref(WRONG_CASE), TIMING_REF, SHA_REF])
def test_unresolved_evidence_refuses_the_report(ref1: World, ref: str) -> None:
    ref1.evidence.missing.add(ref)
    with pytest.raises(UntraceableFact):
        ref1.report()


def test_missing_run_facts_are_never_filled_in(ref1: World) -> None:
    ref1.evidence.facts = None
    with pytest.raises(UntraceableFact):
        ref1.report()


def test_measurement_without_evidence_is_refused(ref1: World) -> None:
    measured = c.RunMeasurements(
        latency_p50_ms=5,
        latency_p95_ms=None,
        throughput_per_minute=None,
        tokens_total=None,
        cost_minor_units=None,
        currency=None,
    )
    ref1.evidence.facts = run_facts(measurements=measured)
    with pytest.raises(UntraceableFact):
        ref1.report()


def test_foreign_evidence_is_refused(ref1: World) -> None:
    ref1.evidence.tenant_id = OTHER_TENANT.tenant_id
    with pytest.raises(UntraceableFact):
        ref1.report()


def test_other_tenant_cannot_report_the_run(ref1: World) -> None:
    with pytest.raises(SfxScopeViolation):
        ref1.report(OTHER_TENANT)


def test_run_without_a_recorded_evaluation_is_refused(ref1: World) -> None:
    with pytest.raises(ReportInputRefused):
        ref1.report(candidate_id="candidate-2")


@pytest.mark.parametrize("changes", [{"run_id": "sfx-run-other"}, {"code_verdict": "FAILED"}])
def test_a_run_that_is_not_the_recorded_one_is_refused(ref1: World, changes: dict[str, str]) -> None:
    fields = ref1.run.model_dump(exclude={"canonical_digest"})
    other = type(ref1.run).sealed(**{**fields, **changes})
    with pytest.raises(ReportInputRefused):
        ref1.report(run=other)


def test_run_facts_and_their_evidence_come_from_the_run_record(ref1: World) -> None:
    reader = RecordedRunEvidence(ref1.records, ref1.evidence)
    built = ScenarioRunReporter(records=ref1.records, evidence=reader).report(SCOPE, ref1.report_request())
    record = RecordedSandboxRuns(ref1.records).get(SCOPE, ref1.run.scenario_id, RUN_ID)
    assert record is not None
    assert (built.run_report.started_at, built.run_report.measurement_sha) == (record.started_at, SHA)
    assert run_record_ref(record) in built.run_report.evidence_refs
    assert all(value is None for value in built.run_report.measurements.model_dump().values())


def test_a_stored_report_is_not_given_for_another_candidate(tmp_path: Path) -> None:
    case = world(tmp_path)
    ports = SfxPorts(records=case.records, run_evidence=case.evidence, clock=lambda: datetime.fromisoformat(NOW))
    context = SfxRequestContext(
        door="STUDIO", credential="IDP_BEARER", tenant_id=SCOPE.tenant_id, principal_id="operator-1"
    )
    command = RunReportCommand(
        workspace_id=SCOPE.workspace_id,
        scenario_id=case.run.scenario_id,
        mission_id=MISSION_ID,
        candidate_id=CANDIDATE_ID,
        blueprint_ref=case.blueprint.artifact_ref(),
        run_id=case.run.run_id,
    )
    assert _run_report(ports, command, context) == _run_report(ports, command, context)

    with pytest.raises(SfxError) as refused:
        _run_report(ports, command.model_copy(update={"candidate_id": "candidate-9"}), context)
    assert refused.value.code == "sfx.reporting.not_evaluated"


@pytest.mark.parametrize("environment_class", ["CUSTOMER_SANDBOX", "SHADOW"])
def test_a_run_of_a_customer_class_is_not_reported_as_lab(ref1: World, environment_class: str) -> None:
    fields = ref1.run.model_dump(exclude={"digest"})
    ref1.run = type(ref1.run).sealed(**{**fields, "environment_class": environment_class})

    with pytest.raises(ReportInputRefused) as refused:
        ref1.report()

    assert refused.value.code == "sfx.reporting.environment_class"


def test_rendering_masks_a_withheld_value(ref1: World) -> None:
    built = ref1.report()
    assert RUN_ID in render_markdown(built)

    with masking(Masker(withheld={"REPORT": (RUN_ID,)})):
        rendered = render_markdown(built)

    assert RUN_ID not in rendered and MASK in rendered
