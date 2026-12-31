# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from agents.scenario_factory.execution import RecordedSandboxRuns, SandboxRunResult
from agents.scenario_factory.execution.recorded import SandboxRunRecord, run_artifact_id
from agents.scenario_factory.persistence import SfxPersistenceError, SfxScope
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.tests.value.support import (
    AUTHOR,
    SCOPE,
    delivery,
    money,
    number,
    share,
)
from agents.scenario_factory.value import (
    PRODUCTION_STATEMENT,
    VALUE_ESTIMATE,
    ScenarioValueService,
    render_handoff,
    value_handlers,
)

AT = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
OTHER_TENANT = SfxScope("tenant-other", SCOPE.workspace_id)


def test_estimate_is_recorded_and_sourced(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    outcome = ScenarioValueService(records=case.world.records).estimate(
        SCOPE, case.request(), created_by=AUTHOR, created_at=AT
    )
    assert outcome.report is not None
    outcome.report.verify_digest()
    assert outcome.report.basis == "ESTIMATE"
    assert outcome.report.estimate.savings_per_month_minor_units == 380_000
    assert all(item.sources for item in outcome.numbers)


def test_the_same_inputs_again_give_the_stored_report_and_other_inputs_a_new_version(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    service = ScenarioValueService(records=case.world.records)
    first = service.estimate(SCOPE, case.request(), created_by=AUTHOR, created_at=AT)

    again = service.estimate(
        SCOPE, case.request(requested_at="2027-01-01T00:00:00+00:00"), created_by=AUTHOR, created_at=AT
    )
    changed = service.estimate(SCOPE, case.request(cases_per_month=number(999)), created_by=AUTHOR, created_at=AT)

    assert again == first
    assert first.report is not None and changed.report is not None
    assert (first.report.version, changed.report.version) == (1, 2)


def test_the_report_carries_the_time_of_the_server_not_of_the_caller(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    request = case.request(requested_at="1999-01-01T00:00:00+00:00")
    report = (
        ScenarioValueService(records=case.world.records)
        .estimate(SCOPE, request, created_by=AUTHOR, created_at=AT)
        .report
    )
    assert report is not None
    assert datetime.fromisoformat(report.created_at) == AT


def test_business_fail_yields_no_claim(tmp_path: Path) -> None:
    case = delivery(tmp_path, passing=False)
    assert case.report.outcome == "SUCCEEDED"
    outcome = ScenarioValueService(records=case.world.records).estimate(
        SCOPE, case.request(), created_by=AUTHOR, created_at=AT
    )
    assert outcome.report is None
    assert any("not PASS" in reason for reason in outcome.reasons)


def test_missing_baseline_states_the_reason(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    request = case.request(cases_per_month=None)
    outcome = ScenarioValueService(records=case.world.records).estimate(
        SCOPE, request, created_by=AUTHOR, created_at=AT
    )
    assert outcome.report is None
    assert outcome.reasons == ("the number of cases per month is not declared or recorded (cases_per_month)",)


def test_recorded_run_cost_is_measured_but_the_estimate_is_not(tmp_path: Path) -> None:
    case = delivery(tmp_path, cost=1001)
    request = case.request(run_cost_per_case=None)
    outcome = ScenarioValueService(records=case.world.records).estimate(
        SCOPE, request, created_by=AUTHOR, created_at=AT
    )
    assert outcome.report is not None
    sources = {item.assumption_id: item.source for item in outcome.report.assumptions}
    assert sources["run_cost_per_case_minor_units"] == "MEASURED"
    assert outcome.report.basis == "ESTIMATE"
    executed = len(case.report.test_results)
    assert outcome.report.projected.run_cost_per_case_minor_units == -(-1001 // executed)


@pytest.mark.parametrize(
    ("member", "claim"),
    [
        ("manual_minutes_per_case", number(10, source="MEASURED")),
        ("cases_per_month", number(1000, source="MEASURED")),
        ("automated_share_bp", {**share(8000).model_dump(), "source": "MEASURED"}),
        ("cost_per_hour", money(6000, source="MEASURED")),
        ("run_cost_per_case", money(20, source="MEASURED")),
        ("one_off_cost", money(5, source="MEASURED")),
    ],
)
def test_measured_claim_without_a_record_is_refused(tmp_path: Path, member: str, claim: dict[str, object]) -> None:
    case = delivery(tmp_path)
    with pytest.raises(SfxError, match="sfx.value.not_measured") as refused:
        ScenarioValueService(records=case.world.records).estimate(
            SCOPE, case.request(**{member: claim}), created_by=AUTHOR, created_at=AT
        )
    assert refused.value.pointer == f"/{member}"


def test_currency_mismatch_is_refused(tmp_path: Path) -> None:
    case = delivery(tmp_path, cost=10, currency="USD")
    with pytest.raises(SfxError, match="sfx.value.currency"):
        ScenarioValueService(records=case.world.records).estimate(
            SCOPE, case.request(), created_by=AUTHOR, created_at=AT
        )


def test_tampered_digest_and_foreign_tenant_are_refused(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    service = ScenarioValueService(records=case.world.records)
    ref = case.run.run_report_ref.model_copy(update={"canonical_digest": "sha256:" + "f" * 64})
    tampered = case.request(runs=(case.run.model_copy(update={"run_report_ref": ref}),))
    with pytest.raises(SfxPersistenceError):
        service.estimate(SCOPE, tampered, created_by=AUTHOR, created_at=AT)
    with pytest.raises(SfxPersistenceError):
        service.estimate(OTHER_TENANT, case.request(), created_by=AUTHOR, created_at=AT)
    foreign = case.request(tenant_id=OTHER_TENANT.tenant_id)
    with pytest.raises(SfxPersistenceError):
        service.estimate(OTHER_TENANT, foreign, created_by=AUTHOR, created_at=AT)


def test_run_report_of_another_verdict_is_refused(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    other = case.request(runs=(case.run.model_copy(update={"candidate_id": "candidate-9"}),))
    with pytest.raises(SfxError, match="sfx.value.foreign_run"):
        ScenarioValueService(records=case.world.records).estimate(SCOPE, other, created_by=AUTHOR, created_at=AT)


def test_handoff_states_production_as_separate_work(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    service = ScenarioValueService(records=case.world.records)
    request = case.request(one_off_cost=money(987_654))
    report = service.estimate(SCOPE, request, created_by=AUTHOR, created_at=AT).report
    assert report is not None
    briefing = service.handoff(SCOPE, case.handoff_request(value_report_ref=report.artifact_ref()))
    text = render_handoff(briefing)
    assert briefing.production_statement == PRODUCTION_STATEMENT
    assert briefing.is_production_commitment is False
    assert "Estimated value, not a measured result" in text
    assert "987654" not in text and "://" not in text
    for item in (*briefing.value_numbers, *briefing.shown[0].numbers):
        assert item.sources


def test_a_superseded_estimate_is_not_handed_off(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    service = ScenarioValueService(records=case.world.records)
    first = service.estimate(SCOPE, case.request(), created_by=AUTHOR, created_at=AT).report
    newer = service.estimate(SCOPE, case.request(cases_per_month=number(10)), created_by=AUTHOR, created_at=AT).report
    assert first is not None and newer is not None and newer.version == 2

    with pytest.raises(SfxError, match="sfx.value.superseded"):
        service.handoff(SCOPE, case.handoff_request(value_report_ref=first.artifact_ref()))
    assert service.handoff(SCOPE, case.handoff_request(value_report_ref=newer.artifact_ref())).value_numbers


def test_handoff_without_estimate_says_so(tmp_path: Path) -> None:
    case = delivery(tmp_path, passing=False)
    briefing = ScenarioValueService(records=case.world.records).handoff(SCOPE, case.handoff_request())
    assert briefing.value_numbers == ()
    assert "No value estimate" in briefing.value_statement
    assert any("does not pass" in item for item in briefing.open_conditions)


def test_handler_refuses_another_tenant(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    service = ScenarioValueService(records=case.world.records)
    handler = value_handlers(service, scope=OTHER_TENANT, principal=AUTHOR, clock=lambda: AT)[
        VALUE_ESTIMATE.operation_id
    ]
    payload = handler.load(case.request().model_dump_json().encode())
    assert handler.run is not None
    with pytest.raises(SfxError, match="sfx.value.tenant"):
        handler.run(payload)


def test_handoff_counts_the_runs_it_does_not_show(tmp_path: Path) -> None:
    case = delivery(tmp_path)
    service = ScenarioValueService(records=case.world.records)

    def left_out() -> list[str]:
        conditions = service.handoff(SCOPE, case.handoff_request()).open_conditions
        return [item for item in conditions if "not shown here" in item]

    assert left_out() == []
    shown = RecordedSandboxRuns(case.world.records).get(SCOPE, case.report.scenario_id, case.report.run_id)
    assert shown is not None
    run = SandboxRunResult.sealed(**{**dict(shown.run), "run_id": "run-other"})
    other = SandboxRunRecord.sealed(
        **{**dict(shown), "run": run, "artifact_id": run_artifact_id(run.scenario_id, run.run_id)}
    )
    case.world.records.append_envelope(SCOPE, other)
    assert left_out() == ["Recorded sandbox runs of this scenario that are not shown here: 1."]
