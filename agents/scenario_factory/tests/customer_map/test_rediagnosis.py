# © Artur Czarnecki. All rights reserved.

"""SFP-S16-06: the diagnosis after a measured effect runs once, on newer data, and is compared."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.customer_map import CustomerMapRefused, DiagnosisDelta, Rediagnosis
from agents.scenario_factory.deployment import ComposedScenario, DeploymentRefused, RunResult, StartJob
from agents.scenario_factory.discovery.finding_service import DiagnosticFindingService
from agents.scenario_factory.execution.recorded import RecordedSandboxRuns
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import VALUE_REPORT_KIND
from agents.scenario_factory.portfolio import PortfolioService
from agents.scenario_factory.proof_level import require_proven
from agents.scenario_factory.scheduling import DiagnosisCompletion
from agents.scenario_factory.tests.blueprint.support import Harness
from agents.scenario_factory.tests.customer_map.support import AMOUNTS, CONTENT, NEWER, finding
from agents.scenario_factory.tests.deployment.stop_support import Runner, worker
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World, plan
from agents.scenario_factory.tests.discovery import finding_support as found
from agents.scenario_factory.tests.persistence.support import (
    SCENARIO,
    SCOPE,
    WORK_ITEM,
    Platform,
    at,
    open_scenario,
)
from agents.scenario_factory.tests.ref1_fixtures import payloads
from agents.scenario_factory.tests.scheduling.support import schedule, starter

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    platform = Platform("sqlite", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    built = World(tmp_path, backend)
    start = plan(event_types=("effect.measured", "invoice.received"))
    built.service.deploy(SCOPE, built.order(start=start), deployed_by=PERSON)
    schedule(built)
    yield built
    platform.close()


def findings_service(world: World) -> DiagnosticFindingService:
    return DiagnosticFindingService(records=world.backend.records, inputs=found.Fixtures(dict(CONTENT)))


def portfolio(world: World) -> PortfolioService:
    approvals = Harness(("user-approver",), WORK_ITEM, tenant=SCOPE.tenant_id, workspace=SCOPE.workspace_id).service
    return PortfolioService(records=world.backend.records, findings=findings_service(world), approvals=approvals)


class Diagnosing(Runner):
    """Records the run over the named sources and the findings given for it."""

    def __init__(self, world: World) -> None:
        super().__init__()
        self.world = world
        self.sources: tuple[str, ...] = ("erp", "bank")
        self.amounts: Mapping[tuple[str, str], str] = AMOUNTS
        self.rules = "sfx:ref1:test-plan"
        self.minute = 1

    def run(self, composed: ComposedScenario, job: StartJob, *, tenant_id: str) -> RunResult:
        super().run(composed, job, tenant_id=tenant_id)
        run_id = f"run-{len(self.runs)}"
        content = {name: CONTENT[name] for name in self.sources}
        backend = self.world.backend
        found.add_run(backend, run_id=run_id, plan_id=self.rules, content=content, minute=self.minute)
        writer = found.World(backend, found.Fixtures(dict(CONTENT)), findings_service(self.world))
        for (source, key), amount in self.amounts.items():
            writer.record(finding(source, key, amount), run_id=run_id, minute=self.minute)
        record = RecordedSandboxRuns(backend.records).get(SCOPE, SCENARIO, run_id)
        assert record is not None
        return RunResult(completed=True, run_id=run_id, run_digest=record.run.canonical_digest)


def drain(world: World, runner: Diagnosing) -> None:
    records = world.backend.records
    completion = DiagnosisCompletion(
        runs=RecordedSandboxRuns(records), portfolio=portfolio(world), admitted_by=PERSON, clock=world.clock
    )
    consumer = worker(world, runner, completion)
    consumer.drain_once()
    consumer.drain_once()


def first_diagnosis(world: World, runner: Diagnosing) -> None:
    starter(world).event(SCOPE, SCENARIO, DEPLOYMENT, event_type="invoice.received", event_id="first")
    drain(world, runner)


def effect(world: World, *, basis: str = "MEASURED", minute: int = 20) -> c.ScenarioValueReport:
    artifact_id = sfx_artifact_id(SCENARIO, VALUE_REPORT_KIND, basis.lower(), str(minute))
    fields: dict[str, Any] = {
        **payloads()[c.ScenarioValueReport],
        "tenant_id": SCOPE.tenant_id,
        "workspace_id": SCOPE.workspace_id,
        "work_item_id": WORK_ITEM,
        "scenario_id": SCENARIO,
        "artifact_id": artifact_id,
        "version": 1,
        "created_at": at(minute),
        "basis": basis,
    }
    record = c.ScenarioValueReport.sealed(**fields)
    world.backend.records.append_envelope(SCOPE, record)
    return record


def rediagnosis(world: World) -> Rediagnosis:
    return Rediagnosis(
        records=world.backend.records,
        starter=starter(world),
        journal=world.board.journal,
        findings=findings_service(world),
        inputs=found.Fixtures(dict(CONTENT)),
        clock=world.clock,
    )


def ask(world: World, value: c.ScenarioValueReport, scope: SfxScope = SCOPE) -> object:
    return rediagnosis(world).request(
        scope,
        effect_ref=value.artifact_ref(),
        effect_scenario_id=SCENARIO,
        diagnosis_scenario_id=SCENARIO,
        deployment_id=DEPLOYMENT,
        requested_by=PERSON,
    )


def compare(world: World, value: c.ScenarioValueReport) -> DiagnosisDelta:
    return rediagnosis(world).compare(
        SCOPE, effect_ref=value.artifact_ref(), diagnosis_scenario_id=SCENARIO, compared_by=PERSON
    )


def repeated(
    world: World, sources: tuple[str, ...], amounts: Mapping[tuple[str, str], str], rules: str | None = None
) -> DiagnosisDelta:
    runner = Diagnosing(world)
    first_diagnosis(world, runner)
    value = effect(world)
    ask(world, value)
    runner.sources, runner.amounts, runner.minute = sources, amounts, 30
    runner.rules = rules or runner.rules
    drain(world, runner)
    return compare(world, value)


def statuses(delta: DiagnosisDelta) -> dict[str, str]:
    return {(item.later_findings or item.earlier_findings)[0].finding_id: item.status for item in delta.items}


def test_the_newer_diagnosis_is_compared_and_overlap_is_not_counted_as_new(world: World) -> None:
    delta = repeated(world, ("erp-2", "bank"), NEWER)

    assert statuses(delta) == {
        "f-E1": "STILL_THERE",
        "f-E2": "CHANGED",
        "f-E3": "NOT_COMPARABLE",
        "f-E5": "GONE",
        "f-E7": "NEW",
    }
    assert delta.same_rules and not delta.nothing_new
    overlap = next(item for item in delta.items if item.status == "NOT_COMPARABLE")
    assert "already in the earlier data" in overlap.reason
    require_proven(delta.SCHEMA_ID, delta.model_dump(mode="json"))


def test_finding_nothing_new_is_a_completed_result(world: World) -> None:
    delta = repeated(world, ("erp-3", "bank"), {("erp-3", "E1"): "15"})

    assert delta.nothing_new
    assert statuses(delta) == {"f-E1": "STILL_THERE", "f-E2": "GONE", "f-E5": "GONE"}


def test_different_rules_are_stated_and_absence_then_proves_nothing(world: World) -> None:
    delta = repeated(world, ("erp-3", "bank"), {("erp-3", "E1"): "15"}, rules="sfx:ref1:test-plan-2")

    assert not delta.same_rules and delta.earlier.rules != delta.later.rules
    assert statuses(delta) == {"f-E1": "STILL_THERE", "f-E2": "NOT_COMPARABLE", "f-E5": "NOT_COMPARABLE"}


def test_a_source_the_later_run_has_no_export_for_is_not_called_gone(world: World) -> None:
    delta = repeated(world, ("bank-2",), {})

    assert {item.status for item in delta.items} == {"NOT_COMPARABLE"}


def test_one_effect_starts_one_run_and_is_compared_once(world: World) -> None:
    runner = Diagnosing(world)
    first_diagnosis(world, runner)
    value = effect(world)

    first = ask(world, value)
    assert ask(world, value) == first
    runner.sources, runner.amounts, runner.minute = ("erp-2", "bank"), NEWER, 30
    drain(world, runner)
    drain(world, runner)

    assert len(runner.runs) == 2
    assert compare(world, value) == compare(world, value)


def test_the_same_data_is_not_a_repeated_diagnosis(world: World) -> None:
    with pytest.raises(CustomerMapRefused) as refused:
        repeated(world, ("erp", "bank"), AMOUNTS)
    assert refused.value.code == "sfx.map.no_newer_data"


def test_an_estimate_starts_nothing(world: World) -> None:
    first_diagnosis(world, Diagnosing(world))

    with pytest.raises(CustomerMapRefused) as refused:
        ask(world, effect(world, basis="ESTIMATE"))
    assert refused.value.code == "sfx.map.effect_not_measured"


def test_an_effect_with_no_earlier_diagnosis_is_refused(world: World) -> None:
    with pytest.raises(CustomerMapRefused) as refused:
        ask(world, effect(world))
    assert refused.value.code == "sfx.map.no_earlier_run"


def test_a_run_that_has_not_finished_is_not_compared(world: World) -> None:
    first_diagnosis(world, Diagnosing(world))
    value = effect(world)
    with pytest.raises(CustomerMapRefused) as refused:
        compare(world, value)
    assert refused.value.code == "sfx.map.not_requested"
    ask(world, value)

    with pytest.raises(CustomerMapRefused) as refused:
        compare(world, value)
    assert refused.value.code == "sfx.map.run_not_finished"


def test_a_deployment_that_does_not_name_the_event_starts_nothing(world: World) -> None:
    first_diagnosis(world, Diagnosing(world))
    value = effect(world)
    service = rediagnosis(world)

    with pytest.raises(DeploymentRefused):
        service.request(
            SCOPE,
            effect_ref=value.artifact_ref(),
            effect_scenario_id=SCENARIO,
            diagnosis_scenario_id=SCENARIO,
            deployment_id="dep-unknown",
            requested_by=PERSON,
        )
    with pytest.raises(CustomerMapRefused):
        compare(world, value)


def test_a_value_record_of_another_scenario_is_not_an_effect(world: World) -> None:
    value = effect(world)

    with pytest.raises(CustomerMapRefused) as refused:
        rediagnosis(world).request(
            SCOPE,
            effect_ref=value.artifact_ref(),
            effect_scenario_id="sfx-other",
            diagnosis_scenario_id=SCENARIO,
            deployment_id=DEPLOYMENT,
            requested_by=PERSON,
        )
    assert refused.value.code == "sfx.map.effect_unknown"
