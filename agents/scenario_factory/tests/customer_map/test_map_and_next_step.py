# © Artur Czarnecki. All rights reserved.

"""SFP-S16-06: the map follows the register and the links; a person chooses the next scenario."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.customer_map import CustomerMap, CustomerMapBuilder, CustomerMapRefused, NextStepService
from agents.scenario_factory.customer_map.map import _state
from agents.scenario_factory.customer_model import CustomerModelService
from agents.scenario_factory.deployment import IncidentService, SuspensionBoard
from agents.scenario_factory.discovery.finding_service import DiagnosticFindingService
from agents.scenario_factory.evaluation.contracts import ScenarioEvaluationVerdict
from agents.scenario_factory.links import ScenarioLink
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import EVALUATION_VERDICT_KIND, VALUE_REPORT_KIND
from agents.scenario_factory.portfolio import PortfolioService
from agents.scenario_factory.proof_level import require_proven
from agents.scenario_factory.register.contracts import RegisteredScenario
from agents.scenario_factory.tests.blueprint.support import Harness, evidence, principal
from agents.scenario_factory.tests.customer_map.support import CONTENT, finding
from agents.scenario_factory.tests.deployment.support import DurableStore
from agents.scenario_factory.tests.discovery import finding_support as found
from agents.scenario_factory.tests.handover.support import linked as handed_over
from agents.scenario_factory.tests.links.support import confirm, offer, specify, use
from agents.scenario_factory.tests.persistence.support import SCENARIO, WORK_ITEM, at, open_scenario
from agents.scenario_factory.tests.persistence.support import SCOPE as RUNS
from agents.scenario_factory.tests.persistence.support import WORK_ITEM as RUN_ITEM
from agents.scenario_factory.tests.ref1_fixtures import payloads
from agents.scenario_factory.tests.register.support import AT, AUTHOR, SCOPE, World
from agents.scenario_factory.tests.register.support import WORK_ITEM as REGISTER_ITEM

pytestmark = pytest.mark.unit

SOURCE, USER = "sfx-source", "sfx-user"


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    built = World(tmp_path)
    yield built
    built.close()


def open_runs(world: World) -> None:
    """The partition of the recorded diagnostic runs of the discovery test support."""
    open_scenario(world.records)
    world.records.open_scenario(RUNS, work_item_id=REGISTER_ITEM, principal_id=found.AUTHOR.principal_id, at=AT)


def findings(world: World) -> DiagnosticFindingService:
    return DiagnosticFindingService(records=world.records, inputs=found.Fixtures(dict(CONTENT)))


def portfolio(world: World, scope: SfxScope = RUNS) -> PortfolioService:
    approvals = Harness(("user-approver",), WORK_ITEM, tenant=scope.tenant_id, workspace=scope.workspace_id).service
    return PortfolioService(records=world.records, findings=findings(world), approvals=approvals)


def build(world: World, scope: SfxScope = SCOPE, board: SuspensionBoard | None = None) -> CustomerMap:
    approvals = Harness(("user-approver",), WORK_ITEM, tenant=scope.tenant_id, workspace=scope.workspace_id).service
    return CustomerMapBuilder(
        records=world.records,
        register=world.builder(),
        portfolio=portfolio(world, scope),
        model=CustomerModelService(records=world.records, approvals=approvals),
        board=board,
    ).build(scope)


def next_step(world: World) -> NextStepService:
    return NextStepService(records=world.records, register=world.builder(), portfolio=portfolio(world))


def diagnosed(world: World, run_id: str = "run-1", minute: int = 1) -> None:
    """One diagnostic run of ``SCENARIO`` with a loss on line E1, taken into the portfolio."""
    open_runs(world)
    content = {"erp": CONTENT["erp"]}
    found.add_run(world, run_id=run_id, content=content, minute=minute)  # type: ignore[arg-type]
    writer = found.World(world, found.Fixtures(dict(CONTENT)), findings(world))  # type: ignore[arg-type]
    writer.record(finding("erp", "E1", "15"), run_id=run_id, minute=minute)
    portfolio(world).admit(RUNS, scenario_id=SCENARIO, run_id=run_id, admitted_by=found.AUTHOR, admitted_at=at(minute))


def linked(world: World) -> None:
    specify(world, SOURCE)
    specify(world, USER)
    confirm(world, SOURCE, offers=(offer("decision"),))
    confirm(world, USER, uses=(use(SOURCE, "decision"),))


def test_the_map_is_the_register_and_the_links_and_follows_them(world: World) -> None:
    linked(world)

    first = build(world)

    assert first.scenarios == world.register().scenarios and first.complete
    (link,) = first.links
    assert (link.user_scenario_id, link.source_scenario_id, link.state) == (USER, SOURCE, "OK")
    assert (link.output_id, link.meaning, link.source_declaration_version) == ("decision", "the decision", 1)
    assert build(world) == first

    specify(world, "sfx-third")
    confirm(world, USER)
    changed = build(world)

    assert {item.scenario_id for item in changed.scenarios} == {SOURCE, USER, "sfx-third"}
    (withdrawn,) = changed.links
    assert withdrawn.state == "LINK_WITHDRAWN" and withdrawn.user_declaration_version == 1


def test_a_link_whose_output_changed_stays_visible_as_broken(world: World) -> None:
    specify(world, SOURCE)
    specify(world, USER)
    confirm(world, USER, uses=(use(SOURCE, "decision"),))

    specify(world, SOURCE, outputs=("other",), version=2)

    (link,) = build(world).links
    assert link.state == "OUTPUT_GONE" and link.source_declaration_version is None


def registered(scenario_id: str, *, retired: bool) -> RegisteredScenario:
    return RegisteredScenario(
        scenario_id=scenario_id,
        package_id="pkg",
        package_version="1.0.0",
        lifecycle_state=None,
        listing_state="retired" if retired else "listed",
        retired=retired,
        customer_owner=None,
        needs=None,
        produces=None,
        deployments=(),
        integrations=(),
    )


def test_withdrawn_and_missing_sources_are_states_not_omissions() -> None:
    link: ScenarioLink = use(SOURCE, "decision")
    ports = {"decision": offer("decision")}
    live, gone = [registered(SOURCE, retired=False)], [registered(SOURCE, retired=True)]

    assert _state(link, gone, live, ports, False)[0] == "SOURCE_WITHDRAWN"
    assert _state(link, [], live, {}, False)[0] == "SOURCE_MISSING"
    assert _state(link, live, [registered(USER, retired=True)], ports, False)[0] == "USER_WITHDRAWN"
    assert _state(link, live, live, {"decision": offer("decision", "something else")}, False)[0] == "MEANING_DIFFERS"
    assert _state(link, live, live, None, False)[0] == "UNREADABLE"


def test_results_and_uncovered_needs_are_on_the_map(world: World) -> None:
    diagnosed(world)
    world.state(RUNS, SCENARIO, "SPECIFIED")

    verdict = ScenarioEvaluationVerdict.sealed(
        schema_version="sfx.scenario_evaluation_verdict.v1",
        mission_id="mission-1",
        candidate_id="candidate-1",
        run_id="run-1",
        criteria=({"criterion_id": "c-1", "result": "PASS"},),
        overall="PASS",
    )
    world.records.publish(
        RUNS,
        verdict,
        work_item_id=RUN_ITEM,
        artifact_id=sfx_artifact_id(SCENARIO, EVALUATION_VERDICT_KIND, "one"),
        version=1,
        at=at(2),
        principal_id=found.AUTHOR.principal_id,
    )
    for basis in ("ESTIMATE", "MEASURED"):
        value = c.ScenarioValueReport.sealed(
            **{
                **payloads()[c.ScenarioValueReport],
                "tenant_id": RUNS.tenant_id,
                "workspace_id": RUNS.workspace_id,
                "work_item_id": RUN_ITEM,
                "scenario_id": SCENARIO,
                "artifact_id": sfx_artifact_id(SCENARIO, VALUE_REPORT_KIND, basis.lower()),
                "version": 1,
                "basis": basis,
            }
        )
        world.records.append_envelope(RUNS, value)

    drawn = build(world, RUNS)

    assert sorted((item.scenario_id, item.kind, item.outcome or "") for item in drawn.results) == [
        (SCENARIO, "EVALUATION_VERDICT", "PASS"),
        (SCENARIO, "SANDBOX_RUN", "PASSED"),
        (SCENARIO, "VALUE_ESTIMATE", ""),
        (SCENARIO, "VALUE_MEASURED", ""),
    ]
    (need,) = drawn.uncovered_needs
    assert need.found_by == (SCENARIO,) and need.findings[0].finding_id == "f-E1"
    assert [(item.amount, item.currency) for item in need.amounts] == [("15", "EUR")]
    require_proven(drawn.SCHEMA_ID, drawn.model_dump(mode="json"))


def test_a_proposal_names_its_finding_links_and_unknowns_in_a_stated_order(world: World) -> None:
    diagnosed(world)
    specify(world, "sfx-erp", outputs=("erp",), scope=RUNS)

    proposal = next_step(world).propose(RUNS)

    (candidate,) = proposal.candidates
    assert candidate.rank == 1 and candidate.findings[0].finding_id == "f-E1"
    assert candidate.proof_level == "TECHNICAL"
    assert all(ref.startswith("sfx-record:sfx.sandbox_run_result.v1:sha256:") for ref in candidate.evidence_refs)
    assert [(item.source_scenario_id, item.basis, item.confirmed) for item in candidate.candidate_links] == [
        ("sfx-erp", "SAME_NAME_AS_SOURCE", False)
    ]
    assert any("cost" in item for item in candidate.unknowns) and "runs" in proposal.ordering_rule
    assert "price" not in candidate.model_dump() and next_step(world).propose(RUNS) == proposal
    require_proven(proposal.SCHEMA_ID, proposal.model_dump(mode="json"))


def test_only_a_person_with_identity_provider_identity_chooses(world: World) -> None:
    diagnosed(world)
    service = next_step(world)
    proposal = service.propose(RUNS)
    chosen = proposal.candidates[0].opportunity_id
    arguments = {
        "proposal_digest": proposal.canonical_digest,
        "opportunity_id": chosen,
        "reason": "worth building",
        "approver": evidence(tenant_id=RUNS.tenant_id),
        "principal": principal(tenant_id=RUNS.tenant_id),
        "decided_at": at(40),
    }
    assert portfolio(world).entry(RUNS, chosen).state == "NEW"

    with pytest.raises(CustomerMapRefused) as refused:
        service.choose(RUNS, **{**arguments, "proposal_digest": "sha256:" + "0" * 64})  # type: ignore[arg-type]
    assert refused.value.code == "sfx.map.proposal_changed"
    with pytest.raises(CustomerMapRefused) as refused:
        service.choose(RUNS, **{**arguments, "opportunity_id": "opportunity-none"})  # type: ignore[arg-type]
    assert refused.value.code == "sfx.map.not_proposed"
    with pytest.raises(ApprovalError):
        stranger = evidence("user-other", tenant_id=RUNS.tenant_id)
        service.choose(RUNS, **{**arguments, "approver": stranger})  # type: ignore[arg-type]
    assert portfolio(world).entry(RUNS, chosen).state == "NEW"

    decision = service.choose(RUNS, **arguments)  # type: ignore[arg-type]

    assert decision.decided_by.actor_kind == "HUMAN" and decision.choice == "ACCEPTED"
    assert portfolio(world).require_accepted(RUNS, chosen) == decision
    assert build(world, RUNS).uncovered_needs[0].state == "ACCEPTED"


def test_a_suspended_source_is_shown_as_suspended_until_a_person_resumes_it(world: World, tmp_path: Path) -> None:
    linked(world)
    world.deployed(SCOPE, SOURCE)
    board = SuspensionBoard(DurableStore(tmp_path / "board.jsonl"))
    board.register(SCOPE, SOURCE, "dep-1")
    incidents = IncidentService(records=world.records, board=board, clock=lambda: AT)
    (before,) = build(world, board=board).links

    incidents.suspend(SCOPE, SOURCE, "dep-1", cause_code="wrong-results", suspended_by=AUTHOR)
    (stopped,) = build(world, board=board).links
    unread = build(world)
    incidents.resume(SCOPE, SOURCE, "dep-1", resumed_by=AUTHOR, reason_code="cause-fixed")

    assert (before.state, stopped.state) == ("OK", "SOURCE_SUSPENDED")
    assert unread.links[0].state == "SUSPENSION_UNKNOWN" and not unread.complete
    assert build(world, board=board).links[0].state == "OK"


def test_a_withdrawn_result_and_what_was_made_from_it_are_shown_as_withdrawn(world: World) -> None:
    handover = handed_over(world, "scn-a", "scn-b")
    handover.publish()
    handover.take()
    handover.publish("scn-b", run_id="run-1")

    published = build(world)
    handover.withdraw()
    withdrawn = build(world)

    def handed(drawn: CustomerMap) -> list[tuple[str, str | None]]:
        return sorted((item.scenario_id, item.outcome) for item in drawn.results if item.kind == "HANDED_OVER")

    assert handed(published) == [("scn-a", "PUBLISHED"), ("scn-b", "PUBLISHED")]
    assert handed(withdrawn) == [("scn-a", "WITHDRAWN"), ("scn-b", "WITHDRAWN")]
