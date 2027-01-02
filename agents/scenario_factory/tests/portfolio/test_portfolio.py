# © Artur Czarnecki. All rights reserved.

"""SFP-S8-09: the opportunity portfolio, rebuilt from the records of synthetic diagnostic runs."""

from __future__ import annotations

import ast
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.collaborative_work import CollaborativePrincipal, MembershipStatus, PrincipalKind
from intergrax.contracts.human_approver import HumanApproverAuthMode

from agents.scenario_factory.blueprint import ScenarioApprovalService
from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.discovery.errors import DiscoveryError
from agents.scenario_factory.discovery.finding_service import FindingDraft
from agents.scenario_factory.discovery.findings import LossTerm
from agents.scenario_factory.discovery.root_cause import FindingRef
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.portfolio import Admission, OpportunityDecision, PortfolioService
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.tests.blueprint.support import Harness, evidence
from agents.scenario_factory.tests.discovery.finding_support import (
    AUTHOR,
    CONTENT,
    RUN_ID,
    World,
    add_run,
    build_world,
    draft,
    overcharge,
    ref,
)
from agents.scenario_factory.tests.persistence.support import (
    FOREIGN_SCOPES,
    SCENARIO,
    SCOPE,
    WORK_ITEM,
    at,
)
from agents.scenario_factory.tests.value.test_opportunity import criteria, nothing, option
from agents.scenario_factory.value.opportunity import OpportunityService

pytestmark = pytest.mark.unit

E1_OLD = "E1,INV-100,10,12.50,11.00,EUR"
NEW_ROW = "E7,INV-700,4,30.00,25.00,EUR\n"


@pytest.fixture
def world(tmp_path: Path) -> World:
    return build_world(tmp_path)


def rights(
    members: tuple[str, ...] = ("user-approver",), status: MembershipStatus = MembershipStatus.ACTIVE
) -> ScenarioApprovalService:
    """The approval service over a real enforcement gate of the portfolio's workspace."""
    return Harness(members, WORK_ITEM, tenant=SCOPE.tenant_id, workspace=SCOPE.workspace_id, status=status).service


def portfolio(world: World, approvals: ScenarioApprovalService | None = None) -> PortfolioService:
    return PortfolioService(records=world.backend.records, findings=world.service, approvals=approvals or rights())


def lines_of(*keys: str) -> Mapping[str, Collection[LossTerm]]:
    return {f"line-{key}": overcharge(key) for key in keys}


def finding(
    world: World, finding_id: str, keys: tuple[str, ...], amount: str, content: Mapping[str, bytes]
) -> FindingDraft:
    refs = tuple(ref("erp", key, content) for key in keys)
    return draft(finding_id, amount, lines_of(*keys), refs=refs)


def run_and_admit(
    world: World,
    run_id: str,
    keys: tuple[str, ...],
    amount: str,
    *,
    content: Mapping[str, bytes] = CONTENT,
    minute: int = 5,
) -> Admission:
    """A later scheduled run over ``content``: its finding and its admission into the portfolio."""
    if run_id != RUN_ID:
        add_run(world.backend, run_id=run_id, plan_id=f"sfx:ref1:test-plan-{run_id}", content=content, minute=minute)
    world.fixtures.content = dict(content)
    world.record(finding(world, "f1", keys, amount, content), run_id=run_id, minute=minute)
    return portfolio(world).admit(
        SCOPE, scenario_id=SCENARIO, run_id=run_id, admitted_by=AUTHOR, admitted_at=at(minute)
    )


def changed(old: str, new: str, extra: str = "") -> dict[str, bytes]:
    erp = CONTENT["erp"].decode()
    assert old in erp
    return {**CONTENT, "erp": (erp.replace(old, new) + extra).encode()}


def decide(world: World, opportunity_id: str, choice: str, minute: int = 20, **who: Any) -> OpportunityDecision:
    return portfolio(world).decide(
        SCOPE,
        opportunity_id=opportunity_id,
        choice=choice,  # type: ignore[arg-type]
        reason="checked with the process owner",
        approver=evidence(tenant_id=SCOPE.tenant_id, **who),
        principal=CollaborativePrincipal(
            principal_id="user-approver", principal_kind=PrincipalKind.HUMAN, tenant_id=SCOPE.tenant_id
        ),
        decided_at=at(minute),
    )


def test_a_new_loss_appears_and_an_unchanged_one_does_not_appear_again(world: World) -> None:
    first = run_and_admit(world, RUN_ID, ("E1",), "15")
    assert len(first.new) == 1 and not first.unchanged
    seeded = changed(E1_OLD, E1_OLD, NEW_ROW)
    second = run_and_admit(world, "run-2", ("E1", "E7"), "35", content=seeded, minute=10)
    assert len(second.new) == 1 and second.unchanged == first.new and not second.changed
    assert len(second.portfolio.entries) == 2
    entry = next(item for item in second.portfolio.entries if item.opportunity_id == first.new[0])
    assert [(item.amount, item.currency) for item in entry.amounts] == [("15", "EUR")]
    assert [event.kind for event in entry.history] == ["FOUND"]
    assert {item.run_id for item in entry.findings} == {RUN_ID, "run-2"}
    assert entry.state == "NEW"


def test_a_declined_loss_stays_declined_and_a_changed_amount_is_its_history(world: World) -> None:
    first = run_and_admit(world, RUN_ID, ("E1",), "15")
    decide(world, first.new[0], "DECLINED")
    again = run_and_admit(world, "run-2", ("E1",), "15", minute=30)
    assert not again.new and again.unchanged == first.new
    assert [(item.state, item.changed_since_decision) for item in again.portfolio.entries] == [("DECLINED", False)]
    dearer = changed(E1_OLD, "E1,INV-100,10,13.00,11.00,EUR")
    third = run_and_admit(world, "run-3", ("E1",), "20", content=dearer, minute=40)
    assert not third.new and third.changed == first.new
    (entry,) = third.portfolio.entries
    assert entry.state == "DECLINED" and entry.changed_since_decision
    assert [event.kind for event in entry.history] == ["FOUND", "DECIDED", "AMOUNT_CHANGED"]
    assert [event.amounts[0].amount for event in entry.history] == ["15", "15", "20"]


def test_the_same_item_under_another_record_key_is_joined(world: World) -> None:
    first = run_and_admit(world, RUN_ID, ("E1",), "15")
    renumbered = changed(E1_OLD, "E9,INV-100,10,12.50,11.00,EUR")
    second = run_and_admit(world, "run-2", ("E9",), "15", content=renumbered, minute=10)
    assert not second.new and second.unchanged == first.new


def test_taking_a_run_again_changes_nothing_and_the_portfolio_is_rebuilt_the_same(world: World) -> None:
    run_and_admit(world, RUN_ID, ("E1",), "15")
    before = portfolio(world).rebuild(SCOPE)
    again = portfolio(world).admit(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID, admitted_by=AUTHOR, admitted_at=at(50))
    assert not again.new
    # A new service over the same records, with no source data at all.
    world.fixtures.content = {}
    rebuilt = portfolio(world).rebuild(SCOPE)
    assert rebuilt == before and rebuilt.canonical_digest == again.portfolio.canonical_digest
    assert rebuilt.entries[0].findings[0].finding_id == "f1"


def test_the_assessment_of_a_finding_is_shown_with_its_opportunity(world: World) -> None:
    run_and_admit(world, RUN_ID, ("E1",), "15")
    stored = world.service.findings(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID)[0]
    service = OpportunityService(records=world.backend.records)
    declared = service.declare_criteria(
        SCOPE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        criteria=criteria(),
        created_by=AUTHOR,
        created_at=at(11),
    )
    change = option("fix", value=80, cost=10, effort=10, risk=10).model_copy(
        update={"finding_refs": (FindingRef(finding_id=stored.finding_id, finding_digest=stored.canonical_digest),)}
    )
    service.assess(
        SCOPE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        criteria_ref=declared.artifact_ref(),
        options=(change, nothing()),
        created_by=AUTHOR,
        created_at=at(12),
    )
    (entry,) = portfolio(world).rebuild(SCOPE).entries
    assert entry.state == "ASSESSED" and entry.assessments[0].option_ids == ("fix",)


def test_no_build_follows_without_the_decision_of_a_person(world: World) -> None:
    opportunity = run_and_admit(world, RUN_ID, ("E1",), "15").new[0]
    with pytest.raises(SfxError) as missing:
        portfolio(world).require_accepted(SCOPE, opportunity)
    assert missing.value.code == "sfx.portfolio.not_accepted"
    with pytest.raises(ApprovalError):
        decide(world, opportunity, "ACCEPTED", auth_mode=HumanApproverAuthMode.API_KEY)
    decide(world, opportunity, "DECLINED", minute=21)
    with pytest.raises(SfxError):
        portfolio(world).require_accepted(SCOPE, opportunity)
    decide(world, opportunity, "ACCEPTED", minute=22)
    assert portfolio(world).require_accepted(SCOPE, opportunity).decided_by.actor_kind == "HUMAN"


def test_the_portfolio_package_reaches_no_build() -> None:
    package = Path(__file__).resolve().parents[2] / "portfolio"
    imported = {
        node.module or ""
        for path in package.glob("*.py")
        for node in ast.walk(ast.parse(path.read_text("utf-8")))
        if isinstance(node, ast.ImportFrom)
    }
    assert not [name for name in imported if {"jobs", "engineering", "deployment", "mission"} & set(name.split("."))]


@pytest.mark.parametrize("foreign", FOREIGN_SCOPES)
def test_another_tenant_or_workspace_sees_and_decides_nothing(world: World, foreign: SfxScope) -> None:
    opportunity = run_and_admit(world, RUN_ID, ("E1",), "15").new[0]
    assert portfolio(world).rebuild(foreign).entries == ()
    with pytest.raises(SfxError):
        portfolio(world).require_accepted(foreign, opportunity)
    with pytest.raises(DiscoveryError):
        portfolio(world).admit(foreign, scenario_id=SCENARIO, run_id=RUN_ID, admitted_by=AUTHOR, admitted_at=at(9))


def test_an_unknown_run_or_opportunity_is_refused(world: World) -> None:
    with pytest.raises(DiscoveryError):
        portfolio(world).admit(SCOPE, scenario_id=SCENARIO, run_id="no-run", admitted_by=AUTHOR, admitted_at=at(9))
    with pytest.raises(SfxError):
        decide(world, "opportunity-unknown", "ACCEPTED")


@pytest.mark.parametrize(
    "denied",
    [{"members": ()}, {"members": ("user-other",)}, {"status": MembershipStatus.SUSPENDED}],
    ids=["no-member", "another-person", "suspended"],
)
def test_a_person_without_the_right_in_the_workspace_decides_nothing(world: World, denied: dict[str, Any]) -> None:
    first = run_and_admit(world, RUN_ID, ("E1",), "15.00")
    service = portfolio(world, rights(**denied))
    with pytest.raises(ApprovalError) as caught:
        service.decide(
            SCOPE,
            opportunity_id=first.new[0],
            choice="ACCEPTED",
            reason="checked",
            approver=evidence(tenant_id=SCOPE.tenant_id),
            principal=CollaborativePrincipal(
                principal_id="user-approver", principal_kind=PrincipalKind.HUMAN, tenant_id=SCOPE.tenant_id
            ),
            decided_at=at(20),
        )
    assert caught.value.code == "sfx.approval.not_permitted"
    assert service.entry(SCOPE, first.new[0]).decision_ref is None


def test_a_finished_diagnosis_reports_its_findings_and_admits_them_once(world: World) -> None:
    world.record(finding(world, "f1", ("E1",), "15.00", CONTENT))
    service = portfolio(world)
    done = service.finish_diagnosis(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID, finished_by=AUTHOR, finished_at=at(5))
    assert [item.finding_id for item in done.findings.findings] == ["f1"] and len(done.admission.new) == 1
    assert service.entry(SCOPE, done.admission.new[0]).findings[0].run_id == RUN_ID
    again = service.finish_diagnosis(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID, finished_by=AUTHOR, finished_at=at(6))
    assert not again.admission.new and again.admission.unchanged == done.admission.new


def test_a_run_whose_findings_do_not_hold_admits_nothing(world: World) -> None:
    world.record(finding(world, "f1", ("E1",), "15.00", CONTENT))
    world.fixtures.content = changed(E1_OLD, "E1,INV-100,10,99.00,11.00,EUR")
    service = portfolio(world)
    with pytest.raises(DiscoveryError):
        service.finish_diagnosis(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID, finished_by=AUTHOR, finished_at=at(5))
    assert not service.rebuild(SCOPE).entries


def test_a_service_that_only_verifies_approvals_decides_nothing(world: World) -> None:
    first = run_and_admit(world, RUN_ID, ("E1",), "15.00")
    harness = Harness(tenant=SCOPE.tenant_id, workspace=SCOPE.workspace_id)
    verifying = ScenarioApprovalService(bindings=harness.binding_service, artifact_versions=harness.artifacts.version)
    with pytest.raises(ApprovalError) as caught:
        portfolio(world, verifying).decide(
            SCOPE,
            opportunity_id=first.new[0],
            choice="ACCEPTED",
            reason="checked",
            approver=evidence(tenant_id=SCOPE.tenant_id),
            principal=CollaborativePrincipal(
                principal_id="user-approver", principal_kind=PrincipalKind.HUMAN, tenant_id=SCOPE.tenant_id
            ),
            decided_at=at(20),
        )
    assert caught.value.code == "sfx.approval.decision_unavailable"
