# © Artur Czarnecki. All rights reserved.

"""SFP-S8-09: an accepted opportunity opens one scenario whose content a person still confirms."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import (
    CollaborativePrincipal,
    PrincipalKind,
    WorkspaceMembershipRole,
)

from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.contracts import BusinessProblemStatement, DiscoveryRecord
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.portfolio import OpportunityBuildEntry
from agents.scenario_factory.services import commands as c
from agents.scenario_factory.services.discovery_records import StoredDiscoveryRecords
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.opportunity_build import OpportunityBuildOrder, open_scenario_from_opportunity
from agents.scenario_factory.services.policy import SfxRequestContext
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.blueprint.support import evidence
from agents.scenario_factory.tests.discovery.finding_support import AUTHOR, CONTENT, RUN_ID, World, build_world
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, at
from agents.scenario_factory.tests.portfolio.test_portfolio import (
    E1_OLD,
    changed,
    decide,
    portfolio,
    rights,
    run_and_admit,
)

pytestmark = pytest.mark.unit

MEMBERS = ("user-approver", "user-second")
OTHER_WORKSPACE = "workspace-other"


@pytest.fixture
def world(tmp_path: Path) -> World:
    return build_world(tmp_path)


def ports(world: World) -> SfxPorts:
    memberships = InMemoryWorkspaceMembershipRepository()
    for workspace_id in (SCOPE.workspace_id, OTHER_WORKSPACE):
        for principal_id in MEMBERS:
            memberships.create(
                CreateWorkspaceMembershipCommand(
                    membership_id=f"{workspace_id}-{principal_id}",
                    tenant_id=SCOPE.tenant_id,
                    workspace_id=workspace_id,
                    principal_id=principal_id,
                    role=WorkspaceMembershipRole.MEMBER,
                )
            )
    records = world.backend.records
    return SfxPorts(
        records=records,
        discovery_records=StoredDiscoveryRecords(records),
        memberships=memberships,
        clock=lambda: datetime.fromisoformat(at(30).isoformat()),
    )


def person(principal_id: str = "user-approver", workspace_id: str = SCOPE.workspace_id) -> SfxRequestContext:
    return SfxRequestContext(
        door="STUDIO",
        credential="IDP_BEARER",
        actor_kind="HUMAN",
        tenant_id=SCOPE.tenant_id,
        principal_id=principal_id,
        workspace_id=workspace_id,
    )


def order(opportunity_id: str) -> OpportunityBuildOrder:
    return OpportunityBuildOrder(opportunity_id, "en", "accounts payable", "stop overpaying", "INTERNAL")


def opened(
    world: World, sfx: SfxPorts, opportunity_id: str, who: SfxRequestContext | None = None
) -> OpportunityBuildEntry:
    return open_scenario_from_opportunity(sfx, portfolio(world), order(opportunity_id), who or person())


def accepted(world: World) -> str:
    opportunity_id = run_and_admit(world, RUN_ID, ("E1",), "15").new[0]
    decide(world, opportunity_id, "ACCEPTED")
    return opportunity_id


def discovery(world: World, build: OpportunityBuildEntry) -> DiscoveryRecord:
    artifact_id = sfx_artifact_id(build.scenario_id, "discovery")
    record = world.backend.records.current(SCOPE, artifact_id, DiscoveryRecord)
    assert record is not None
    return record


def test_an_accepted_opportunity_opens_a_scenario_of_unconfirmed_proposals(world: World) -> None:
    opportunity_id = accepted(world)
    sfx = ports(world)

    build = opened(world, sfx, opportunity_id)

    assert build.opportunity_id == opportunity_id and build.scenario_id != SCENARIO
    record = discovery(world, build)
    proposals = {fact.fact_id: fact for fact in record.inferred_facts}
    assert {fact.source for fact in proposals.values()} == {"INFERRED"}
    assert "Invoiced above the agreed price" in proposals["proposal.problem"].statement
    assert RUN_ID in proposals["proposal.evidence-1"].statement
    assert build.findings[0].finding_digest in proposals["proposal.evidence-1"].statement
    amount = proposals["proposal.amount-EUR"].statement
    assert "15 EUR" in amount and "Basis: recomputed" in amount and "neither a value estimate" in amount
    assert SCOPE.tenant_id in proposals["proposal.customer-scope"].statement
    records = world.backend.records
    artifact_id = sfx_artifact_id(build.scenario_id, "problem-statement")
    problem = records.current(SCOPE, artifact_id, BusinessProblemStatement)
    assert problem is not None and not problem.success_criteria
    kinds = {item.split(":")[2] for item in records.scenario_artifact_ids(SCOPE, build.scenario_id)}
    assert kinds == {"problem-statement", "lifecycle", "discovery", "opportunity-build"}
    (entry,) = portfolio(world).rebuild(SCOPE).entries
    assert [(item.scenario_id, item.work_item_id) for item in entry.answered_by] == [
        (build.scenario_id, build.work_item_id)
    ]

    confirm = c.ConfirmAssumptionCommand(
        workspace_id=SCOPE.workspace_id, scenario_id=build.scenario_id, fact_id="proposal.amount-EUR"
    )
    build_service_layer(sfx).invoke("sfx.confirm_assumption", confirm.model_dump_json().encode(), person())
    sources = {fact.fact_id: fact.source for fact in discovery(world, build).inferred_facts}
    assert sources["proposal.amount-EUR"] == "ANSWERED" and sources["proposal.problem"] == "INFERRED"


def test_a_repeated_call_returns_the_same_work_item_and_writes_nothing(world: World) -> None:
    opportunity_id = accepted(world)
    sfx = ports(world)
    first = opened(world, sfx, opportunity_id)
    version = discovery(world, first).version

    again = opened(world, sfx, opportunity_id, person("user-second"))

    assert again == first and discovery(world, first).version == version


def test_an_interrupted_call_is_continued_in_the_same_work_item(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    opportunity_id = accepted(world)
    sfx = ports(world)
    service = portfolio(world)

    def broken(scope: SfxScope, build: OpportunityBuildEntry) -> None:
        raise OSError("the process dies here")

    monkeypatch.setattr(service, "record_build", broken)
    with pytest.raises(OSError):
        open_scenario_from_opportunity(sfx, service, order(opportunity_id), person())

    build = opened(world, sfx, opportunity_id)

    ids = [fact.fact_id for fact in discovery(world, build).inferred_facts]
    assert ids.count("proposal.problem") == 1 and len(ids) == len(set(ids))


def code_of(world: World, opportunity_id: str, who: SfxRequestContext | None = None) -> str:
    with pytest.raises(SfxError) as caught:
        opened(world, ports(world), opportunity_id, who)
    return caught.value.code


def test_an_undecided_declined_or_foreign_opportunity_is_refused(world: World) -> None:
    opportunity_id = run_and_admit(world, RUN_ID, ("E1",), "15").new[0]
    assert code_of(world, opportunity_id) == "sfx.portfolio.not_accepted"
    decide(world, opportunity_id, "DECLINED")
    assert code_of(world, opportunity_id) == "sfx.portfolio.not_accepted"
    decide(world, opportunity_id, "ACCEPTED", minute=25)
    assert code_of(world, opportunity_id, person(workspace_id=OTHER_WORKSPACE)) == "sfx.portfolio.unknown"
    assert code_of(world, opportunity_id, person("user-stranger")) == "sfx.policy.not_a_workspace_member"
    agent = person().model_copy(update={"actor_kind": "AGENT"})
    assert code_of(world, opportunity_id, agent) == "sfx.policy.person_required"
    assert not portfolio(world).rebuild(SCOPE).entries[0].answered_by


def test_an_opportunity_whose_amount_changed_after_the_decision_is_refused(world: World) -> None:
    opportunity_id = accepted(world)
    dearer = changed(E1_OLD, "E1,INV-100,10,13.00,11.00,EUR")
    run_and_admit(world, "run-2", ("E1",), "20", content=dearer, minute=40)

    assert code_of(world, opportunity_id) == "sfx.portfolio.superseded"


def test_the_person_who_authored_a_finding_cannot_decide_on_it(world: World) -> None:
    opportunity_id = run_and_admit(world, RUN_ID, ("E1",), "15", content=CONTENT).new[0]
    assert AUTHOR.actor_kind == "HUMAN"

    with pytest.raises(ApprovalError) as caught:
        portfolio(world, rights(members=(AUTHOR.principal_id,))).decide(
            SCOPE,
            opportunity_id=opportunity_id,
            choice="ACCEPTED",
            reason="my own finding",
            approver=evidence(AUTHOR.principal_id, tenant_id=SCOPE.tenant_id),
            principal=CollaborativePrincipal(
                principal_id=AUTHOR.principal_id, principal_kind=PrincipalKind.HUMAN, tenant_id=SCOPE.tenant_id
            ),
            decided_at=at(20),
        )

    assert caught.value.code == "sfx.approval.self_approval"
