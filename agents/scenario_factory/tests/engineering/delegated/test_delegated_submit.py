# © Artur Czarnecki. All rights reserved.

"""SFS-W3-03: delegated engineering intents under a grant (REQ-R2-011)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.engineering import TenantMismatch
from agents.scenario_factory.engineering.agentic import (
    DelegatedSubmitRefused,
    DraftRefused,
    HumanSubmitRequired,
    SubmissionConflict,
    SubmissionInFlight,
)
from agents.scenario_factory.engineering.delegated import (
    DelegatedUse,
    DelegationDisabled,
    DelegationScopeRefused,
    GrantRefused,
    SefGrantValidationMissing,
)
from agents.scenario_factory.tests.engineering.agentic import support as s
from agents.scenario_factory.tests.engineering.delegated import support as d


def _hand_off(world: d.World, draft: Any) -> Any:
    return world.adapter.hand_off(
        tenant_id=s.TENANT, request=d.request(draft), blueprint=d.blueprint(), workspace_root=Path(".")
    )


def _nothing_sent(world: d.World) -> None:
    assert not world.client.submits and not world.uses()


def test_off_by_default(tmp_path: Path) -> None:
    world = d.World(tmp_path, enabled=False)
    with pytest.raises(DelegationDisabled):
        world.draft()
    _nothing_sent(world)


def test_refused_without_the_sef_capability(tmp_path: Path) -> None:
    draft = d.World(tmp_path / "a").draft()
    world = d.World(tmp_path / "b", with_capability=False)
    with pytest.raises(SefGrantValidationMissing):
        world.submit(draft)
    _nothing_sent(world)


def test_refused_when_sef_does_not_accept_the_grant(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    world.capability.accepts = False
    with pytest.raises(SefGrantValidationMissing):
        world.submit(world.draft())
    _nothing_sent(world)


def test_derivation_is_deterministic_and_bound(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    assert world.draft() == draft
    for bound in ("grant-1", d.MISSION, d.CANDIDATE, d.blueprint().canonical_digest):
        assert bound in draft.text_untrusted
    assert draft.operator_id == d.approval().approver.principal_id
    _nothing_sent(world)


def test_submit_sends_once_and_reserves_once(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    job = world.submit(draft)
    assert world.submit(draft) == job
    assert world.client.submits == [(s.TENANT, draft.intent_id)]
    assert world.uses() == ["OPEN"]
    assert _hand_off(world, draft).sef_job_ref == job


def test_a_missing_grant_refuses(tmp_path: Path) -> None:
    world = d.World(tmp_path, with_grant=False)
    with pytest.raises(GrantRefused):
        world.draft()


def test_a_grant_without_a_delegation_reference_refuses(tmp_path: Path) -> None:
    world = d.World(tmp_path, envelope={"delegation_grant_ref": None})
    with pytest.raises(GrantRefused):
        world.draft()


def test_an_expired_grant_refuses(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    world.clock.now = d.START + timedelta(hours=5)
    with pytest.raises(GrantRefused) as refused:
        world.submit(draft)
    assert refused.value.reason == "expired"
    _nothing_sent(world)


def test_a_revoked_grant_refuses(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    world.revoke()
    with pytest.raises(GrantRefused) as refused:
        world.submit(draft)
    assert refused.value.reason == "revoked"
    _nothing_sent(world)


def test_revocation_right_before_the_reservation(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    world.capability.on_ask = world.revoke
    with pytest.raises(GrantRefused) as refused:
        world.submit(draft)
    assert refused.value.reason == "revoked"
    _nothing_sent(world)


def test_a_grant_that_is_not_activated_refuses(tmp_path: Path) -> None:
    world = d.World(tmp_path, activated=False)
    with pytest.raises(GrantRefused):
        world.submit(world.draft())
    _nothing_sent(world)


@pytest.mark.parametrize(
    "changes",
    [
        {"asset_refs": ("asset:other",)},
        {"currency": "EUR"},
        {"estimated_cost": 101},
        {"estimated_cost": None},
    ],
)
def test_the_grant_budget_and_assets_hold(tmp_path: Path, changes: dict[str, Any]) -> None:
    world = d.World(tmp_path)
    fields: dict[str, Any] = {
        "iteration_id": "iteration-1",
        "asset_refs": (d.ASSET,),
        "currency": "PLN",
        "estimated_cost": 10,
        **changes,
    }
    with pytest.raises(GrantRefused):
        world.submit(world.draft(), use=DelegatedUse(**fields))
    _nothing_sent(world)


def test_a_grant_without_engineering_jobs_refuses(tmp_path: Path) -> None:
    world = d.World(tmp_path, envelope={"allowed_effect_classes": ["SANDBOX_RUN"]})
    with pytest.raises(DelegationScopeRefused):
        world.draft()


@pytest.mark.parametrize("mission", [{"execution_mode": "ASSISTED"}, {"lifecycle_phase": "CHAMPION_FROZEN"}])
def test_only_a_running_bounded_mission_sends(tmp_path: Path, mission: dict[str, Any]) -> None:
    world = d.World(tmp_path, mission=mission)
    with pytest.raises(DelegationScopeRefused):
        world.submit(world.draft())
    _nothing_sent(world)


def test_no_bypass_of_the_human_submit(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    with pytest.raises(DelegatedSubmitRefused):
        world.adapter.submit(
            tenant_id=s.TENANT,
            request=d.request(draft),
            blueprint=d.blueprint(),
            specification=d.specification(),
            test_plan=d.test_plan(),
            evidence=s.evidence(),
            delegation_grant_ref="grant-1",
        )
    human = world.adapter.prepare_draft(
        tenant_id=s.TENANT,
        approval_ref="approval-1",
        blueprint=d.blueprint(),
        specification=d.specification(),
        test_plan=d.test_plan(),
    )
    with pytest.raises(DraftRefused):
        world.submit(human)
    with pytest.raises(HumanSubmitRequired):
        _hand_off(world, draft)
    _nothing_sent(world)


def test_concurrent_submit_sends_once(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()

    def attempt() -> object:
        try:
            return world.submit(draft)
        except SubmissionInFlight as refused:
            return refused

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: attempt(), range(8)))
    assert world.client.submits == [(s.TENANT, draft.intent_id)]
    assert world.uses() == ["OPEN"]


def test_crash_after_send_recovers_without_a_second_send(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    world.ledger.lose_next_record = True
    with pytest.raises(ConnectionError):
        world.submit(draft)
    # The outcome is unknown to the grant: its use is unmeasured and blocks further uses.
    assert world.uses() == ["UNMEASURED"]
    world.revoke()
    assert _hand_off(world, draft).sef_job_ref.intent_id == draft.intent_id
    assert world.client.submits == [(s.TENANT, draft.intent_id)]


def test_a_later_revision_keeps_the_intent(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    world.iterate(2, phase="HANDOFF_PENDING")
    assert world.draft() == draft


def test_another_tenant_gets_nothing(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    with pytest.raises(TenantMismatch):
        world.draft(tenant_id="tenant-other")
    with pytest.raises(TenantMismatch):
        world.submit(draft, tenant_id="tenant-other")
    _nothing_sent(world)


def _human_draft(world: d.World) -> Any:
    return world.adapter.prepare_draft(
        tenant_id=s.TENANT,
        approval_ref="approval-1",
        blueprint=d.blueprint(),
        specification=d.specification(),
        test_plan=d.test_plan(),
    )


def _human_submit(world: d.World) -> Any:
    return world.adapter.submit(
        tenant_id=s.TENANT,
        request=d.request(_human_draft(world)),
        blueprint=d.blueprint(),
        specification=d.specification(),
        test_plan=d.test_plan(),
        evidence=s.evidence(),
    )


def test_the_record_names_the_actor_and_the_grant(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    world.submit(draft)
    record = world.ledger.get(tenant_id=s.TENANT, intent_id=draft.intent_id)
    assert record is not None
    assert (record.path, record.submitted_by, record.grant_ref) == ("DELEGATED", d.AGENT.principal_id, "grant-1")
    assert record.envelope_digest is not None and record.envelope_digest in draft.text_untrusted


def test_ho2_never_passes_for_a_delegated_submit(tmp_path: Path) -> None:
    world = d.World(tmp_path / "store")
    draft = world.draft()
    world.submit(draft)
    report = world.adapter.verify_delivery(
        tenant_id=s.TENANT, request=d.request(draft), blueprint=d.blueprint(), delivered_root=tmp_path
    )
    assert not report.check("HO2_HUMAN_SUBMIT").passed
    assert "delegation grant" in (report.check("HO2_HUMAN_SUBMIT").reason or "")


def test_a_human_submission_blocks_the_delegated_path(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    _human_submit(world)
    with pytest.raises(SubmissionConflict):
        world.submit(draft)
    assert len(world.client.submits) == 1 and not world.uses()


def test_a_delegated_submission_blocks_the_human_path(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    world.submit(world.draft())
    with pytest.raises(SubmissionConflict):
        _human_submit(world)
    assert len(world.client.submits) == 1


def test_a_refusal_before_the_send_gives_the_claim_back(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    draft = world.draft()
    world.capability.accepts = False
    with pytest.raises(SefGrantValidationMissing):
        world.submit(draft)
    world.capability.accepts = True
    world.submit(draft)
    assert world.client.submits == [(s.TENANT, draft.intent_id)]


def test_the_draft_states_the_hypothesis_of_its_iteration(tmp_path: Path) -> None:
    world = d.World(tmp_path, hypothesis="Match totals before the tax line.")
    block = json.loads(world.draft().text_untrusted)["delegation"]
    assert block["improvement_hypothesis"] == "Match totals before the tax line."


def test_the_grant_of_another_mission_refuses(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    with pytest.raises(GrantRefused):
        world.draft(mission_id="mission-other")


def test_an_unknown_candidate_refuses(tmp_path: Path) -> None:
    world = d.World(tmp_path)
    with pytest.raises(DelegationScopeRefused):
        world.draft(candidate_id="candidate-other")
