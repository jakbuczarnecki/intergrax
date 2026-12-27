# © Artur Czarnecki. All rights reserved.

"""SFS-W3-03: delegated engineering intents under a grant (REQ-R2-011)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.engineering import TenantMismatch
from agents.scenario_factory.engineering.agentic import (
    DelegatedSubmitRefused,
    DraftRefused,
    HumanSubmitRequired,
    SubmissionInFlight,
)
from agents.scenario_factory.engineering.delegated import (
    DelegationDisabled,
    DelegationScopeRefused,
    GrantRefused,
    SefGrantValidationMissing,
)
from agents.scenario_factory.tests.engineering.agentic import support as s
from agents.scenario_factory.tests.engineering.delegated import support as d


def _nothing_sent(harness: d.Harness) -> None:
    assert not harness.client.submits and not harness.grants.consumed


def test_off_by_default() -> None:
    harness = d.Harness(enabled=False)
    with pytest.raises(DelegationDisabled):
        harness.draft()
    _nothing_sent(harness)


def test_refused_without_the_sef_capability() -> None:
    enabled = d.Harness()
    draft = enabled.draft()
    harness = d.Harness(with_capability=False)
    with pytest.raises(SefGrantValidationMissing):
        harness.submit(draft)
    _nothing_sent(harness)


def test_refused_when_sef_does_not_accept_the_grant() -> None:
    harness = d.Harness()
    harness.capability.accepts = False
    with pytest.raises(SefGrantValidationMissing):
        harness.submit(harness.draft())
    _nothing_sent(harness)


def test_derivation_is_deterministic_and_bound() -> None:
    harness = d.Harness()
    draft = harness.draft()
    assert harness.draft() == draft
    for bound in (d.GRANT, d.MISSION, d.CANDIDATE, s.blueprint().canonical_digest):
        assert bound in draft.text_untrusted
    assert draft.operator_id == s.approval().approver.principal_id
    _nothing_sent(harness)


def test_submit_sends_once_and_consumes_once() -> None:
    harness = d.Harness()
    draft = harness.draft()
    job = harness.submit(draft)
    assert harness.submit(draft) == job
    assert harness.client.submits == [(s.TENANT, draft.intent_id)]
    assert len(harness.grants.consumed) == 1 and harness.grants.calls == 1


@pytest.mark.parametrize("outcome", ["MISSING", "EXPIRED", "REVOKED", "EXHAUSTED", "FOREIGN", "UNVERIFIABLE"])
def test_each_grant_defect_refuses_the_send(outcome: Any) -> None:
    harness = d.Harness()
    draft = harness.draft()
    harness.grants.defect = outcome
    with pytest.raises(GrantRefused):
        harness.submit(draft)
    _nothing_sent(harness)


@pytest.mark.parametrize(
    "view",
    [
        None,
        d.grant_view(tenant_id="tenant-other"),
        d.grant_view(grant_ref="grant-other"),
        d.grant_view(expires_at="2000-01-01T00:00:00.000000Z"),
    ],
)
def test_an_unusable_grant_view_refuses(view: Any) -> None:
    harness = d.Harness()
    harness.grants.view = view
    with pytest.raises(GrantRefused):
        harness.draft()


@pytest.mark.parametrize(
    "overrides",
    [
        {"mission_id": "mission-other"},
        {"goal_digest": "sha256:" + "c" * 64},
        {"blueprint_digest": "sha256:" + "c" * 64},
        {"allowed_workspace_roots": ("applications/invoice",)},
        {"allowed_modes": ()},
        {"deny_egress": False},
        {"issuer_operator_id": "someone-else"},
    ],
)
def test_the_intent_never_extends_the_grant(overrides: dict[str, Any]) -> None:
    harness = d.Harness()
    harness.grants.view = d.grant_view(**overrides)
    with pytest.raises(DelegationScopeRefused):
        harness.draft()


@pytest.mark.parametrize("overrides", [{"execution_mode": "ASSISTED"}, {"lifecycle_phase": "CLOSED"}])
def test_only_a_running_bounded_mission_sends(overrides: dict[str, Any]) -> None:
    harness = d.Harness()
    harness.missions.record = d.mission(**overrides)
    with pytest.raises(DelegationScopeRefused):
        harness.submit(harness.draft())
    _nothing_sent(harness)


def test_revocation_between_derivation_and_send() -> None:
    harness = d.Harness()
    draft = harness.draft()
    harness.grants.defect = "REVOKED"
    with pytest.raises(GrantRefused):
        harness.submit(draft)
    _nothing_sent(harness)


def test_grant_withdrawn_right_before_the_send() -> None:
    harness = d.Harness()
    draft = harness.draft()
    harness.grants.revoke_after_reads = harness.grants.reads + 1
    with pytest.raises(GrantRefused):
        harness.submit(draft)
    _nothing_sent(harness)


def test_no_bypass_of_the_human_submit() -> None:
    harness = d.Harness()
    draft = harness.draft()
    with pytest.raises(GrantRefused):
        harness.submit(draft, grant_ref="")
    with pytest.raises(DelegatedSubmitRefused):
        harness.adapter.submit(
            tenant_id=s.TENANT,
            request=s.request(draft),
            blueprint=s.blueprint(),
            specification=s.specification(),
            test_plan=s.test_plan(),
            evidence=s.evidence(),
            delegation_grant_ref=d.GRANT,
        )
    human = harness.adapter.prepare_draft(
        tenant_id=s.TENANT,
        approval_ref="approval-1",
        blueprint=s.blueprint(),
        specification=s.specification(),
        test_plan=s.test_plan(),
    )
    with pytest.raises(DraftRefused):
        harness.submit(human)
    with pytest.raises(HumanSubmitRequired):
        harness.adapter.hand_off(
            tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), workspace_root=Path(".")
        )
    _nothing_sent(harness)


def test_hand_off_returns_the_delegated_job() -> None:
    harness = d.Harness()
    draft = harness.draft()
    job = harness.submit(draft)
    result = harness.adapter.hand_off(
        tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), workspace_root=Path(".")
    )
    assert result.sef_job_ref == job


def test_concurrent_submit_sends_once() -> None:
    harness = d.Harness()
    draft = harness.draft()

    def attempt() -> object:
        try:
            return harness.submit(draft)
        except SubmissionInFlight as refused:
            return refused

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: attempt(), range(8)))
    assert harness.client.submits == [(s.TENANT, draft.intent_id)]
    assert len(harness.grants.consumed) == 1


def test_crash_after_send_recovers_without_a_second_send() -> None:
    harness = d.Harness()
    draft = harness.draft()
    harness.ledger.lose_next_record = True
    with pytest.raises(ConnectionError):
        harness.submit(draft)
    harness.grants.defect = "REVOKED"
    result = harness.adapter.hand_off(
        tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), workspace_root=Path(".")
    )
    assert result.sef_job_ref.intent_id == draft.intent_id
    assert harness.client.submits == [(s.TENANT, draft.intent_id)]
    assert len(harness.grants.consumed) == 1 and harness.grants.calls == 1


def test_a_spent_budget_refuses_another_candidate() -> None:
    harness = d.Harness()
    harness.grants.consumed.add((s.TENANT, d.GRANT, "sfx-intent-earlier"))
    with pytest.raises(GrantRefused):
        harness.submit(harness.draft())
    assert not harness.client.submits


def test_a_later_revision_keeps_the_intent() -> None:
    harness = d.Harness()
    draft = harness.draft()
    harness.missions.history = (d.iteration(), d.iteration(2, phase="HANDOFF_PENDING"))
    assert harness.draft() == draft


def test_another_tenant_gets_nothing() -> None:
    harness = d.Harness()
    draft = harness.draft()
    with pytest.raises(TenantMismatch):
        harness.draft(tenant_id="tenant-other")
    with pytest.raises(TenantMismatch):
        harness.submit(draft, tenant_id="tenant-other")
    _nothing_sent(harness)
