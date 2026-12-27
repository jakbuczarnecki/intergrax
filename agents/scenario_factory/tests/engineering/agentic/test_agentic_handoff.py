# © Artur Czarnecki. All rights reserved.

"""SFS-W2-08: flag, draft, human submit (HO-2), idempotency, recovery, tenant isolation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import PrincipalKind
from intergrax.contracts.human_approver import HumanApproverAuthMode

from agents.scenario_factory import contracts as c
from agents.scenario_factory.engineering import BlueprintRefused, EngineeringHandoffPort, TenantMismatch
from agents.scenario_factory.engineering.agentic import (
    AgenticEngineeringAdapter,
    AgenticEngineeringDisabled,
    DelegatedSubmitRefused,
    DraftRefused,
    HumanSubmitRequired,
    SubmissionConflict,
    SubmissionInFlight,
    SubmitRefused,
)
from agents.scenario_factory.tests.engineering.agentic import support as s


def _hand_off(harness: s.Harness, draft: c.SefIntentDraft) -> Any:
    return harness.adapter.hand_off(
        tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), workspace_root=Path.cwd()
    )


def test_adapter_satisfies_the_port() -> None:
    assert isinstance(s.Harness().adapter, EngineeringHandoffPort)


def test_off_by_default() -> None:
    adapter = AgenticEngineeringAdapter(approvals=s.Approvals(), ledger=s.Ledger(), client=s.SefClient())
    with pytest.raises(AgenticEngineeringDisabled):
        adapter.prepare_draft(
            tenant_id=s.TENANT,
            approval_ref="approval-1",
            blueprint=s.blueprint(),
            specification=s.specification(),
            test_plan=s.test_plan(),
        )


@pytest.mark.parametrize(("enabled", "with_client"), [(False, True), (True, False)])
def test_every_call_is_refused_without_flag_and_client(enabled: bool, with_client: bool) -> None:
    draft = s.Harness().draft()
    harness = s.Harness(enabled=enabled, with_client=with_client)
    calls = (
        harness.draft,
        lambda: harness.submit(draft),
        lambda: _hand_off(harness, draft),
        lambda: harness.adapter.verify_delivery(
            tenant_id=s.TENANT, request=s.request(draft), blueprint=s.blueprint(), delivered_root=Path.cwd()
        ),
    )
    for call in calls:
        with pytest.raises(AgenticEngineeringDisabled):
            call()
    assert not harness.client.submits and not harness.ledger.records


def test_draft_is_reproducible_and_carries_the_approved_digests() -> None:
    harness = s.Harness()
    draft = harness.draft()
    assert draft == harness.draft()
    assert draft.operator_id == s.approval().approver.principal_id
    for digest in (s.blueprint(), s.specification(), s.test_plan()):
        assert digest.canonical_digest in draft.text_untrusted
    assert not harness.client.submits


def test_draft_refuses_a_test_plan_of_another_blueprint() -> None:
    other = s.test_plan(blueprint_ref=s.blueprint(scenario_slug="other").artifact_ref())
    with pytest.raises(BlueprintRefused):
        s.Harness().adapter.prepare_draft(
            tenant_id=s.TENANT,
            approval_ref="approval-1",
            blueprint=s.blueprint(),
            specification=s.specification(),
            test_plan=other,
        )


def test_hand_off_never_submits() -> None:
    harness = s.Harness()
    with pytest.raises(HumanSubmitRequired):
        _hand_off(harness, harness.draft())
    assert not harness.client.submits


def test_human_submit_returns_a_reference_only() -> None:
    harness = s.Harness()
    draft = harness.draft()
    job = harness.submit(draft)
    result = _hand_off(harness, draft)
    assert result.sef_job_ref == job and result.output is None
    assert harness.client.submits == [(s.TENANT, draft.intent_id)]


@pytest.mark.parametrize(
    "overrides",
    [
        {"auth_mode": HumanApproverAuthMode.API_KEY},
        {"auth_mode": HumanApproverAuthMode.LOCAL_DEVELOPMENT},
        {"principal_type": PrincipalType.SERVICE},
        {"principal_kind": PrincipalKind.AGENT},
        {"actor_kind": "AGENT"},
        {"credential": "API_KEY"},
        {"door": "CLI"},
        {"mode": "BOUNDED_AUTONOMOUS"},
        {"subject": "someone-else"},
    ],
)
def test_no_submit_without_the_human_approver(overrides: dict[str, Any]) -> None:
    harness = s.Harness()
    with pytest.raises(SubmitRefused):
        harness.submit(harness.draft(), evidence=s.evidence(**overrides))
    assert not harness.client.submits and not harness.ledger.records


def test_delegated_submit_is_refused() -> None:
    harness = s.Harness()
    with pytest.raises(DelegatedSubmitRefused):
        harness.submit(harness.draft(), delegation_grant_ref="grant-1")
    assert not harness.client.submits


def test_an_edited_draft_is_refused() -> None:
    harness = s.Harness()
    draft = harness.draft().model_copy(update={"text_untrusted": "build something else"})
    with pytest.raises(DraftRefused):
        harness.submit(draft)


def test_resubmit_has_no_second_effect() -> None:
    harness = s.Harness()
    draft = harness.draft()
    assert harness.submit(draft) == harness.submit(draft)
    assert len(harness.client.submits) == 1


def test_a_live_claim_blocks_a_second_send() -> None:
    harness = s.Harness()
    harness.ledger.busy = True
    with pytest.raises(SubmissionInFlight):
        harness.submit(harness.draft())
    assert not harness.client.submits


def test_crash_between_submit_and_record_recovers() -> None:
    harness = s.Harness()
    draft = harness.draft()
    harness.ledger.lose_next_record = True
    with pytest.raises(ConnectionError):
        harness.submit(draft)
    assert harness.submit(draft).job_id == s.JOB_ID
    assert len(harness.client.submits) == 1


def test_hand_off_recovers_the_job_without_sending() -> None:
    harness = s.Harness()
    draft = harness.draft()
    harness.ledger.lose_next_record = True
    with pytest.raises(ConnectionError):
        harness.submit(draft)
    assert _hand_off(harness, draft).sef_job_ref.job_id == s.JOB_ID
    assert len(harness.client.submits) == 1


def test_a_late_answer_with_another_job_is_refused() -> None:
    harness = s.Harness()
    draft = harness.draft()
    send = harness.client.submit_intent

    def overtaken(*, tenant_id: str, intent: c.SefIntentDraft) -> c.SefJobRef:
        first = c.SefJobRef(job_id="sef-job-0", intent_id=intent.intent_id, execution_record_digest=None)
        harness.ledger.record_job(tenant_id=tenant_id, intent_id=intent.intent_id, job=first)
        return send(tenant_id=tenant_id, intent=intent)

    harness.client.submit_intent = overtaken  # type: ignore[method-assign]
    with pytest.raises(SubmissionConflict):
        harness.submit(draft)
    record = harness.ledger.get(tenant_id=s.TENANT, intent_id=draft.intent_id)
    assert record is not None and record.job is not None and record.job.job_id == "sef-job-0"


def test_an_answer_for_another_intent_is_refused() -> None:
    harness = s.Harness()
    draft = harness.draft()
    harness.client.jobs[(s.TENANT, draft.intent_id)] = c.SefJobRef(
        job_id=s.JOB_ID, intent_id="another", execution_record_digest=None
    )
    with pytest.raises(SubmissionConflict):
        harness.submit(draft)


def test_another_tenant_reaches_nothing() -> None:
    harness = s.Harness()
    draft = harness.draft()
    harness.submit(draft)
    with pytest.raises(TenantMismatch):
        harness.adapter.hand_off(
            tenant_id="tenant-other", request=s.request(draft), blueprint=s.blueprint(), workspace_root=Path.cwd()
        )
    with pytest.raises(TenantMismatch):
        harness.submit(draft, evidence=s.evidence(tenant_id="tenant-other"))
    assert harness.ledger.get(tenant_id="tenant-other", intent_id=draft.intent_id) is None
    assert len(harness.client.submits) == 1
