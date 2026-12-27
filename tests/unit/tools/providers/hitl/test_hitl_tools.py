# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.human_approver import HumanApproverAuthMode, local_development_approver_evidence
from intergrax.runtime.human.models import (
    EscalationTarget,
    HumanDecisionRecord,
    HumanResponseVerdict,
    build_human_decision_record,
)
from intergrax.runtime.human.persistence_contract import InMemoryHumanDecisionPersistence
from intergrax.runtime.human.store import SQLiteHumanDecisionStore
from intergrax.tools.core.run_tenant_handler import RUN_TENANT_MISMATCH, RUN_TENANT_MISSING, RunTenantRefusedError
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.hitl.contracts import (
    HitlGetDecisionInput,
    HitlListForTaskInput,
    HitlListPendingInput,
    HitlSubmitResponseInput,
    HitlSummarizeQueueInput,
)
from intergrax.tools.providers.hitl.handlers import (
    HitlGetDecisionHandler,
    HitlListForTaskHandler,
    HitlListPendingHandler,
    HitlSubmitResponseHandler,
    HitlSummarizeQueueHandler,
)
from intergrax.tools.providers.hitl.service import (
    hitl_get_decision,
    hitl_list_for_task,
    hitl_list_pending,
    hitl_submit_response,
    hitl_summarize_queue,
)
from intergrax.tools.registry.wiring import ToolWiringContext

pytestmark = pytest.mark.unit


def _wiring(store: object, identity: RequestIdentity | None = None) -> ToolWiringContext:
    identity = identity or RequestIdentity(tenant_id="tenant-1", user_id="operator-1")
    return ToolWiringContext(
        human_decision_store=store,
        tenant_id="tenant-1",
        run_tenant_id="tenant-1",
        extras={"request_identity": identity},
    )


@pytest.fixture
def hitl_ctx(tmp_path: Path) -> ToolWiringContext:
    store = SQLiteHumanDecisionStore(db_path=tmp_path / "human.db")
    record = build_human_decision_record(
        task_id="task-1",
        tenant_id="tenant-1",
        approver=local_development_approver_evidence(tenant_id="tenant-1", actor_id="user-1"),
        verdict=HumanResponseVerdict.ESCALATE,
        response_text="needs review",
        escalation_target=EscalationTarget.HUMAN_OPERATOR,
    )
    store.record(record)
    return _wiring(store)


def test_hitl_list_pending(hitl_ctx: ToolWiringContext) -> None:
    out = hitl_list_pending(hitl_ctx, HitlListPendingInput(tenant_id="tenant-1"))
    assert out.used is True
    assert out.total == 1
    assert out.decisions[0].verdict == "escalate"


def test_hitl_get_decision(hitl_ctx: ToolWiringContext) -> None:
    pending = hitl_list_pending(hitl_ctx, HitlListPendingInput(tenant_id="tenant-1"))
    decision_id = pending.decisions[0].decision_id
    out = hitl_get_decision(
        hitl_ctx,
        HitlGetDecisionInput(tenant_id="tenant-1", decision_id=decision_id),
    )
    assert out.used is True
    assert out.found is True
    assert out.decision is not None
    assert out.decision.task_id == "task-1"


def test_hitl_summarize_queue(hitl_ctx: ToolWiringContext) -> None:
    out = hitl_summarize_queue(hitl_ctx, HitlSummarizeQueueInput(tenant_id="tenant-1"))
    assert out.used is True
    assert out.pending_escalations == 1
    assert out.counts_by_verdict["escalate"] == 1


def test_hitl_not_configured() -> None:
    with pytest.raises(RuntimeError, match="human_decision_store_not_configured"):
        hitl_list_pending(ToolWiringContext(run_tenant_id="tenant-1"), HitlListPendingInput(tenant_id="tenant-1"))


def test_hitl_submit_response(hitl_ctx: ToolWiringContext) -> None:
    out = hitl_submit_response(
        hitl_ctx,
        HitlSubmitResponseInput(
            tenant_id="tenant-1",
            task_id="task-2",
            user_id="operator-1",
            verdict="approve",
            response_text="looks good",
        ),
    )
    assert out.used is True
    assert out.recorded is True
    assert out.decision is not None
    assert out.decision.verdict == "approve"


def test_hitl_submit_response_uses_vendor_neutral_factory() -> None:
    store = InMemoryHumanDecisionPersistence()
    ctx = _wiring(store)
    out = hitl_submit_response(
        ctx,
        HitlSubmitResponseInput(
            tenant_id="tenant-1",
            task_id="task-3",
            user_id="operator-1",
            verdict="approve",
            response_text="approved without sqlite",
        ),
    )
    assert out.used is True
    assert out.recorded is True
    assert out.decision is not None
    listed = store.list_for_task("task-3", "tenant-1")
    assert len(listed) == 1
    assert isinstance(listed[0], HumanDecisionRecord)
    assert listed[0].verdict is HumanResponseVerdict.APPROVE


def test_hitl_list_for_task(hitl_ctx: ToolWiringContext) -> None:
    hitl_submit_response(
        hitl_ctx,
        HitlSubmitResponseInput(
            tenant_id="tenant-1",
            task_id="task-2",
            verdict="reject",
            response_text="no",
        ),
    )
    out = hitl_list_for_task(hitl_ctx, HitlListForTaskInput(tenant_id="tenant-1", task_id="task-2"))
    assert out.used is True
    assert out.total == 1
    assert out.decisions[0].verdict == "reject"


def _request(params: object, run_tenant: str | None = "tenant-1") -> ToolExecutionRequest:
    return ToolExecutionRequest(
        run_id="run-1", step_id="step/1", tool_id="hitl.test", input=params, run_tenant_id=run_tenant
    )


def _submit(user_id: str = "", tenant_id: str = "tenant-1") -> HitlSubmitResponseInput:
    return HitlSubmitResponseInput(tenant_id=tenant_id, task_id="task-9", user_id=user_id, verdict="approve")


_HITL_CALLS = [
    (HitlListPendingHandler, lambda tenant: HitlListPendingInput(tenant_id=tenant)),
    (HitlGetDecisionHandler, lambda tenant: HitlGetDecisionInput(tenant_id=tenant, decision_id="d")),
    (HitlSummarizeQueueHandler, lambda tenant: HitlSummarizeQueueInput(tenant_id=tenant)),
    (HitlSubmitResponseHandler, lambda tenant: _submit(tenant_id=tenant)),
    (HitlListForTaskHandler, lambda tenant: HitlListForTaskInput(tenant_id=tenant, task_id="task-9")),
]


@pytest.mark.parametrize(("handler", "params"), _HITL_CALLS)
@pytest.mark.parametrize(
    ("run_tenant", "asserted", "reason"),
    [
        ("tenant-2", "tenant-1", RUN_TENANT_MISMATCH),
        (None, "tenant-1", RUN_TENANT_MISSING),
        ("  ", "tenant-1", RUN_TENANT_MISSING),
    ],
    ids=["foreign", "missing", "blank"],
)
def test_hitl_tools_are_bound_to_the_run_tenant(
    handler: type, params: object, run_tenant: str | None, asserted: str, reason: str
) -> None:
    store = MagicMock(spec=InMemoryHumanDecisionPersistence)

    with pytest.raises(RunTenantRefusedError) as refused:
        handler(_wiring(store)).execute(_request(params(asserted), run_tenant))

    assert refused.value.reason == reason
    assert store.mock_calls == []


@pytest.mark.parametrize("asserted_user", ["", "operator-1"])
def test_approver_is_the_trusted_run_identity_and_marked_unverified(asserted_user: str) -> None:
    store = InMemoryHumanDecisionPersistence()

    out = HitlSubmitResponseHandler(_wiring(store)).execute(_request(_submit(asserted_user)))

    assert out.recorded is True
    assert out.decision is not None
    assert out.decision.approver_auth_mode == HumanApproverAuthMode.LOCAL_DEVELOPMENT.value
    [record] = store.list_for_task("task-9", "tenant-1")
    assert record.approver.user_id == "operator-1"


@pytest.mark.parametrize(
    ("identity", "asserted_user", "reason"),
    [
        (None, "someone-else", "approver_user_id_conflicts_with_identity"),
        (RequestIdentity(tenant_id="tenant-1"), "someone-else", "approver_identity_required"),
        (
            RequestIdentity(tenant_id="tenant-1", user_id="svc", principal_type=PrincipalType.SERVICE),
            "",
            "approver_identity_not_human",
        ),
        (RequestIdentity(tenant_id="tenant-2", user_id="operator-1"), "", "approver_identity_tenant_mismatch"),
    ],
    ids=["caller-named", "no-user", "service", "foreign-tenant"],
)
def test_caller_never_chooses_the_approver(identity: RequestIdentity | None, asserted_user: str, reason: str) -> None:
    store = InMemoryHumanDecisionPersistence()

    out = HitlSubmitResponseHandler(_wiring(store, identity)).execute(_request(_submit(asserted_user)))

    assert (out.recorded, out.reason) == (False, reason)
    assert store.list_for_task("task-9", "tenant-1") == []


def test_no_identity_records_no_approver() -> None:
    store = InMemoryHumanDecisionPersistence()
    ctx = ToolWiringContext(human_decision_store=store, tenant_id="tenant-1")

    out = HitlSubmitResponseHandler(ctx).execute(_request(_submit("someone-else")))

    assert (out.recorded, out.reason) == (False, "approver_identity_required")
    assert store.list_for_task("task-9", "tenant-1") == []


@pytest.mark.parametrize("notes", ["", "seen by the operator"])
def test_a_recorded_response_carries_its_tool_origin(notes: str) -> None:
    store = InMemoryHumanDecisionPersistence()
    params = _submit().model_copy(update={"notes": notes})

    out = HitlSubmitResponseHandler(_wiring(store)).execute(_request(params))

    [record] = store.list_for_task("task-9", "tenant-1")
    assert record.notes == f"[recorded-by:hitl.submit_response] {notes}".rstrip()
    assert out.decision is not None
    assert out.decision.notes == record.notes


@pytest.mark.parametrize(
    "notes",
    ["[recorded-by:operator] ok", "ok [RECORDED-BY:hitl.submit_response]"],
)
def test_caller_notes_cannot_imitate_the_origin_marker(notes: str) -> None:
    store = InMemoryHumanDecisionPersistence()
    params = _submit().model_copy(update={"notes": notes})

    out = HitlSubmitResponseHandler(_wiring(store)).execute(_request(params))

    assert (out.recorded, out.reason) == (False, "notes_origin_marker_reserved")
    assert store.list_for_task("task-9", "tenant-1") == []
