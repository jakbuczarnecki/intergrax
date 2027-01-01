# © Artur Czarnecki. All rights reserved.

"""SFP-S9-05: governed write path against a controlled system, including bypass attempts."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.idempotency_store import InvocationOperationIdentity
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationConsistencyError,
)
from intergrax.contracts.runtime_policy import PolicyAction
from pydantic import ValidationError

from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.execution.action_records import ActionOutcome, ActionParameter, ActionProposal
from agents.scenario_factory.execution.errors import ActionRefused
from agents.scenario_factory.tests.execution.write_support import SCOPE, Redrive, World

pytestmark = pytest.mark.unit


async def test_an_approved_proposal_is_written_once_and_recorded(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    assert world.system.writes == 0 and proposal.planned_changes
    approval = world.approve(proposal)
    outcome = await world.execute(proposal, approval)
    assert (outcome.status, world.system.writes, world.system.values["order-1"]) == ("APPLIED", 1, "closed")
    stored = world.records.current(SCOPE, outcome.artifact_id, ActionOutcome)
    assert stored is not None and stored == outcome
    assert stored.approval_binding_id == approval.binding_id
    request = world.authorization.requests[-1].meaningful_side_effect_request
    assert request is not None and request.side_effect_scope_digest == proposal.canonical_digest


async def test_no_write_without_the_approval_of_exactly_that_proposal(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    other = world.propose(request_ref="request-2", value="cancelled", name="proposal-2")
    approval = world.approve(other)
    with pytest.raises(ApprovalError) as missing:
        await world.execute(proposal, None)
    with pytest.raises(ApprovalError) as foreign:
        await world.execute(proposal, approval)
    forged = world.approve(proposal).model_copy(update={"binding_id": "binding-forged"})
    forged = type(forged).sealed(**forged.model_dump(exclude={"canonical_digest"}))
    with pytest.raises(ApprovalError) as unbacked:
        await world.execute(proposal, forged)
    assert [e.value.code for e in (missing, foreign, unbacked)] == [
        "sfx.approval.missing",
        "sfx.approval.stale_digest",
        "sfx.approval.no_binding",
    ]
    assert world.system.writes == 0


async def test_the_proposer_and_a_stale_review_are_refused_at_approval(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    with pytest.raises(ApprovalError, match="stale_digest|reviewed"):
        world.approve(proposal, "sha256:" + "1" * 64)
    with pytest.raises(ApprovalError, match="self-approval"):
        world.approve_as("user-author", world.propose(request_ref="r9", name="p9"))


async def test_a_superseded_proposal_is_not_written(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    world.propose(value="cancelled", version=2)
    with pytest.raises(ActionRefused, match="superseded"):
        await world.execute(proposal, approval)
    assert world.system.writes == 0


async def test_platform_authorization_is_required_and_must_be_consistent(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    world.authorization.action = PolicyAction.DENY
    with pytest.raises(ActionRefused, match="not_authorized"):
        await world.execute(proposal, approval)
    authorize = world.authorization.authorize

    def lying(*args: object, **kwargs: object) -> object:
        result = authorize(*args, **kwargs)  # type: ignore[arg-type]
        return type(result)(True, result.decision, result.enforcement_result, False)

    world.authorization.authorize = lying  # type: ignore[assignment,method-assign]
    with pytest.raises(MeaningfulSideEffectAuthorizationConsistencyError):
        await world.execute(proposal, approval)
    assert world.system.writes == 0


async def test_a_retry_creates_no_duplicate(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    first = await world.execute(proposal, approval)
    second = await world.execute(proposal, approval)
    assert (first.status, second.status, second.version) == ("APPLIED", "ALREADY_APPLIED", 2)
    again = world.propose(name="proposal-again", store=False)
    assert again.idempotency_key == proposal.idempotency_key
    world.records.append(SCOPE, again)
    third = await world.execute(again, world.approve(again))
    assert third.status == "ALREADY_APPLIED" and world.system.writes == 1


async def test_a_lost_acknowledgement_is_checked_and_not_repeated(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    world.system.timeout_after_apply = True
    outcome = await world.execute(proposal, approval)
    assert (outcome.status, outcome.connector_error) == ("APPLIED", "sfx.connector.timeout")
    assert world.system.writes == 1


async def test_an_unknown_outcome_is_checked_before_any_repeat(tmp_path: Path) -> None:
    world = World(tmp_path, redrive=Redrive())
    proposal = world.propose()
    approval = world.approve(proposal)
    world.system.timeout_after_apply = True
    world.system.blind_lookup = True
    first = await world.execute(proposal, approval)
    second = await world.execute(proposal, approval)
    assert (first.status, second.status) == ("UNKNOWN", "UNKNOWN")
    assert world.system.calls.count("apply") == 1
    world.system.blind_lookup = False
    world.system.calls.clear()
    third = await world.execute(proposal, approval)
    assert third.status == "ALREADY_APPLIED" and world.system.calls == ["lookup"]


async def test_a_repeat_of_a_write_not_found_needs_a_recovery_owner(tmp_path: Path) -> None:
    for redrive in (None, Redrive()):
        world = World(tmp_path, redrive=redrive)
        proposal = world.propose()
        approval = world.approve(proposal)
        world.system.timeout_before_apply = True
        assert (await world.execute(proposal, approval)).status == "NOT_APPLIED"
        world.system.timeout_before_apply = False
        world.system.calls.clear()
        if redrive is None:
            with pytest.raises(ActionRefused, match="repeat_not_admitted"):
                await world.execute(proposal, approval)
            assert world.system.calls == ["lookup"] and world.system.writes == 0
        else:
            assert (await world.execute(proposal, approval)).status == "APPLIED"
            assert world.system.calls.index("lookup") < world.system.calls.index("apply")
            assert world.system.writes == 1


async def test_an_acknowledged_write_that_is_missing_is_a_silent_loss(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    world.system.drop_write = True
    assert (await world.execute(proposal, approval)).status == "SILENT_LOSS"


async def test_a_changed_or_unreadable_resource_stops_the_write_before_any_effect(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    world.system.values["order-1"] = "shipped"
    with pytest.raises(ActionRefused, match="state_changed"):
        await world.execute(proposal, approval)
    world.system.dry_run_error = "sfx.connector.credential_expired"
    with pytest.raises(ActionRefused, match="credential_expired"):
        await world.execute(proposal, approval)
    world.system.dry_run_error = None
    world.system.values["order-1"] = "open"
    assert (await world.execute(proposal, approval)).status == "APPLIED"


async def test_compensation_takes_the_write_back_once(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    with pytest.raises(ActionRefused, match="nothing_to_compensate"):
        await world.compensate(proposal, approval)
    await world.execute(proposal, approval)
    with pytest.raises(ApprovalError):
        await world.compensate(proposal, None)
    first = await world.compensate(proposal, approval)
    second = await world.compensate(proposal, approval)
    assert (first.status, second.status) == ("COMPENSATED", "ALREADY_COMPENSATED")
    assert world.system.values["order-1"] == "open" and len(world.compensation.inputs) == 1
    sent = world.compensation.inputs[0]
    assert sent.original_side_effect_id == proposal.idempotency_key
    assert sent.compensation_tool_id == "reopen_order"
    with pytest.raises(ActionRefused, match="compensated"):
        await world.execute(proposal, approval)
    assert world.system.writes == 1


async def test_a_denied_compensation_is_reported_and_not_claimed(tmp_path: Path) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    await world.execute(proposal, approval)
    world.compensation.denied = True
    outcome = await world.compensate(proposal, approval)
    assert (outcome.status, outcome.connector_error) == ("NOT_APPLIED", "sfx.action.compensation_denied")
    assert world.system.values["order-1"] == "closed"


async def test_a_connector_crash_leaves_the_write_uncertain_and_a_running_write_blocks_another(
    tmp_path: Path,
) -> None:
    world = World(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    apply = world.system.apply

    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("connector bug")

    world.system.apply = crash  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        await world.execute(proposal, approval)
    world.system.apply = apply  # type: ignore[method-assign]
    with pytest.raises(ActionRefused, match="repeat_not_admitted"):
        await world.execute(proposal, approval)
    other = world.propose(request_ref="request-2", name="proposal-2")
    identity = InvocationOperationIdentity(
        tool_id="sfx.write.erp.update_order", operation_fingerprint=other.idempotency_key
    )
    world.ledger.claim(other.tenant_id, other.idempotency_key, "another-writer", 60, identity)
    with pytest.raises(ActionRefused, match="in_progress"):
        await world.execute(other, world.approve(other))
    assert world.system.writes == 0


def test_only_a_matched_write_operation_can_be_proposed(tmp_path: Path) -> None:
    world = World(tmp_path)
    for operation, code in (("read_orders", "not_a_write"), ("unmatched_write", "capability_gap"), ("x", "unknown")):
        with pytest.raises(ActionRefused, match=code):
            world.propose(operation_id=operation, store=False)


def test_a_proposal_carries_no_credential_and_no_forged_key(tmp_path: Path) -> None:
    world = World(tmp_path)
    for name in ("password", "api_key", "AccessToken"):
        with pytest.raises(ValidationError, match="credential"):
            ActionParameter(name=name, value="x")
    for reference in ("hunter2", "Bearer abc", "https://user:pw@host/x"):
        with pytest.raises(ValidationError):
            world.propose(connection_ref=reference, store=False)
    proposal = world.propose(store=False)
    with pytest.raises(ValidationError, match="idempotency_key"):
        ActionProposal.model_validate({**proposal.model_dump(mode="json"), "idempotency_key": "sha256:" + "0" * 64})
