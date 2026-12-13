# © Artur Czarnecki. All rights reserved.

"""Witness tests for ``prepare_agent_governance_grant_for_reentry`` (allowed path and refusals)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_governance_grant_lifecycle_port import (
    AgentGovernanceGrantLifecycleOutcome,
)
from intergrax.contracts.agent_governance_hitl import AgentGovernanceGrantLifecycleState
from intergrax.contracts.execution.suspended_operation.payload_catalog import (
    CODE_EXEC_INPUT_SCHEMA_ID,
    ExecutionBoundCatalogToolOperationPayload,
)
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.contracts.lease_claim import LeaseOwnership
from intergrax.runtime.agent_governance.grant_verifier import AgentGovernanceGrantVerificationError
from intergrax.runtime.execution.suspended_operation.agent_governance_reentry_grant import (
    AgentGovernanceReentryGrantError,
    prepare_agent_governance_grant_for_reentry,
)
from intergrax.runtime.human.agent_governance_grant_lifecycle import (
    TaskAgentGovernanceGrantLifecycleAdapter,
)
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.providers.sandbox.contracts import CodeExecInput
from pydantic import BaseModel
from tests.unit.runtime.architecture.test_uca_6c_r6_r5_foundation_hardening_gates import (
    _grant,
    _pending,
    _requirement,
)
from tests.unit.runtime.human.test_agent_governance_grant_lifecycle_h1 import (
    _MemoryTaskCheckpointStore,
    _seed_checkpoint,
    _task,
)

pytestmark = pytest.mark.unit

_OWNER = "owner-a"


class _Io(BaseModel):
    pass


class _RecordingVerifier:
    """Stands in for the grant verifier: records the call and returns a sentinel."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self._error = error
        self.sentinel = object()

    def verify_for_resume(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self.sentinel


def _contract() -> ToolContract:
    return ToolContract(
        tool_id="code.exec",
        name="code.exec",
        description="test",
        input_schema=_Io,
        output_schema=_Io,
        error_mapping={},
        side_effects=True,
        category="approve_payment",
    )


def _ownership(*, owner_id: str = _OWNER, fence: int = 1, seconds: int = 300) -> LeaseOwnership:
    return LeaseOwnership(
        owner_id=owner_id,
        lease_expires_at=datetime.now(UTC) + timedelta(seconds=seconds),
        fence=fence,
    )


class _Setup:
    def __init__(self, *, with_grant: bool = True, with_pending: bool = True) -> None:
        self.requirement = _requirement()
        self.pending = _pending(self.requirement)
        self.task = _task()
        self.task.task_id = self.pending.task_id
        self.store = _MemoryTaskCheckpointStore()
        _seed_checkpoint(self.task, self.store)
        self.adapter = TaskAgentGovernanceGrantLifecycleAdapter(task=self.task, checkpoint_store=self.store)
        if with_grant:
            persisted = self.adapter.persist_available_grant(
                task_id=self.pending.task_id,
                tenant_id=self.task.tenant_id,
                expected_lifecycle_revision=0,
                grant=_grant(self.requirement, self.pending),
            )
            assert persisted.outcome is AgentGovernanceGrantLifecycleOutcome.APPLIED
        if with_pending:
            self.task.runtime.governance.agent_governance_hitl_pending = self.pending
        self.payload = ExecutionBoundCatalogToolOperationPayload(
            tool_id="code.exec",
            tool_input_schema_id=CODE_EXEC_INPUT_SCHEMA_ID,
            tool_input=CodeExecInput(code="print(1)", language="python"),
            tenant_id=self.task.tenant_id,
            task_id=str(self.pending.task_id),
            run_id=str(self.pending.run_id),
            agent_id=self.pending.agent_id,
            step_id=self.pending.step_id,
            invocation_scope_id=self.pending.agent_governance_invocation_scope_id,
            idempotency_key=self.pending.idempotency_key,
        )
        self.state = SimpleNamespace(
            tenant_id=self.task.tenant_id,
            task_id=str(self.pending.task_id),
            run_id=str(self.pending.run_id),
        )

    def prepare(self, verifier: object, *, ownership: LeaseOwnership | None = None):
        token = bind_active_execution_identity(run_id=mint_run_id(), attempt_id=mint_attempt_id())
        try:
            return prepare_agent_governance_grant_for_reentry(
                task=self.task,
                checkpoint_store=self.store,
                payload=self.payload,
                contract=_contract(),
                state=self.state,  # type: ignore[arg-type]
                claim_ownership=ownership or _ownership(),
                pause_generation=1,
                lease_seconds=120,
                verifier=verifier,  # type: ignore[arg-type]
            )
        finally:
            reset_active_execution_identity(token)

    def reload(self):
        return self.adapter.load(task_id=self.task.task_id, tenant_id=self.task.tenant_id)


def test_available_grant_is_reserved_for_the_claim_owner_and_verified() -> None:
    setup = _Setup()
    verifier = _RecordingVerifier()

    result = setup.prepare(verifier)

    assert result.verified is verifier.sentinel
    assert result.lifecycle_record.lifecycle_state is AgentGovernanceGrantLifecycleState.RESERVED
    assert result.claim_ownership.owner_id == _OWNER
    persisted = setup.reload()
    assert persisted is not None
    assert persisted.lifecycle_state is AgentGovernanceGrantLifecycleState.RESERVED
    assert persisted.reservation is not None
    assert persisted.reservation.ownership.owner_id == _OWNER
    assert len(verifier.calls) == 1
    call = verifier.calls[0]
    assert call["pause_generation"] == 1
    assert call["requirement"] is setup.pending.requirement
    assert call["lifecycle_record"] is result.lifecycle_record


def test_missing_grant_is_refused() -> None:
    setup = _Setup(with_grant=False)
    verifier = _RecordingVerifier()

    with pytest.raises(AgentGovernanceReentryGrantError, match="grant missing"):
        setup.prepare(verifier)

    assert verifier.calls == []


def test_missing_pending_for_an_unapplied_grant_is_refused_without_reserving() -> None:
    setup = _Setup(with_pending=False)
    verifier = _RecordingVerifier()

    with pytest.raises(AgentGovernanceReentryGrantError, match="pending required"):
        setup.prepare(verifier)

    assert verifier.calls == []
    persisted = setup.reload()
    assert persisted is not None
    assert persisted.lifecycle_state is AgentGovernanceGrantLifecycleState.AVAILABLE


def test_reservation_held_by_another_owner_is_refused() -> None:
    setup = _Setup()
    setup.prepare(_RecordingVerifier())
    # The reserve mutation reloads the task from the checkpoint, which does not carry the pending.
    setup.task.runtime.governance.agent_governance_hitl_pending = setup.pending
    verifier = _RecordingVerifier()

    with pytest.raises(AgentGovernanceReentryGrantError, match="owner mismatch"):
        setup.prepare(verifier, ownership=_ownership(owner_id="owner-b"))

    assert verifier.calls == []


def test_verifier_refusal_is_raised_as_the_reentry_error() -> None:
    setup = _Setup()
    verifier = _RecordingVerifier(error=AgentGovernanceGrantVerificationError("fingerprint mismatch"))

    with pytest.raises(AgentGovernanceReentryGrantError, match="fingerprint mismatch"):
        setup.prepare(verifier)
