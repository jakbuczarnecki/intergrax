# © Artur Czarnecki. All rights reserved.

"""AFS-W7-07: the accept follow-on runs under its own run id, linked to the CREATE run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
    validate_run_id,
)
from intergrax.contracts.sanctioned_external_work_operation import (
    META_PRIOR_EXECUTION_ID,
    META_SANCTIONED_MUTATION_OPERATION,
    SanctionedExternalWorkMutationOperation,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.governance.post_run_governance_binding import (
    PostRunFollowOnRefusal,
    PostRunGovernanceBinding,
)
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.task.task import Task

from external_contractor_adapter.external_work_adapter import META_PRINCIPAL_ID, META_TENANT_ID
from governed_contractor_application.host.orchestrator import GovernedExternalWorkOrchestrator
from governed_contractor_application.host.strict_sanctioned_follow_on_http_execution_admission import (
    follow_on_run_id,
    try_resolve_sanctioned_follow_on_execution_admission,
)

_OP = SanctionedExternalWorkMutationOperation
_TENANT = "tenant-w707"


def _gate(*, active_run: str, requested_run: str, operation: _OP | None) -> object:
    task_id = mint_task_id()
    token = bind_active_execution_identity(
        run_id=active_run,  # type: ignore[arg-type]
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        task_id=task_id,
    )
    gov = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(tenant_id=_TENANT, workspace_id="ws", principal_id="p")
    )
    try:
        # The gate reads only context variables, so no orchestrator instance is needed.
        return GovernedExternalWorkOrchestrator._require_canonical_execution_identity(
            None,  # type: ignore[arg-type]
            task_id=str(task_id),
            run_id=requested_run,
            execution_id=None,
            tenant_id=_TENANT,
            **({} if operation is None else {"follow_on_operation": operation}),
        )
    finally:
        reset_active_execution_governance_identity(gov)
        reset_active_execution_identity(token)


def test_gate_accepts_the_derived_run_id_for_accept_quote() -> None:
    create_run = mint_run_id()
    identity = _gate(
        active_run=follow_on_run_id(create_run, _OP.ACCEPT_QUOTE),
        requested_run=create_run,
        operation=_OP.ACCEPT_QUOTE,
    )
    assert identity.run_id == follow_on_run_id(create_run, _OP.ACCEPT_QUOTE)  # type: ignore[attr-defined]


def test_gate_still_refuses_a_non_derived_mismatched_run_id() -> None:
    create_run = mint_run_id()
    with pytest.raises(ValueError, match="run_id_mismatch"):
        _gate(active_run=mint_run_id(), requested_run=create_run, operation=_OP.ACCEPT_QUOTE)
    with pytest.raises(ValueError, match="run_id_mismatch"):
        _gate(
            active_run=follow_on_run_id(mint_run_id(), _OP.ACCEPT_QUOTE),
            requested_run=create_run,
            operation=_OP.ACCEPT_QUOTE,
        )


@pytest.mark.parametrize("operation", [None, _OP.CANCEL, _OP.CREATE])
def test_gate_does_not_accept_the_derived_run_id_for_other_operations(operation: _OP | None) -> None:
    create_run = mint_run_id()
    with pytest.raises(ValueError, match="run_id_mismatch"):
        _gate(
            active_run=follow_on_run_id(create_run, _OP.ACCEPT_QUOTE),
            requested_run=create_run,
            operation=operation,
        )


def test_gate_for_cancel_keeps_the_create_run_id() -> None:
    create_run = mint_run_id()
    assert _gate(active_run=create_run, requested_run=create_run, operation=_OP.CANCEL).run_id == create_run  # type: ignore[attr-defined]


def test_derivation_is_deterministic_valid_linked_and_operation_specific() -> None:
    create_run = mint_run_id()
    first = follow_on_run_id(create_run, _OP.ACCEPT_QUOTE)
    assert first == follow_on_run_id(create_run, _OP.ACCEPT_QUOTE)
    assert validate_run_id(first) == first
    assert first != create_run
    assert first != follow_on_run_id(mint_run_id(), _OP.ACCEPT_QUOTE)
    assert first != follow_on_run_id(create_run, _OP.CANCEL)


class _Store:
    def __init__(self) -> None:
        self.saved: set[tuple[str, str]] = set()

    def save(self, tenant_id: str, record: object) -> None:
        self.saved.add((tenant_id, str(record)))

    def get(self, tenant_id: str, run_id: str) -> object:
        if (tenant_id, run_id) in self.saved:
            return object()
        raise LookupError(run_id)


class _ExecutionStore:
    def __init__(self, record: object) -> None:
        self._record = record

    def get_create_follow_on_record(self, execution_id: str) -> object | None:
        return self._record if str(self._record.execution_id) == execution_id else None  # type: ignore[attr-defined]


def _follow_on_task(operation: _OP, record: SimpleNamespace) -> Task:
    return Task(
        tenant_id=_TENANT,
        user_id="u",
        message="m",
        metadata={
            META_SANCTIONED_MUTATION_OPERATION: operation.value,
            META_PRIOR_EXECUTION_ID: str(record.execution_id),
            META_TENANT_ID: _TENANT,
            META_PRINCIPAL_ID: "p",
        },
    )


def _create_record() -> SimpleNamespace:
    return SimpleNamespace(
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        tenant_id=_TENANT,
        principal_id="p",
    )


def test_admission_gives_accept_its_own_run_id_and_cancel_the_create_run_id() -> None:
    record = _create_record()
    store = _ExecutionStore(record)
    accept = try_resolve_sanctioned_follow_on_execution_admission(
        _follow_on_task(_OP.ACCEPT_QUOTE, record),
        execution_store=store,  # type: ignore[arg-type]
    )
    cancel = try_resolve_sanctioned_follow_on_execution_admission(
        _follow_on_task(_OP.CANCEL, record),
        execution_store=store,  # type: ignore[arg-type]
    )
    assert accept is not None and cancel is not None
    assert accept.run_id == follow_on_run_id(record.run_id, _OP.ACCEPT_QUOTE)
    assert accept.run_id != record.run_id
    assert cancel.run_id == record.run_id
    for admitted in (accept, cancel):
        assert admitted.execution_id == record.execution_id
        assert admitted.attempt_id == record.attempt_id
        assert admitted.task_id == record.task_id


def test_a_repeated_accept_derives_the_same_run_id_and_is_refused_as_already_recorded() -> None:
    record = _create_record()
    store = _ExecutionStore(record)
    task = _follow_on_task(_OP.ACCEPT_QUOTE, record)
    first = try_resolve_sanctioned_follow_on_execution_admission(task, execution_store=store)  # type: ignore[arg-type]
    second = try_resolve_sanctioned_follow_on_execution_admission(task, execution_store=store)  # type: ignore[arg-type]
    assert first is not None and second is not None
    assert first.run_id == second.run_id

    runs = _Store()
    binding = PostRunGovernanceBinding(SimpleNamespace(evaluate=lambda *a, **k: None), runs, ExecutionPolicyConfig())  # type: ignore[arg-type]
    # The CREATE run is recorded, the accept run is new: the first accept is not refused.
    runs.saved.add((_TENANT, str(record.run_id)))
    assert binding.follow_on_refusal(task, run_id=str(first.run_id)) is None
    # Once the accept run is recorded, the repeated accept derives it again and is refused.
    runs.saved.add((_TENANT, str(first.run_id)))
    assert binding.follow_on_refusal(task, run_id=str(second.run_id)) is PostRunFollowOnRefusal.RUN_ALREADY_RECORDED
