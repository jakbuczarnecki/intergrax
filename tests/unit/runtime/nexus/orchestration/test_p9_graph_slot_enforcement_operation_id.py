# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P9: a graph slot's enforcement request names the slot action as its operation id.

The collaborative-work gate looks the operation profile up by ``operation_id`` and requires the
side-effect action to equal ``profile.operation_id``. The slot enforcement builder therefore
carries ``orchestration.graph_slot:<operation>`` as both. The operation id is also the effect
idempotency key: an effect recorded under the pre-upgrade bare key must not run a second time.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
    validate_task_id,
)
from intergrax.contracts.meaningful_side_effect import MeaningfulSideEffectKind
from intergrax.contracts.orchestration_graph_slot_mse_operation import (
    ORCHESTRATION_GRAPH_SLOT_ACTION_PREFIX,
)
from intergrax.contracts.orchestration_tool_invocation_mse_operation import (
    CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID as BARE_TOOL_ID,
)
from intergrax.contracts.orchestration_topology import OrchestrationSlotId
from intergrax.runtime.enterprise_reliability.sqlite_provider_invocation_store import (
    SQLiteProviderInvocationStore,
)
from intergrax.runtime.execution.orchestration_topology_slot_mse_enforcement import (
    default_topology_slot_enforcement_request,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.governance.active_governed_execution_task import (
    ActiveGovernedExecutionTask,
)
from intergrax.runtime.governance.orchestration_consequential_effect_reliability_boundary import (
    OrchestrationConsequentialEffectUncertaintyError,
    ProviderInvocationOrchestrationConsequentialEffectReliabilityBoundary,
)
from intergrax.runtime.nexus.orchestration.governed_consequential_operation import (
    GovernedOrchestrationSlotExecutor,
    OrchestrationConsequentialEffectBlockedError,
    authorize_orchestration_consequential_effect,
    execute_governed_orchestration_consequential_effect,
    legacy_effect_idempotency_keys,
)
from intergrax.runtime.nexus.orchestration.orchestration_graph_meaningful_side_effect import (
    build_orchestration_graph_slot_enforcement_request,
    build_orchestration_graph_slot_meaningful_side_effect_request,
)
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)
from intergrax.runtime.task.task import Task, TaskContext
from tests.unit.runtime.governance.gr3_test_support import default_gr3_inner_guard
from tests.unit.runtime.nexus.tools.test_p8_tool_invocation_enforcement_operation_id import (
    _PRINCIPAL,
    _TENANT,
    _WORKSPACE,
    _gate,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_PREFIX = ORCHESTRATION_GRAPH_SLOT_ACTION_PREFIX
_SLOT_A = OrchestrationSlotId("slot-a")
_BARE_A = "custom.slot.a"
_BARE_B = "custom.slot.b"
_ACTION_A = f"{_PREFIX}:{_BARE_A}"
_ACTION_B = f"{_PREFIX}:{_BARE_B}"
_T0 = datetime(2026, 1, 1, tzinfo=UTC)


@contextmanager
def _active(task_id: str) -> Iterator[None]:
    identity_token = bind_active_execution_identity(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    governance_token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            principal_id=_PRINCIPAL,
        ),
    )
    governed = ActiveGovernedExecutionTask()
    task_token = governed.bind(
        Task(
            task_id=task_id,
            tenant_id=_TENANT,
            user_id="user-1",
            agent_id="agent-1",
            context=TaskContext(capability="orchestration"),
        )
    )
    try:
        yield
    finally:
        governed.reset(task_token)
        reset_active_execution_governance_identity(governance_token)
        reset_active_execution_identity(identity_token)


def _request(slot_id: OrchestrationSlotId, bare_operation: str):
    """Build through the shared builders, the way a custom slot host does (bare operation)."""
    resource = f"resource/{bare_operation}"
    side_effect = build_orchestration_graph_slot_meaningful_side_effect_request(
        slot_id=slot_id,
        operation_id=bare_operation,
        resource_scope=resource,
        side_effect_scope_id=f"{resource}:effect",
        kinds=(MeaningfulSideEffectKind.MUTATION,),
    )
    return build_orchestration_graph_slot_enforcement_request(
        slot_id=slot_id,
        side_effect=side_effect,
        operation_id=bare_operation,
        resource_scope=resource,
    )


def _boundary(
    gate: CollaborativeWorkEnforcementGate,
    task_id: str,
) -> MeaningfulSideEffectAuthorizationBoundary:
    return MeaningfulSideEffectAuthorizationBoundary(
        enforcement_gate=gate,
        inner_execution_guard=default_gr3_inner_guard(validate_task_id(task_id)),
    )


def _authorizes(profile_operation_ids: tuple[str, ...], allowed: tuple[str, ...], bare: str) -> bool:
    task_id = str(mint_task_id())
    boundary = _boundary(_gate(profile_operation_ids=profile_operation_ids, allowed_actions=allowed), task_id)
    with _active(task_id):
        request = _request(_SLOT_A, bare)
        try:
            authorize_orchestration_consequential_effect(
                boundary,
                enforcement_request=request,
                production_mode=True,
                source_agent_id="agent-1",
                source_step_id=str(_SLOT_A),
            )
        except OrchestrationConsequentialEffectBlockedError:
            return False
    return True


def test_builder_operation_id_equals_side_effect_action() -> None:
    with _active(str(mint_task_id())):
        request = _request(_SLOT_A, _BARE_A)
    assert request.meaningful_side_effect_request is not None
    assert request.operation_id == request.meaningful_side_effect_request.action
    assert request.operation_id == _ACTION_A


def test_default_topology_request_operation_id_equals_side_effect_action() -> None:
    with _active(str(mint_task_id())):
        request = default_topology_slot_enforcement_request(_SLOT_A, object())
    assert request.meaningful_side_effect_request is not None
    assert request.operation_id == request.meaningful_side_effect_request.action


def test_exact_profile_for_the_slot_action_authorizes() -> None:
    assert _authorizes((_ACTION_A,), (_ACTION_A,), _BARE_A) is True


def test_profile_for_another_slot_refuses() -> None:
    assert _authorizes((_ACTION_B,), (_ACTION_B,), _BARE_A) is False


def test_profile_for_a_bare_tool_refuses() -> None:
    tool_action = f"{BARE_TOOL_ID}:probe.tool"
    assert _authorizes((tool_action, BARE_TOOL_ID), (tool_action, BARE_TOOL_ID), _BARE_A) is False


def test_profile_under_the_bare_slot_operation_refuses() -> None:
    assert _authorizes((_BARE_A,), (_BARE_A,), _BARE_A) is False


def test_runtime_rule_for_another_slot_does_not_allow_this_slot() -> None:
    assert _authorizes((_ACTION_A,), (_ACTION_B,), _BARE_A) is False


# --- effect idempotency key on a durable store ---


def _reliability(
    db: Path,
) -> tuple[SQLiteProviderInvocationStore, ProviderInvocationOrchestrationConsequentialEffectReliabilityBoundary]:
    store = SQLiteProviderInvocationStore(db)
    return store, ProviderInvocationOrchestrationConsequentialEffectReliabilityBoundary(
        store=store,
        clock=lambda: _T0,
        tenant_id="platform",
    )


class _CountingSlot:
    def __init__(self) -> None:
        self.calls = 0

    async def execute_slot(self, *, slot_id: OrchestrationSlotId, payload: object) -> str:
        self.calls += 1
        return "done"


def _governed_executor(inner: _CountingSlot, reliability, task_id: str) -> GovernedOrchestrationSlotExecutor:
    gate = _gate(profile_operation_ids=(_ACTION_A,), allowed_actions=(_ACTION_A,))
    return GovernedOrchestrationSlotExecutor(
        inner=inner,
        meaningful_side_effect_authorization=_boundary(gate, task_id),
        production_mode=True,
        build_enforcement_request=lambda slot_id, payload: _request(slot_id, _BARE_A),
        effect_reliability=reliability,
    )


def test_legacy_effect_keys_are_the_bare_slot_operation() -> None:
    with _active(str(mint_task_id())):
        request = _request(_SLOT_A, _BARE_A)
    assert legacy_effect_idempotency_keys(request) == (_BARE_A,)


@pytest.mark.asyncio
async def test_effect_recorded_under_the_old_key_does_not_run_again_after_upgrade(tmp_path: Path) -> None:
    db = tmp_path / "slot_effects.sqlite"
    task_id = str(mint_task_id())
    inner = _CountingSlot()

    # Before the upgrade: the effect ran under the bare slot operation, outcome persisted.
    store, boundary = _reliability(db)
    with _active(task_id):
        await boundary.execute_admitted_effect(
            slot_id=str(_SLOT_A),
            operation_id=_BARE_A,
            idempotency_key=_BARE_A,
            execute=lambda: inner.execute_slot(slot_id=_SLOT_A, payload=None),
        )
    store.close()
    assert inner.calls == 1

    # After the upgrade and a restart: same durable store, new operation id, same slot.
    store, boundary = _reliability(db)
    try:
        executor = _governed_executor(inner, boundary, task_id)
        with _active(task_id), pytest.raises(OrchestrationConsequentialEffectUncertaintyError):
            await executor.execute_slot(slot_id=_SLOT_A, payload=None)
    finally:
        store.close()
    assert inner.calls == 1


@pytest.mark.asyncio
async def test_old_key_intent_without_outcome_also_blocks_a_second_run(tmp_path: Path) -> None:
    db = tmp_path / "slot_effects_intent.sqlite"
    task_id = str(mint_task_id())
    inner = _CountingSlot()
    store, boundary = _reliability(db)

    async def _timeout() -> str:
        raise TimeoutError("dispatch outcome unknown")

    with _active(task_id), pytest.raises(OrchestrationConsequentialEffectUncertaintyError):
        await boundary.execute_admitted_effect(
            slot_id=str(_SLOT_A),
            operation_id=_BARE_A,
            idempotency_key=_BARE_A,
            execute=_timeout,
        )
    store.close()

    store, boundary = _reliability(db)
    try:
        executor = _governed_executor(inner, boundary, task_id)
        with _active(task_id), pytest.raises(OrchestrationConsequentialEffectUncertaintyError):
            await executor.execute_slot(slot_id=_SLOT_A, payload=None)
    finally:
        store.close()
    assert inner.calls == 0


@pytest.mark.asyncio
async def test_new_key_effect_runs_once_and_not_twice(tmp_path: Path) -> None:
    db = tmp_path / "slot_effects_new.sqlite"
    task_id = str(mint_task_id())
    inner = _CountingSlot()
    store, boundary = _reliability(db)
    try:
        executor = _governed_executor(inner, boundary, task_id)
        with _active(task_id):
            assert await executor.execute_slot(slot_id=_SLOT_A, payload=None) == "done"
        with _active(task_id), pytest.raises(OrchestrationConsequentialEffectUncertaintyError):
            await executor.execute_slot(slot_id=_SLOT_A, payload=None)
    finally:
        store.close()
    assert inner.calls == 1


@pytest.mark.asyncio
async def test_old_key_of_another_operation_does_not_block(tmp_path: Path) -> None:
    db = tmp_path / "slot_effects_other.sqlite"
    task_id = str(mint_task_id())
    inner = _CountingSlot()
    store, boundary = _reliability(db)
    try:
        with _active(task_id):
            await boundary.execute_admitted_effect(
                slot_id=str(_SLOT_A),
                operation_id=_BARE_B,
                idempotency_key=_BARE_B,
                execute=lambda: inner.execute_slot(slot_id=_SLOT_A, payload=None),
            )
        assert inner.calls == 1
        executor = _governed_executor(inner, boundary, task_id)
        with _active(task_id):
            assert await executor.execute_slot(slot_id=_SLOT_A, payload=None) == "done"
    finally:
        store.close()
    assert inner.calls == 2


@pytest.mark.asyncio
async def test_direct_governed_effect_path_recognises_the_old_key(tmp_path: Path) -> None:
    db = tmp_path / "slot_effects_direct.sqlite"
    task_id = str(mint_task_id())
    inner = _CountingSlot()
    store, boundary = _reliability(db)
    gate = _gate(profile_operation_ids=(_ACTION_A,), allowed_actions=(_ACTION_A,))
    try:
        with _active(task_id):
            await boundary.execute_admitted_effect(
                slot_id=str(_SLOT_A),
                operation_id=_BARE_A,
                idempotency_key=_BARE_A,
                execute=lambda: inner.execute_slot(slot_id=_SLOT_A, payload=None),
            )
            with pytest.raises(OrchestrationConsequentialEffectUncertaintyError):
                await execute_governed_orchestration_consequential_effect(
                    _boundary(gate, task_id),
                    enforcement_request=_request(_SLOT_A, _BARE_A),
                    production_mode=True,
                    source_agent_id="agent-1",
                    source_step_id=str(_SLOT_A),
                    effect=lambda: inner.execute_slot(slot_id=_SLOT_A, payload=None),
                    effect_reliability=boundary,
                )
    finally:
        store.close()
    assert inner.calls == 1
