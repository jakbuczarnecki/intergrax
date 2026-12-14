# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import time

import pytest
from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    ClaimResult,
    IdempotencyStore,
    InvocationClaim,
    InvocationStatus,
    InvocationUncertaintyError,
)
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.contracts.persistence_topology import PersistenceTopology
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.queueing.worker.execution import (
    IdempotencyLockConflictError,
    RetryableHandlerError,
    execute_logical_task,
)
from intergrax.queueing.worker.registry import (
    BackgroundTaskHandler,
    TaskExecutionRegistry,
    mark_background_task_declares_external_side_effects,
    mark_background_task_external_effects_via_runtime_tool_invoker,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.background_execution.bootstrap import (
    BackgroundExecutionIdentity,
    bootstrap_background_execution,
)
from intergrax.runtime.background_execution.identity_persistence import (
    KvBackgroundExecutionIdentityPersistence,
)
from intergrax.runtime.background_execution.transport_ref import (
    BackgroundTransportExecutionRef,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel

pytestmark = pytest.mark.unit


class _ExecKV(DistributedKVStore):
    def __init__(self) -> None:
        self._data: dict[tuple[str, str], bytes] = {}

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return self._data.get((tenant_id, key))

    def set(
        self,
        tenant_id: str,
        key: str,
        value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        self._data[(tenant_id, key)] = value

    def delete(self, tenant_id: str, key: str) -> None:
        self._data.pop((tenant_id, key), None)

    def compare_and_set(
        self,
        tenant_id: str,
        key: str,
        expected: bytes | None,
        new_value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        current = self.get(tenant_id, key)
        if expected is None and current is not None:
            return False
        if expected is not None and current != expected:
            return False
        self.set(tenant_id, key, new_value, ttl_seconds=ttl_seconds)
        return True


def _bootstrap_identity(
    *,
    tenant_id: str = "t1",
    transport_task_id: str = "exec-test-1",
) -> BackgroundExecutionIdentity:
    return bootstrap_background_execution(
        transport_ref=BackgroundTransportExecutionRef(
            tenant_id=tenant_id,
            provider="test",
            transport_task_id=transport_task_id,
        ),
        identity_persistence=KvBackgroundExecutionIdentityPersistence(_ExecKV()),
    )


class DummyOutput(BaseModel):
    value: str


class SpyIdempotencyStore(InMemoryIdempotencyStore):
    """Tracks claim protocol usage and optional outcome overrides."""

    def __init__(self) -> None:
        super().__init__()
        self.claim_calls: list[tuple[str, str, str, int]] = []
        self.complete_with_claim_calls: list[tuple[str, str, InvocationClaim]] = []
        self.record_started_calls = 0
        self.record_completed_calls = 0
        self._forced_outcome: ClaimOutcome | None = None
        self._crash_on_complete = False

    def claim(
        self,
        tenant_id: str,
        key: str,
        owner_id: str,
        lease_seconds: int,
        operation_identity=None,
    ) -> ClaimResult:
        self.claim_calls.append((tenant_id, key, owner_id, lease_seconds))
        if self._forced_outcome is not None:
            if self._forced_outcome == ClaimOutcome.BLOCKED_ACTIVE:
                return ClaimResult(outcome=ClaimOutcome.BLOCKED_ACTIVE)
            if self._forced_outcome == ClaimOutcome.UNCERTAIN:
                return ClaimResult(outcome=ClaimOutcome.UNCERTAIN)
        return super().claim(
            tenant_id,
            key,
            owner_id,
            lease_seconds,
            operation_identity=operation_identity,
        )

    def complete_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
        result: ToolExecutionResult,
        completed_ttl_seconds: int | None = None,
    ) -> None:
        self.complete_with_claim_calls.append((tenant_id, key, claim))
        if self._crash_on_complete:
            raise RuntimeError("simulated crash before completion persistence")
        return super().complete_with_claim(
            tenant_id,
            key,
            claim,
            result,
            completed_ttl_seconds=completed_ttl_seconds,
        )

    def record_started(
        self,
        tenant_id: str,
        key: str,
        lease_seconds: int | None = None,
    ) -> None:
        self.record_started_calls += 1
        return super().record_started(tenant_id, key, lease_seconds)

    def record_completed(
        self,
        tenant_id: str,
        key: str,
        result: ToolExecutionResult,
        completed_ttl_seconds: int | None = None,
    ) -> None:
        self.record_completed_calls += 1
        return super().record_completed(
            tenant_id,
            key,
            result,
            completed_ttl_seconds=completed_ttl_seconds,
        )


class LegacyOnlyIdempotencyStore(IdempotencyStore):
    """Minimal store for lock-held regression using BLOCKED_ACTIVE claim outcome."""

    @property
    def persistence_topology(self) -> PersistenceTopology:
        return PersistenceTopology.PROCESS_LOCAL

    def __init__(self) -> None:
        self._started: set[tuple[str, str]] = set()

    def claim(
        self,
        tenant_id: str,
        key: str,
        owner_id: str,
        lease_seconds: int,
        operation_identity=None,
    ) -> ClaimResult:
        del owner_id, lease_seconds, operation_identity
        if (tenant_id, key) in self._started:
            return ClaimResult(outcome=ClaimOutcome.BLOCKED_ACTIVE)
        return ClaimResult(outcome=ClaimOutcome.ACQUIRED, claim=None)

    def complete_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
        result: ToolExecutionResult,
        completed_ttl_seconds: int | None = None,
    ) -> None:
        del claim, result, completed_ttl_seconds

    def renew_lease_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
        lease_seconds: int,
    ) -> InvocationClaim:
        del tenant_id, key, claim, lease_seconds
        raise NotImplementedError

    def mark_uncertain_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        del tenant_id, key, claim

    def abandon_pre_effect_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        del tenant_id, key, claim

    def reconcile_abandoned_pre_effect_not_started(self, *args, **kwargs):  # noqa: ANN002, ANN003
        del args, kwargs
        return False

    def reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(self, *args, **kwargs):  # noqa: ANN002, ANN003
        del args, kwargs
        return False

    def external_effect_may_have_started(self, tenant_id: str, key: str) -> bool:
        del tenant_id, key
        return False

    def admit_external_effect_may_have_started_with_claim(
        self,
        tenant_id: str,
        key: str,
        claim: InvocationClaim,
    ) -> None:
        del tenant_id, key, claim

    def record_started(
        self,
        tenant_id: str,
        key: str,
        lease_seconds: int | None = None,
    ) -> None:
        del lease_seconds
        self._started.add((tenant_id, key))

    def record_completed(
        self,
        tenant_id: str,
        key: str,
        result: ToolExecutionResult,
        completed_ttl_seconds: int | None = None,
    ) -> None:
        del result, completed_ttl_seconds

    def get_status(self, tenant_id: str, key: str):
        if (tenant_id, key) in self._started:
            return InvocationStatus.STARTED
        return None

    def get_completed_result(self, tenant_id: str, key: str):
        return None


@pytest.fixture
def execution_identity() -> BackgroundExecutionIdentity:
    return _bootstrap_identity()


@pytest.fixture
def registry() -> TaskExecutionRegistry:
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[DummyOutput]:
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        return ToolExecutionResult(
            success=True,
            output=DummyOutput(value="ok"),
            error=None,
        )

    registry.register("task.a", handler)
    return registry


def _counting_registry(counter: list[int]) -> TaskExecutionRegistry:
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[DummyOutput]:
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        counter[0] += 1
        return ToolExecutionResult(
            success=True,
            output=DummyOutput(value="ok"),
            error=None,
        )

    registry.register("task.a", handler)
    return registry


def test_execute_without_idempotency(registry, execution_identity):
    result = execute_logical_task(
        registry=registry,
        logical_task_name="task.a",
        tenant_id="t1",
        run_id="r1",
        payload=b"data",
        idempotency_key=None,
        idempotency_store=None,
        execution_identity=execution_identity,
    )

    assert result.success is True
    assert result.output is not None
    assert isinstance(result.output, DummyOutput)


def test_r2_1_logical_task_uses_claim_protocol(registry, execution_identity):
    store = SpyIdempotencyStore()

    execute_logical_task(
        registry=registry,
        logical_task_name="task.a",
        tenant_id="t1",
        run_id="r1",
        payload=b"data",
        idempotency_key="k1",
        idempotency_store=store,
        lease_seconds=60,
        execution_identity=execution_identity,
    )

    assert len(store.claim_calls) == 1
    assert len(store.complete_with_claim_calls) == 1
    assert store.record_started_calls == 0
    assert store.record_completed_calls == 0


def test_execute_with_idempotency_fresh(registry, execution_identity):
    store = SpyIdempotencyStore()

    result = execute_logical_task(
        registry=registry,
        logical_task_name="task.a",
        tenant_id="t1",
        run_id="r1",
        payload=b"data",
        idempotency_key="k1",
        idempotency_store=store,
        lease_seconds=60,
        execution_identity=execution_identity,
    )

    assert result.success is True
    assert result.output is not None
    assert isinstance(result.output, DummyOutput)


def test_r2_5_completed_replay(execution_identity):
    store = SpyIdempotencyStore()
    counter: list[int] = [0]
    counting_registry = _counting_registry(counter)

    result1 = execute_logical_task(
        registry=counting_registry,
        logical_task_name="task.a",
        tenant_id="t1",
        run_id="r1",
        payload=b"data",
        idempotency_key="k1",
        idempotency_store=store,
        lease_seconds=60,
        execution_identity=execution_identity,
    )

    result2 = execute_logical_task(
        registry=counting_registry,
        logical_task_name="task.a",
        tenant_id="t1",
        run_id="r2",
        payload=b"data",
        idempotency_key="k1",
        idempotency_store=store,
        lease_seconds=60,
        execution_identity=execution_identity,
    )

    assert result1.success is True
    assert result2.success is True
    assert result2.output.value == "ok"
    assert counter[0] == 1


def test_r2_2_active_claim_is_retryable_contention(execution_identity):
    store = SpyIdempotencyStore()
    store._forced_outcome = ClaimOutcome.BLOCKED_ACTIVE
    counter: list[int] = [0]
    counting_registry = _counting_registry(counter)

    with pytest.raises(IdempotencyLockConflictError):
        execute_logical_task(
            registry=counting_registry,
            logical_task_name="task.a",
            tenant_id="t1",
            run_id="r1",
            payload=b"data",
            idempotency_key="k1",
            idempotency_store=store,
            lease_seconds=60,
            execution_identity=execution_identity,
        )

    assert counter[0] == 0


def test_r2_3_uncertain_is_not_lock_conflict(execution_identity):
    store = SpyIdempotencyStore()
    store._forced_outcome = ClaimOutcome.UNCERTAIN
    counter: list[int] = [0]
    counting_registry = _counting_registry(counter)

    with pytest.raises(InvocationUncertaintyError):
        execute_logical_task(
            registry=counting_registry,
            logical_task_name="task.a",
            tenant_id="t1",
            run_id="r1",
            payload=b"data",
            idempotency_key="k1",
            idempotency_store=store,
            lease_seconds=60,
            execution_identity=execution_identity,
        )

    assert counter[0] == 0


def test_execute_lock_held(registry, execution_identity):
    store = LegacyOnlyIdempotencyStore()
    store._started.add(("t1", "task.a:k1"))

    with pytest.raises(IdempotencyLockConflictError):
        execute_logical_task(
            registry=registry,
            logical_task_name="task.a",
            tenant_id="t1",
            run_id="r1",
            payload=b"data",
            idempotency_key="k1",
            idempotency_store=store,
            lease_seconds=60,
            execution_identity=execution_identity,
        )


def test_r2_4_crash_after_handler_effect(execution_identity):
    store = SpyIdempotencyStore()
    counter: list[int] = [0]
    counting_registry = _counting_registry(counter)
    store._crash_on_complete = True

    with pytest.raises(RuntimeError, match="simulated crash"):
        execute_logical_task(
            registry=counting_registry,
            logical_task_name="task.a",
            tenant_id="t1",
            run_id="r1",
            payload=b"data",
            idempotency_key="k1",
            idempotency_store=store,
            lease_seconds=1,
            execution_identity=execution_identity,
        )

    assert counter[0] == 1
    time.sleep(1.2)

    with pytest.raises(InvocationUncertaintyError):
        execute_logical_task(
            registry=counting_registry,
            logical_task_name="task.a",
            tenant_id="t1",
            run_id="r2",
            payload=b"data",
            idempotency_key="k1",
            idempotency_store=store,
            lease_seconds=1,
            execution_identity=execution_identity,
        )

    assert counter[0] == 1


def test_r2_6_completion_uses_original_claim(registry, execution_identity):
    store = SpyIdempotencyStore()

    execute_logical_task(
        registry=registry,
        logical_task_name="task.a",
        tenant_id="t1",
        run_id="r1",
        payload=b"data",
        idempotency_key="k1",
        idempotency_store=store,
        lease_seconds=60,
        execution_identity=execution_identity,
    )

    acquired_claim = store.complete_with_claim_calls[0][2]
    assert acquired_claim.owner_id == store.claim_calls[0][2]
    assert acquired_claim.fence == 1


def test_r2_7_stale_completion_propagates(registry):
    store = SpyIdempotencyStore()
    claim_result = store.claim("t1", "task.a:k1", "owner-a", 60)
    assert claim_result.claim is not None

    # Supersede active claim with a different owner/fence.
    store._store[("t1", "task.a:k1")] = store._store[("t1", "task.a:k1")]
    entry = store._store[("t1", "task.a:k1")]
    stale_claim = claim_result.claim
    superseding = InvocationClaim(
        tenant_id="t1",
        key="task.a:k1",
        owner_id="owner-b",
        lease_expires_at=stale_claim.lease_expires_at,
        fence=stale_claim.fence + 1,
    )
    entry.claim = superseding

    result = ToolExecutionResult(
        success=True,
        output=DummyOutput(value="ok"),
        error=None,
    )

    with pytest.raises(StaleClaimError):
        store.complete_with_claim("t1", "task.a:k1", stale_claim, result)


def test_execute_logical_task_passes_exact_execution_identity() -> None:
    registry = TaskExecutionRegistry()
    fixed = _bootstrap_identity(tenant_id="tenant-a", transport_task_id="identity-pass-through")
    seen: dict[str, object] = {}

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[DummyOutput]:
        seen["tenant_id"] = tenant_id
        seen["run_id"] = run_id
        seen["execution_identity"] = execution_identity
        seen["task_id"] = execution_identity.task_id
        seen["run_id_obj"] = execution_identity.run_id
        seen["attempt_id"] = execution_identity.attempt_id
        _ = payload, idempotency_key
        return ToolExecutionResult.ok(DummyOutput(value="ok"))

    registry.register("task.a", handler)
    execute_logical_task(
        registry=registry,
        logical_task_name="task.a",
        tenant_id=fixed.tenant_id,
        run_id=str(fixed.run_id),
        payload=b"data",
        idempotency_key=None,
        idempotency_store=None,
        execution_identity=fixed,
    )

    assert seen["execution_identity"] is fixed
    assert seen["task_id"] == fixed.task_id
    assert seen["run_id_obj"] == fixed.run_id
    assert seen["attempt_id"] == fixed.attempt_id
    assert seen["tenant_id"] == fixed.tenant_id
    assert seen["run_id"] == str(fixed.run_id)


def test_legacy_handler_without_execution_identity_rejected_at_runtime() -> None:
    registry = TaskExecutionRegistry()
    identity = _bootstrap_identity(tenant_id="tenant-a", transport_task_id="legacy-handler")

    @mark_background_task_without_external_side_effects
    def legacy_handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
    ) -> ToolExecutionResult[DummyOutput]:
        _ = tenant_id, run_id, payload, idempotency_key
        return ToolExecutionResult.ok(DummyOutput(value="legacy"))

    registry.register("task.a", legacy_handler)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        execute_logical_task(
            registry=registry,
            logical_task_name="task.a",
            tenant_id=identity.tenant_id,
            run_id=str(identity.run_id),
            payload=b"data",
            idempotency_key=None,
            idempotency_store=None,
            execution_identity=identity,
        )


def test_task_execution_registry_stores_background_task_handler() -> None:
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[DummyOutput]:
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        return ToolExecutionResult.ok(DummyOutput(value="ok"))

    registry.register("task.a", handler)
    resolved: BackgroundTaskHandler = registry.get_handler("task.a")
    assert resolved is handler


def _reclaimed_row(counter: list[int], *, external_effects: bool, ledger: str):
    """A re-claimed queue row: its own claim, and a ledger entry that grants no new owner."""
    store = InMemoryIdempotencyStore()
    lease = 60 if ledger == "completed" else 0
    claim = store.claim(tenant_id="t1", key="task.a:k1", owner_id="dead-worker", lease_seconds=lease).claim
    if ledger == "completed":
        store.complete_with_claim(
            tenant_id="t1",
            key="task.a:k1",
            claim=claim,
            result=ToolExecutionResult(success=True, output=DummyOutput(value="recorded"), error=None),
        )
    else:
        store.claim(tenant_id="t1", key="task.a:k1", owner_id="probe", lease_seconds=60)

    def handler(**_kwargs) -> ToolExecutionResult[DummyOutput]:
        counter[0] += 1
        return ToolExecutionResult(success=True, output=DummyOutput(value="ran"), error=None)

    if external_effects:
        mark_background_task_declares_external_side_effects(handler)
        mark_background_task_external_effects_via_runtime_tool_invoker(handler)
    else:
        mark_background_task_without_external_side_effects(handler)
    registry = TaskExecutionRegistry()
    registry.register("task.a", handler)
    return registry, store, claim


def _run_reclaimed(registry, store, claim, execution_identity):
    return execute_logical_task(
        registry=registry,
        logical_task_name="task.a",
        tenant_id="t1",
        run_id=str(execution_identity.run_id),
        payload=b"data",
        idempotency_key="k1",
        idempotency_store=store,
        execution_identity=execution_identity,
        existing_claim=claim,
    )


def test_reclaimed_row_with_unknown_external_effect_is_not_run_again(execution_identity):
    counter = [0]
    registry, store, claim = _reclaimed_row(counter, external_effects=True, ledger="uncertain")
    with pytest.raises(InvocationUncertaintyError):
        _run_reclaimed(registry, store, claim, execution_identity)
    assert counter[0] == 0


def test_reclaimed_row_without_external_effects_runs_again(execution_identity):
    counter = [0]
    registry, store, claim = _reclaimed_row(counter, external_effects=False, ledger="uncertain")
    assert _run_reclaimed(registry, store, claim, execution_identity).success
    assert counter[0] == 1
    assert store.get_status("t1", "task.a:k1") is InvocationStatus.UNCERTAIN


def test_reclaimed_row_replays_the_completed_result(execution_identity):
    counter = [0]
    registry, store, claim = _reclaimed_row(counter, external_effects=True, ledger="completed")
    result = _run_reclaimed(registry, store, claim, execution_identity)
    assert result.output.value == "recorded"
    assert counter[0] == 0


def test_retryable_error_releases_the_claim_for_the_next_attempt(execution_identity):
    attempts = [0]

    @mark_background_task_without_external_side_effects
    def handler(**_kwargs) -> ToolExecutionResult[DummyOutput]:
        attempts[0] += 1
        if attempts[0] == 1:
            raise RetryableHandlerError("transient")
        return ToolExecutionResult(success=True, output=DummyOutput(value="ok"), error=None)

    registry = TaskExecutionRegistry()
    registry.register("task.a", mark_background_task_without_external_side_effects(handler))
    store = InMemoryIdempotencyStore()

    def run():
        return execute_logical_task(
            registry=registry,
            logical_task_name="task.a",
            tenant_id="t1",
            run_id=str(execution_identity.run_id),
            payload=b"data",
            idempotency_key="k1",
            idempotency_store=store,
            execution_identity=execution_identity,
        )

    with pytest.raises(RetryableHandlerError):
        run()
    assert run().success
    assert attempts[0] == 2


def test_handler_without_effect_declaration_is_refused():
    def handler(**_kwargs):
        raise AssertionError("never runs")

    with pytest.raises(ValueError, match="must declare"):
        TaskExecutionRegistry().register("task.a", handler)


class _WorkerDied(BaseException):
    """Ends the handler the way a killed worker does: no result, the claim stays held."""


def _run_unkeyed(registry, store, execution_identity):
    return execute_logical_task(
        registry=registry,
        logical_task_name="task.a",
        tenant_id="t1",
        run_id=str(execution_identity.run_id),
        payload=b"data",
        idempotency_key=None,
        idempotency_store=store,
        execution_identity=execution_identity,
        lease_seconds=0,
    )


def _effectful_registry(counter: list[int]) -> TaskExecutionRegistry:
    @mark_background_task_external_effects_via_runtime_tool_invoker
    @mark_background_task_declares_external_side_effects
    def handler(**_kwargs) -> ToolExecutionResult[DummyOutput]:
        counter[0] += 1
        raise _WorkerDied

    registry = TaskExecutionRegistry()
    registry.register("task.a", handler)
    return registry


def test_unkeyed_external_effect_is_not_run_again_after_worker_death(execution_identity):
    counter = [0]
    registry = _effectful_registry(counter)
    store = InMemoryIdempotencyStore()
    with pytest.raises(_WorkerDied):
        _run_unkeyed(registry, store, execution_identity)
    for _redelivery in range(3):
        with pytest.raises(InvocationUncertaintyError):
            _run_unkeyed(registry, store, execution_identity)
    assert counter[0] == 1


def test_unkeyed_external_effect_without_a_ledger_is_refused(execution_identity):
    counter = [0]
    with pytest.raises(ValueError, match="require an idempotency ledger"):
        _run_unkeyed(_effectful_registry(counter), None, execution_identity)
    assert counter[0] == 0


def test_handler_declared_without_external_effects_cannot_reach_the_network(execution_identity):
    from intergrax.contracts.background_egress_guard import BackgroundEgressRefusedError
    from intergrax.integrations.providers.http_client.allowlist.client import AllowlistHttpClient

    client = AllowlistHttpClient(allowed_hosts=frozenset({"example.com"}))

    @mark_background_task_without_external_side_effects
    def handler(**_kwargs) -> ToolExecutionResult[DummyOutput]:
        client.request("GET", "https://example.com/")
        return ToolExecutionResult(success=True, output=DummyOutput(value="ok"), error=None)

    registry = TaskExecutionRegistry()
    registry.register("task.a", handler)
    with pytest.raises(BackgroundEgressRefusedError):
        execute_logical_task(
            registry=registry,
            logical_task_name="task.a",
            tenant_id="t1",
            run_id=str(execution_identity.run_id),
            payload=b"data",
            idempotency_key=None,
            idempotency_store=None,
            execution_identity=execution_identity,
        )


def test_egress_refusal_is_scoped_to_the_handler_invocation():
    from intergrax.contracts.background_egress_guard import (
        BackgroundEgressRefusedError,
        assert_outbound_egress_permitted,
        refuse_outbound_egress,
    )

    assert_outbound_egress_permitted("https://example.com/")
    with refuse_outbound_egress():
        with pytest.raises(BackgroundEgressRefusedError):
            assert_outbound_egress_permitted("https://example.com/")
    assert_outbound_egress_permitted("https://example.com/")
