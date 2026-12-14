# © Artur Czarnecki. All rights reserved.
"""ECS-S5-42-D6: a tool thread that outlives ``invoke_sanctioned_physical_redrive`` meets the REAL redrive gates.

The stubbed redrive tests of the P38 file replace ``assert_sanctioned_physical_redrive_dispatch_admitted`` and the
suspended-work reconcile, so they only show that a claim on an ``UNCERTAIN`` row is refused. Here nothing of the
redrive chain is replaced:

* the durable operation record is built by the F8 helper ``_bind_class_b_and_transfer`` (SQLite store, certified
  owner loss, redrive authority transferred, physical ``NOT_STARTED``);
* the registry holds the real qualification Class B tool (provenance check of the admission passes);
* the real ``IdempotencyPreEffectCoordinator`` runs the real suspended-work reconcile, which DELETES an
  ``UNCERTAIN`` ledger row (in-memory ``in_memory_idempotency_store.py`` and SQLite ``sqlite_idempotency_store.py``);
* only the tool body is a thread blocked on an event, and the wait of the caller is shortened or interrupted.

Case (c), the original ``invoke`` timing out with its thread alive and redrive authority being transferred, is covered
for the bare timeout only: the timeout leaves the record ``UNKNOWN`` without worker binding, revocation or certified
owner-loss evidence, and the transfer is refused. The transfer with all of that present is the F8 helper path; nothing
there looks at a still running tool thread (see the register record, section 20).

What protects a second redrive of the same durable operation is therefore the durable record
(``physical_state`` must be ``NOT_STARTED``, ``sanctioned_physical_redrive_dispatch_admission.py``), not the ledger.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from intergrax.contracts.external_operation_cancellation import ExternalOperationPhysicalState
from intergrax.contracts.external_operation_redrive_authority import ExternalOperationRedriveAdmissionRejectedError
from intergrax.contracts.external_operation_redrive_trusted_effect_contracts import (
    TOOL_LIFE_HTTP_IDEMPOTENT_POST_QUAL_EFFECT,
)
from intergrax.contracts.idempotency_store import IdempotencyStore, InvocationStatus
from intergrax.runtime.external_operations.certified_owner_loss_composition import (
    reset_certified_owner_loss_composition_for_tests,
)
from intergrax.runtime.external_operations.external_operation_ownership import (
    ProcessLocalExternalOperationOwner,
)
from intergrax.runtime.external_operations.redrive_external_operation_authority import (
    transfer_redrive_authority_after_reconciliation,
)
from intergrax.runtime.external_operations.sanctioned_physical_redrive_dispatch_admission import (
    SanctionedPhysicalRedriveDispatchRejectedError,
)
from intergrax.runtime.external_operations.sqlite_tool_life_durable_stores import (
    SqliteToolLifeDurableStoresBundle,
)
from intergrax.runtime.external_operations.tool_external_operation_attempt import tool_external_operation_identity
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.tools import in_memory_idempotency_store as in_memory_module
from intergrax.runtime.tools import sqlite_idempotency_store as sqlite_module
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import IdempotencyPreEffectCoordinator
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.operation_identity import compute_invocation_operation_identity
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.http.bundle import register_http_tools
from intergrax.tools.providers.http.idempotent_post_qual import HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID
from intergrax.tools.providers.http.qualification_composition import (
    register_tool_life_http_class_b_qualification_tools,
)
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from testing_support.builder import canonical_governed_execution_scope, canonical_run_id_for_tests
from tests.unit.runtime.external_operations.test_tool_life_x_l3_r8_sqlite_durable_revocation_shared_store import (
    _TENANT,
)
from tests.unit.runtime.external_operations.test_tool_life_x_r4_f8_redrive_dispatch_adversarial import (
    _HTTP_INPUT,
    _IDEM,
    _bind_class_b_and_transfer,
)
from tests.unit.runtime.nexus.tools.test_ecs_s5_42_p38_tool_outlives_invoker import (
    _SAFETY_WAIT_S,
    _BlockingTool,
    _Clock,
    _InterruptedWait,
    _rows,
    _State,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_RUN_ID = canonical_run_id_for_tests("ecs-s5-42-d6-real")
_LEASE = 10
_OP = "op-d6-real"
_BEAT_THREAD = "intergrax-ledger-claim-heartbeat"
_MAC_ENV = "INTERGRAX_WORKER_EXECUTION_REVOCATION_MAC_KEY"


class _TenantState(_State):
    """The P38 state with the tenant of the durable record built by the F8 helper."""

    def __init__(self) -> None:
        super().__init__()
        self.tenant_id = _TENANT


@pytest.fixture(autouse=True)
def _composition(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(_MAC_ENV, "test-mac-key-d6-real-redrive")
    reset_certified_owner_loss_composition_for_tests()
    with canonical_governed_execution_scope(
        _RUN_ID,
        governance_tenant_id=_TENANT,
        governance_principal_id="principal-d6-real",
    ):
        with patch("intergrax.runtime.nexus.tools.invoker.require_meaningful_side_effect_authorization"):
            yield
    reset_certified_owner_loss_composition_for_tests()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()

    class _FakeDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return fake.now()

    for module in (in_memory_module, sqlite_module):
        monkeypatch.setattr(module, "datetime", _FakeDatetime)
    return fake


@pytest.fixture(autouse=True)
def _short_physical_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        RuntimeToolInvoker,
        "_physical_attempt_timeout_after_admission_seconds",
        staticmethod(lambda contract: 0.15),
    )


@pytest.fixture(params=["in_memory", "sqlite"])
def ledger(request: pytest.FixtureRequest, tmp_path: Path, clock: _Clock) -> IdempotencyStore:
    del clock
    if request.param == "in_memory":
        return InMemoryIdempotencyStore()
    return SQLiteIdempotencyStore(str(tmp_path / "ledger.sqlite3"))


@pytest.fixture
def durable(tmp_path: Path) -> Iterator[SqliteToolLifeDurableStoresBundle]:
    yield SqliteToolLifeDurableStoresBundle(db_path=tmp_path / "redrive-real.db")


class _Rig:
    def __init__(
        self, ledger: IdempotencyStore, durable: SqliteToolLifeDurableStoresBundle, *, prepared: bool = True
    ) -> None:
        self.ledger = ledger
        self.durable = durable
        self.release = threading.Event()
        self.registry = ToolRegistry()
        register_http_tools(self.registry, ToolWiringContext())
        register_tool_life_http_class_b_qualification_tools(self.registry, ToolWiringContext())
        self._invokers: list[RuntimeToolInvoker] = []
        if prepared:
            _bind_class_b_and_transfer(durable, op_id=_OP)

    def invoker(self, tool: _BlockingTool) -> RuntimeToolInvoker:
        invoker = RuntimeToolInvoker(
            registry=self.registry,
            executor=tool,
            pre_effect_coordinator=IdempotencyPreEffectCoordinator(idempotency_store=self.ledger, lease_seconds=_LEASE),
            external_operation_store=self.durable.external_operation_state,
            external_operation_owner=ProcessLocalExternalOperationOwner.mint(),
        )
        self._invokers.append(invoker)
        return invoker

    def redrive(self, invoker: RuntimeToolInvoker) -> object:
        return invoker.invoke_sanctioned_physical_redrive(
            state=_TenantState(),
            agent_id="d6-real-agent",
            request=ToolExecutionRequest(
                run_id=_RUN_ID,
                step_id="step-d6-real",
                tool_id=HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID,
                input=_HTTP_INPUT,
                idempotency_key=_IDEM,
            ),
            physical_attempt_sequence=2,
            durable_operation_id=_OP,
        )

    def record(self) -> object:
        loaded = self.durable.external_operation_state.load(_TENANT, _OP)
        assert loaded is not None
        return loaded

    def teardown(self) -> None:
        self.release.set()
        for invoker in self._invokers:
            invoker.close()


@pytest.fixture
def rig(ledger: IdempotencyStore, durable: SqliteToolLifeDurableStoresBundle) -> Iterator[_Rig]:
    value = _Rig(ledger, durable)
    try:
        yield value
    finally:
        value.teardown()


def _beats() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == _BEAT_THREAD and t.is_alive()]


def _ledger_status(ledger: IdempotencyStore) -> InvocationStatus | None:
    return ledger.get_status(_TENANT, _IDEM)


def _second_redrive_is_refused_before_the_ledger(rig: _Rig, ledger: IdempotencyStore) -> None:
    """The admission refuses on the durable record; the ledger row and the durable record stay as they were."""
    rows, record = _rows(ledger), rig.record()
    again = _BlockingTool(rig.release, ("raise",))
    with pytest.raises(SanctionedPhysicalRedriveDispatchRejectedError, match="requires physical NOT_STARTED"):
        rig.redrive(rig.invoker(again))
    assert again.calls == 0
    assert _rows(ledger) == rows
    assert rig.record() == record


def test_the_helper_leaves_a_redrivable_record(rig: _Rig) -> None:
    """Precondition of every case below: physical NOT_STARTED with the redrive admission consumed."""
    record = rig.record()
    assert record.physical_state is ExternalOperationPhysicalState.NOT_STARTED
    assert record.consumed_redrive_admission_ids


def test_real_redrive_timeout_with_a_live_tool_thread_leaves_the_record_unknown_and_a_second_redrive_is_refused(
    rig: _Rig, ledger: IdempotencyStore, clock: _Clock
) -> None:
    tool = _BlockingTool(rig.release)
    with pytest.raises(FuturesTimeoutError):
        rig.redrive(rig.invoker(tool))

    # The thread is alive and has not finished; the ledger row is UNCERTAIN, the durable record UNKNOWN.
    assert tool.entered.is_set() and tool.in_flight == 1 and tool.completed == 0
    assert _ledger_status(ledger) is InvocationStatus.UNCERTAIN
    assert rig.record().physical_state is ExternalOperationPhysicalState.UNKNOWN
    assert _beats() == []

    _second_redrive_is_refused_before_the_ledger(rig, ledger)
    clock.advance(_LEASE * 3)
    _second_redrive_is_refused_before_the_ledger(rig, ledger)

    # The late completion changes neither the ledger nor the durable record, and does not make it redrivable.
    rows, record = _rows(ledger), rig.record()
    rig.release.set()
    assert tool.finished.wait(_SAFETY_WAIT_S)
    assert tool.completed == 1 and tool.calls == 1
    assert _rows(ledger) == rows
    assert rig.record() == record
    assert ledger.get_completed_result(_TENANT, _IDEM) is None
    _second_redrive_is_refused_before_the_ledger(rig, ledger)


@pytest.mark.parametrize("exc", [asyncio.CancelledError, KeyboardInterrupt])
def test_real_redrive_interrupted_wait_leaves_the_record_not_redrivable_and_a_second_redrive_is_refused(
    rig: _Rig, ledger: IdempotencyStore, clock: _Clock, monkeypatch: pytest.MonkeyPatch, exc: type[BaseException]
) -> None:
    tool = _BlockingTool(rig.release)
    invoker = rig.invoker(tool)
    original = invoker._submit_physical_attempt  # noqa: SLF001
    monkeypatch.setattr(
        invoker,
        "_submit_physical_attempt",
        lambda request, *, timeout_s: _InterruptedWait(original(request, timeout_s=timeout_s), exc),
    )
    with pytest.raises(exc):
        rig.redrive(invoker)

    assert tool.entered.wait(_SAFETY_WAIT_S) and tool.in_flight == 1
    assert _ledger_status(ledger) is InvocationStatus.STARTED
    # UNKNOWN (P39), as on a timeout: the outcome is not known while the thread lives, never FAILED and never
    # NOT_STARTED, so the record is not offered to a redrive.
    assert rig.record().physical_state is ExternalOperationPhysicalState.UNKNOWN
    assert _beats() == []

    _second_redrive_is_refused_before_the_ledger(rig, ledger)
    clock.advance(_LEASE * 3)
    _second_redrive_is_refused_before_the_ledger(rig, ledger)

    rows, record = _rows(ledger), rig.record()
    rig.release.set()
    assert tool.finished.wait(_SAFETY_WAIT_S)
    assert tool.calls == 1
    assert _rows(ledger) == rows
    assert rig.record() == record
    _second_redrive_is_refused_before_the_ledger(rig, ledger)


def test_a_timeout_of_the_original_invoke_with_a_live_thread_cannot_by_itself_transfer_redrive_authority(
    ledger: IdempotencyStore, durable: SqliteToolLifeDurableStoresBundle
) -> None:
    """Case (c): the original ``invoke`` timed out, its thread lives; a bare timeout gives no redrive authority."""
    rig = _Rig(ledger, durable, prepared=False)
    try:
        tool = _BlockingTool(rig.release)
        request = ToolExecutionRequest(
            run_id=_RUN_ID,
            step_id="step-d6-real",
            tool_id=HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID,
            input=_HTTP_INPUT,
            idempotency_key=_IDEM,
        )
        rig.invoker(tool).invoke(state=_TenantState(), agent_id="d6-real-agent", request=request)
        assert tool.entered.is_set() and tool.in_flight == 1

        operation_id = tool_external_operation_identity(
            tenant_id=_TENANT,
            tool_id=HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID,
            step_id="step-d6-real",
            physical_attempt_sequence=1,
        ).operation_id
        assert operation_id is not None
        store = durable.external_operation_state
        record = store.load(_TENANT, operation_id)
        assert record is not None and record.physical_state is ExternalOperationPhysicalState.UNKNOWN
        assert not record.consumed_certified_loss_evidence_ids and record.worker_instance_id is None

        with pytest.raises(ExternalOperationRedriveAdmissionRejectedError, match="certified owner-loss evidence"):
            transfer_redrive_authority_after_reconciliation(
                store,
                tenant_id=_TENANT,
                operation_id=operation_id,
                expected_revision=record.revision,
                trusted_effect_contract=TOOL_LIFE_HTTP_IDEMPOTENT_POST_QUAL_EFFECT,
                worker_instance_id="recovery-worker-1",
                worker_ownership_epoch=1,
                provider_id="http_rest",
                tool_id="http_idempotent_post",
                physical_idempotency_key=_IDEM,
                physical_effect_fingerprint=compute_invocation_operation_identity(
                    HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID, _HTTP_INPUT
                ).operation_fingerprint,
            )
        assert store.load(_TENANT, operation_id) == record
        assert not store.load(_TENANT, operation_id).consumed_redrive_admission_ids
    finally:
        rig.teardown()


class _RecordingTool(_BlockingTool):
    """The P38 blocking tool that also records what each provider call carried (key and effect fingerprint)."""

    def __init__(self, release: threading.Event, plan: tuple[str, ...] = ("block",)) -> None:
        super().__init__(release, plan)
        self.seen: list[tuple[str | None, str]] = []

    def execute(self, request: ToolExecutionRequest[Any]) -> Any:
        self.seen.append(
            (
                request.idempotency_key,
                compute_invocation_operation_identity(request.tool_id, request.input).operation_fingerprint,
            )
        )
        return super().execute(request)


def test_p39_redrive_with_a_live_first_thread_makes_a_second_call_with_the_same_key_and_fingerprint(
    ledger: IdempotencyStore, durable: SqliteToolLifeDurableStoresBundle
) -> None:
    """The first attempt's thread is alive; owner loss, revocation and the authority transfer exist; then the redrive.

    The first attempt is an ordinary ``invoke`` that timed out (thread alive, ledger row ``UNCERTAIN``). The durable
    record of the redrive is the one the F8 helper builds (certified owner loss, revoked epoch, authority transferred,
    ``NOT_STARTED``); nothing of the gates is replaced. Result: the real gates admit the redrive, a SECOND provider
    call takes place while the first thread lives, and it carries the same physical idempotency key and the same
    effect fingerprint as the first. That is the designed guarantee for a Class B effect: the trusted contract
    ``tool_life.http_idempotent_post.qual.v1`` declares idempotency (provider-side deduplication on the key); the
    platform declares it and does not verify it here.
    """
    rig = _Rig(ledger, durable, prepared=False)
    try:
        first = _RecordingTool(rig.release)
        request = ToolExecutionRequest(
            run_id=_RUN_ID,
            step_id="step-d6-real",
            tool_id=HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID,
            input=_HTTP_INPUT,
            idempotency_key=_IDEM,
        )
        rig.invoker(first).invoke(state=_TenantState(), agent_id="d6-real-agent", request=request)
        assert first.entered.is_set() and first.in_flight == 1
        assert _ledger_status(ledger) is InvocationStatus.UNCERTAIN

        _bind_class_b_and_transfer(durable, op_id=_OP)
        second = _RecordingTool(rig.release, ("raise",))
        with pytest.raises(RuntimeError, match="transient backend failure"):
            rig.redrive(rig.invoker(second))

        # A second provider call took place while the first thread is still inside its call.
        assert second.calls == 1 and first.in_flight == 1 and first.calls == 1
        # Same physical idempotency key and same effect fingerprint on both calls.
        assert len(first.seen) == 1 and len(second.seen) == 1
        assert first.seen[0][0] == _IDEM and second.seen[0][0] == _IDEM
        assert first.seen[0][1] == second.seen[0][1]
        # The redrive that failed leaves its own record FAILED; the first attempt's record stays UNKNOWN.
        assert rig.record().physical_state is ExternalOperationPhysicalState.FAILED
    finally:
        rig.teardown()
