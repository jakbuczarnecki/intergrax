# © Artur Czarnecki. All rights reserved.

"""Durable per-Run execution budget persistence (UE-9AR1)."""

from __future__ import annotations

import json
import math
import random
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    RunId,
    validate_attempt_id,
    validate_execution_id,
    validate_run_id,
)
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.contracts.document_store import (
    ConditionalDocumentStore,
    DocumentRecord,
    DocumentStore,
)
from intergrax.runtime.execution.budget.aggregate_accounting import PriceSource
from intergrax.runtime.execution.budget.cost_dimension import CostBooking, CostHoldState, CostState
from intergrax.runtime.execution.budget.ledger import (
    ExecutionBudgetLedger,
    InMemoryExecutionBudgetLedger,
    composition_price_source,
    create_execution_budget_ledger,
)
from intergrax.runtime.execution.budget.models import (
    BudgetReservationScope,
    BudgetUsageTotals,
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetReservationGrant,
)
from intergrax.runtime.execution.budget.snapshot import (
    PersistedBudgetRecord,
    RunBudgetLedgerSnapshot,
    RunBudgetLedgerSnapshotError,
    validate_snapshot_attempt_id,
    validate_snapshot_schema_version,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget

_KV_KEY_PREFIX = "run_budget_ledger"
_DOCUMENT_STORE_PARTITION_PREFIX = "intergrax.run_budget_ledger.v1"
_SNAPSHOT_SCHEMA_VERSION = 1


class RunBudgetPersistenceError(RuntimeError):
    """Raised when durable budget state cannot be loaded or stored safely."""


class UndeclaredRunBudgetError(RunBudgetPersistenceError):
    """Raised when a Run's ledger would be created by a process that was given no limits."""


class StaleRunBudgetSnapshotWriteError(RunBudgetPersistenceError):
    """Raised when durable budget CAS rejects a stale snapshot write."""


class RunBudgetPersistence(ABC):
    """Platform-owned durable per-Run budget ledger snapshots."""

    @abstractmethod
    def load_snapshot(
        self,
        *,
        tenant_id: str,
        run_id: RunId,
    ) -> bytes | None:
        """Return encoded snapshot bytes or ``None`` when absent."""

    @abstractmethod
    def compare_and_swap_snapshot(
        self,
        *,
        tenant_id: str,
        run_id: RunId,
        expected: bytes | None,
        snapshot: RunBudgetLedgerSnapshot,
    ) -> bool:
        """Atomically store ``snapshot`` when ``expected`` matches current bytes."""


def _kv_storage_key(run_id: RunId) -> str:
    return f"{_KV_KEY_PREFIX}:{run_id}"


def _document_partition(tenant_id: str) -> str:
    return f"{_DOCUMENT_STORE_PARTITION_PREFIX}:{tenant_id}"


def _document_row_key(run_id: RunId) -> str:
    return str(run_id)


def _usage_totals_to_json(totals: BudgetUsageTotals) -> dict[str, int | float]:
    return {
        "input_tokens": totals.input_tokens,
        "output_tokens": totals.output_tokens,
        "total_tokens": totals.total_tokens,
        "llm_calls": totals.llm_calls,
        "tool_calls": totals.tool_calls,
        "rag_invocations": totals.rag_invocations,
        "websearch_invocations": totals.websearch_invocations,
        "wall_time_seconds": totals.wall_time_seconds,
        "planner_iterations": totals.planner_iterations,
        "replans": totals.replans,
    }


def _usage_totals_from_json(raw: object) -> BudgetUsageTotals:
    if not isinstance(raw, dict):
        raise RunBudgetLedgerSnapshotError("budget usage totals must be an object")
    return BudgetUsageTotals(
        input_tokens=_require_int(raw.get("input_tokens"), field="input_tokens"),
        output_tokens=_require_int(raw.get("output_tokens"), field="output_tokens"),
        total_tokens=_require_int(raw.get("total_tokens"), field="total_tokens"),
        llm_calls=_require_int(raw.get("llm_calls"), field="llm_calls"),
        tool_calls=_require_int(raw.get("tool_calls"), field="tool_calls"),
        rag_invocations=_require_int(raw.get("rag_invocations"), field="rag_invocations"),
        websearch_invocations=_require_int(
            raw.get("websearch_invocations"),
            field="websearch_invocations",
        ),
        wall_time_seconds=_require_float(raw.get("wall_time_seconds"), field="wall_time_seconds"),
        planner_iterations=_require_int(raw.get("planner_iterations"), field="planner_iterations"),
        replans=_require_int(raw.get("replans"), field="replans"),
    )


def _optional_int(raw: object) -> int | None:
    if raw is None:
        return None
    if not isinstance(raw, int):
        raise RunBudgetLedgerSnapshotError("run budget limit must be int or null")
    return raw


def _optional_float(raw: object) -> float | None:
    if raw is None:
        return None
    if not isinstance(raw, (int, float)):
        raise RunBudgetLedgerSnapshotError("run budget limit must be number or null")
    return float(raw)


def _run_budget_to_json(budget: RunBudget) -> dict[str, int | float | None]:
    payload: dict[str, int | float | None] = {
        "max_input_tokens": budget.max_input_tokens,
        "max_output_tokens": budget.max_output_tokens,
        "max_total_tokens": budget.max_total_tokens,
        "max_llm_calls": budget.max_llm_calls,
        "max_tool_calls": budget.max_tool_calls,
        "max_rag_invocations": budget.max_rag_invocations,
        "max_websearch_invocations": budget.max_websearch_invocations,
        "max_wall_time_seconds": budget.max_wall_time_seconds,
        "max_planner_iterations": budget.max_planner_iterations,
        "max_replans": budget.max_replans,
    }
    # Written only when set, so a budget without a cost limit keeps its earlier payload.
    if budget.max_cost_micros is not None:
        payload["max_cost_micros"] = budget.max_cost_micros
    return payload


def _run_budget_from_json(raw: object) -> RunBudget:
    if not isinstance(raw, dict):
        raise RunBudgetLedgerSnapshotError("run budget limits must be an object")
    return RunBudget(
        max_input_tokens=_optional_int(raw.get("max_input_tokens")),
        max_output_tokens=_optional_int(raw.get("max_output_tokens")),
        max_total_tokens=_optional_int(raw.get("max_total_tokens")),
        max_llm_calls=_optional_int(raw.get("max_llm_calls")),
        max_tool_calls=_optional_int(raw.get("max_tool_calls")),
        max_rag_invocations=_optional_int(raw.get("max_rag_invocations")),
        max_websearch_invocations=_optional_int(raw.get("max_websearch_invocations")),
        max_wall_time_seconds=_optional_float(raw.get("max_wall_time_seconds")),
        max_planner_iterations=_optional_int(raw.get("max_planner_iterations")),
        max_replans=_optional_int(raw.get("max_replans")),
        max_cost_micros=_optional_int(raw.get("max_cost_micros")),
    )


def _scope_to_json(scope: BudgetReservationScope) -> dict[str, bool]:
    return {
        "input_tokens": scope.input_tokens,
        "output_tokens": scope.output_tokens,
        "total_tokens": scope.total_tokens,
        "llm_calls": scope.llm_calls,
        "tool_calls": scope.tool_calls,
        "rag_invocations": scope.rag_invocations,
        "websearch_invocations": scope.websearch_invocations,
        "wall_time_seconds": scope.wall_time_seconds,
        "planner_iterations": scope.planner_iterations,
        "replans": scope.replans,
    }


def _scope_from_json(raw: object) -> BudgetReservationScope:
    if not isinstance(raw, dict):
        raise RunBudgetLedgerSnapshotError("budget reservation scope must be an object")
    return BudgetReservationScope(
        input_tokens=_require_bool(raw.get("input_tokens"), field="input_tokens"),
        output_tokens=_require_bool(raw.get("output_tokens"), field="output_tokens"),
        total_tokens=_require_bool(raw.get("total_tokens"), field="total_tokens"),
        llm_calls=_require_bool(raw.get("llm_calls"), field="llm_calls"),
        tool_calls=_require_bool(raw.get("tool_calls"), field="tool_calls"),
        rag_invocations=_require_bool(raw.get("rag_invocations"), field="rag_invocations"),
        websearch_invocations=_require_bool(
            raw.get("websearch_invocations"),
            field="websearch_invocations",
        ),
        wall_time_seconds=_require_bool(raw.get("wall_time_seconds"), field="wall_time_seconds"),
        planner_iterations=_require_bool(
            raw.get("planner_iterations"),
            field="planner_iterations",
        ),
        replans=_require_bool(raw.get("replans"), field="replans"),
    )


def _record_to_json(record: PersistedBudgetRecord) -> dict[str, object]:
    return {
        "execution_id": str(record.execution_id),
        "parent_execution_id": str(record.parent_execution_id),
        "mode": record.mode.value,
        "allowance": _usage_totals_to_json(record.allowance),
        "reserved_scope": _scope_to_json(record.reserved_scope),
        "consumed": _usage_totals_to_json(record.consumed),
        "child_reserved": _usage_totals_to_json(record.child_reserved),
        "released": record.released,
    }


def _record_from_json(raw: object) -> PersistedBudgetRecord:
    if not isinstance(raw, dict):
        raise RunBudgetLedgerSnapshotError("budget reservation record must be an object")
    mode_raw = raw.get("mode")
    if mode_raw == ExecutionBudgetAllocationMode.SHARED.value:
        mode = ExecutionBudgetAllocationMode.SHARED
    elif mode_raw == ExecutionBudgetAllocationMode.RESERVED.value:
        mode = ExecutionBudgetAllocationMode.RESERVED
    else:
        raise RunBudgetLedgerSnapshotError("budget reservation record mode is invalid")
    execution_raw = raw.get("execution_id")
    parent_raw = raw.get("parent_execution_id")
    if not isinstance(execution_raw, str) or not isinstance(parent_raw, str):
        raise RunBudgetLedgerSnapshotError("budget reservation record execution ids are invalid")
    released_raw = raw.get("released")
    if not isinstance(released_raw, bool):
        raise RunBudgetLedgerSnapshotError("budget reservation record released must be bool")
    return PersistedBudgetRecord(
        execution_id=validate_execution_id(execution_raw),
        parent_execution_id=validate_execution_id(parent_raw),
        mode=mode,
        allowance=_usage_totals_from_json(raw.get("allowance")),
        reserved_scope=_scope_from_json(raw.get("reserved_scope")),
        consumed=_usage_totals_from_json(raw.get("consumed")),
        child_reserved=_usage_totals_from_json(raw.get("child_reserved")),
        released=released_raw,
    )


def _cost_to_json(cost: CostState) -> dict[str, object]:
    return {
        "limit_micros": cost.limit_micros,
        "consumed_micros": cost.consumed_micros,
        "unknown_charges": cost.unknown_charges,
        "price_basis": cost.price_basis,
        "holds": [
            {
                "execution_id": str(hold.execution_id),
                "backing": None if hold.backing is None else str(hold.backing),
                "allowance_micros": hold.allowance_micros,
                "consumed_micros": hold.consumed_micros,
            }
            for hold in cost.holds
        ],
    }


def _cost_from_json(raw: object) -> CostState:
    """A snapshot written before the cost dimension has no ``cost`` entry: no limit, nothing spent."""
    if raw is None:
        return CostState()
    if not isinstance(raw, dict) or not isinstance(raw.get("holds"), list):
        raise RunBudgetLedgerSnapshotError("run budget cost state must be an object with holds")
    holds: list[CostHoldState] = []
    for item in raw["holds"]:
        if not isinstance(item, dict):
            raise RunBudgetLedgerSnapshotError("run budget cost hold must be an object")
        backing = item.get("backing")
        holds.append(
            CostHoldState(
                execution_id=_execution_id_from_json(item.get("execution_id")),
                backing=None if backing is None else _execution_id_from_json(backing),
                allowance_micros=_require_int(item.get("allowance_micros"), field="allowance_micros"),
                consumed_micros=_require_int(item.get("consumed_micros"), field="consumed_micros"),
            )
        )
    limit = raw.get("limit_micros")
    basis = raw.get("price_basis")
    if basis is not None and not isinstance(basis, str):
        raise RunBudgetLedgerSnapshotError("price_basis must be str or null")
    return CostState(
        price_basis=basis,
        limit_micros=None if limit is None else _require_int(limit, field="limit_micros"),
        consumed_micros=_require_int(raw.get("consumed_micros"), field="consumed_micros"),
        unknown_charges=_require_int(raw.get("unknown_charges"), field="unknown_charges"),
        holds=tuple(holds),
    )


def _execution_id_from_json(raw: object) -> ExecutionId:
    if not isinstance(raw, str):
        raise RunBudgetLedgerSnapshotError("run budget execution id must be a string")
    return validate_execution_id(raw)


def _closed_from_json(raw: object) -> tuple[ExecutionId, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise RunBudgetLedgerSnapshotError("run budget closed executions must be a list")
    return tuple(_execution_id_from_json(item) for item in raw)


def encode_run_budget_snapshot(snapshot: RunBudgetLedgerSnapshot) -> bytes:
    payload = {
        "schema_version": snapshot.schema_version,
        "attempt_id": str(snapshot.attempt_id),
        "root_limits": _run_budget_to_json(snapshot.root_limits),
        "root_shared_consumed": _usage_totals_to_json(snapshot.root_shared_consumed),
        "root_permanent_consumed": _usage_totals_to_json(snapshot.root_permanent_consumed),
        "records": [_record_to_json(record) for record in snapshot.records],
        "cost": _cost_to_json(snapshot.cost),
        "closed": [str(item) for item in snapshot.closed],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def decode_run_budget_snapshot(raw: bytes) -> RunBudgetLedgerSnapshot:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunBudgetLedgerSnapshotError("run budget snapshot is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise RunBudgetLedgerSnapshotError("run budget snapshot root must be an object")
    schema_version = payload.get("schema_version")
    if not isinstance(schema_version, int):
        raise RunBudgetLedgerSnapshotError("run budget snapshot schema_version must be int")
    validate_snapshot_schema_version(schema_version)
    attempt_id = validate_snapshot_attempt_id(payload.get("attempt_id"))
    records_raw = payload.get("records")
    if not isinstance(records_raw, list):
        raise RunBudgetLedgerSnapshotError("run budget snapshot records must be a list")
    records = tuple(_record_from_json(item) for item in records_raw)
    return RunBudgetLedgerSnapshot(
        schema_version=schema_version,
        attempt_id=attempt_id,
        root_limits=_run_budget_from_json(payload.get("root_limits")),
        root_shared_consumed=_usage_totals_from_json(payload.get("root_shared_consumed")),
        root_permanent_consumed=_usage_totals_from_json(payload.get("root_permanent_consumed")),
        records=records,
        cost=_cost_from_json(payload.get("cost")),
        closed=_closed_from_json(payload.get("closed")),
    )


def _require_int(raw: object, *, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise RunBudgetLedgerSnapshotError(f"{field} must be int")
    if raw < 0:
        raise RunBudgetLedgerSnapshotError(f"{field} must not be negative")
    return raw


def _require_float(raw: object, *, field: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RunBudgetLedgerSnapshotError(f"{field} must be number")
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise RunBudgetLedgerSnapshotError(f"{field} must be finite and not negative")
    return value


def _require_bool(raw: object, *, field: str) -> bool:
    if not isinstance(raw, bool):
        raise RunBudgetLedgerSnapshotError(f"{field} must be bool")
    return raw


class KvRunBudgetPersistence(RunBudgetPersistence):
    """DistributedKVStore-backed per-Run budget ledger snapshots."""

    def __init__(self, kv_store: DistributedKVStore) -> None:
        self._kv_store = kv_store

    def load_snapshot(self, *, tenant_id: str, run_id: RunId) -> bytes | None:
        return self._kv_store.get(tenant_id=tenant_id, key=_kv_storage_key(run_id))

    def compare_and_swap_snapshot(
        self,
        *,
        tenant_id: str,
        run_id: RunId,
        expected: bytes | None,
        snapshot: RunBudgetLedgerSnapshot,
    ) -> bool:
        return self._kv_store.compare_and_set(
            tenant_id=tenant_id,
            key=_kv_storage_key(run_id),
            expected=expected,
            new_value=encode_run_budget_snapshot(snapshot),
        )


class DocumentStoreRunBudgetPersistence(RunBudgetPersistence):
    """ConditionalDocumentStore-backed per-Run budget ledger snapshots."""

    def __init__(self, document_store: ConditionalDocumentStore) -> None:
        if not isinstance(document_store, ConditionalDocumentStore):
            raise TypeError(
                "run budget persistence requires ConditionalDocumentStore",
            )
        self._document_store = document_store

    def load_snapshot(self, *, tenant_id: str, run_id: RunId) -> bytes | None:
        record = self._document_store.get(_document_partition(tenant_id), _document_row_key(run_id))
        if record is None:
            return None
        encoded = record.data.get("snapshot")
        if encoded is None:
            return None
        if not isinstance(encoded, str):
            raise RunBudgetPersistenceError("run budget document snapshot must be a string")
        return encoded.encode("utf-8")

    def compare_and_swap_snapshot(
        self,
        *,
        tenant_id: str,
        run_id: RunId,
        expected: bytes | None,
        snapshot: RunBudgetLedgerSnapshot,
    ) -> bool:
        partition_key = _document_partition(tenant_id)
        row_key = _document_row_key(run_id)
        replacement = DocumentRecord(
            partition_key=partition_key,
            row_key=row_key,
            data={"snapshot": encode_run_budget_snapshot(snapshot).decode("utf-8")},
        )
        if expected is None:
            return self._document_store.put_if_absent(replacement)
        existing = self._document_store.get(partition_key, row_key)
        if existing is None:
            return False
        current = self._snapshot_bytes_from_record(existing)
        if current != expected:
            return False
        return self._document_store.replace_if_match(
            expected=existing,
            replacement=replacement,
        )

    @staticmethod
    def _snapshot_bytes_from_record(record: DocumentRecord) -> bytes:
        encoded = record.data.get("snapshot")
        if not isinstance(encoded, str):
            raise RunBudgetPersistenceError("run budget document snapshot must be a string")
        return encoded.encode("utf-8")


def wire_run_budget_persistence(
    *,
    kv_store: DistributedKVStore | None = None,
    document_store: DocumentStore | None = None,
) -> RunBudgetPersistence:
    """Platform composition boundary: storage capability → budget persistence."""
    if kv_store is not None and document_store is not None:
        raise ValueError(
            "wire_run_budget_persistence accepts kv_store or document_store, not both",
        )
    if kv_store is not None:
        return KvRunBudgetPersistence(kv_store)
    if document_store is not None:
        if not isinstance(document_store, ConditionalDocumentStore):
            raise TypeError(
                "run budget persistence requires ConditionalDocumentStore",
            )
        return DocumentStoreRunBudgetPersistence(document_store)
    raise ValueError(
        "wire_run_budget_persistence requires kv_store or document_store",
    )


class DurableExecutionBudgetLedger:
    """ExecutionBudgetLedger wrapper that persists canonical state per RunId."""

    __slots__ = (
        "_attempt_id",
        "_fenced",
        "_inner",
        "_last_known_raw",
        "_lock",
        "_persistence",
        "_run_id",
        "_tenant_id",
    )

    def __init__(
        self,
        *,
        inner: InMemoryExecutionBudgetLedger,
        persistence: RunBudgetPersistence,
        tenant_id: str,
        run_id: RunId,
        attempt_id: AttemptId,
        last_known_raw: bytes | None,
    ) -> None:
        self._inner = inner
        self._persistence = persistence
        self._tenant_id = tenant_id
        self._run_id = run_id
        self._attempt_id = attempt_id
        self._last_known_raw = last_known_raw
        # One lock spans "mutate the ledger" and "persist it": two threads of one run can no
        # longer persist the same state twice (the second would see a spurious stale write).
        self._lock = threading.RLock()
        # Set once a newer attempt of the Run is seen in storage; a fenced ledger never writes.
        self._fenced = False

    def grant_child_budget(
        self,
        *,
        execution_id: ExecutionId,
        parent_execution_id: ExecutionId,
        decision: ChildBudgetAllocationDecision,
    ) -> ExecutionBudgetReservationGrant:
        return self._mutate(
            lambda: self._inner.grant_child_budget(
                execution_id=execution_id,
                parent_execution_id=parent_execution_id,
                decision=decision,
            )
        )

    def release_child_budget(self, execution_id: ExecutionId) -> None:
        self._mutate(lambda: self._inner.release_child_budget(execution_id))

    def ensure_shared_participant(
        self,
        execution_id: ExecutionId,
        *,
        parent_execution_id: ExecutionId,
    ) -> None:
        self._mutate(
            lambda: self._inner.ensure_shared_participant(
                execution_id,
                parent_execution_id=parent_execution_id,
            )
        )

    def consume_budget(self, execution_id: ExecutionId, amounts: BudgetUsageTotals) -> None:
        self._mutate(lambda: self._inner.consume_budget(execution_id, amounts))

    def snapshot_root_available(self) -> RunBudget:
        return self._inner.snapshot_root_available()

    def close_execution(self, execution_id: ExecutionId) -> None:
        self._mutate(lambda: self._inner.close_execution(execution_id))

    def cost_tracked(self) -> bool:
        return self._inner.cost_tracked()

    def cost_admission_error(self, execution_id: ExecutionId) -> str | None:
        return self._inner.cost_admission_error(execution_id)

    def cost_available_micros(self, execution_id: ExecutionId) -> int | None:
        return self._inner.cost_available_micros(execution_id)

    def cost_consumed_micros(self) -> int | None:
        return self._inner.cost_consumed_micros()

    def book_call_cost(self, execution_id: ExecutionId, quote: Callable[[int], int]) -> CostBooking | None:
        return self._inner.book_call_cost(execution_id, quote)

    def draw_call_cost(self, booking: CostBooking, micros: int) -> None:
        self._inner.draw_call_cost(booking, micros)

    def settle_call_cost(self, booking: CostBooking, top_up_micros: int) -> None:
        with self._lock:
            self._inner.settle_call_cost(booking, top_up_micros)
            if top_up_micros:
                self._require_not_fenced()
                self._persist_current_state()

    def price_call(self, *, provider: str, model_id: str, input_tokens: int, output_tokens: int) -> int | None:
        return self._inner.price_call(
            provider=provider, model_id=model_id, input_tokens=input_tokens, output_tokens=output_tokens
        )

    def charge_cost(self, execution_id: ExecutionId, micros: int | None) -> str | None:
        return self._mutate(lambda: self._inner.charge_cost(execution_id, micros))

    def snapshot_reservation_remaining(self, execution_id: ExecutionId) -> RunBudget:
        return self._inner.snapshot_reservation_remaining(execution_id)

    def _mutate[R](self, operation: Callable[[], R]) -> R:
        """Apply ``operation`` and persist the result; a concurrent write raises."""
        with self._lock:
            self._require_not_fenced()
            result = operation()
            self._persist_current_state()
            return result

    def _require_not_fenced(self) -> None:
        if self._fenced:
            raise StaleRunBudgetSnapshotWriteError(
                f"run budget ledger for run {self._run_id} was superseded by a newer attempt",
            )

    def _persist_current_state(self) -> None:
        snapshot = self._inner.export_snapshot(self._attempt_id)
        if self._persistence.compare_and_swap_snapshot(
            tenant_id=self._tenant_id,
            run_id=self._run_id,
            expected=self._last_known_raw,
            snapshot=snapshot,
        ):
            self._last_known_raw = encode_run_budget_snapshot(snapshot)
            return
        self._reload_from_storage()
        raise StaleRunBudgetSnapshotWriteError(
            f"stale run budget snapshot write for run {self._run_id}",
        )

    def _reload_from_storage(self) -> None:
        raw = self._persistence.load_snapshot(tenant_id=self._tenant_id, run_id=self._run_id)
        if raw is None:
            raise RunBudgetPersistenceError("run budget state disappeared during persistence")
        snapshot = _decode_or_fail(raw)
        if snapshot.attempt_id != self._attempt_id:
            # A newer attempt owns the Run. Do not adopt its state or bytes: that would let this
            # ledger overwrite the live attempt under the old attempt id. Fence it for good.
            self._fenced = True
            return
        self._inner.restore_snapshot(snapshot)
        self._last_known_raw = raw


_SHARED_WRITE_ATTEMPTS = 64


class SharedDurableExecutionBudgetLedger(DurableExecutionBudgetLedger):
    """The durable ledger when several processes write one Run attempt through one store.

    Every read and admission starts from the stored state, and a mutation that lost the
    compare-and-swap is applied again to the winner's state, so limits are decided on what was
    persisted. An unreadable or vanished record refuses; a newer attempt fences this ledger.
    The worst case of a call in flight is process state, as in the in-memory ledger.
    """

    __slots__ = ()

    def _sync(self) -> None:
        self._require_not_fenced()
        self._reload_from_storage()
        self._require_not_fenced()

    def _mutate[R](self, operation: Callable[[], R]) -> R:
        with self._lock:
            for round_number in range(_SHARED_WRITE_ATTEMPTS):
                self._sync()
                result = operation()
                try:
                    self._persist_current_state()
                except StaleRunBudgetSnapshotWriteError:
                    self._require_not_fenced()
                    time.sleep(random.uniform(0.0, min(0.001 * (round_number + 1), 0.02)))
                    continue
                return result
        raise StaleRunBudgetSnapshotWriteError(
            f"run budget of run {self._run_id} stayed contended; the operation was not applied",
        )

    def settle_call_cost(self, booking: CostBooking, top_up_micros: int) -> None:
        with self._lock:
            if not self._inner.holds_call_cost(booking):
                return
            if not top_up_micros:
                self._inner.settle_call_cost(booking, 0)
                return

            def settle() -> None:
                self._inner.rebook_call_cost(booking)
                self._inner.settle_call_cost(booking, top_up_micros)

            try:
                self._mutate(settle)
            except Exception:
                # Not persisted: the worst case stays booked, so the room is not offered again.
                self._inner.rebook_call_cost(booking)
                raise

    def book_call_cost(self, execution_id: ExecutionId, quote: Callable[[int], int]) -> CostBooking | None:
        with self._lock:
            self._sync()
            return self._inner.book_call_cost(execution_id, quote)

    def snapshot_root_available(self) -> RunBudget:
        with self._lock:
            self._sync()
            return self._inner.snapshot_root_available()

    def snapshot_reservation_remaining(self, execution_id: ExecutionId) -> RunBudget:
        with self._lock:
            self._sync()
            return self._inner.snapshot_reservation_remaining(execution_id)

    def cost_admission_error(self, execution_id: ExecutionId) -> str | None:
        with self._lock:
            self._sync()
            return self._inner.cost_admission_error(execution_id)

    def cost_available_micros(self, execution_id: ExecutionId) -> int | None:
        with self._lock:
            self._sync()
            return self._inner.cost_available_micros(execution_id)

    def cost_consumed_micros(self) -> int | None:
        with self._lock:
            self._sync()
            return self._inner.cost_consumed_micros()


@dataclass(frozen=True, slots=True)
class DurableRunBudgetLedgerFactory:
    """Create durable per-Run ledgers backed by platform storage."""

    persistence: RunBudgetPersistence
    default_run_budget: RunBudget | None = None
    # Applied when the Run's ledger is created; a restored snapshot keeps the limit it was created with.
    cost_limit_micros: int | None = None
    prices: PriceSource | None = None
    ledger_class: type[DurableExecutionBudgetLedger] = DurableExecutionBudgetLedger
    # Refuse to start a Run's ledger without limits; ``RunBudget()`` declares an unlimited Run.
    require_declared_limits: bool = False

    def create_ledger(
        self,
        run_budget: RunBudget | None = None,
        *,
        tenant_id: str | None = None,
        run_id: RunId | None = None,
        attempt_id: AttemptId | None = None,
    ) -> ExecutionBudgetLedger:
        if tenant_id is None or run_id is None or attempt_id is None:
            raise RunBudgetPersistenceError(
                "durable run budget ledger requires tenant_id, run_id, and attempt_id",
            )
        resolved_limits = run_budget if run_budget is not None else self.default_run_budget
        limits = resolved_limits if resolved_limits is not None else RunBudget()
        scoped_run_id = validate_run_id(run_id)
        scoped_attempt_id = validate_attempt_id(attempt_id)
        raw = self.persistence.load_snapshot(tenant_id=tenant_id, run_id=scoped_run_id)
        if raw is None:
            if resolved_limits is None and self.require_declared_limits:
                raise UndeclaredRunBudgetError(
                    f"run {scoped_run_id} has no budget ledger yet and this process was given no run budget; "
                    "pass the host's RunBudget (RunBudget() for a run without limits)",
                )
            prices = composition_price_source(
                self.prices,
                limited=self.cost_limit_micros is not None or limits.max_cost_micros is not None,
            )
            inner = create_execution_budget_ledger(limits, cost_limit_micros=self.cost_limit_micros, prices=prices)
            snapshot = inner.export_snapshot(scoped_attempt_id)
            if self.persistence.compare_and_swap_snapshot(
                tenant_id=tenant_id,
                run_id=scoped_run_id,
                expected=None,
                snapshot=snapshot,
            ):
                return self.ledger_class(
                    inner=inner,
                    persistence=self.persistence,
                    tenant_id=tenant_id,
                    run_id=scoped_run_id,
                    attempt_id=scoped_attempt_id,
                    last_known_raw=encode_run_budget_snapshot(snapshot),
                )
            raw = self.persistence.load_snapshot(
                tenant_id=tenant_id,
                run_id=scoped_run_id,
            )
            if raw is None:
                raise RunBudgetPersistenceError(
                    "run budget create race left no durable state",
                )
        return self._ledger_from_loaded_raw(
            raw=raw,
            tenant_id=tenant_id,
            run_id=scoped_run_id,
            attempt_id=scoped_attempt_id,
        )

    def _ledger_from_loaded_raw(
        self,
        *,
        raw: bytes,
        tenant_id: str,
        run_id: RunId,
        attempt_id: AttemptId,
    ) -> ExecutionBudgetLedger:
        snapshot = _decode_or_fail(raw)
        prices = composition_price_source(self.prices, limited=snapshot.cost.limit_micros is not None)
        inner = create_execution_budget_ledger(snapshot.root_limits, prices=prices)
        inner.restore_snapshot(snapshot)
        if snapshot.attempt_id != attempt_id:
            inner.prepare_for_attempt_redelivery()
            settled = inner.export_snapshot(attempt_id)
            if not self.persistence.compare_and_swap_snapshot(
                tenant_id=tenant_id,
                run_id=run_id,
                expected=raw,
                snapshot=settled,
            ):
                current_raw = self.persistence.load_snapshot(
                    tenant_id=tenant_id,
                    run_id=run_id,
                )
                if current_raw is None:
                    raise RunBudgetPersistenceError(
                        "run budget state disappeared during redelivery settlement",
                    )
                current_snapshot = _decode_or_fail(current_raw)
                if current_snapshot.attempt_id == attempt_id:
                    winner_inner = create_execution_budget_ledger(
                        current_snapshot.root_limits,
                        prices=prices,
                    )
                    winner_inner.restore_snapshot(current_snapshot)
                    return self.ledger_class(
                        inner=winner_inner,
                        persistence=self.persistence,
                        tenant_id=tenant_id,
                        run_id=run_id,
                        attempt_id=attempt_id,
                        last_known_raw=current_raw,
                    )
                raise StaleRunBudgetSnapshotWriteError(
                    f"stale run budget redelivery settlement for run {run_id}",
                )
            raw = encode_run_budget_snapshot(settled)
        return self.ledger_class(
            inner=inner,
            persistence=self.persistence,
            tenant_id=tenant_id,
            run_id=run_id,
            attempt_id=attempt_id,
            last_known_raw=raw,
        )


def create_durable_run_budget_ledger_factory(
    persistence: RunBudgetPersistence,
    run_budget: RunBudget | None = None,
    *,
    cost_limit_micros: int | None = None,
    prices: PriceSource | None = None,
) -> DurableRunBudgetLedgerFactory:
    return DurableRunBudgetLedgerFactory(
        persistence=persistence,
        default_run_budget=run_budget,
        cost_limit_micros=cost_limit_micros,
        prices=prices,
    )


def _decode_or_fail(raw: bytes) -> RunBudgetLedgerSnapshot:
    try:
        return decode_run_budget_snapshot(raw)
    except RunBudgetLedgerSnapshotError as exc:
        raise RunBudgetPersistenceError(str(exc)) from exc
