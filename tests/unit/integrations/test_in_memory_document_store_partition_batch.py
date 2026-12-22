# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Atomicity and cost of ``InMemoryDocumentStore.execute_partition_atomic_batch``."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from intergrax.integrations._shared import in_memory_document_store as store_module
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.integrations.contracts.partition_atomic_document_store import (
    PartitionAtomicBatch,
    PartitionOnCreatedOp,
    PartitionPutIfAbsentOnCreated,
    PartitionReplaceIfMatchOnCreated,
)

pytestmark = pytest.mark.unit

_PARTITION = "partition-a"


def _doc(row_key: str, value: int = 0) -> DocumentRecord:
    return DocumentRecord(partition_key=_PARTITION, row_key=row_key, data={"value": value})


def _batch(primary: DocumentRecord, *ops: PartitionOnCreatedOp) -> PartitionAtomicBatch:
    return PartitionAtomicBatch(partition_key=_PARTITION, primary_put_if_absent=primary, on_created_ops=ops)


def _put(document: DocumentRecord) -> PartitionPutIfAbsentOnCreated:
    return PartitionPutIfAbsentOnCreated(document=document)


def _replace(expected: DocumentRecord, replacement: DocumentRecord) -> PartitionReplaceIfMatchOnCreated:
    return PartitionReplaceIfMatchOnCreated(expected=expected, replacement=replacement)


def _rows(store: InMemoryDocumentStore) -> list[tuple[str, object]]:
    return [(document.row_key, document.data["value"]) for document in store._rows.values()]


def _seeded_store() -> InMemoryDocumentStore:
    store = InMemoryDocumentStore()
    store.put(_doc("b", 1))
    store.put(_doc("d", 2))
    return store


@pytest.mark.parametrize("failing_position", [0, 1, 2, 3])
@pytest.mark.parametrize(
    ("failing_op", "message"),
    [
        (_put(_doc("b", 9)), "partition_atomic_batch_on_created_conflict"),
        (_replace(_doc("d", 99), _doc("d", 100)), "partition_atomic_batch_on_created_stale"),
        (_replace(_doc("missing", 0), _doc("missing", 1)), "partition_atomic_batch_on_created_stale"),
    ],
)
def test_nothing_is_visible_after_an_error_at_any_operation(
    failing_position: int, failing_op: PartitionOnCreatedOp, message: str
) -> None:
    store = _seeded_store()
    before = _rows(store)
    ops: list[PartitionOnCreatedOp] = [_put(_doc("n1")), _replace(_doc("b", 1), _doc("b", 5)), _put(_doc("n2"))]
    ops.insert(failing_position, failing_op)

    with pytest.raises(RuntimeError, match=message):
        store.execute_partition_atomic_batch(_batch(_doc("primary"), *ops))

    assert _rows(store) == before


def test_later_operation_sees_earlier_writes_of_the_batch() -> None:
    store = _seeded_store()

    result = store.execute_partition_atomic_batch(
        _batch(
            _doc("primary", 1),
            _replace(_doc("primary", 1), _doc("primary", 2)),
            _put(_doc("n1", 1)),
            _replace(_doc("n1", 1), _doc("n1", 2)),
            _replace(_doc("n1", 2), _doc("n1", 3)),
        )
    )

    assert result.primary_created is True
    assert store.get(_PARTITION, "primary") == _doc("primary", 2)
    assert store.get(_PARTITION, "n1") == _doc("n1", 3)


@pytest.mark.parametrize("duplicate_of", ["primary", "n1"])
def test_put_conflicts_with_a_row_written_earlier_in_the_batch(duplicate_of: str) -> None:
    store = _seeded_store()
    before = _rows(store)

    with pytest.raises(RuntimeError, match="partition_atomic_batch_on_created_conflict"):
        store.execute_partition_atomic_batch(_batch(_doc("primary"), _put(_doc("n1")), _put(_doc(duplicate_of, 7))))

    assert _rows(store) == before


def test_existing_primary_runs_no_follow_up_operation() -> None:
    store = _seeded_store()
    before = _rows(store)

    result = store.execute_partition_atomic_batch(
        _batch(_doc("b", 9), _replace(_doc("d", 2), _doc("d", 3)), _put(_doc("n1")))
    )

    assert result.primary_created is False
    assert _rows(store) == before


def test_rows_keep_their_order_and_new_rows_follow_in_operation_order() -> None:
    store = _seeded_store()

    store.execute_partition_atomic_batch(_batch(_doc("z", 3), _replace(_doc("b", 1), _doc("b", 4)), _put(_doc("a", 5))))

    assert _rows(store) == [("b", 4), ("d", 2), ("z", 3), ("a", 5)]
    assert [document.row_key for document in store.query(_PARTITION).documents] == ["a", "b", "d", "z"]


def test_operations_run_under_the_store_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryDocumentStore()
    store.put(_doc("b", 1))
    lock_held: list[bool] = []
    data_matches = store_module._data_matches

    def _probe(current: DocumentRecord, expected: DocumentRecord) -> bool:
        lock_held.append(store._lock._is_owned())  # type: ignore[attr-defined]
        return data_matches(current, expected)

    monkeypatch.setattr(store_module, "_data_matches", _probe)

    store.execute_partition_atomic_batch(_batch(_doc("primary"), _replace(_doc("b", 1), _doc("b", 2))))

    assert lock_held == [True]


class _NoScanRows(dict[tuple[str, str], DocumentRecord]):
    """Fails on any whole-store walk or copy and counts the single-row reads."""

    def __init__(self, rows: dict[tuple[str, str], DocumentRecord]) -> None:
        super().__init__(rows)
        self.reads = 0

    def __iter__(self) -> Iterator[tuple[str, str]]:
        raise AssertionError("batch walked the whole store")

    def keys(self):  # type: ignore[no-untyped-def]
        raise AssertionError("batch walked the whole store")

    def values(self):  # type: ignore[no-untyped-def]
        raise AssertionError("batch walked the whole store")

    def items(self):  # type: ignore[no-untyped-def]
        raise AssertionError("batch walked the whole store")

    def copy(self):  # type: ignore[no-untyped-def]
        raise AssertionError("batch copied the whole store")

    def __contains__(self, key: object) -> bool:
        self.reads += 1
        return super().__contains__(key)

    def __getitem__(self, key: tuple[str, str]) -> DocumentRecord:
        self.reads += 1
        return super().__getitem__(key)


def _reads_for_one_batch(stored_rows: int) -> int:
    store = InMemoryDocumentStore()
    for index in range(stored_rows):
        store.put(_doc(f"row-{index}"))
    store.put(_doc("meta", 1))
    rows = _NoScanRows(store._rows)
    store._rows = rows

    store.execute_partition_atomic_batch(_batch(_doc("primary"), _replace(_doc("meta", 1), _doc("meta", 2))))

    assert store._rows is rows
    assert store.get(_PARTITION, "primary") == _doc("primary")
    return rows.reads


def test_batch_cost_does_not_grow_with_the_store() -> None:
    assert _reads_for_one_batch(10) == _reads_for_one_batch(1_000)
