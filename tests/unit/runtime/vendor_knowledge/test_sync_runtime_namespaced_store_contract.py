# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Contract tests: the tenant-namespaced DocumentStore wrapper matches the full contract."""

from __future__ import annotations

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import (
    ConditionalDocumentStore,
    DocumentDataEquality,
    DocumentDataSort,
    DocumentRecord,
)
from intergrax.integrations.contracts.document_store_process_durability import (
    ProcessRestartDurableDocumentStore,
    document_store_survives_process_restart,
)
from intergrax.integrations.contracts.document_store_query_cursor_provider import (
    DocumentStoreQueryCursorProvider,
)
from intergrax.integrations.contracts.partition_atomic_document_store import (
    PartitionAtomicBatch,
    PartitionAtomicDocumentStore,
    PartitionPutIfAbsentOnCreated,
)
from intergrax.runtime.vendor_knowledge.sync_runtime import _NamespacedDocumentStore

_NS = "ns-a:"


def _rec(pk: str, rk: str, **data: object) -> DocumentRecord:
    return DocumentRecord(partition_key=pk, row_key=rk, data=dict(data))


def test_wrapper_satisfies_conditional_and_cursor_contracts() -> None:
    wrapped = _NamespacedDocumentStore(InMemoryDocumentStore(), namespace=_NS)
    assert isinstance(wrapped, ConditionalDocumentStore)
    assert isinstance(wrapped, DocumentStoreQueryCursorProvider)


def test_query_forwards_upper_bound_prefix_and_cursor() -> None:
    base = InMemoryDocumentStore()
    wrapped = _NamespacedDocumentStore(base, namespace=_NS)
    for key in ("a1", "a2", "a3", "b1"):
        wrapped.put(_rec("p", key))
    bounded = wrapped.query("p", row_key_upper_bound="a3")
    assert [d.row_key for d in bounded.documents] == ["a1", "a2"]
    first = wrapped.query("p", row_key_prefix="a", limit=2)
    assert [d.row_key for d in first.documents] == ["a1", "a2"]
    assert first.next_cursor is not None
    second = wrapped.query("p", row_key_prefix="a", limit=2, cursor=first.next_cursor)
    assert [d.row_key for d in second.documents] == ["a3"]
    assert all(d.partition_key == "p" for d in first.documents)


def test_query_forwards_equalities_and_sort() -> None:
    wrapped = _NamespacedDocumentStore(InMemoryDocumentStore(), namespace=_NS)
    wrapped.put(_rec("p", "r1", kind="x", n=2))
    wrapped.put(_rec("p", "r2", kind="x", n=1))
    wrapped.put(_rec("p", "r3", kind="y", n=0))
    page = wrapped.query(
        "p",
        data_equalities=(DocumentDataEquality(path="kind", value="x"),),
        sort=(DocumentDataSort(path="n", direction="asc"),),
    )
    assert [d.row_key for d in page.documents] == ["r2", "r1"]


def test_foreign_partitions_are_invisible_and_physical_prefix_applied() -> None:
    base = InMemoryDocumentStore()
    other = _NamespacedDocumentStore(base, namespace="ns-b:")
    wrapped = _NamespacedDocumentStore(base, namespace=_NS)
    wrapped.put(_rec("p", "mine"))
    other.put(_rec("p", "theirs"))
    base.put(_rec("p", "raw"))
    assert [d.row_key for d in wrapped.query("p").documents] == ["mine"]
    assert wrapped.get("p", "theirs") is None
    assert base.get(_NS + "p", "mine") is not None


def test_conditional_writes_are_namespaced() -> None:
    base = InMemoryDocumentStore()
    wrapped = _NamespacedDocumentStore(base, namespace=_NS)
    first = _rec("p", "r", v=1)
    second = _rec("p", "r", v=2)
    assert wrapped.put_if_absent(first) is True
    assert wrapped.put_if_absent(first) is False
    assert base.get(_NS + "p", "r") is not None
    assert wrapped.replace_if_match(expected=first, replacement=second) is True
    assert wrapped.replace_if_match(expected=first, replacement=second) is False
    assert wrapped.get("p", "r").data["v"] == 2
    assert wrapped.delete_if_match(expected=first) is False
    assert wrapped.delete_if_match(expected=second) is True
    assert base.get(_NS + "p", "r") is None


def test_durability_is_derived_from_wrapped_store() -> None:
    class _Durable(InMemoryDocumentStore):
        @property
        def survives_process_restart(self) -> bool:
            return True

    volatile = _NamespacedDocumentStore(InMemoryDocumentStore(), namespace=_NS)
    durable = _NamespacedDocumentStore(_Durable(), namespace=_NS)
    assert volatile.survives_process_restart is False
    assert durable.survives_process_restart is True
    assert isinstance(durable, ProcessRestartDurableDocumentStore)
    assert document_store_survives_process_restart(durable) is True
    assert document_store_survives_process_restart(volatile) is False


def test_cursor_codec_is_the_wrapped_stores_codec() -> None:
    base = InMemoryDocumentStore()
    wrapped = _NamespacedDocumentStore(base, namespace=_NS)
    assert wrapped.query_cursor_codec is base.query_cursor_codec


def test_partition_atomic_capability_only_when_wrapped_has_it() -> None:
    plain = _NamespacedDocumentStore(InMemoryDocumentStore(), namespace=_NS)
    if not isinstance(InMemoryDocumentStore(), PartitionAtomicDocumentStore):
        assert not isinstance(plain, PartitionAtomicDocumentStore)
        return
    base = InMemoryDocumentStore()
    wrapped = _NamespacedDocumentStore(base, namespace=_NS)
    result = wrapped.execute_partition_atomic_batch(
        PartitionAtomicBatch(
            partition_key="p",
            primary_put_if_absent=_rec("p", "a"),
            on_created_ops=(PartitionPutIfAbsentOnCreated(_rec("p", "b")),),
        )
    )
    assert result.primary_created is True
    assert base.get(_NS + "p", "b") is not None


def test_non_conditional_store_is_rejected() -> None:
    class _Plain:
        def get(self, partition_key, row_key):
            return None

        def put(self, document):
            return None

        def delete(self, partition_key, row_key):
            return None

        def query(self, partition_key, **kwargs):
            raise AssertionError

        def close(self):
            return None

    with pytest.raises(TypeError, match="ConditionalDocumentStore"):
        _NamespacedDocumentStore(_Plain(), namespace=_NS)  # type: ignore[arg-type]
