# © Artur Czarnecki. All rights reserved.

"""DynamoDBDocumentStore serves the DocumentStore query contract and the task queue over a boto3-like table."""

from __future__ import annotations

import time
from typing import Any

import pytest

pytest.importorskip("boto3")

from boto3.dynamodb.conditions import ConditionBase  # noqa: E402
from boto3.dynamodb.types import TypeDeserializer, TypeSerializer  # noqa: E402
from intergrax.integrations._shared.p2.factories import (  # noqa: E402
    _DynamoDBTableFacade,
    create_dynamodb_document_store,
)
from intergrax.integrations.contracts.document_store import (  # noqa: E402
    DocumentDataEquality,
    DocumentDataSort,
    DocumentRecord,
    DocumentStore,
)
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus  # noqa: E402
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue  # noqa: E402
from intergrax.queueing.worker.retry_policy import RetryPolicy  # noqa: E402

pytestmark = [pytest.mark.unit]


class _FakeTable:
    """boto3 Table fake: key conditions, ExclusiveStartKey, Limit, page cap and boto3 value types."""

    def __init__(self, *, page_cap: int = 3) -> None:
        self._page_cap = page_cap
        self._items: dict[tuple[str, str], dict[str, Any]] = {}
        self.calls: list[dict[str, Any]] = []
        self.gets: list[dict[str, Any]] = []

    def put_item(self, *, Item: dict[str, Any]) -> None:
        # The boto3 serializer refuses float, as the service client does.
        self._items[(Item["pk"], Item["sk"])] = {k: TypeSerializer().serialize(v) for k, v in Item.items()}

    def get_item(self, *, Key: dict[str, str], **kwargs: Any) -> dict[str, Any]:
        self.gets.append(dict(kwargs))
        stored = self._items.get((Key["pk"], Key["sk"]))
        return {} if stored is None else {"Item": self._load(stored)}

    def delete_item(self, *, Key: dict[str, str]) -> None:
        self._items.pop((Key["pk"], Key["sk"]), None)

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(dict(kwargs))
        partition, matches_sort = self._condition(kwargs["KeyConditionExpression"])
        rows = sorted(sk for pk, sk in self._items if pk == partition and matches_sort(sk))
        start = kwargs.get("ExclusiveStartKey")
        if start is not None:
            if start["pk"] != partition or not matches_sort(start["sk"]):
                raise ValueError("ValidationException: starting key outside query boundaries")
            rows = [sk for sk in rows if sk > start["sk"]]
        take = min(self._page_cap, int(kwargs["Limit"]))
        response: dict[str, Any] = {"Items": [self._load(self._items[(partition, sk)]) for sk in rows[:take]]}
        if len(rows) > take:
            response["LastEvaluatedKey"] = {"pk": partition, "sk": rows[take - 1]}
        return response

    @staticmethod
    def _load(stored: dict[str, Any]) -> dict[str, Any]:
        return {k: TypeDeserializer().deserialize(v) for k, v in stored.items()}

    @staticmethod
    def _condition(condition: ConditionBase) -> tuple[str, Any]:
        expression = condition.get_expression()
        sort_condition = None
        if expression["operator"] == "AND":
            condition, sort_condition = expression["values"]
            expression = condition.get_expression()
        assert expression["operator"] == "=" and expression["values"][0].name == "pk"
        partition = expression["values"][1]
        if sort_condition is None:
            return partition, lambda sk: True
        sort_expression = sort_condition.get_expression()
        operator = sort_expression["operator"]
        key, *values = sort_expression["values"]
        assert key.name == "sk" and all(values), "empty key value"
        if operator == "begins_with":
            return partition, lambda sk: sk.startswith(values[0])
        if operator == "<=":
            return partition, lambda sk: sk <= values[0]
        assert operator == "BETWEEN" and values[0] <= values[1]
        return partition, lambda sk: values[0] <= sk <= values[1]


def _store(table: _FakeTable | None = None) -> DocumentStore:
    facade = _DynamoDBTableFacade(table or _FakeTable(), partition_attr="pk", sort_attr="sk")
    return create_dynamodb_document_store(table=facade, partition_attr="pk", sort_attr="sk")


def _seeded(*row_keys: str) -> DocumentStore:
    store = _store()
    for number, row_key in enumerate(row_keys):
        store.put(DocumentRecord(partition_key="p", row_key=row_key, data={"n": number, "even": number % 2 == 0}))
    return store


def _pages(store: DocumentStore, **query: Any) -> list[list[str]]:
    pages: list[list[str]] = []
    page = store.query("p", **query)
    pages.append([document.row_key for document in page.documents])
    for _ in range(20):
        if page.next_cursor is None:
            break
        page = store.query("p", cursor=page.next_cursor, **query)
        pages.append([document.row_key for document in page.documents])
    return pages


_KEYS = ("a1", "a2", "a3", "a4", "a5", "a6", "a7", "b1")


def test_cursor_pages_cover_the_partition_once() -> None:
    assert _pages(_seeded(*_KEYS), limit=3) == [["a1", "a2", "a3"], ["a4", "a5", "a6"], ["a7", "b1"]]


@pytest.mark.parametrize(
    ("prefix", "bound", "expected"),
    [
        (None, "a5", ["a1", "a2", "a3", "a4", "a5"]),
        ("a", "a5", ["a1", "a2", "a3", "a4", "a5"]),
        ("a", "a", []),
        ("a", "b", ["a1", "a2", "a3", "a4", "a5", "a6", "a7"]),
        ("b", "a9", []),
        (None, "", []),
    ],
)
def test_upper_bound_is_inclusive_with_and_without_prefix(prefix: str | None, bound: str, expected: list[str]) -> None:
    pages = _pages(_seeded(*_KEYS), limit=2, row_key_prefix=prefix, row_key_upper_bound=bound)
    assert [key for page in pages for key in page] == expected


def test_equalities_and_sort_are_served() -> None:
    store = _seeded(*_KEYS)
    equal = _pages(store, limit=3, data_equalities=(DocumentDataEquality(path="even", value=True),))
    assert equal == [["a1", "a3", "a5"], ["a7"]]
    ordered = _pages(store, limit=5, sort=(DocumentDataSort(path="n", direction="desc"),))
    assert ordered == [["b1", "a7", "a6", "a5", "a4"], ["a3", "a2", "a1"]]


def test_cursor_of_another_query_is_refused() -> None:
    store = _seeded(*_KEYS)
    cursor = store.query("p", limit=2, row_key_prefix="a").next_cursor
    assert cursor is not None
    for query in ({"row_key_prefix": "b"}, {"row_key_prefix": "a", "row_key_upper_bound": "a5"}):
        with pytest.raises(ValueError, match="document_store_cursor"):
            store.query("p", limit=2, cursor=cursor, **query)


def test_numbers_round_trip_as_the_queue_wrote_them() -> None:
    store = _store()
    data = {"at": 1798500000.123456, "attempts": 2, "nested": [{"x": 0.5}]}
    store.put(DocumentRecord(partition_key="p", row_key="r", data=data))
    read = store.get("p", "r")
    assert read is not None
    assert dict(read.data) == data
    assert type(read.data["attempts"]) is int


def test_every_read_is_consistent() -> None:
    table = _FakeTable()
    store = _store(table)
    store.put(DocumentRecord(partition_key="p", row_key="r", data={"n": 1}))
    store.get("p", "r")
    store.query("p")
    assert table.gets and all(call.get("ConsistentRead") is True for call in table.gets)
    assert table.calls and all(call["ConsistentRead"] is True for call in table.calls)


def _request(tenant_id: str, run_id: str = "r1") -> TaskRequest:
    return TaskRequest(tenant_id=tenant_id, run_id=run_id, task_name="demo", payload=b"{}")


def test_queue_runs_enqueue_claim_delayed_promotion_and_recovery() -> None:
    queue = DocumentStoreTaskQueue(_store())
    handle = queue.enqueue(_request("tenant-a"))
    claimed = queue.claim_pending(tenant_id="tenant-a")
    assert [item for item, _ in claimed] == [handle]

    policy = RetryPolicy(
        max_retries=3,
        initial_backoff_seconds=0.05,
        backoff_multiplier=1.0,
        max_backoff_seconds=None,
        jitter=False,
        retry_on_lock_conflict=True,
        retry_on_handler_exception=True,
    )
    assert queue.retry_or_dead_letter(handle, error_message="x", retry_policy=policy) is TaskStatus.PENDING
    assert queue.claim_pending() == []
    time.sleep(0.1)
    assert [item for item, _ in queue.claim_pending()] == [handle]

    assert [item for item, _ in queue.recover_interrupted_running(tenant_id="tenant-a")] == [handle]
    assert queue.get_status(handle) is TaskStatus.FAILED


def test_queue_claims_past_one_read_page() -> None:
    queue = DocumentStoreTaskQueue(_store())
    handles = {queue.enqueue(_request("tenant-a", run_id=f"r{number}")) for number in range(7)}
    assert {item for item, _ in queue.claim_pending(limit=10)} == handles
