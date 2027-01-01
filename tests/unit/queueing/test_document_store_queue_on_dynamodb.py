# © Artur Czarnecki. All rights reserved.

"""DynamoDBDocumentStore serves the DocumentStore query contract and the task queue over a boto3-like table."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest

pytest.importorskip("boto3")

from boto3.dynamodb.conditions import ConditionBase  # noqa: E402
from boto3.dynamodb.types import TypeDeserializer, TypeSerializer  # noqa: E402
from botocore.exceptions import ClientError  # noqa: E402
from intergrax.integrations._shared.p2.factories import (  # noqa: E402
    _DynamoDBTableFacade,
    create_dynamodb_document_store,
)
from intergrax.integrations.contracts.document_store import (  # noqa: E402
    ConditionalDocumentStore,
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
        self.write_error: str | None = None
        self.before_put: Callable[[dict[str, Any]], None] | None = None

    def put_item(
        self, *, Item: dict[str, Any], ConditionExpression: ConditionBase | None = None, **kwargs: Any
    ) -> None:
        if self.before_put is not None:
            self.before_put(Item)
        self._check((Item["pk"], Item["sk"]), ConditionExpression)
        # The boto3 serializer refuses float, as the service client does.
        self._items[(Item["pk"], Item["sk"])] = {k: TypeSerializer().serialize(v) for k, v in Item.items()}

    def get_item(self, *, Key: dict[str, str], **kwargs: Any) -> dict[str, Any]:
        self.gets.append(dict(kwargs))
        stored = self._items.get((Key["pk"], Key["sk"]))
        return {} if stored is None else {"Item": self._load(stored)}

    def delete_item(
        self, *, Key: dict[str, str], ConditionExpression: ConditionBase | None = None, **kwargs: Any
    ) -> None:
        self._check((Key["pk"], Key["sk"]), ConditionExpression)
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

    def _check(self, key: tuple[str, str], condition: ConditionBase | None) -> None:
        if self.write_error is not None:
            raise ClientError({"Error": {"Code": self.write_error, "Message": "x"}}, "Write")
        if condition is None:
            return
        stored = self._items.get(key)
        item = {} if stored is None else self._load(stored)
        if not self._holds(item, condition):
            response: dict[str, Any] = {"Error": {"Code": "ConditionalCheckFailedException", "Message": "x"}}
            if stored is not None:
                response["Item"] = stored
            raise ClientError(response, "Write")

    @classmethod
    def _holds(cls, item: dict[str, Any], condition: ConditionBase) -> bool:
        expression = condition.get_expression()
        operator = expression["operator"]
        if operator in ("AND", "OR"):
            results = [cls._holds(item, part) for part in expression["values"]]
            return all(results) if operator == "AND" else any(results)
        attribute, *values = expression["values"]
        if operator == "attribute_not_exists":
            return attribute.name not in item
        if operator == "attribute_exists":
            return attribute.name in item
        assert operator in ("=", "<=", ">"), operator
        if attribute.name not in item:
            return False
        expected = TypeDeserializer().deserialize(TypeSerializer().serialize(values[0]))
        if operator == "=":
            return item[attribute.name] == expected
        return item[attribute.name] <= expected if operator == "<=" else item[attribute.name] > expected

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


def _record(data: dict[str, Any], row_key: str = "r") -> DocumentRecord:
    return DocumentRecord(partition_key="p", row_key=row_key, data=data)


def _conditional(table: _FakeTable | None = None) -> ConditionalDocumentStore:
    store = _store(table)
    assert isinstance(store, ConditionalDocumentStore)
    return store


def test_put_if_absent_inserts_once() -> None:
    store = _conditional()
    assert store.put_if_absent(_record({"n": 1})) is True
    assert store.put_if_absent(_record({"n": 2})) is False
    assert store.get("p", "r") == _record({"n": 1})


_STORED = {"rate": 1.5, "whole": 2.0, "count": 3, "flag": True, "none": None, "nested": {"items": [1, 0.1]}}


@pytest.mark.parametrize("data", [_STORED, {}])
def test_replace_and_delete_match_the_data_as_read_back(data: dict[str, Any]) -> None:
    store = _conditional()
    store.put(_record(data))
    read = store.get("p", "r")
    assert read is not None and dict(read.data) == data
    assert store.replace_if_match(expected=read, replacement=_record({"n": 1})) is True
    assert store.replace_if_match(expected=read, replacement=_record({"n": 2})) is False
    assert store.delete_if_match(expected=read) is False
    assert store.delete_if_match(expected=_record({"n": 1})) is True
    assert store.get("p", "r") is None
    assert store.delete_if_match(expected=_record({"n": 1})) is False
    assert store.replace_if_match(expected=read, replacement=_record({"n": 2})) is False
    assert store.get("p", "r") is None


@pytest.mark.parametrize(
    "other",
    [
        {**_STORED, "extra": 1},
        {key: value for key, value in _STORED.items() if key != "none"},
        {**_STORED, "nested": {"items": [1, 0.2]}},
    ],
)
def test_a_difference_anywhere_in_the_data_does_not_match(other: dict[str, Any]) -> None:
    store = _conditional()
    store.put(_record(_STORED))
    assert store.replace_if_match(expected=_record(other), replacement=_record({"n": 1})) is False
    assert store.delete_if_match(expected=_record(other)) is False


def test_replacement_keys_must_match() -> None:
    store = _conditional()
    with pytest.raises(ValueError, match="partition_key and row_key"):
        store.replace_if_match(expected=_record({}), replacement=_record({}, row_key="other"))


@pytest.mark.parametrize(
    "write",
    [
        lambda store: store.put_if_absent(_record({"n": 1})),
        lambda store: store.replace_if_match(expected=_record({}), replacement=_record({"n": 1})),
        lambda store: store.delete_if_match(expected=_record({})),
    ],
)
def test_other_write_errors_propagate(write: Callable[[ConditionalDocumentStore], bool]) -> None:
    table = _FakeTable()
    store = _conditional(table)
    table.write_error = "ProvisionedThroughputExceededException"
    with pytest.raises(ClientError, match="ProvisionedThroughputExceededException"):
        write(store)


class _UnconditionalTable:
    def get_item(self, partition_key: str, row_key: str) -> None: ...

    def put_item(self, item: dict[str, Any]) -> None: ...

    def delete_item(self, partition_key: str, row_key: str) -> None: ...

    def query(self, partition_key: str, **kwargs: Any) -> list[dict[str, Any]]:
        return []


def test_table_without_conditional_writes_is_not_a_conditional_store() -> None:
    store = create_dynamodb_document_store(table=_UnconditionalTable())
    assert isinstance(store, DocumentStore)
    assert not isinstance(store, ConditionalDocumentStore)


def test_two_queues_over_one_table_claim_a_task_once() -> None:
    table = _FakeTable()
    first = DocumentStoreTaskQueue(_store(table))
    second = DocumentStoreTaskQueue(_store(table))
    handle = first.enqueue(_request("tenant-a"))
    taken: list[Any] = []

    def second_claims_first(item: dict[str, Any]) -> None:
        # Runs between the first queue's read of the task row and its write of the claim.
        if item["sk"] == handle.task_id and item["data"]["status"] == TaskStatus.RUNNING.value:
            table.before_put = None
            taken.extend(second.claim_pending())

    table.before_put = second_claims_first
    assert first.claim_pending() == []
    assert [item for item, _ in taken] == [handle]


def test_a_full_range_read_covers_more_than_one_batch() -> None:
    store = _store(_FakeTable(page_cap=5000))
    for number in range(1001):
        store.put(DocumentRecord(partition_key="p", row_key=f"r{number:04d}", data={"even": number % 2 == 0}))

    page = store.query("p", limit=1000, data_equalities=(DocumentDataEquality(path="even", value=True),))

    assert [document.row_key for document in page.documents][-2:] == ["r0998", "r1000"]
    assert len(page.documents) == 501


def test_a_cursor_holds_for_the_same_region_and_table_only() -> None:
    table = _FakeTable()

    def _create(table_name: str) -> DocumentStore:
        facade = _DynamoDBTableFacade(table, partition_attr="pk", sort_attr="sk")
        return create_dynamodb_document_store(
            table=facade, partition_attr="pk", sort_attr="sk", region="eu-west-1", table_name=table_name
        )

    first = _create("jobs")
    for row_key in ("a1", "a2"):
        first.put(DocumentRecord(partition_key="p", row_key=row_key, data={}))
    cursor = first.query("p", limit=1).next_cursor

    assert [document.row_key for document in _create("jobs").query("p", limit=1, cursor=cursor).documents] == ["a2"]
    with pytest.raises(ValueError, match="document_store_cursor"):
        _create("other").query("p", limit=1, cursor=cursor)


class _PartlyConditionalTable(_UnconditionalTable):
    def put_item_if_absent(self, item: dict[str, Any]) -> bool:
        return True


def test_a_table_with_only_some_conditional_writes_is_not_a_conditional_store() -> None:
    store = create_dynamodb_document_store(table=_PartlyConditionalTable())
    assert isinstance(store, DocumentStore)
    assert not isinstance(store, ConditionalDocumentStore)
