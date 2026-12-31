# © Artur Czarnecki. All rights reserved.

"""Values the DynamoDB store cannot keep, the look-ahead past expired rows, stores without CAS (FIXM-F8..F14)."""

from __future__ import annotations

import logging
import time
from decimal import Decimal
from typing import Any

import pytest

pytest.importorskip("boto3")

from intergrax.integrations._shared.p2.clients import DynamoDBDocumentStore  # noqa: E402
from intergrax.integrations._shared.p2.factories import create_dynamodb_document_store  # noqa: E402
from intergrax.integrations.contracts.document_store import DocumentRecord  # noqa: E402
from tests.unit.queueing.test_document_store_queue_on_dynamodb import (  # noqa: E402
    _FakeTable,
    _store,
    _UnconditionalTable,
)

pytestmark = [pytest.mark.unit]


def _record(data: dict[str, Any], *, row_key: str = "r", ttl: int | None = None) -> DocumentRecord:
    return DocumentRecord(partition_key="p", row_key=row_key, data=data, ttl_seconds=ttl)


class _Spelled(float):
    """A float subclass whose repr is not a number, as numpy 2 scalars have."""

    def __repr__(self) -> str:
        return f"Spelled({float(self)})"


@pytest.mark.parametrize("value", [1.0, 2.5])
def test_a_float_subclass_is_stored_by_its_float_value(value: float) -> None:
    store = _store()

    store.put(_record({"v": _Spelled(value)}))
    stored = store.get("p", "r")

    assert stored is not None
    assert type(stored.data["v"]) is float and stored.data["v"] == value


@pytest.mark.parametrize("value", [1.5e-131, 1e-140, -(1e-160)])
def test_a_number_below_the_service_range_is_refused_locally(value: float) -> None:
    table = _FakeTable()

    with pytest.raises(ValueError, match="DynamoDB cannot store"):
        _store(table).put(_record({"v": value}))

    assert _store(table).get("p", "r") is None


def test_the_smallest_number_of_the_service_range_is_stored() -> None:
    store = _store()

    store.put(_record({"v": 1e-130}))

    stored = store.get("p", "r")
    assert stored is not None and stored.data["v"] == 1e-130


@pytest.mark.parametrize("value", [Decimal("1.0"), Decimal("1.5"), Decimal(2)])
def test_a_decimal_is_refused_because_its_type_would_not_survive(value: Decimal) -> None:
    store = _store()

    with pytest.raises(ValueError, match="DynamoDB cannot store"):
        store.put(_record({"nested": [value]}))

    assert store.get("p", "r") is None


def test_a_long_run_of_expired_rows_is_not_read_one_row_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    table = _FakeTable(page_cap=1000)  # the service page is not the limit under test
    store = _store(table)
    for number in range(2):
        store.put(_record({"n": number}, row_key=f"a{number}"))
    for number in range(500):
        store.put(_record({"n": number}, row_key=f"b{number:03}", ttl=60))
    for number in range(3):
        store.put(_record({"n": number}, row_key=f"c{number}"))
    now[0] += 61
    table.calls.clear()

    page = store.query("p", limit=2)

    assert [document.row_key for document in page.documents] == ["a0", "a1"]
    assert len(table.calls) <= 7
    following = store.query("p", limit=2, cursor=page.next_cursor)
    assert [document.row_key for document in following.documents] == ["c0", "c1"]
    assert [d.row_key for d in store.query("p", limit=2, cursor=following.next_cursor).documents] == ["c2"]


def test_a_plain_store_passed_as_table_is_announced(caplog: pytest.LogCaptureFixture) -> None:
    plain = create_dynamodb_document_store(table=_UnconditionalTable(), partition_attr="pk", sort_attr="sk")
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        assert create_dynamodb_document_store(table=plain) is plain

    assert "no compare-and-set" in caplog.text


def test_a_directly_built_plain_store_is_announced_once(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        DynamoDBDocumentStore(_UnconditionalTable(), partition_attr="pk", sort_attr="sk")

    assert caplog.text.count("no compare-and-set") == 1


def test_a_live_item_without_data_is_not_overwritten_by_put_if_absent() -> None:
    table = _FakeTable()
    store = _store(table)
    table.put_item(Item={"pk": "p", "sk": "r", "expires_at": 1, "owner": "other"})

    assert store.put_if_absent(_record({"n": 1})) is False
    stored = store.get("p", "r")
    assert stored is not None and stored.data["owner"] == "other"
