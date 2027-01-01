# © Artur Czarnecki. All rights reserved.

"""A resent conditional write is recognised, TTL is honoured, a store without CAS says so (FIXGH-I3, I5)."""

from __future__ import annotations

import logging
import time
from typing import Any

import pytest

pytest.importorskip("boto3")

from intergrax.integrations._shared.p2.factories import create_dynamodb_document_store  # noqa: E402
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore, DocumentRecord  # noqa: E402
from tests.unit.queueing.test_document_store_queue_on_dynamodb import (  # noqa: E402
    _FakeTable,
    _store,
    _UnconditionalTable,
)

pytestmark = [pytest.mark.unit]


class _ResendingTable(_FakeTable):
    """The first conditional write lands, its answer is lost, the client sends the same request again."""

    resend = False

    def put_item(self, *, Item: dict[str, Any], ConditionExpression: Any = None, **kwargs: Any) -> None:
        super().put_item(Item=Item, ConditionExpression=ConditionExpression)
        if self.resend and ConditionExpression is not None:
            super().put_item(Item=Item, ConditionExpression=ConditionExpression)


def _record(n: int, *, row_key: str = "r", ttl: int | None = None) -> DocumentRecord:
    return DocumentRecord(partition_key="p", row_key=row_key, data={"n": n}, ttl_seconds=ttl)


def _store_over(table: Any) -> Any:
    return create_dynamodb_document_store(table=table, partition_attr="pk", sort_attr="sk")


def test_a_resent_write_that_landed_reports_success() -> None:
    table = _ResendingTable()
    store = _store(table)
    table.resend = True

    assert store.put_if_absent(_record(1)) is True
    assert store.replace_if_match(expected=_record(1), replacement=_record(2)) is True


def test_an_identical_write_of_somebody_else_is_never_reported_as_ours() -> None:
    table = _FakeTable()
    first, second = _store(table), _store(table)

    assert first.put_if_absent(_record(1)) is True
    assert second.put_if_absent(_record(1)) is False
    assert first.replace_if_match(expected=_record(1), replacement=_record(2)) is True
    assert second.replace_if_match(expected=_record(1), replacement=_record(2)) is False


def test_an_expired_row_is_gone_for_reads_and_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    store = _store()
    store.put(_record(1, row_key="a", ttl=60))
    store.put(_record(2, row_key="b"))
    for number in range(3, 9):
        store.put(_record(number, row_key=f"c{number}", ttl=60))
    store.put(_record(9, row_key="d"))
    assert store.get("p", "a") is not None

    now[0] += 61

    assert store.get("p", "a") is None
    assert [d.row_key for d in store.query("p", limit=2).documents] == ["b", "d"]
    assert store.replace_if_match(expected=_record(1, row_key="a"), replacement=_record(5, row_key="a")) is False
    assert store.delete_if_match(expected=_record(1, row_key="a")) is False
    assert store.put_if_absent(_record(7, row_key="a")) is True
    assert store.get("p", "a") is not None


def test_a_table_without_conditional_writes_is_announced(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        store = _store_over(_UnconditionalTable())

    assert not isinstance(store, ConditionalDocumentStore)
    assert "no compare-and-set" in caplog.text


def test_an_injected_store_without_conditional_writes_is_announced(caplog: pytest.LogCaptureFixture) -> None:
    plain = _store_over(_UnconditionalTable())
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        assert create_dynamodb_document_store(document_store=plain) is plain

    assert "no compare-and-set" in caplog.text


def test_a_conditional_table_is_not_announced(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert isinstance(_store(), ConditionalDocumentStore)

    assert "no compare-and-set" not in caplog.text
