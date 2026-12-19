# © Artur Czarnecki. All rights reserved.

"""DynamoDB table facade query reads consistently and follows LastEvaluatedKey up to the limit."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("boto3")

from intergrax.integrations._shared.p2.factories import _DynamoDBTableFacade  # noqa: E402

pytestmark = [pytest.mark.unit]


class _PagedTable:
    """Fake boto3 Table: serves rows in fixed-size pages, like the 1 MB response cap."""

    def __init__(self, rows: list[dict[str, Any]], page_size: int) -> None:
        self._rows = rows
        self._page_size = page_size
        self.calls: list[dict[str, Any]] = []

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(dict(kwargs))
        start = int(kwargs["ExclusiveStartKey"]["i"]) + 1 if "ExclusiveStartKey" in kwargs else 0
        take = min(self._page_size, int(kwargs["Limit"]))
        page = self._rows[start : start + take]
        response: dict[str, Any] = {"Items": page}
        if start + take < len(self._rows):
            response["LastEvaluatedKey"] = {"i": start + take - 1}
        return response


def _rows(n: int) -> list[dict[str, Any]]:
    return [{"pk": "p", "sk": f"r{i:03d}", "i": i} for i in range(n)]


def _facade(table: _PagedTable) -> _DynamoDBTableFacade:
    return _DynamoDBTableFacade(table, partition_attr="pk", sort_attr="sk")


def test_query_follows_last_evaluated_key_up_to_limit() -> None:
    table = _PagedTable(_rows(25), page_size=10)
    result = _facade(table).query("p", limit=100, row_key_prefix=None)
    assert [r["i"] for r in result] == list(range(25))


def test_query_stops_at_limit_across_pages() -> None:
    table = _PagedTable(_rows(25), page_size=10)
    result = _facade(table).query("p", limit=15, row_key_prefix=None)
    assert [r["i"] for r in result] == list(range(15))


def test_query_requests_consistent_read_on_every_page() -> None:
    table = _PagedTable(_rows(25), page_size=10)
    _facade(table).query("p", limit=100, row_key_prefix="r")
    assert len(table.calls) == 3
    assert all(call["ConsistentRead"] is True for call in table.calls)
