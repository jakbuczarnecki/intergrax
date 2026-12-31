# © Artur Czarnecki. All rights reserved.

"""DynamoDB numbers keep their type and value, or the write is refused (FIXGH-H1)."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import pytest

pytest.importorskip("boto3")

from boto3.dynamodb.types import TypeDeserializer, TypeSerializer  # noqa: E402
from intergrax.integrations._shared.p2.clients import ConditionalDynamoDBDocumentStore  # noqa: E402
from intergrax.integrations.contracts.document_store import DocumentRecord  # noqa: E402

pytestmark = [pytest.mark.unit]


def _as_service(attribute: dict[str, Any]) -> dict[str, Any]:
    """DynamoDB keeps a number's value, not its spelling: leading and trailing zeros are dropped."""
    kind, value = next(iter(attribute.items()))
    if kind == "N":
        number = Decimal(value)
        integral = number == number.to_integral_value()
        return {"N": str(int(number)) if integral else format(number.normalize(), "f")}
    if kind == "M":
        return {"M": {key: _as_service(item) for key, item in value.items()}}
    if kind == "L":
        return {"L": [_as_service(item) for item in value]}
    return attribute


class _Table:
    def __init__(self) -> None:
        self.items: dict[tuple[str, str], dict[str, Any]] = {}

    def put_item(self, item: dict[str, Any]) -> None:
        self.items[(item["pk"], item["sk"])] = {
            key: _as_service(TypeSerializer().serialize(value)) for key, value in item.items()
        }

    def get_item(self, partition_key: str, row_key: str) -> dict[str, Any] | None:
        stored = self.items.get((partition_key, row_key))
        if stored is None:
            return None
        return {key: TypeDeserializer().deserialize(value) for key, value in stored.items()}

    def put_item_if_absent(self, item: dict[str, Any]) -> bool:
        if (item["pk"], item["sk"]) in self.items:
            return False
        self.put_item(item)
        return True

    def put_item_if_data_matches(self, item: dict[str, Any], expected_data: dict[str, Any]) -> bool:
        if not self._matches((item["pk"], item["sk"]), expected_data):
            return False
        self.put_item(item)
        return True

    def delete_item_if_data_matches(self, partition_key: str, row_key: str, expected_data: dict[str, Any]) -> bool:
        if not self._matches((partition_key, row_key), expected_data):
            return False
        del self.items[(partition_key, row_key)]
        return True

    def _matches(self, key: tuple[str, str], expected_data: dict[str, Any]) -> bool:
        stored = self.get_item(*key)
        expected = TypeDeserializer().deserialize(_as_service(TypeSerializer().serialize(expected_data)))
        return stored is not None and stored["data"] == expected


def _store(table: _Table) -> ConditionalDynamoDBDocumentStore:
    return ConditionalDynamoDBDocumentStore(table, partition_attr="pk", sort_attr="sk")


def _record(data: dict[str, Any]) -> DocumentRecord:
    return DocumentRecord(partition_key="p", row_key="r", data=data)


def _exact(value: Any) -> Any:
    """Type and value, with the sign of zero."""
    if isinstance(value, dict):
        return {key: _exact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_exact(item) for item in value]
    return (type(value).__name__, repr(value))


@pytest.mark.parametrize(
    "value",
    [1.0, -0.0, 0.0, 1e20, 1e300, 0.1, -2.5, 1.5e-100, 0, 7, -(10**20), 10**37, True, False],
)
def test_type_and_value_survive_the_round_trip(value: Any) -> None:
    store = _store(_Table())
    data = {"v": value, "nested": {"list": [value]}}

    store.put(_record(data))
    stored = store.get("p", "r")

    assert stored is not None
    assert _exact(dict(stored.data)) == _exact(data)
    assert store.replace_if_match(expected=stored, replacement=_record({**data, "seen": 1})) is True


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, 1.5e-200, 10**38 + 1, 10**200])
def test_a_number_that_cannot_be_stored_is_refused_by_the_store(value: Any) -> None:
    table = _Table()

    with pytest.raises(ValueError, match="DynamoDB cannot store"):
        _store(table).put(_record({"v": value}))

    assert table.items == {}


def test_a_mapping_shaped_like_a_stored_float_is_refused() -> None:
    with pytest.raises(ValueError, match="reserved"):
        _store(_Table()).put(_record({"v": {"intergrax:float": "1.0"}}))


def test_a_row_written_as_a_plain_number_still_reads_and_matches() -> None:
    table = _Table()
    table.put_item({"pk": "p", "sk": "r", "data": {"n": Decimal("1.0"), "f": Decimal("2.5")}})
    store = _store(table)

    stored = store.get("p", "r")
    assert stored is not None and dict(stored.data) == {"n": 1, "f": 2.5}
    # A caller that still holds the float it wrote matches the row written in the plain form.
    assert store.replace_if_match(expected=_record({"n": 1.0, "f": 2.5}), replacement=_record({"n": 2.0})) is True
    assert store.delete_if_match(expected=_record({"n": 2.0})) is True
