# © Artur Czarnecki. All rights reserved.

"""A failed DynamoDB condition brings the stored item back, so no further request is needed (FIXM-F14)."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("boto3")

import boto3  # noqa: E402
from boto3.dynamodb.conditions import ConditionBase  # noqa: E402
from botocore.exceptions import ClientError  # noqa: E402
from botocore.stub import ANY, Stubber  # noqa: E402
from intergrax.integrations._shared.p2.factories import _DynamoDBTableFacade  # noqa: E402
from intergrax.integrations.contracts.document_store import DocumentRecord  # noqa: E402
from tests.unit.queueing.test_document_store_queue_on_dynamodb import _FakeTable, _store  # noqa: E402

pytestmark = [pytest.mark.unit]


class _CountingTable(_FakeTable):
    def __init__(self) -> None:
        super().__init__()
        self.writes = 0
        self.resend_delete = False

    def put_item(
        self, *, Item: dict[str, Any], ConditionExpression: ConditionBase | None = None, **kwargs: Any
    ) -> None:
        self.writes += 1
        super().put_item(Item=Item, ConditionExpression=ConditionExpression, **kwargs)

    def delete_item(
        self, *, Key: dict[str, str], ConditionExpression: ConditionBase | None = None, **kwargs: Any
    ) -> None:
        self.writes += 1
        super().delete_item(Key=Key, ConditionExpression=ConditionExpression, **kwargs)
        if self.resend_delete:
            super().delete_item(Key=Key, ConditionExpression=ConditionExpression, **kwargs)

    def forget_requests(self) -> None:
        self.writes = 0
        self.gets.clear()


class _SilentTable(_CountingTable):
    """A service that returns no item with a failed condition."""

    def _check(self, key: tuple[str, str], condition: ConditionBase | None) -> None:
        try:
            super()._check(key, condition)
        except ClientError as exc:
            raise ClientError({"Error": exc.response["Error"]}, "Write") from None


def _record(n: float) -> DocumentRecord:
    return DocumentRecord(partition_key="p", row_key="r", data={"n": n})


def test_a_refused_insert_needs_one_request() -> None:
    table = _CountingTable()
    store = _store(table)
    store.put(_record(1))
    table.forget_requests()

    assert store.put_if_absent(_record(2)) is False
    assert (table.writes, len(table.gets)) == (1, 0)


def test_a_refused_replace_and_delete_need_one_request_each_when_the_forms_differ() -> None:
    table = _CountingTable()
    store = _store(table)
    store.put(_record(2.0))
    table.forget_requests()

    assert store.replace_if_match(expected=_record(1.0), replacement=_record(3.0)) is False
    assert (table.writes, len(table.gets)) == (1, 0)
    assert store.delete_if_match(expected=_record(1.0)) is False
    assert (table.writes, len(table.gets)) == (2, 0)


@pytest.mark.parametrize("table_type", [_CountingTable, _SilentTable])
def test_a_row_stored_in_the_plain_number_form_still_matches(table_type: type[_CountingTable]) -> None:
    table = table_type()
    store = _store(table)
    plain = DocumentRecord(partition_key="p", row_key="r", data={"n": 1})
    store.put(plain)

    assert store.replace_if_match(expected=_record(1.0), replacement=_record(2.0)) is True
    store.put(plain)
    assert store.delete_if_match(expected=_record(1.0)) is True


def test_without_the_returned_item_the_answer_is_still_read() -> None:
    table = _SilentTable()
    store = _store(table)
    store.put(_record(1))
    table.forget_requests()

    assert store.put_if_absent(_record(2)) is False
    assert len(table.gets) == 1


def test_a_resent_delete_that_landed_answers_false() -> None:
    """The deleted row carries nothing that would tell whose delete it was."""
    table = _CountingTable()
    store = _store(table)
    store.put(_record(1))
    table.resend_delete = True

    assert store.delete_if_match(expected=_record(1)) is False
    assert store.get("p", "r") is None


def test_the_returned_item_arrives_through_the_real_boto3_table() -> None:
    session = boto3.session.Session(region_name="eu-central-1", aws_access_key_id="x", aws_secret_access_key="x")
    table = session.resource("dynamodb").Table("t")
    facade = _DynamoDBTableFacade(table, partition_attr="pk", sort_attr="sk")
    with Stubber(table.meta.client) as stubber:
        stubber.add_client_error(
            "put_item",
            service_error_code="ConditionalCheckFailedException",
            modeled_fields={"Item": {"pk": {"S": "p"}, "data": {"M": {"n": {"N": "1"}}}}},
            expected_params={
                "TableName": "t",
                "Item": ANY,
                "ConditionExpression": ANY,
                "ReturnValuesOnConditionCheckFailure": "ALL_OLD",
            },
        )
        held = facade.put_item_if_absent({"pk": "p", "sk": "r", "data": {}})

    assert not held
    assert held.current == {"pk": "p", "data": {"n": 1}}
