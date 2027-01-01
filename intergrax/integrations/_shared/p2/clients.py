# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""P2/P3 catalog adapters over duck-typed backends."""

from __future__ import annotations

import logging
import math
import secrets
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Clamped, Context, Decimal, Inexact, Overflow, Rounded, Underflow
from typing import Any

from intergrax.integrations._shared.document_store_query_support import query_documents_with_data_filters
from intergrax.integrations._shared.rest_search import hits_from_brave_payload, hits_from_serpapi_payload
from intergrax.integrations.contracts.base import HealthStatus, IntegrationConfigurationError
from intergrax.integrations.contracts.browser_automation import PageContent
from intergrax.integrations.contracts.browser_automation_navigation import (
    BrowserAutomationNavigationTimeoutPort,
)
from intergrax.integrations.contracts.collaboration_suite import (
    CalendarEvent,
    CalendarEventsResult,
    MailListResult,
    MailMessage,
    UserRecord,
)
from intergrax.integrations.contracts.document_store import (
    DocumentDataEquality,
    DocumentDataSort,
    DocumentQueryCursorCodec,
    DocumentQueryPageV1,
    DocumentRecord,
    validate_document_query_limit,
)
from intergrax.integrations.contracts.issue_tracker import IssueComment, IssueRecord, IssueSearchResult
from intergrax.integrations.contracts.observability_backend import (
    MetricPoint,
    MetricQueryResult,
    MetricSeries,
    TraceQueryResult,
)
from intergrax.integrations.contracts.wiki_knowledge import WikiPageRecord, WikiSearchResult
from intergrax.utils import attribute_access
from intergrax.websearch.schemas.search_hit import SearchHit

_LOG = logging.getLogger(__name__)

_DYNAMODB_FULL_READ_PAGE = 1000
# Fewest rows asked for while reading past expired ones, so a long run of them does not cost one query each.
_DYNAMODB_LOOK_AHEAD_PAGE = 100


# The service returns a number by value, so an integral float would come back as an int: it is stored tagged.
_DYNAMODB_FLOAT_TAG = "intergrax:float"
# The precision and range boto3 and the service accept for a number.
_DYNAMODB_NUMBER = Context(prec=38, Emin=-128, Emax=126, traps=[Clamped, Overflow, Inexact, Rounded, Underflow])
_DYNAMODB_MAX_EXPONENT = 125
# The context would let smaller (subnormal) numbers through, which only the service then refuses.
_DYNAMODB_MIN_EXPONENT = -130
_DYNAMODB_EXPIRES_AT = "expires_at"
_DYNAMODB_WRITE_ID = "write_id"


def _dynamodb_number(number: Decimal) -> Decimal:
    try:
        _DYNAMODB_NUMBER.create_decimal(number)
    except ArithmeticError as exc:
        raise ValueError(f"DynamoDB cannot store this number: {number}") from exc
    if number and not _DYNAMODB_MIN_EXPONENT <= number.adjusted() <= _DYNAMODB_MAX_EXPONENT:
        raise ValueError(f"DynamoDB cannot store this number: {number}")
    return number


def _to_dynamodb(value: Any) -> Any:
    """boto3 refuses float; every number keeps its type and value or the write is refused."""
    if isinstance(value, Decimal):
        # It would read back as an int or a float.
        raise ValueError(f"DynamoDB cannot store this number: a Decimal ({value}) would not keep its type")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"DynamoDB cannot store this number: {value}")
        if value.is_integer():
            return {_DYNAMODB_FLOAT_TAG: float.__repr__(value)}
        return _dynamodb_number(Decimal(float.__repr__(value)))
    if isinstance(value, int) and not isinstance(value, bool):
        _dynamodb_number(Decimal(value))
        return value
    if isinstance(value, Mapping):
        if set(value) == {_DYNAMODB_FLOAT_TAG}:
            raise ValueError(f"The key {_DYNAMODB_FLOAT_TAG!r} is reserved by the DynamoDB document store")
        return {key: _to_dynamodb(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_to_dynamodb(item) for item in value]
    return value


def _to_dynamodb_plain(value: Any) -> Any:
    """The untagged form: rows stored with every float as a plain number hold this."""
    if isinstance(value, float):
        return _dynamodb_number(Decimal(float.__repr__(value)))
    if isinstance(value, Mapping):
        return {key: _to_dynamodb_plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_to_dynamodb_plain(item) for item in value]
    return value


def _expected_forms(expected: DocumentRecord) -> list[Any]:
    """The stored forms that equal the expected data."""
    tagged = _to_dynamodb(dict(expected.data))
    try:
        plain = _to_dynamodb_plain(dict(expected.data))
    except ValueError:
        return [tagged]
    return [tagged] if plain == tagged else [tagged, plain]


def _from_dynamodb(value: Any) -> Any:
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, Mapping):
        if set(value) == {_DYNAMODB_FLOAT_TAG}:
            return float(value[_DYNAMODB_FLOAT_TAG])
        return {key: _from_dynamodb(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_dynamodb(item) for item in value]
    return value


def warn_no_compare_and_set(injected: object) -> None:
    """Refusing would break reading and writing over such an object, so the gap is announced."""
    _LOG.warning(
        "DynamoDB document store built over %s has no compare-and-set: conditional writes are not offered "
        "and callers that require them refuse this store",
        type(injected).__name__,
    )


def _is_expired_item(item: Mapping[str, Any]) -> bool:
    expires_at = item.get(_DYNAMODB_EXPIRES_AT) if "data" in item else None
    return expires_at is not None and expires_at <= int(time.time())


class DynamoDBDocumentStore:
    def __init__(
        self,
        table: Any,
        *,
        partition_attr: str,
        sort_attr: str,
        cursor_codec: DocumentQueryCursorCodec | None = None,
    ) -> None:
        self._table = table
        self._partition_attr = partition_attr
        self._sort_attr = sort_attr
        self._cursor_codec = cursor_codec or DocumentQueryCursorCodec(secret=secrets.token_bytes(32))
        self._closed = False
        if type(self) is DynamoDBDocumentStore:
            warn_no_compare_and_set(table)

    def get(self, partition_key: str, row_key: str) -> DocumentRecord | None:
        self._require_open()
        item = self._table.get_item(partition_key, row_key)
        if item is None or _is_expired_item(item):
            return None
        return DocumentRecord(
            partition_key=partition_key,
            row_key=row_key,
            data=_from_dynamodb(dict(item["data"] if "data" in item else item)),
        )

    def put(self, document: DocumentRecord) -> None:
        self._require_open()
        self._table.put_item(self._item(document))

    def _item(self, document: DocumentRecord) -> dict[str, Any]:
        item = {
            self._partition_attr: document.partition_key,
            self._sort_attr: document.row_key,
            "data": _to_dynamodb(dict(document.data)),
        }
        # Reads and conditions skip an expired row; DynamoDB TTL on this attribute also removes it.
        if document.ttl_seconds is not None and document.ttl_seconds > 0:
            item[_DYNAMODB_EXPIRES_AT] = math.ceil(time.time()) + int(document.ttl_seconds)
        return item

    def delete(self, partition_key: str, row_key: str) -> None:
        self._require_open()
        self._table.delete_item(partition_key, row_key)

    def query(
        self,
        partition_key: str,
        *,
        limit: int = 100,
        row_key_prefix: str | None = None,
        cursor: str | None = None,
        row_key_upper_bound: str | None = None,
        data_equalities: Sequence[DocumentDataEquality] = (),
        sort: Sequence[DocumentDataSort] = (),
    ) -> DocumentQueryPageV1:
        """Keyset page in row_key order; equalities and sort read the whole key range first."""
        self._require_open()
        bounded_limit = validate_document_query_limit(limit)
        if data_equalities or sort:
            documents, next_cursor = query_documents_with_data_filters(
                rows=self._read_range(partition_key, row_key_prefix, row_key_upper_bound),
                partition_key=partition_key,
                limit=bounded_limit,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
                data_equalities=data_equalities,
                sort=sort,
                cursor_codec=self._cursor_codec,
                cursor=cursor,
            )
            return DocumentQueryPageV1(documents=documents, next_cursor=next_cursor)

        after_row_key: str | None = None
        if cursor is not None:
            if row_key_upper_bound is None:
                after_row_key = self._cursor_codec.decode(
                    cursor,
                    partition_key=partition_key,
                    row_key_prefix=row_key_prefix,
                ).last_row_key
            else:
                after_row_key = self._cursor_codec.decode_v2(
                    cursor,
                    partition_key=partition_key,
                    row_key_prefix=row_key_prefix,
                    row_key_upper_bound=row_key_upper_bound,
                    data_equalities=(),
                    sort=(),
                ).last_row_key
        rows = self._read(
            partition_key,
            limit=bounded_limit + 1,
            row_key_prefix=row_key_prefix,
            row_key_upper_bound=row_key_upper_bound,
            after_row_key=after_row_key,
        )
        page = rows[:bounded_limit]
        next_cursor = None
        if len(rows) > bounded_limit:
            if row_key_upper_bound is None:
                next_cursor = self._cursor_codec.encode(
                    partition_key=partition_key,
                    row_key_prefix=row_key_prefix,
                    last_row_key=page[-1].row_key,
                )
            else:
                next_cursor = self._cursor_codec.encode_v2(
                    partition_key=partition_key,
                    row_key_prefix=row_key_prefix,
                    row_key_upper_bound=row_key_upper_bound,
                    data_equalities=(),
                    sort=(),
                    last_row_key=page[-1].row_key,
                    last_sort_values=(),
                )
        return DocumentQueryPageV1(documents=tuple(page), next_cursor=next_cursor)

    def _read(
        self,
        partition_key: str,
        *,
        limit: int,
        row_key_prefix: str | None,
        row_key_upper_bound: str | None,
        after_row_key: str | None,
    ) -> list[DocumentRecord]:
        documents: list[DocumentRecord] = []
        examined = False
        while True:
            missing = limit - len(documents)
            # After the first round the rows still missing sit behind expired ones.
            requested = max(missing, _DYNAMODB_LOOK_AHEAD_PAGE) if examined else missing
            rows = self._table.query(
                partition_key,
                limit=requested,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
                after_row_key=after_row_key,
            )
            documents.extend(
                DocumentRecord(
                    partition_key=partition_key,
                    row_key=self._row_key(row),
                    data=_from_dynamodb(dict(row["data"] if "data" in row else row)),
                )
                for row in rows
                if not _is_expired_item(row)
            )
            # Expired rows leave the page short, so the read goes on past them.
            if len(rows) < requested or len(documents) >= limit:
                return documents[:limit]
            examined = True
            last_row_key = self._row_key(rows[-1])
            if after_row_key is not None and last_row_key <= after_row_key:
                return documents
            after_row_key = last_row_key

    def _row_key(self, row: Mapping[str, Any]) -> str:
        return str(row.get(self._sort_attr) or row.get("row_key") or "")

    def _read_range(
        self,
        partition_key: str,
        row_key_prefix: str | None,
        row_key_upper_bound: str | None,
    ) -> list[DocumentRecord]:
        documents: list[DocumentRecord] = []
        after_row_key: str | None = None
        while True:
            batch = self._read(
                partition_key,
                limit=_DYNAMODB_FULL_READ_PAGE,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
                after_row_key=after_row_key,
            )
            documents.extend(batch)
            # A short batch is the end; a batch that does not advance ends the read too.
            if len(batch) < _DYNAMODB_FULL_READ_PAGE or (
                after_row_key is not None and batch[-1].row_key <= after_row_key
            ):
                return documents
            after_row_key = batch[-1].row_key

    def close(self) -> None:
        self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise IntegrationConfigurationError("DynamoDB document store is closed")


@dataclass(frozen=True, slots=True)
class ConditionNotHeld:
    """A refused conditional write; ``current`` is the stored item when the service returned it."""

    current: Mapping[str, Any] | None

    def __bool__(self) -> bool:
        return False


def _current_item(outcome: object) -> Mapping[str, Any] | None:
    """None when unknown: a table may answer a plain False, and an absent row returns no item."""
    return outcome.current if isinstance(outcome, ConditionNotHeld) else None


class ConditionalDynamoDBDocumentStore(DynamoDBDocumentStore):
    """ConditionalDocumentStore over a table that offers conditional writes; False means no match.

    The client may send a write again after losing the answer; the condition then fails although the
    write landed. Each write carries its own id, so the stored row tells whose write it is. A deleted
    row carries nothing, so a resent delete answers False.
    """

    def put_if_absent(self, document: DocumentRecord) -> bool:
        self._require_open()
        item = self._stamped_item(document)
        outcome = self._table.put_item_if_absent(item)
        return bool(outcome) or self._landed(document, item, _current_item(outcome))

    def replace_if_match(self, *, expected: DocumentRecord, replacement: DocumentRecord) -> bool:
        if (expected.partition_key, expected.row_key) != (replacement.partition_key, replacement.row_key):
            raise ValueError("replace_if_match requires expected and replacement to share partition_key and row_key")
        self._require_open()
        item = self._stamped_item(replacement)
        current: Mapping[str, Any] | None = None
        for form in _expected_forms(expected):
            # A returned item that holds another value cannot match this form either.
            if current is not None and current.get("data") != form:
                continue
            outcome = self._table.put_item_if_data_matches(item, form)
            if outcome:
                return True
            current = _current_item(outcome)
        return self._landed(replacement, item, current)

    def delete_if_match(self, *, expected: DocumentRecord) -> bool:
        self._require_open()
        current: Mapping[str, Any] | None = None
        for form in _expected_forms(expected):
            if current is not None and current.get("data") != form:
                continue
            outcome = self._table.delete_item_if_data_matches(expected.partition_key, expected.row_key, form)
            if outcome:
                return True
            current = _current_item(outcome)
        return False

    def _stamped_item(self, document: DocumentRecord) -> dict[str, Any]:
        return {**self._item(document), _DYNAMODB_WRITE_ID: uuid.uuid4().hex}

    def _landed(self, document: DocumentRecord, item: Mapping[str, Any], current: Mapping[str, Any] | None) -> bool:
        stored = current if current is not None else self._table.get_item(document.partition_key, document.row_key)
        return stored is not None and stored.get(_DYNAMODB_WRITE_ID) == item[_DYNAMODB_WRITE_ID]


class MemcachedKeyValueCache:
    def __init__(self, client: Any) -> None:
        self._client = client
        self._closed = False

    def get(self, tenant_id: str, key: str) -> bytes | None:
        self._require_open()
        raw = self._client.get(self._scoped(tenant_id, key))
        return raw if isinstance(raw, bytes) else (str(raw).encode() if raw is not None else None)

    def set(
        self,
        tenant_id: str,
        key: str,
        value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        self._require_open()
        self._client.set(self._scoped(tenant_id, key), value, ttl_seconds=ttl_seconds)

    def delete(self, tenant_id: str, key: str) -> None:
        self._require_open()
        self._client.delete(self._scoped(tenant_id, key))

    def set_if_absent(
        self,
        tenant_id: str,
        key: str,
        value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        self._require_open()
        return bool(self._client.set_if_absent(self._scoped(tenant_id, key), value, ttl_seconds=ttl_seconds))

    def close(self) -> None:
        self._closed = True

    @staticmethod
    def _scoped(tenant_id: str, key: str) -> str:
        return f"{tenant_id}:{key}"

    def _require_open(self) -> None:
        if self._closed:
            raise IntegrationConfigurationError("Memcached cache is closed")


class SqlRelationalStore:
    def __init__(self, connection: Any, *, factory_name: str) -> None:
        self._connection = connection
        self._factory_name = factory_name

    def connect(self) -> None:
        if self._connection is None:
            raise IntegrationConfigurationError(f"SQL store is closed; create a new store via {self._factory_name}()")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        conn = self._require_connection()
        conn.execute(sql, params)
        if hasattr(conn, "commit"):
            conn.commit()

    def fetch_all(self, sql: str, params: Sequence[Any] = ()) -> Sequence[Mapping[str, Any]]:
        conn = self._require_connection()
        cursor = conn.execute(sql, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        if self._connection is not None:
            if hasattr(self._connection, "close"):
                self._connection.close()
            self._connection = None

    def _require_connection(self) -> Any:
        if self._connection is None:
            raise IntegrationConfigurationError(f"SQL store is closed; create a new store via {self._factory_name}()")
        return self._connection

    def health(self) -> HealthStatus:
        if self._connection is None:
            return HealthStatus(slug=self._factory_name, healthy=False, detail="connection closed")
        try:
            self._connection.execute("SELECT 1")
            return HealthStatus(slug=self._factory_name, healthy=True, detail="sql ping")
        except Exception as exc:  # noqa: BLE001 — health probe surface
            return HealthStatus(slug=self._factory_name, healthy=False, detail=str(exc))


class SmtpNotificationChannel:
    def __init__(self, sender: Callable[..., None], *, from_address: str) -> None:
        self._sender = sender
        self._from_address = from_address

    async def notify(self, message: Any) -> None:
        from intergrax.runtime.notifications.models import NotificationMessage

        if not isinstance(message, NotificationMessage):
            raise IntegrationConfigurationError("SMTP adapter expects NotificationMessage")
        recipient = str(message.metadata.get("to") or message.channel)
        self._sender(
            from_address=self._from_address,
            to=recipient,
            subject=message.subject or f"[{message.task_id}] notification",
            body=message.body,
            metadata=dict(message.metadata),
        )


class OtelObservabilityBackend:
    def __init__(self, exporter: Any) -> None:
        self._exporter = exporter

    def query_instant(self, query: str, *, eval_time: float | None = None) -> MetricQueryResult:
        value = float(self._exporter.query_instant(query, eval_time=eval_time))
        ts = float(eval_time or 0.0)
        return MetricQueryResult(
            result_type="vector",
            series=[MetricSeries(metric={}, points=[MetricPoint(timestamp=ts, value=value)])],
        )

    def query_range(
        self,
        query: str,
        *,
        start: float,
        end: float,
        step: str = "15s",
    ) -> MetricQueryResult:
        points_raw = self._exporter.query_range(query, start=start, end=end, step=step)
        points = [
            MetricPoint(timestamp=float(row["timestamp"]), value=float(row["value"]))
            for row in points_raw
            if isinstance(row, dict)
        ]
        return MetricQueryResult(result_type="matrix", series=[MetricSeries(metric={}, points=points)])

    def query_traces(self, *, limit: int = 20, name: str | None = None) -> TraceQueryResult:
        _ = limit, name
        from intergrax.integrations.contracts.observability_backend import TraceQueryResult

        return TraceQueryResult()


class RestIssueTracker:
    def __init__(self, client: Any, *, provider: str) -> None:
        self._client = client
        self._provider = provider

    def get_issue(self, issue_key: str) -> IssueRecord:
        payload = self._client.get_issue(issue_key)
        return IssueRecord(
            key=str(payload.get("key") or issue_key),
            summary=str(payload.get("summary") or payload.get("title") or ""),
            description=str(payload.get("description") or payload.get("body") or ""),
            status=str(payload.get("status") or ""),
            assignee=payload.get("assignee"),
            url=str(payload.get("url") or ""),
        )

    def add_comment(self, issue_key: str, body: str) -> IssueComment:
        payload = self._client.add_comment(issue_key, body)
        return IssueComment(
            id=str(payload.get("id") or uuid.uuid4()),
            body=body,
            author=payload.get("author"),
        )

    def search_issues(self, query: str, *, limit: int = 50) -> IssueSearchResult:
        rows = self._client.search_issues(query, limit=limit)
        issues = [
            IssueRecord(
                key=str(row.get("key") or row.get("number") or ""),
                summary=str(row.get("summary") or row.get("title") or ""),
                description=str(row.get("description") or ""),
                status=str(row.get("status") or row.get("state") or ""),
                assignee=row.get("assignee"),
                url=str(row.get("url") or row.get("html_url") or ""),
            )
            for row in rows
        ]
        return IssueSearchResult(issues=issues, total=len(issues))

    def health(self) -> HealthStatus:
        from intergrax.integrations._shared.health import probe_client_health

        return probe_client_health(self._client, slug=self._provider)


class RestWikiKnowledge:
    def __init__(self, client: Any) -> None:
        self._client = client

    def get_page(self, page_id: str) -> WikiPageRecord:
        payload = self._client.get_page(page_id)
        return WikiPageRecord(
            id=str(payload.get("id") or page_id),
            title=str(payload.get("title") or ""),
            space_key=str(payload.get("space_key") or payload.get("space") or ""),
            body=str(payload.get("body") or payload.get("content") or ""),
            url=str(payload.get("url") or ""),
            version=payload.get("version"),
        )

    def search_pages(self, query: str, *, limit: int = 25) -> WikiSearchResult:
        rows = self._client.search_pages(query, limit=limit)
        pages = [
            WikiPageRecord(
                id=str(row.get("id") or ""),
                title=str(row.get("title") or ""),
                space_key=str(row.get("space_key") or row.get("space") or ""),
                body=str(row.get("body") or row.get("snippet") or ""),
                url=str(row.get("url") or ""),
            )
            for row in rows
        ]
        return WikiSearchResult(pages=pages, total=len(pages))


class GoogleWorkspaceCollaborationSuite:
    def __init__(self, client: Any) -> None:
        self._client = client

    def get_message(self, user_id: str, message_id: str) -> MailMessage:
        payload = self._client.get_message(user_id, message_id)
        return MailMessage(
            id=str(payload.get("id") or message_id),
            subject=str(payload.get("subject") or ""),
            body_preview=str(payload.get("body_preview") or payload.get("snippet") or ""),
            from_address=payload.get("from"),
            received_at=payload.get("received_at"),
        )

    def list_messages(self, user_id: str, *, folder: str = "inbox", limit: int = 25) -> MailListResult:
        rows = self._client.list_messages(user_id, folder=folder, limit=limit)
        messages = [
            MailMessage(
                id=str(row.get("id") or ""),
                subject=str(row.get("subject") or ""),
                body_preview=str(row.get("body_preview") or row.get("snippet") or ""),
                from_address=row.get("from"),
                received_at=row.get("received_at"),
            )
            for row in rows
        ]
        return MailListResult(messages=messages, total=len(messages))

    def send_mail(self, user_id: str, *, subject: str, body: str, to: Sequence[str]) -> None:
        self._client.send_mail(user_id, subject=subject, body=body, to=list(to))

    def list_calendar_events(
        self,
        user_id: str,
        *,
        start: str,
        end: str,
        limit: int = 50,
    ) -> CalendarEventsResult:
        from intergrax.integrations.contracts.collaboration_suite import CalendarEvent

        rows = self._client.list_calendar_events(user_id, start=start, end=end, limit=limit)
        events = [
            CalendarEvent(
                id=str(row.get("id") or ""),
                subject=str(row.get("subject") or row.get("summary") or ""),
                start=str(row.get("start") or ""),
                end=str(row.get("end") or ""),
                location=str(row.get("location") or ""),
                organizer=row.get("organizer"),
            )
            for row in rows
        ]
        return CalendarEventsResult(events=events, total=len(events))

    def get_user(self, user_id: str) -> UserRecord:
        payload = self._client.get_user(user_id)
        return UserRecord(
            id=str(payload.get("id") or user_id),
            display_name=str(payload.get("display_name") or payload.get("name") or ""),
            email=payload.get("email"),
        )

    def reply_message(self, user_id: str, message_id: str, *, body: str) -> None:
        try:
            self._client.reply_message(user_id, message_id, body=body)
        except AttributeError as exc:
            raise RuntimeError("reply_message_not_supported") from exc

    def create_event(
        self,
        user_id: str,
        *,
        subject: str,
        start: str,
        end: str,
        location: str = "",
        attendees: Sequence[str] = (),
    ) -> CalendarEvent:
        try:
            payload = self._client.create_event(
                user_id,
                subject=subject,
                start=start,
                end=end,
                location=location,
                attendees=list(attendees),
            )
        except AttributeError as exc:
            raise RuntimeError("create_event_not_supported") from exc
        if isinstance(payload, CalendarEvent):
            return payload
        data = dict(payload or {})
        return CalendarEvent(
            id=str(data.get("id") or ""),
            subject=str(data.get("subject") or subject),
            start=str(data.get("start") or start),
            end=str(data.get("end") or end),
            location=str(data.get("location") or location),
            organizer=data.get("organizer"),
        )


class RestSearchProvider:
    def __init__(
        self,
        *,
        provider: str,
        search_fn: Callable[[str, int], Mapping[str, Any]],
        hits_fn: Callable[[str, Mapping[str, Any], int], Sequence[SearchHit]],
    ) -> None:
        self._provider = provider
        self._search_fn = search_fn
        self._hits_fn = hits_fn

    def search(self, query: str, *, limit: int = 10) -> Sequence[SearchHit]:
        payload = self._search_fn(query, limit)
        return self._hits_fn(query, payload, limit)


class PlaywrightBrowserAutomation(BrowserAutomationNavigationTimeoutPort):
    def __init__(self, browser: Any, *, timeout_ms: int) -> None:
        self._browser = browser
        self._timeout_ms = timeout_ms
        self._closed = False

    @property
    def navigation_timeout_integration_enforced(self) -> bool:
        return True

    def fetch_page(
        self,
        url: str,
        *,
        wait_until: str = "load",
        navigation_timeout_s: float | None = None,
    ) -> PageContent:
        self._require_open()
        timeout_ms = int(navigation_timeout_s * 1000) if navigation_timeout_s is not None else self._timeout_ms
        page = self._browser.new_page()
        try:
            response = page.goto(url, wait_until=wait_until, timeout=timeout_ms)
            status = int(attribute_access.optional(response, "status", 200) or 200)
            title = str(page.title() or "")
            html = str(page.content() or "")
            text = str(page.inner_text("body") if hasattr(page, "inner_text") else "")
            return PageContent(url=url, title=title, text=text, html=html, status_code=status)
        finally:
            page.close()

    def close(self) -> None:
        if not self._closed:
            if hasattr(self._browser, "close"):
                self._browser.close()
            self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise IntegrationConfigurationError("Playwright browser is closed")


def brave_hits(query: str, payload: Mapping[str, Any], limit: int) -> Sequence[SearchHit]:
    return hits_from_brave_payload(query, payload, limit=limit)


def serpapi_hits(query: str, payload: Mapping[str, Any], limit: int) -> Sequence[SearchHit]:
    return hits_from_serpapi_payload(query, payload, limit=limit)
