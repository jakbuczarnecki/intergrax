# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Shared helpers for bounded DocumentStore data-path queries."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cmp_to_key
from typing import Any

from intergrax.integrations.contracts.document_store import (
    _ROW_KEY_SORT_PATH,
    DocumentDataEquality,
    DocumentDataSort,
    DocumentQueryCursorCodec,
    DocumentQueryCursorPayloadV2,
    DocumentRecord,
    document_data_path_value,
    document_sort_key_values,
    normalize_document_data_equalities,
    normalize_document_data_sort,
    query_requires_v2_cursor,
)


def _canonical_json_value(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _decode_canonical_json_value(value_json: str) -> Any:
    return json.loads(value_json)


def prefix_end(prefix: str) -> str | None:
    """Smallest string above every string with ``prefix``, in code point order; None when there is none."""
    stem = prefix.rstrip("\U0010ffff")
    if not stem:
        return None
    following = ord(stem[-1]) + 1
    if following == 0xD800:  # surrogates are not characters
        following = 0xE000
    return stem[:-1] + chr(following)


def document_matches_equalities(
    document: DocumentRecord,
    equalities: Sequence[DocumentDataEquality],
) -> bool:
    for equality in equalities:
        actual = document_data_path_value(document.data, equality.path)
        if actual != equality.value:
            return False
    return True


def compare_document_sort_keys(
    left_values: tuple[Any, ...],
    right_values: tuple[Any, ...],
    sort: Sequence[DocumentDataSort],
) -> int:
    """Lexicographic compare honoring each field's own sort direction."""
    for index, spec in enumerate(sort):
        left_value = left_values[index]
        right_value = right_values[index]
        if left_value == right_value:
            continue
        if left_value is None:
            if right_value is None:
                continue
            return 1 if spec.direction == "desc" else -1
        if right_value is None:
            return -1 if spec.direction == "desc" else 1
        if spec.direction == "asc":
            if left_value < right_value:
                return -1
            return 1
        if left_value > right_value:
            return -1
        return 1
    return 0


def document_after_sort_cursor(
    document: DocumentRecord,
    sort: Sequence[DocumentDataSort],
    cursor_values: tuple[Any, ...],
    cursor_row_key: str,
) -> bool:
    """Return True when ``document`` sorts strictly after the cursor position."""
    document_values = document_sort_key_values(document, sort)
    order = compare_document_sort_keys(document_values, cursor_values, sort)
    return order > 0 or (order == 0 and document.row_key > cursor_row_key)


def sort_documents(
    documents: Sequence[DocumentRecord],
    sort: Sequence[DocumentDataSort],
) -> list[DocumentRecord]:
    """Order by ``sort``; rows that tie on every field are in ascending row_key order."""
    rows = sorted(documents, key=lambda doc: doc.row_key)
    if not sort:
        return rows
    rows.sort(
        key=cmp_to_key(
            lambda left, right: compare_document_sort_keys(
                document_sort_key_values(left, sort),
                document_sort_key_values(right, sort),
                sort,
            ),
        ),
    )
    return rows


def decode_v2_sort_values(
    payload: DocumentQueryCursorPayloadV2,
) -> tuple[Any, ...]:
    return tuple(_decode_canonical_json_value(value_json) for value_json in payload.last_sort_values)


def build_mongo_data_field(path: str) -> str:
    if path == _ROW_KEY_SORT_PATH:
        return "row_key"
    return f"data.{path}"


def build_mongo_equality_filter(
    equalities: Sequence[DocumentDataEquality],
) -> dict[str, Any]:
    mongo_filter: dict[str, Any] = {}
    for equality in equalities:
        mongo_filter[build_mongo_data_field(equality.path)] = equality.value
    return mongo_filter


def build_mongo_keyset_filter(
    sort: Sequence[DocumentDataSort],
    sort_values: tuple[Any, ...],
    last_row_key: str,
) -> dict[str, Any]:
    """Rows strictly after the cursor position, in the order the server sorts them.

    A server orders null and missing before every value, and ``$gt``/``$lt`` never match them,
    so both sides of the null boundary are stated explicitly.
    """
    if not sort:
        raise ValueError("document_store_data_sort_invalid")
    clauses: list[dict[str, Any]] = []
    for index, spec in enumerate(sort):
        clause: dict[str, Any] = {}
        for prior_index in range(index):
            prior_spec = sort[prior_index]
            clause[build_mongo_data_field(prior_spec.path)] = sort_values[prior_index]
        field = build_mongo_data_field(spec.path)
        value = sort_values[index]
        if spec.direction == "asc":
            clauses.append({**clause, field: {"$ne": None} if value is None else {"$gt": value}})
        elif value is not None:
            # After null or missing, a descending order has nothing but ties.
            clauses.append({**clause, field: {"$lt": value}})
            if spec.path != _ROW_KEY_SORT_PATH:
                clauses.append({**clause, field: None})
    if all(spec.path != _ROW_KEY_SORT_PATH for spec in sort):
        tie = {build_mongo_data_field(spec.path): value for spec, value in zip(sort, sort_values, strict=True)}
        tie["row_key"] = {"$gt": last_row_key}
        clauses.append(tie)
    return {"$or": clauses}


def keyset_after_row_key(
    cursor_codec: DocumentQueryCursorCodec,
    cursor: str,
    *,
    partition_key: str,
    row_key_prefix: str | None,
    row_key_upper_bound: str | None,
) -> str:
    """Last row key of the cursor of a query without equalities and sort."""
    if row_key_upper_bound is None:
        return cursor_codec.decode(
            cursor,
            partition_key=partition_key,
            row_key_prefix=row_key_prefix,
        ).last_row_key
    return cursor_codec.decode_v2(
        cursor,
        partition_key=partition_key,
        row_key_prefix=row_key_prefix,
        row_key_upper_bound=row_key_upper_bound,
        data_equalities=(),
        sort=(),
    ).last_row_key


def keyset_page(
    cursor_codec: DocumentQueryCursorCodec,
    rows: Sequence[DocumentRecord],
    *,
    limit: int,
    partition_key: str,
    row_key_prefix: str | None,
    row_key_upper_bound: str | None,
) -> tuple[tuple[DocumentRecord, ...], str | None]:
    """Page and cursor from up to ``limit + 1`` rows in row_key order."""
    page = tuple(rows[:limit])
    if len(rows) <= limit:
        return page, None
    if row_key_upper_bound is None:
        return page, cursor_codec.encode(
            partition_key=partition_key,
            row_key_prefix=row_key_prefix,
            last_row_key=page[-1].row_key,
        )
    return page, cursor_codec.encode_v2(
        partition_key=partition_key,
        row_key_prefix=row_key_prefix,
        row_key_upper_bound=row_key_upper_bound,
        data_equalities=(),
        sort=(),
        last_row_key=page[-1].row_key,
        last_sort_values=(),
    )


def query_documents_with_data_filters(
    *,
    rows: Sequence[DocumentRecord],
    partition_key: str,
    limit: int,
    row_key_prefix: str | None,
    row_key_upper_bound: str | None,
    data_equalities: Sequence[DocumentDataEquality],
    sort: Sequence[DocumentDataSort],
    cursor_codec: DocumentQueryCursorCodec,
    cursor: str | None,
    rows_examined_counter: list[int] | None = None,
) -> tuple[tuple[DocumentRecord, ...], str | None]:
    normalized_equalities = normalize_document_data_equalities(data_equalities)
    normalized_sort = normalize_document_data_sort(sort)
    bounded_limit = limit
    uses_v2_cursor = query_requires_v2_cursor(
        data_equalities=normalized_equalities,
        sort=normalized_sort,
        row_key_upper_bound=row_key_upper_bound,
    )

    candidates: list[DocumentRecord] = []
    for document in rows:
        if document.partition_key != partition_key:
            continue
        if row_key_prefix is not None and not document.row_key.startswith(row_key_prefix):
            continue
        if row_key_upper_bound is not None and document.row_key > row_key_upper_bound:
            continue
        if rows_examined_counter is not None:
            rows_examined_counter[0] += 1
        if normalized_equalities and not document_matches_equalities(document, normalized_equalities):
            continue
        candidates.append(document)

    if normalized_sort:
        candidates = sort_documents(candidates, normalized_sort)
        if cursor is not None:
            payload = cursor_codec.decode_v2(
                cursor,
                partition_key=partition_key,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
                data_equalities=normalized_equalities,
                sort=normalized_sort,
            )
            cursor_values = decode_v2_sort_values(payload)
            candidates = [
                document
                for document in candidates
                if document_after_sort_cursor(document, normalized_sort, cursor_values, payload.last_row_key)
            ]
        page = candidates[:bounded_limit]
        has_more = len(candidates) > bounded_limit
        next_cursor = (
            cursor_codec.encode_v2(
                partition_key=partition_key,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
                data_equalities=normalized_equalities,
                sort=normalized_sort,
                last_row_key=page[-1].row_key,
                last_sort_values=document_sort_key_values(page[-1], normalized_sort),
            )
            if has_more and page
            else None
        )
        return tuple(page), next_cursor

    candidates.sort(key=lambda doc: doc.row_key)
    if uses_v2_cursor:
        if cursor is not None:
            last_row_key = cursor_codec.decode_v2(
                cursor,
                partition_key=partition_key,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
                data_equalities=normalized_equalities,
                sort=normalized_sort,
            ).last_row_key
            candidates = [document for document in candidates if document.row_key > last_row_key]
        page = candidates[:bounded_limit]
        has_more = len(candidates) > bounded_limit
        next_cursor = (
            cursor_codec.encode_v2(
                partition_key=partition_key,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
                data_equalities=normalized_equalities,
                sort=normalized_sort,
                last_row_key=page[-1].row_key,
                last_sort_values=(),
            )
            if has_more and page
            else None
        )
        return tuple(page), next_cursor

    if cursor is not None:
        last_row_key = cursor_codec.decode(
            cursor,
            partition_key=partition_key,
            row_key_prefix=row_key_prefix,
        ).last_row_key
        candidates = [document for document in candidates if document.row_key > last_row_key]
    page = candidates[:bounded_limit]
    next_cursor = (
        cursor_codec.encode(
            partition_key=partition_key,
            row_key_prefix=row_key_prefix,
            last_row_key=page[-1].row_key,
        )
        if len(candidates) > bounded_limit and page
        else None
    )
    return tuple(page), next_cursor
