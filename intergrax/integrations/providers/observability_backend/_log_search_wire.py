# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Log search wire format shared by the Elasticsearch-compatible ``_search`` providers."""

from __future__ import annotations

import json

from intergrax.contracts.application_observability_attributes import ObservabilityAttributeValue
from intergrax.integrations.contracts.observability_backend import LogRecord, LogSearchRequest, LogSearchResult
from intergrax.integrations.providers.observability_backend._http_contract import (
    ElasticsearchSearchBody,
    ProviderJsonMapping,
)


def build_log_search_body(request: LogSearchRequest, *, timestamp_field: str) -> ElasticsearchSearchBody:
    return {
        "size": request.limit,
        "query": {"query_string": {"query": request.query or "*"}},
        "sort": [{timestamp_field: {"order": "desc"}}],
    }


def parse_log_search_response(payload: ProviderJsonMapping, *, limit: int) -> LogSearchResult:
    hits_obj = payload.get("hits")
    if not isinstance(hits_obj, dict):
        return LogSearchResult()
    raw_hits = hits_obj.get("hits") or []
    records: list[LogRecord] = []
    for item in raw_hits[:limit]:
        if not isinstance(item, dict):
            continue
        source = item.get("_source")
        if not isinstance(source, dict):
            source = {}
        message = str(source.get("message") or source.get("log") or source.get("@message") or item.get("_id") or "")
        timestamp = source.get("@timestamp") or source.get("timestamp")
        records.append(
            LogRecord(
                record_id=str(item.get("_id") or ""),
                message=message,
                timestamp=str(timestamp) if timestamp is not None else None,
                attributes=_flatten_attributes(source),
            )
        )
    total = hits_obj.get("total")
    if isinstance(total, dict):
        count = int(total.get("value", 0) or 0)
    elif isinstance(total, int):
        count = total
    else:
        count = len(raw_hits)
    return LogSearchResult(records=records, total=count)


def _flatten_attributes(source: ProviderJsonMapping, *, prefix: str = "") -> dict[str, ObservabilityAttributeValue]:
    """Name nested fields by dotted path; list items that are not text are kept as JSON text."""
    attributes: dict[str, ObservabilityAttributeValue] = {}
    for key, value in source.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            attributes.update(_flatten_attributes(value, prefix=f"{name}."))
        elif isinstance(value, list):
            attributes[name] = [item if isinstance(item, str) else json.dumps(item) for item in value]
        elif value is None or isinstance(value, (str, int, float, bool)):
            attributes[name] = value
    return attributes
