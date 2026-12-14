# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from urllib.parse import quote

from intergrax.integrations.contracts.document_store import DocumentRecord, DocumentStore
from intergrax.tools.providers.records.contracts import (
    RecordsCountInput,
    RecordsCountOutput,
    RecordsDeleteInput,
    RecordsDeleteOutput,
    RecordsDescribeCollectionInput,
    RecordsDescribeCollectionOutput,
    RecordsDocumentOutput,
    RecordsGetInput,
    RecordsGetOutput,
    RecordsPutInput,
    RecordsPutOutput,
    RecordsQueryInput,
    RecordsQueryOutput,
)
from intergrax.tools.providers.storage.service import TenantScopeRequiredError
from intergrax.tools.registry.wiring import ToolWiringContext

RECORDS_GET_TOOL_ID = "records.get"
RECORDS_PUT_TOOL_ID = "records.put"
RECORDS_DELETE_TOOL_ID = "records.delete"
RECORDS_QUERY_TOOL_ID = "records.query"
RECORDS_DESCRIBE_COLLECTION_TOOL_ID = "records.describe_collection"
RECORDS_COUNT_TOOL_ID = "records.count"


def _require_document_store(ctx: ToolWiringContext) -> DocumentStore:
    store = ctx.document_store
    if store is None:
        raise RuntimeError("document_store_not_configured")
    return store


RECORDS_TENANT_PARTITION_PREFIX = "intergrax.records.tenant.v1:"


def _caller_partition(params_partition_key: str) -> str:
    return params_partition_key.strip()


def _store_partition(ctx: ToolWiringContext, caller_partition_key: str) -> str:
    """Partition the store sees: confined to the context tenant when there is one.

    The tenant is percent-encoded (``:`` becomes ``%3A``), so the first ``:`` after the prefix always ends
    the tenant and a tenant or partition key containing the separator cannot collide with another pair.
    A context without a tenant keeps the caller's key unchanged (legacy, unscoped).
    """
    tenant = (ctx.tenant_id or "").strip()
    if not tenant:
        if caller_partition_key.startswith(RECORDS_TENANT_PARTITION_PREFIX):
            raise TenantScopeRequiredError(
                "a context without a tenant cannot address the reserved tenant partition namespace"
            )
        return caller_partition_key
    return f"{RECORDS_TENANT_PARTITION_PREFIX}{quote(tenant, safe='')}:{caller_partition_key}"


def _to_document_output(record: DocumentRecord, *, caller_partition_key: str) -> RecordsDocumentOutput:
    return RecordsDocumentOutput(
        partition_key=caller_partition_key,
        row_key=record.row_key,
        data=dict(record.data),
        ttl_seconds=record.ttl_seconds,
    )


def records_get(ctx: ToolWiringContext, params: RecordsGetInput) -> RecordsGetOutput:
    caller = _caller_partition(params.partition_key)
    record = _require_document_store(ctx).get(_store_partition(ctx, caller), params.row_key.strip())
    if record is None:
        return RecordsGetOutput(found=False)
    return RecordsGetOutput(found=True, document=_to_document_output(record, caller_partition_key=caller))


def records_put(ctx: ToolWiringContext, params: RecordsPutInput) -> RecordsPutOutput:
    caller = _caller_partition(params.partition_key)
    _require_document_store(ctx).put(
        DocumentRecord(
            partition_key=_store_partition(ctx, caller),
            row_key=params.row_key.strip(),
            data=dict(params.data),
            ttl_seconds=params.ttl_seconds,
        )
    )
    return RecordsPutOutput(
        stored=True,
        partition_key=caller,
        row_key=params.row_key.strip(),
    )


def records_delete(ctx: ToolWiringContext, params: RecordsDeleteInput) -> RecordsDeleteOutput:
    caller = _caller_partition(params.partition_key)
    _require_document_store(ctx).delete(_store_partition(ctx, caller), params.row_key.strip())
    return RecordsDeleteOutput(
        deleted=True,
        partition_key=caller,
        row_key=params.row_key.strip(),
    )


def records_query(ctx: ToolWiringContext, params: RecordsQueryInput) -> RecordsQueryOutput:
    caller = _caller_partition(params.partition_key)
    result = _require_document_store(ctx).query(
        _store_partition(ctx, caller),
        limit=params.limit,
        row_key_prefix=params.row_key_prefix,
    )
    documents = [_to_document_output(item, caller_partition_key=caller) for item in result.documents]
    return RecordsQueryOutput(documents=documents, total=result.total or len(documents))


def records_describe_collection(
    ctx: ToolWiringContext,
    params: RecordsDescribeCollectionInput,
) -> RecordsDescribeCollectionOutput:
    store = _require_document_store(ctx)
    partition_key = _caller_partition(params.partition_key)
    result = store.query(_store_partition(ctx, partition_key), limit=params.sample_limit)
    documents = list(result.documents)
    field_names: set[str] = set()
    sample_row_keys: list[str] = []
    for item in documents:
        sample_row_keys.append(item.row_key)
        field_names.update(str(key) for key in item.data.keys())
    total = int(result.total or len(documents))
    return RecordsDescribeCollectionOutput(
        used=True,
        partition_key=partition_key,
        document_count=total,
        sample_row_keys=sample_row_keys,
        sample_field_names=sorted(field_names),
        reason="ok",
    )


def records_count(ctx: ToolWiringContext, params: RecordsCountInput) -> RecordsCountOutput:
    store = _require_document_store(ctx)
    caller = _caller_partition(params.partition_key)
    result = store.query(
        _store_partition(ctx, caller),
        limit=1,
        row_key_prefix=params.row_key_prefix,
    )
    return RecordsCountOutput(
        partition_key=caller,
        total=int(result.total or len(result.documents)),
    )
