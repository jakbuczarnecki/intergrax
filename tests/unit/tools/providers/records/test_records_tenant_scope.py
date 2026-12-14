"""AFS-W3-23-P13 defect 4: records.* tools are confined to the context tenant's partitions."""

from __future__ import annotations

import pytest
from intergrax.integrations.registry.reference_document_store import create_reference_in_memory_document_store
from intergrax.tools.providers.records.contracts import (
    RecordsCountInput,
    RecordsDeleteInput,
    RecordsDescribeCollectionInput,
    RecordsGetInput,
    RecordsPutInput,
    RecordsQueryInput,
)
from intergrax.tools.providers.records.service import (
    records_count,
    records_delete,
    records_describe_collection,
    records_get,
    records_put,
    records_query,
)
from intergrax.tools.registry.wiring import ToolWiringContext

pytestmark = pytest.mark.unit


def _ctx(store, tenant: str | None) -> ToolWiringContext:
    return ToolWiringContext(document_store=store, tenant_id=tenant)


def test_tenant_cannot_reach_another_tenants_partition() -> None:
    store = create_reference_in_memory_document_store()
    a = _ctx(store, "tenant-a")
    b = _ctx(store, "tenant-b")
    records_put(a, RecordsPutInput(partition_key="shared", row_key="r1", data={"owner": "a"}))

    assert records_get(b, RecordsGetInput(partition_key="shared", row_key="r1")).found is False
    assert records_query(b, RecordsQueryInput(partition_key="shared")).total == 0
    assert records_count(b, RecordsCountInput(partition_key="shared")).total == 0
    assert records_describe_collection(b, RecordsDescribeCollectionInput(partition_key="shared")).document_count == 0
    records_delete(b, RecordsDeleteInput(partition_key="shared", row_key="r1"))
    assert records_get(a, RecordsGetInput(partition_key="shared", row_key="r1")).found is True


def test_caller_sees_its_own_partition_key() -> None:
    store = create_reference_in_memory_document_store()
    ctx = _ctx(store, "tenant-a")
    put = records_put(ctx, RecordsPutInput(partition_key="shared", row_key="r1", data={"x": 1}))
    assert put.partition_key == "shared"
    got = records_get(ctx, RecordsGetInput(partition_key="shared", row_key="r1"))
    assert got.document is not None and got.document.partition_key == "shared"
    listed = records_query(ctx, RecordsQueryInput(partition_key="shared"))
    assert [d.partition_key for d in listed.documents] == ["shared"]
    assert records_count(ctx, RecordsCountInput(partition_key="shared")).partition_key == "shared"
    described = records_describe_collection(ctx, RecordsDescribeCollectionInput(partition_key="shared"))
    assert described.partition_key == "shared" and described.document_count == 1


def test_separator_in_tenant_or_partition_does_not_collide() -> None:
    store = create_reference_in_memory_document_store()
    # ("a:b", "c") and ("a", "b:c") must stay two different partitions.
    one = _ctx(store, "a:b")
    two = _ctx(store, "a")
    records_put(one, RecordsPutInput(partition_key="c", row_key="r", data={"who": "one"}))
    assert records_get(two, RecordsGetInput(partition_key="b:c", row_key="r")).found is False
    records_put(two, RecordsPutInput(partition_key="b:c", row_key="r", data={"who": "two"}))
    got = records_get(one, RecordsGetInput(partition_key="c", row_key="r"))
    assert got.document is not None and got.document.data == {"who": "one"}


def test_tenantless_context_keeps_unscoped_keys() -> None:
    store = create_reference_in_memory_document_store()
    ctx = _ctx(store, None)
    records_put(ctx, RecordsPutInput(partition_key="p", row_key="r", data={"k": 1}))
    assert store.get("p", "r") is not None
    assert records_get(ctx, RecordsGetInput(partition_key="p", row_key="r")).found is True


def test_tenantless_context_cannot_address_reserved_tenant_namespace() -> None:
    from intergrax.tools.providers.records.service import RECORDS_TENANT_PARTITION_PREFIX
    from intergrax.tools.providers.storage.service import TenantScopeRequiredError

    store = create_reference_in_memory_document_store()
    records_put(_ctx(store, "tenant-a"), RecordsPutInput(partition_key="shared", row_key="r1", data={}))
    forged = f"{RECORDS_TENANT_PARTITION_PREFIX}tenant-a:shared"
    ctx = _ctx(store, None)
    calls = (
        lambda: records_get(ctx, RecordsGetInput(partition_key=forged, row_key="r1")),
        lambda: records_put(ctx, RecordsPutInput(partition_key=forged, row_key="r1", data={})),
        lambda: records_delete(ctx, RecordsDeleteInput(partition_key=forged, row_key="r1")),
        lambda: records_query(ctx, RecordsQueryInput(partition_key=forged)),
        lambda: records_describe_collection(ctx, RecordsDescribeCollectionInput(partition_key=forged)),
        lambda: records_count(ctx, RecordsCountInput(partition_key=forged)),
    )
    for call in calls:
        with pytest.raises(TenantScopeRequiredError):
            call()
    assert records_get(_ctx(store, "tenant-a"), RecordsGetInput(partition_key="shared", row_key="r1")).found is True
