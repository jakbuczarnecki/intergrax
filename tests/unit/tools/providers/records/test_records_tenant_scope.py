"""AFS-W3-23-P13 defect 4 / ECS-S5-42: records.* tools are confined to the run tenant's partitions."""

from __future__ import annotations

from unittest.mock import MagicMock
from urllib.parse import quote

import pytest
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.integrations.registry.reference_document_store import create_reference_in_memory_document_store
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.tools.core.run_tenant_handler import RUN_TENANT_MISSING, RunTenantRefusedError
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.records.bundle import register_records_tools
from intergrax.tools.providers.records.contracts import (
    RecordsCountInput,
    RecordsDeleteInput,
    RecordsDescribeCollectionInput,
    RecordsGetInput,
    RecordsPutInput,
    RecordsQueryInput,
)
from intergrax.tools.providers.records.handlers import (
    RecordsCountHandler,
    RecordsDeleteHandler,
    RecordsDescribeCollectionHandler,
    RecordsGetHandler,
    RecordsPutHandler,
    RecordsQueryHandler,
)
from intergrax.tools.providers.records.service import (
    RECORDS_TENANT_PARTITION_PREFIX,
    records_count,
    records_delete,
    records_describe_collection,
    records_get,
    records_put,
    records_query,
)
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope

pytestmark = pytest.mark.unit


def _ctx(store, tenant: str | None) -> ToolWiringContext:
    return ToolWiringContext(document_store=store, run_tenant_id=tenant)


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


_HANDLER_CALLS = [
    (RecordsGetHandler, RecordsGetInput(partition_key="shared", row_key="r1")),
    (RecordsPutHandler, RecordsPutInput(partition_key="shared", row_key="r1", data={"owner": "b"})),
    (RecordsDeleteHandler, RecordsDeleteInput(partition_key="shared", row_key="r1")),
    (RecordsQueryHandler, RecordsQueryInput(partition_key="shared")),
    (RecordsDescribeCollectionHandler, RecordsDescribeCollectionInput(partition_key="shared")),
    (RecordsCountHandler, RecordsCountInput(partition_key="shared")),
]


def _request(params: BaseModel, run_tenant: str | None) -> ToolExecutionRequest[BaseModel]:
    return ToolExecutionRequest(
        run_id="run-1", step_id="step/1", tool_id="records.test", input=params, run_tenant_id=run_tenant
    )


@pytest.mark.parametrize(("handler", "params"), _HANDLER_CALLS)
@pytest.mark.parametrize("run_tenant", [None, "", "   "], ids=["missing", "empty", "blank"])
def test_call_without_a_run_tenant_never_touches_the_store(
    handler: type, params: BaseModel, run_tenant: str | None
) -> None:
    store = MagicMock()
    ctx = ToolWiringContext(document_store=store, tenant_id="tenant-a")

    with pytest.raises(RunTenantRefusedError) as refused:
        handler(ctx).execute(_request(params, run_tenant))

    assert refused.value.reason == RUN_TENANT_MISSING
    assert store.mock_calls == []


@pytest.mark.parametrize("host_tenant", [None, "tenant-a"], ids=["tenantless-host", "tenant-a-host"])
def test_run_tenant_and_not_the_host_selects_the_partition(host_tenant: str | None) -> None:
    store = create_reference_in_memory_document_store()
    ctx = ToolWiringContext(document_store=store, tenant_id=host_tenant)
    RecordsPutHandler(ctx).execute(
        _request(RecordsPutInput(partition_key="shared", row_key="r1", data={"owner": "a"}), "tenant-a")
    )
    partition = f"{RECORDS_TENANT_PARTITION_PREFIX}tenant-a:shared"
    assert store.get(partition, "r1") is not None
    assert store.get("shared", "r1") is None

    outputs = {handler: handler(ctx).execute(_request(params, "tenant-b")) for handler, params in _HANDLER_CALLS}

    assert outputs[RecordsGetHandler].found is False
    assert store.get(partition, "r1").data == {"owner": "a"}
    own = RecordsGetHandler(ctx).execute(_request(RecordsGetInput(partition_key="shared", row_key="r1"), "tenant-a"))
    assert own.document is not None and own.document.data == {"owner": "a"}


def test_a_forged_tenant_partition_key_stays_inside_the_run_tenant() -> None:
    store = create_reference_in_memory_document_store()
    records_put(_ctx(store, "tenant-a"), RecordsPutInput(partition_key="shared", row_key="r1", data={"owner": "a"}))
    forged = f"{RECORDS_TENANT_PARTITION_PREFIX}tenant-a:shared"
    ctx = _ctx(store, "tenant-b")

    assert records_get(ctx, RecordsGetInput(partition_key=forged, row_key="r1")).found is False
    records_put(ctx, RecordsPutInput(partition_key=forged, row_key="r1", data={"owner": "b"}))
    got = records_get(_ctx(store, "tenant-a"), RecordsGetInput(partition_key="shared", row_key="r1"))
    assert got.document is not None and got.document.data == {"owner": "a"}


def test_get_through_the_runtime_invoker_reads_the_run_tenant_partition() -> None:
    """End to end from ``RuntimeToolInvoker``, which sets the run tenant from the run state."""
    run_seed = "records-run-tenant"
    state = build_runtime_state_for_tests(run_id=run_seed)
    store = create_reference_in_memory_document_store()
    partition = f"{RECORDS_TENANT_PARTITION_PREFIX}{quote(state.tenant_id, safe='')}:shared"
    store.put(DocumentRecord(partition_key=partition, row_key="r1", data={"owner": "run"}))
    store.put(DocumentRecord(partition_key="shared", row_key="r1", data={"owner": "unscoped"}))
    registry = ToolRegistry()
    register_records_tools(registry, ToolWiringContext(document_store=store, tenant_id=state.tenant_id))
    invoker = RuntimeToolInvoker(registry=registry, executor=RegistryToolExecutor(registry))
    request = ToolExecutionRequest(
        run_id=str(state.run_id),
        step_id="step/1",
        tool_id="records.get",
        input=RecordsGetInput(partition_key="shared", row_key="r1"),
        run_tenant_id="tenant-forged",
    )

    with canonical_governed_execution_scope(run_seed):
        result = invoker.invoke(state=state, agent_id="agent", request=request)

    assert result.success is True
    assert result.output.document.data == {"owner": "run"}
