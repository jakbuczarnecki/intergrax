# © Artur Czarnecki. All rights reserved.

"""P2.1-S2C3 — delegated correlation list/query read model."""

from __future__ import annotations

import ast
import base64
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.delegated_correlation_query_index_backfill import (
    MAX_DELEGATED_CORRELATION_BACKEND_PAGES_PER_BACKFILL_CALL,
    DelegatedCorrelationQueryIndexBackfillPage,
    DelegatedCorrelationQueryIndexBackfillPort,
    DelegatedCorrelationQueryIndexBackfillRequest,
)
from intergrax.contracts.delegated_execution_invocation_binding import (
    DelegatedExecutionInvocationBinding,
    mint_delegated_execution_invocation_binding,
)
from intergrax.contracts.delegated_execution_provider import (
    DelegatedExecutionBudgetMode,
    DelegatedExecutionBudgetProjection,
    DelegatedExecutionContext,
    DelegatedExecutionOperationMetadata,
    DelegatedExecutionProvider,
    DelegatedExecutionRequest,
    digest_delegated_execution_request,
)
from intergrax.contracts.delegated_execution_query import (
    DEFAULT_DELEGATED_CORRELATION_QUERY_PAGE_SIZE,
    DELEGATED_EXECUTION_QUERY_INVALID_CURSOR_MESSAGE,
    MAX_DELEGATED_CORRELATION_QUERY_PAGE_SIZE,
    DelegatedExecutionCorrelationView,
    DelegatedExecutionQueryInvalidCursorError,
    DelegatedInvocationCorrelationQuery,
    DelegatedInvocationCorrelationQueryStore,
    DelegatedInvocationCorrelationQueryStorePage,
    delegated_correlation_backend_scan_limit,
)
from intergrax.contracts.delegated_execution_status import (
    DelegatedExecutionStatusProvider,
)
from intergrax.contracts.delegated_invocation_correlation import (
    DELEGATED_INVOCATION_CORRELATION_PERSISTENCE_UNAVAILABLE_MESSAGE,
    DelegatedInvocationCorrelationIntegrityError,
    DelegatedInvocationCorrelationNotFoundError,
    DelegatedInvocationCorrelationPersistenceError,
    DelegatedInvocationCorrelationRecord,
)
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    ExecutionId,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
)
from intergrax.contracts.provider_invocation import ProviderInvocation
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import (
    ConditionalDocumentStore,
    DocumentRecord,
)
from intergrax.runtime.execution.delegated_execution.correlation_persistence import (
    _DOCUMENT_PARTITION,
    DelegatedCorrelationBackfillCorruptRowsError,
    DocumentStoreDelegatedInvocationCorrelationStore,
    InMemoryDelegatedInvocationCorrelationStore,
    backfill_correlation_document_query_index,
    encode_correlation_record,
)
from intergrax.runtime.execution.delegated_execution.correlation_query_cursor import (
    DelegatedCorrelationQueryCursorCodec,
)
from intergrax.runtime.execution.delegated_execution.correlation_query_persistence import (
    DocumentStoreDelegatedInvocationCorrelationQueryStore,
    paired_in_memory_correlation_stores,
)
from intergrax.runtime.execution.delegated_execution.correlation_service import (
    DelegatedInvocationCorrelationService,
)
from intergrax.runtime.execution.delegated_execution.query_service import (
    DelegatedExecutionQueryService,
)
from intergrax.runtime.execution.delegated_execution.status_service import (
    DelegatedExecutionStatusReadService,
)
from pydantic import ValidationError

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[4]
_QUERY_SERVICE_MODULE = _REPO_ROOT / "intergrax" / "runtime" / "execution" / "delegated_execution" / "query_service.py"
_QUERY_CONTRACT = _REPO_ROOT / "intergrax" / "contracts" / "delegated_execution_query.py"
_BACKFILL_CONTRACT = _REPO_ROOT / "intergrax" / "contracts" / "delegated_correlation_query_index_backfill.py"
_CORRELATION_PERSISTENCE_MODULE = (
    _REPO_ROOT / "intergrax" / "runtime" / "execution" / "delegated_execution" / "correlation_persistence.py"
)
_T0 = datetime(2026, 9, 7, 8, 0, 0, tzinfo=UTC)
_PAYLOAD_DIGEST = "sha256:" + ("ab" * 32)
_CURSOR_SECRET = b"c" * 32


@dataclass(frozen=True)
class EchoPayload:
    value: str


@dataclass(frozen=True)
class EchoResult:
    value: str


def _operation() -> DelegatedExecutionOperationMetadata:
    return DelegatedExecutionOperationMetadata.model_validate(
        {"operation": "execute_delegate", "task_id": "task_query"},
    )


def _context(
    *,
    parent_execution_id: ExecutionId | None = None,
    run_id=None,
) -> DelegatedExecutionContext:
    return DelegatedExecutionContext(
        execution_id=mint_execution_id(),
        parent_execution_id=parent_execution_id or mint_execution_id(),
        run_id=run_id or mint_run_id(),
        attempt_id=mint_attempt_id(),
        authority=ParentExecutionAuthority.scoped(("delegated.query",)),
        budget=DelegatedExecutionBudgetProjection(
            allocation_mode=DelegatedExecutionBudgetMode.SHARED,
        ),
        tenant_id="tenant-delegated",
    )


def _invocation(
    *,
    provider_id: str,
    context: DelegatedExecutionContext,
    invocation_id: str,
) -> ProviderInvocation:
    digest = digest_delegated_execution_request(
        context=context,
        operation=_operation(),
        payload_digest=_PAYLOAD_DIGEST,
    )
    return ProviderInvocation.model_validate(
        {
            "tenant_id": "tenant-delegated",
            "invocation_id": invocation_id,
            "provider_id": provider_id,
            "operation": _operation().operation,
            "task_id": _operation().task_id,
            "run_id": str(context.run_id),
            "request_digest": digest,
            "started_at": _T0.isoformat(),
            "provider_request_id": f"preq-{invocation_id}",
            "provider_operation_id": f"pop-{invocation_id}",
        }
    )


def _binding(
    *,
    provider_id: str = "query_fake",
    parent: ExecutionId | None = None,
    run_id=None,
    invocation_id: str = "inv-q",
) -> DelegatedExecutionInvocationBinding:
    ctx = _context(parent_execution_id=parent, run_id=run_id)
    return mint_delegated_execution_invocation_binding(
        context=ctx,
        operation=_operation(),
        payload_digest=_PAYLOAD_DIGEST,
        provider_invocation=_invocation(
            provider_id=provider_id,
            context=ctx,
            invocation_id=invocation_id,
        ),
    )


def _query_stack() -> tuple[
    DelegatedInvocationCorrelationService,
    DelegatedExecutionQueryService,
]:
    write_store, query_store = paired_in_memory_correlation_stores()
    correlation = DelegatedInvocationCorrelationService(write_store)
    query = DelegatedExecutionQueryService(query_store)
    return correlation, query


def _persist_many(
    correlation: DelegatedInvocationCorrelationService,
    count: int,
    *,
    parent: ExecutionId | None = None,
    provider_id: str = "query_fake",
    base_time: datetime = _T0,
) -> list[DelegatedExecutionInvocationBinding]:
    bindings: list[DelegatedExecutionInvocationBinding] = []
    for index in range(count):
        binding = _binding(
            provider_id=provider_id,
            parent=parent,
            invocation_id=f"inv-{index}",
        )
        correlation.persist_binding(
            binding,
            persisted_at=base_time + timedelta(seconds=index),
        )
        bindings.append(binding)
    return bindings


def test_s2c3_t1_list_first_page() -> None:
    correlation, query_service = _query_stack()
    _persist_many(correlation, 5)
    page = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=2),
    )
    assert len(page.items) == 2
    assert page.has_more is True
    assert page.next_cursor is not None
    times = [item.persisted_at for item in page.items]
    assert times[0] >= times[1]


def test_s2c3_t2_second_page_no_duplicates() -> None:
    correlation, query_service = _query_stack()
    bindings = _persist_many(correlation, 5)
    first = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=2),
    )
    second = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=2, cursor=first.next_cursor),
    )
    first_ids = {str(item.execution_id) for item in first.items}
    second_ids = {str(item.execution_id) for item in second.items}
    assert first_ids.isdisjoint(second_ids)
    assert len(first_ids | second_ids) == 4
    all_expected = {str(binding.execution_id) for binding in bindings}
    assert (first_ids | second_ids).issubset(all_expected)


def test_s2c3_t3_empty_result() -> None:
    _, query_service = _query_stack()
    page = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(
            tenant_id="tenant-delegated",
        )
    )
    assert page.items == ()
    assert page.next_cursor is None
    assert page.has_more is False


def test_s2c3_t4_page_limit_max_validation() -> None:
    with pytest.raises(ValidationError):
        DelegatedInvocationCorrelationQuery(
            tenant_id="tenant-delegated",
            page_size=MAX_DELEGATED_CORRELATION_QUERY_PAGE_SIZE + 1,
        )


def test_s2c3_t5_page_limit_zero_validation() -> None:
    with pytest.raises(ValidationError):
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=0)


def test_s2c3_t6_filter_parent_execution() -> None:
    correlation, query_service = _query_stack()
    parent = mint_execution_id()
    other_parent = mint_execution_id()
    _persist_many(correlation, 2, parent=parent)
    _persist_many(correlation, 3, parent=other_parent)
    page = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", parent_execution_id=parent, page_size=10),
    )
    assert len(page.items) == 2
    assert all(item.parent_execution_id == parent for item in page.items)


def test_s2c3_t7_filter_provider() -> None:
    correlation, query_service = _query_stack()
    _persist_many(correlation, 2, provider_id="alpha")
    _persist_many(correlation, 3, provider_id="beta")
    page = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", provider_id="alpha", page_size=10),
    )
    assert len(page.items) == 2
    assert all(item.provider_id == "alpha" for item in page.items)


def test_s2c3_t8_filter_time_window() -> None:
    correlation, query_service = _query_stack()
    _persist_many(correlation, 1, base_time=_T0)
    _persist_many(correlation, 1, base_time=_T0 + timedelta(hours=2))
    page = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(
            tenant_id="tenant-delegated",
            persisted_from=_T0 + timedelta(hours=1),
            persisted_to=_T0 + timedelta(hours=3),
            page_size=10,
        ),
    )
    assert len(page.items) == 1
    assert page.items[0].persisted_at == _T0 + timedelta(hours=2)


def test_s2c3_t9_combined_filters_and() -> None:
    correlation, query_service = _query_stack()
    parent = mint_execution_id()
    _persist_many(correlation, 2, parent=parent, provider_id="keep")
    _persist_many(correlation, 2, parent=parent, provider_id="drop")
    page = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(
            tenant_id="tenant-delegated",
            parent_execution_id=parent,
            provider_id="keep",
            page_size=10,
        ),
    )
    assert len(page.items) == 2


def test_s2c3_t10_deterministic_order_equal_persisted_at() -> None:
    correlation, query_service = _query_stack()
    same_time = _T0 + timedelta(minutes=5)
    bindings = []
    for index in range(3):
        binding = _binding(invocation_id=f"tie-{index}")
        correlation.persist_binding(binding, persisted_at=same_time)
        bindings.append(binding)
    page = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=10),
    )
    ids = [str(item.execution_id) for item in page.items]
    assert ids == sorted(ids, reverse=True)


def test_s2c3_t11_cursor_opaque() -> None:
    correlation, query_service = _query_stack()
    _persist_many(correlation, 4)
    first = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=2),
    )
    assert first.next_cursor is not None
    raw = base64.urlsafe_b64decode(first.next_cursor + "==")
    assert b"query_fake" not in raw


def test_s2c3_t12_cursor_invalid() -> None:
    _, query_service = _query_stack()
    with pytest.raises(DelegatedExecutionQueryInvalidCursorError) as exc:
        query_service.query_delegated_executions(
            DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", cursor="not-a-valid-cursor"),
        )
    assert str(exc.value) == DELEGATED_EXECUTION_QUERY_INVALID_CURSOR_MESSAGE


def test_s2c3_t13_corrupted_record_fail_closed() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    write = DocumentStoreDelegatedInvocationCorrelationStore(doc)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    correlation = DelegatedInvocationCorrelationService(write)
    binding = _binding()
    correlation.persist_binding(binding, persisted_at=_T0)
    doc.put(
        DocumentRecord(
            partition_key=_DOCUMENT_PARTITION,
            row_key="corrupt-row",
            data={
                "correlation": "not-json",
                "query_parent_execution_id": str(mint_execution_id()),
                "query_provider_id": "corrupt",
                "query_persisted_at": (_T0 + timedelta(hours=1)).isoformat(),
            },
        ),
    )
    service = DelegatedExecutionQueryService(query_store)
    with pytest.raises(DelegatedInvocationCorrelationIntegrityError):
        service.query_delegated_executions(
            DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=10)
        )


def test_s2c3_t14_storage_unavailable() -> None:
    class BrokenStore(DelegatedInvocationCorrelationQueryStore):
        @property
        def cursor_codec(self) -> DelegatedCorrelationQueryCursorCodec:
            return DelegatedCorrelationQueryCursorCodec(secret=_CURSOR_SECRET)

        def query_page(
            self,
            query: DelegatedInvocationCorrelationQuery,
        ) -> DelegatedInvocationCorrelationQueryStorePage:
            raise RuntimeError("mongo socket reset")

    service = DelegatedExecutionQueryService(BrokenStore())
    with pytest.raises(DelegatedInvocationCorrelationPersistenceError) as exc:
        service.query_delegated_executions(
            DelegatedInvocationCorrelationQuery(
                tenant_id="tenant-delegated",
            )
        )
    assert str(exc.value) == DELEGATED_INVOCATION_CORRELATION_PERSISTENCE_UNAVAILABLE_MESSAGE
    assert "mongo" not in str(exc.value)


@pytest.mark.asyncio
async def test_s2c3_t15_no_provider_calls() -> None:
    class ExplodingProvider(DelegatedExecutionProvider[EchoPayload, EchoResult]):
        @property
        def provider_id(self) -> str:
            return "query_fake"

        @property
        def provider_version(self) -> str:
            return "0.0.1"

        @property
        def capabilities(self):
            raise AssertionError("provider must not be invoked during query")

        async def execute(self, request: DelegatedExecutionRequest[EchoPayload]):
            raise AssertionError("provider execute must not run during query")

    correlation, query_service = _query_stack()
    _persist_many(correlation, 1)
    _ = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(
            tenant_id="tenant-delegated",
        )
    )
    _ = ExplodingProvider()


def test_s2c3_t16_no_correlation_writes() -> None:
    write_store, query_store = paired_in_memory_correlation_stores()
    correlation = DelegatedInvocationCorrelationService(write_store)
    bindings = _persist_many(correlation, 2)
    service = DelegatedExecutionQueryService(query_store)
    service.query_delegated_executions(DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=10))
    for binding in bindings:
        assert correlation.load_binding_by_execution_id(binding.execution_id, tenant_id="tenant-delegated") == binding


def test_s2c3_t17_query_store_pluginability() -> None:
    class StaticQueryStore(DelegatedInvocationCorrelationQueryStore):
        @property
        def cursor_codec(self) -> DelegatedCorrelationQueryCursorCodec:
            return DelegatedCorrelationQueryCursorCodec(secret=_CURSOR_SECRET)

        def query_page(
            self,
            query: DelegatedInvocationCorrelationQuery,
        ) -> DelegatedInvocationCorrelationQueryStorePage:
            return DelegatedInvocationCorrelationQueryStorePage(records=(), has_more=False)

    page = DelegatedExecutionQueryService(StaticQueryStore()).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(
            tenant_id="tenant-delegated",
        ),
    )
    assert page.items == ()


def test_s2c3_t18_no_concrete_db_import_in_service() -> None:
    source = _QUERY_SERVICE_MODULE.read_text(encoding="utf-8")
    forbidden = ("mongodb", "cassandra", "dynamodb", "pymongo", "InMemoryDocumentStore")
    for token in forbidden:
        assert token not in source


def test_s2c3_t19_no_reflection() -> None:
    tree = ast.parse(_QUERY_SERVICE_MODULE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"getattr", "hasattr", "setattr"}


def test_s2c3_t20_no_global_cursor_registry() -> None:
    source = _QUERY_SERVICE_MODULE.read_text(encoding="utf-8")
    assert "cursor_registry" not in source.lower()


def test_s2c3_t21_no_any_abi() -> None:
    source = _QUERY_CONTRACT.read_text(encoding="utf-8")
    assert "Any" not in source
    assert "dict[str, Any]" not in source


def test_s2c3_t22_s2c1_regression_exact_lookup() -> None:
    store = InMemoryDelegatedInvocationCorrelationStore()
    correlation = DelegatedInvocationCorrelationService(store)
    binding = _binding()
    correlation.persist_binding(binding, persisted_at=_T0)
    loaded = correlation.load_binding_by_execution_id(binding.execution_id, tenant_id="tenant-delegated")
    assert loaded == binding


@pytest.mark.asyncio
async def test_s2c3_t23_s2c2_regression_status_lookup() -> None:
    from intergrax.contracts.delegated_execution_status import (
        DelegatedExecutionProviderPhysicalStatus,
        DelegatedExecutionStatusOutcomeCategory,
    )
    from intergrax.runtime.execution.delegated_execution.provider_resolver import (
        MappingDelegatedExecutionProviderResolver,
    )

    class MinimalStatusProvider(DelegatedExecutionStatusProvider):
        @property
        def provider_id(self) -> str:
            return "query_fake"

        @property
        def capabilities(self):
            from intergrax.contracts.delegated_execution_provider import (
                DelegatedExecutionCapabilities,
            )

            return DelegatedExecutionCapabilities(
                provider_id="query_fake",
                supports_cancel=False,
                supports_status_read=True,
            )

        async def read_delegated_execution_status(self, request):
            from intergrax.contracts.delegated_execution_status import (
                DelegatedExecutionProviderStatusObservation,
            )

            inv = request.provider_invocation
            return DelegatedExecutionProviderStatusObservation(
                physical_status=DelegatedExecutionProviderPhysicalStatus.RUNNING,
                provider_id=self.provider_id,
                invocation_id=inv.invocation_id,
                provider_request_id=inv.provider_request_id,
                provider_operation_id=inv.provider_operation_id,
            )

    write_store, _ = paired_in_memory_correlation_stores()
    correlation = DelegatedInvocationCorrelationService(write_store)
    binding = _binding()
    correlation.persist_binding(binding, persisted_at=_T0)
    status = DelegatedExecutionStatusReadService(
        correlation,
        MappingDelegatedExecutionProviderResolver(
            {MinimalStatusProvider().provider_id: MinimalStatusProvider()},
        ),
        clock=lambda: _T0,
    )
    outcome = await status.read_status_by_execution_id(binding.execution_id, tenant_id="tenant-delegated")
    assert outcome.category is DelegatedExecutionStatusOutcomeCategory.AVAILABLE


def test_s2c3_t24_restart_like_durable_query() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    write = DocumentStoreDelegatedInvocationCorrelationStore(doc)
    query_a = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    correlation = DelegatedInvocationCorrelationService(write)
    binding = _binding()
    correlation.persist_binding(binding, persisted_at=_T0)
    page_a = DelegatedExecutionQueryService(query_a).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=10),
    )
    query_b = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    page_b = DelegatedExecutionQueryService(query_b).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=10),
    )
    assert len(page_a.items) == 1
    assert page_a.items[0].execution_id == binding.execution_id
    assert page_b.items[0].execution_id == binding.execution_id


def test_s2c3_t26_query_view_has_no_physical_status() -> None:
    assert "physical_status" not in DelegatedExecutionCorrelationView.model_fields


def test_s2c3_time_window_validation() -> None:
    with pytest.raises(ValidationError):
        DelegatedInvocationCorrelationQuery(
            tenant_id="tenant-delegated",
            persisted_from=_T0 + timedelta(hours=2),
            persisted_to=_T0,
        )


def test_s2c3_default_page_size_matches_canonical() -> None:
    query = DelegatedInvocationCorrelationQuery(
        tenant_id="tenant-delegated",
    )
    assert query.page_size == DEFAULT_DELEGATED_CORRELATION_QUERY_PAGE_SIZE


def test_s2c3_architecture_gate_no_nexus() -> None:
    tree = ast.parse(_QUERY_SERVICE_MODULE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "runtime.nexus" not in node.module


class _InstrumentedDocumentStore(InMemoryDocumentStore):
    def __init__(self, *, cursor_secret: bytes) -> None:
        super().__init__(cursor_secret=cursor_secret)
        self.query_call_count = 0
        self.query_cursors_used: list[str | None] = []
        self.last_query_limit: int | None = None

    def query(self, partition_key: str, **kwargs):
        self.query_call_count += 1
        self.query_cursors_used.append(kwargs.get("cursor"))
        self.last_query_limit = kwargs.get("limit")
        return super().query(partition_key, **kwargs)


class _BackfillInstrumentedStore(_InstrumentedDocumentStore):
    def __init__(self, *, cursor_secret: bytes) -> None:
        super().__init__(cursor_secret=cursor_secret)
        self.scanned_row_keys_by_call: list[frozenset[str]] = []

    def query(self, partition_key: str, **kwargs):
        page = super().query(partition_key, **kwargs)
        self.scanned_row_keys_by_call.append(
            frozenset(document.row_key for document in page.documents),
        )
        return page


def _put_legacy_correlation(
    doc: InMemoryDocumentStore,
    *,
    binding: DelegatedExecutionInvocationBinding,
    persisted_at: datetime = _T0,
    ttl_seconds: int | None = None,
    extra_data: dict[str, str] | None = None,
) -> str:
    record = DelegatedInvocationCorrelationRecord(binding=binding, persisted_at=persisted_at)
    correlation_text = encode_correlation_record(record).decode("utf-8")
    data: dict[str, object] = {"correlation": correlation_text}
    if extra_data:
        data.update(extra_data)
    doc.put(
        DocumentRecord(
            partition_key=_DOCUMENT_PARTITION,
            row_key=str(binding.execution_id),
            data=data,
            ttl_seconds=ttl_seconds,
        ),
    )
    return correlation_text


def _backfill_all_pages(
    doc: ConditionalDocumentStore,
    *,
    scan_limit: int = 100,
) -> DelegatedCorrelationQueryIndexBackfillPage:
    cursor: str | None = None
    last = DelegatedCorrelationQueryIndexBackfillPage(
        scanned_count=0,
        updated_count=0,
        next_cursor=None,
    )
    while True:
        last = backfill_correlation_document_query_index(
            doc,
            request=DelegatedCorrelationQueryIndexBackfillRequest(
                scan_limit=scan_limit,
                cursor=cursor,
            ),
        )
        cursor = last.next_cursor
        if not last.has_more:
            return last


def _seed_document_store(
    doc: InMemoryDocumentStore,
    *,
    count: int,
    provider_id: str = "rare_provider",
    parent: ExecutionId | None = None,
    base_time: datetime = _T0,
) -> None:
    write = DocumentStoreDelegatedInvocationCorrelationStore(doc)
    correlation = DelegatedInvocationCorrelationService(write)
    for index in range(count):
        binding = _binding(
            provider_id=provider_id,
            parent=parent,
            invocation_id=f"seed-{index}",
        )
        correlation.persist_binding(
            binding,
            persisted_at=base_time + timedelta(seconds=index),
        )


def test_c1_t1_rare_filter_bounded_backend_scan() -> None:
    doc = _InstrumentedDocumentStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=200, provider_id="common")
    _seed_document_store(
        doc,
        count=1,
        provider_id="needle",
        base_time=_T0 + timedelta(days=1),
    )
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    service = DelegatedExecutionQueryService(query_store)
    page = service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", provider_id="needle", page_size=100),
    )
    assert len(page.items) == 1
    assert doc.query_call_count == 1
    assert doc.last_query_limit == delegated_correlation_backend_scan_limit(100)


def test_c1_t2_short_page_when_scan_budget_exhausted() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    write = DocumentStoreDelegatedInvocationCorrelationStore(doc)
    correlation = DelegatedInvocationCorrelationService(write)
    for index in range(87):
        binding = _binding(provider_id="drop", invocation_id=f"drop-a-{index}")
        correlation.persist_binding(
            binding,
            persisted_at=_T0 + timedelta(hours=1, seconds=index),
        )
    for index in range(13):
        binding = _binding(provider_id="keep", invocation_id=f"keep-{index}")
        correlation.persist_binding(
            binding,
            persisted_at=_T0 + timedelta(hours=2, seconds=index),
        )
    for index in range(40):
        binding = _binding(provider_id="drop", invocation_id=f"drop-b-{index}")
        correlation.persist_binding(binding, persisted_at=_T0 + timedelta(seconds=index))
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    service = DelegatedExecutionQueryService(query_store)
    page = service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", provider_id="keep", page_size=100),
    )
    assert len(page.items) == 13
    assert page.has_more is True
    assert page.next_cursor is not None


def test_c1_t3_next_page_resumes_backend_cursor() -> None:
    doc = _InstrumentedDocumentStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=250)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    service = DelegatedExecutionQueryService(query_store)
    first = service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=100),
    )
    assert first.has_more is True
    service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=100, cursor=first.next_cursor),
    )
    assert doc.query_call_count == 2
    assert doc.query_cursors_used[1] is not None
    assert doc.query_cursors_used[1] != doc.query_cursors_used[0]


def test_c1_t4_no_rescan_of_previous_backend_pages() -> None:
    doc = _InstrumentedDocumentStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=180)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    service = DelegatedExecutionQueryService(query_store)
    first = service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=100),
    )
    service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=100, cursor=first.next_cursor),
    )
    assert doc.query_cursors_used[0] is None
    assert doc.query_cursors_used[1] is not None
    assert doc.query_cursors_used[1] != doc.query_cursors_used[0]


def test_c1_t7_cursor_query_binding_rejects_filter_change() -> None:
    correlation, query_service = _query_stack()
    _persist_many(correlation, 4)
    first = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=2),
    )
    with pytest.raises(DelegatedExecutionQueryInvalidCursorError):
        query_service.query_delegated_executions(
            DelegatedInvocationCorrelationQuery(
                tenant_id="tenant-delegated",
                page_size=2,
                cursor=first.next_cursor,
                provider_id="other",
            ),
        )


def test_c1_t8_cursor_tampering_rejected() -> None:
    correlation, query_service = _query_stack()
    _persist_many(correlation, 3)
    first = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=1),
    )
    tampered = f"{first.next_cursor}invalid"
    with pytest.raises(DelegatedExecutionQueryInvalidCursorError):
        query_service.query_delegated_executions(
            DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=1, cursor=tampered),
        )


def test_c1_t9_cursor_backend_continuation_roundtrip() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=150)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    service = DelegatedExecutionQueryService(query_store)
    first = service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=50),
    )
    second = service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=50, cursor=first.next_cursor),
    )
    first_ids = {str(item.execution_id) for item in first.items}
    second_ids = {str(item.execution_id) for item in second.items}
    assert first_ids.isdisjoint(second_ids)


def test_c1_t11_legacy_record_exact_lookup() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    write = DocumentStoreDelegatedInvocationCorrelationStore(doc)
    correlation = DelegatedInvocationCorrelationService(write)
    binding = _binding()
    correlation.persist_binding(binding, persisted_at=_T0)
    loaded = correlation.load_binding_by_execution_id(binding.execution_id, tenant_id="tenant-delegated")
    assert loaded == binding


def test_c1_t12_legacy_record_query_discoverability() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    binding = _binding()
    record = DelegatedInvocationCorrelationRecord(
        binding=binding,
        persisted_at=_T0,
    )
    doc.put(
        DocumentRecord(
            partition_key=_DOCUMENT_PARTITION,
            row_key=str(binding.execution_id),
            data={"correlation": encode_correlation_record(record).decode("utf-8")},
        ),
    )
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    page = DelegatedExecutionQueryService(query_store).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(
            tenant_id="tenant-delegated",
            parent_execution_id=binding.parent_execution_id,
            page_size=10,
        ),
    )
    assert len(page.items) == 1
    assert page.items[0].execution_id == binding.execution_id


def test_c1_t14_mixed_legacy_and_indexed_dataset() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    write = DocumentStoreDelegatedInvocationCorrelationStore(doc)
    correlation = DelegatedInvocationCorrelationService(write)
    indexed = _binding(invocation_id="indexed")
    correlation.persist_binding(indexed, persisted_at=_T0)
    legacy_binding = _binding(invocation_id="legacy")
    legacy_record = DelegatedInvocationCorrelationRecord(
        binding=legacy_binding,
        persisted_at=_T0 + timedelta(seconds=1),
    )
    doc.put(
        DocumentRecord(
            partition_key=_DOCUMENT_PARTITION,
            row_key=str(legacy_binding.execution_id),
            data={"correlation": encode_correlation_record(legacy_record).decode("utf-8")},
        ),
    )
    _backfill_all_pages(doc, scan_limit=10)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    page = DelegatedExecutionQueryService(query_store).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=10),
    )
    assert len(page.items) == 2


def test_c1_t15_run_id_filter_bounded() -> None:
    doc = _InstrumentedDocumentStore(cursor_secret=_CURSOR_SECRET)
    write = DocumentStoreDelegatedInvocationCorrelationStore(doc)
    correlation = DelegatedInvocationCorrelationService(write)
    target_run = mint_run_id()
    for index in range(30):
        binding = _binding(run_id=target_run if index == 29 else None, invocation_id=f"r-{index}")
        correlation.persist_binding(binding, persisted_at=_T0 + timedelta(seconds=index))
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(
        doc,
        cursor_secret=_CURSOR_SECRET,
    )
    page = DelegatedExecutionQueryService(query_store).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", run_id=target_run, page_size=30),
    )
    assert len(page.items) == 1
    assert doc.query_call_count == 1


def test_c1_backfill_restores_query_index() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    binding = _binding()
    record = DelegatedInvocationCorrelationRecord(binding=binding, persisted_at=_T0)
    doc.put(
        DocumentRecord(
            partition_key=_DOCUMENT_PARTITION,
            row_key=str(binding.execution_id),
            data={"correlation": encode_correlation_record(record).decode("utf-8")},
        ),
    )
    page = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
    )
    assert page.updated_count == 1
    stored = doc.get(_DOCUMENT_PARTITION, str(binding.execution_id))
    assert stored is not None
    assert "query_run_id" in stored.data


def test_c2_t1_hard_scan_bound_on_already_migrated() -> None:
    doc = _BackfillInstrumentedStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=10_000)
    page = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=100),
    )
    assert doc.query_call_count == 1
    assert doc.last_query_limit == 100
    assert page.scanned_count <= 100
    assert page.scanned_count == 100


def test_c2_t2_zero_update_page_still_has_more() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=250)
    page = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=100),
    )
    assert page.scanned_count == 100
    assert page.updated_count == 0
    assert page.has_more is True
    assert page.next_cursor is not None


def test_c2_t3_resume_page_two_uses_backend_cursor() -> None:
    doc = _BackfillInstrumentedStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=250)
    first = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=100),
    )
    second = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(
            scan_limit=100,
            cursor=first.next_cursor,
        ),
    )
    assert doc.query_cursors_used[0] is None
    assert doc.query_cursors_used[1] == first.next_cursor
    assert second.scanned_count == 100


def test_c2_t4_no_rescan_between_pages() -> None:
    doc = _BackfillInstrumentedStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=250)
    first = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=100),
    )
    second = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(
            scan_limit=100,
            cursor=first.next_cursor,
        ),
    )
    assert doc.scanned_row_keys_by_call[0].isdisjoint(doc.scanned_row_keys_by_call[1])
    assert first.scanned_count == 100
    assert second.scanned_count == 100


def test_c2_t5_mixed_page_counts() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=60)
    for index in range(40):
        _put_legacy_correlation(
            doc,
            binding=_binding(invocation_id=f"legacy-{index}"),
            persisted_at=_T0 + timedelta(days=1, seconds=index),
        )
    page = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=100),
    )
    assert page.scanned_count == 100
    assert page.updated_count == 40


def test_c2_t6_all_legacy_page() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    for index in range(100):
        _put_legacy_correlation(
            doc,
            binding=_binding(invocation_id=f"only-legacy-{index}"),
            persisted_at=_T0 + timedelta(seconds=index),
        )
    page = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=100),
    )
    assert page.scanned_count == 100
    assert page.updated_count == 100


def test_c2_t7_last_page_has_more_false() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=50)
    page = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=100),
    )
    assert page.scanned_count == 50
    assert page.has_more is False
    assert page.next_cursor is None


def test_c2_t8_invalid_scan_limit_zero() -> None:
    with pytest.raises(ValueError):
        DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=0)


def test_c2_t9_invalid_scan_limit_over_max() -> None:
    with pytest.raises(ValueError):
        DelegatedCorrelationQueryIndexBackfillRequest(
            scan_limit=MAX_DELEGATED_CORRELATION_QUERY_PAGE_SIZE + 1,
        )


def test_c2_t10_bool_scan_limit_rejected() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    with pytest.raises(TypeError):
        backfill_correlation_document_query_index(doc, scan_limit=True)


def test_c2_t11_idempotent_second_full_pass() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    for index in range(120):
        _put_legacy_correlation(
            doc,
            binding=_binding(invocation_id=f"idempotent-{index}"),
            persisted_at=_T0 + timedelta(seconds=index),
        )
    _backfill_all_pages(doc, scan_limit=50)
    cursor: str | None = None
    total_updated = 0
    while True:
        page = backfill_correlation_document_query_index(
            doc,
            request=DelegatedCorrelationQueryIndexBackfillRequest(
                scan_limit=50,
                cursor=cursor,
            ),
        )
        total_updated += page.updated_count
        cursor = page.next_cursor
        if not page.has_more:
            break
    assert total_updated == 0


def test_c2_t12_correlation_bytes_preserved() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    binding = _binding(invocation_id="preserve-correlation")
    before = _put_legacy_correlation(doc, binding=binding)
    backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
    )
    stored = doc.get(_DOCUMENT_PARTITION, str(binding.execution_id))
    assert stored is not None
    assert stored.data["correlation"] == before


def test_c2_t13_ttl_preserved() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    binding = _binding(invocation_id="preserve-ttl")
    _put_legacy_correlation(doc, binding=binding, ttl_seconds=7200)
    backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
    )
    stored = doc.get(_DOCUMENT_PARTITION, str(binding.execution_id))
    assert stored is not None
    assert stored.ttl_seconds == 7200


def test_c2_t14_other_metadata_preserved() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    binding = _binding(invocation_id="preserve-meta")
    _put_legacy_correlation(
        doc,
        binding=binding,
        extra_data={"custom_meta": "keep-me"},
    )
    backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
    )
    stored = doc.get(_DOCUMENT_PARTITION, str(binding.execution_id))
    assert stored is not None
    assert stored.data["custom_meta"] == "keep-me"


def test_c2_t15_cas_conflict_does_not_increment_updated() -> None:
    class _CasRejectStore(InMemoryDocumentStore):
        def replace_if_match(self, expected, replacement):
            return False

    doc = _CasRejectStore(cursor_secret=_CURSOR_SECRET)
    _put_legacy_correlation(doc, binding=_binding(invocation_id="cas"))
    page = backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
    )
    assert page.scanned_count == 1
    assert page.updated_count == 0


def test_c2_t16_corrupted_record_fail_closed() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    doc.put(
        DocumentRecord(
            partition_key=_DOCUMENT_PARTITION,
            row_key="corrupt-backfill",
            data={"correlation": "not-json"},
        ),
    )
    with pytest.raises(DelegatedInvocationCorrelationIntegrityError):
        backfill_correlation_document_query_index(
            doc,
            request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
        )


def test_c2_t17_query_failure_stable_message() -> None:
    class _BrokenQueryStore(InMemoryDocumentStore):
        def query(self, partition_key: str, **kwargs):
            raise RuntimeError("vendor socket reset")

    doc = _BrokenQueryStore(cursor_secret=_CURSOR_SECRET)
    with pytest.raises(DelegatedInvocationCorrelationPersistenceError) as exc:
        backfill_correlation_document_query_index(
            doc,
            request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
        )
    assert str(exc.value) == DELEGATED_INVOCATION_CORRELATION_PERSISTENCE_UNAVAILABLE_MESSAGE
    assert "vendor" not in str(exc.value)


def test_c2_t18_replace_failure_stable_message() -> None:
    class _BrokenReplaceStore(InMemoryDocumentStore):
        def replace_if_match(self, expected, replacement):
            raise RuntimeError("disk full")

    doc = _BrokenReplaceStore(cursor_secret=_CURSOR_SECRET)
    _put_legacy_correlation(doc, binding=_binding(invocation_id="replace-fail"))
    with pytest.raises(DelegatedInvocationCorrelationPersistenceError) as exc:
        backfill_correlation_document_query_index(
            doc,
            request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
        )
    assert str(exc.value) == DELEGATED_INVOCATION_CORRELATION_PERSISTENCE_UNAVAILABLE_MESSAGE
    assert "disk" not in str(exc.value)


def test_c2_t19_query_path_does_not_call_backfill() -> None:
    source = _QUERY_SERVICE_MODULE.read_text(encoding="utf-8")
    assert "backfill_correlation_document_query_index" not in source


def test_c2_t20_no_global_migration_state() -> None:
    source = _CORRELATION_PERSISTENCE_MODULE.read_text(encoding="utf-8")
    assert "migration_registry" not in source.lower()
    assert "cursor_registry" not in source.lower()


def test_c2_t21_backfill_no_reflection() -> None:
    tree = ast.parse(_CORRELATION_PERSISTENCE_MODULE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"getattr", "hasattr", "setattr"}


def test_c2_t22_backfill_contract_no_any_abi() -> None:
    source = _BACKFILL_CONTRACT.read_text(encoding="utf-8")
    assert "Any" not in source
    assert "dict[str, Any]" not in source


def test_c2_t23_custom_backfill_port() -> None:
    class Adapter(DelegatedCorrelationQueryIndexBackfillPort):
        def __init__(self, store: ConditionalDocumentStore) -> None:
            self._store = store

        def backfill_correlation_query_index_page(
            self,
            request: DelegatedCorrelationQueryIndexBackfillRequest,
        ) -> DelegatedCorrelationQueryIndexBackfillPage:
            return backfill_correlation_document_query_index(self._store, request=request)

    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    _put_legacy_correlation(doc, binding=_binding(invocation_id="port"))
    adapter = Adapter(doc)
    page = adapter.backfill_correlation_query_index_page(
        DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
    )
    assert page.updated_count == 1


def test_c2_t24_max_one_backend_page_per_call() -> None:
    assert MAX_DELEGATED_CORRELATION_BACKEND_PAGES_PER_BACKFILL_CALL == 1
    doc = _InstrumentedDocumentStore(cursor_secret=_CURSOR_SECRET)
    _seed_document_store(doc, count=500)
    backfill_correlation_document_query_index(
        doc,
        request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=100),
    )
    assert doc.query_call_count == 1


def _binding_of_tenant(tenant_id: str, *, suffix: str = "") -> DelegatedExecutionInvocationBinding:
    binding = _binding(invocation_id=f"inv-{tenant_id}{suffix}")
    return binding.model_copy(
        update={"provider_invocation": binding.provider_invocation.model_copy(update={"tenant_id": tenant_id})},
    )


def test_afs_w3_18_query_never_returns_another_tenants_correlation() -> None:
    """AFS-W3-18 / FRZ-TEN-10: list reads are tenant-scoped (in-memory adapter)."""
    correlation, query_service = _query_stack()
    own = _binding_of_tenant("tenant-delegated")
    foreign = _binding_of_tenant("tenant-other")
    correlation.persist_binding(own, persisted_at=_T0)
    correlation.persist_binding(foreign, persisted_at=_T0)

    own_page = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated")
    )
    other_page = query_service.query_delegated_executions(DelegatedInvocationCorrelationQuery(tenant_id="tenant-other"))
    empty_page = query_service.query_delegated_executions(DelegatedInvocationCorrelationQuery(tenant_id="tenant-none"))

    assert [str(item.execution_id) for item in own_page.items] == [str(own.execution_id)]
    assert [str(item.execution_id) for item in other_page.items] == [str(foreign.execution_id)]
    assert empty_page.items == ()


def test_afs_w3_18_query_requires_a_tenant() -> None:
    with pytest.raises(ValueError):
        DelegatedInvocationCorrelationQuery.model_validate({})
    with pytest.raises(ValueError):
        DelegatedInvocationCorrelationQuery(tenant_id="   ")


def test_afs_w3_18_document_store_reads_are_tenant_scoped() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    write = DocumentStoreDelegatedInvocationCorrelationStore(doc)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(doc, cursor_secret=_CURSOR_SECRET)
    correlation = DelegatedInvocationCorrelationService(write)
    own = _binding_of_tenant("tenant-delegated")
    foreign = _binding_of_tenant("tenant-other")
    correlation.persist_binding(own, persisted_at=_T0)
    correlation.persist_binding(foreign, persisted_at=_T0)

    assert write.get_by_execution_id(own.execution_id, tenant_id="tenant-delegated") is not None
    assert write.get_by_execution_id(own.execution_id, tenant_id="tenant-other") is None
    with pytest.raises(DelegatedInvocationCorrelationNotFoundError):
        correlation.load_binding_by_execution_id(foreign.execution_id, tenant_id="tenant-delegated")
    page = DelegatedExecutionQueryService(query_store).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-other"),
    )
    assert [str(item.execution_id) for item in page.items] == [str(foreign.execution_id)]


def test_afs_w3_18_cursor_is_bound_to_its_tenant() -> None:
    """A cursor issued for one tenant is rejected for a query of another tenant (FRZ-TEN-10)."""
    correlation, query_service = _query_stack()
    _persist_many(correlation, 3)
    for index in range(3):
        correlation.persist_binding(_binding_of_tenant("tenant-other", suffix=f"-{index}"), persisted_at=_T0)
    first = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=1),
    )
    assert first.next_cursor is not None

    with pytest.raises(DelegatedExecutionQueryInvalidCursorError):
        query_service.query_delegated_executions(
            DelegatedInvocationCorrelationQuery(tenant_id="tenant-other", page_size=1, cursor=first.next_cursor),
        )
    same_tenant = query_service.query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated", page_size=1, cursor=first.next_cursor),
    )
    assert len(same_tenant.items) == 1


def _corrupt_correlation_payload(doc: InMemoryDocumentStore, execution_id: ExecutionId) -> None:
    row_key = str(execution_id)
    current = doc.get(_DOCUMENT_PARTITION, row_key)
    assert current is not None
    doc.put(
        DocumentRecord(
            partition_key=_DOCUMENT_PARTITION,
            row_key=row_key,
            data={**dict(current.data), "correlation": "not-json"},
        ),
    )


def _tenant_scoped_corruption_stack() -> tuple[
    InMemoryDocumentStore,
    DelegatedExecutionQueryService,
    DelegatedExecutionInvocationBinding,
    DelegatedExecutionInvocationBinding,
]:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    write = DocumentStoreDelegatedInvocationCorrelationStore(doc)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(doc, cursor_secret=_CURSOR_SECRET)
    correlation = DelegatedInvocationCorrelationService(write)
    own = _binding_of_tenant("tenant-delegated")
    foreign = _binding_of_tenant("tenant-other")
    correlation.persist_binding(own, persisted_at=_T0)
    correlation.persist_binding(foreign, persisted_at=_T0 + timedelta(seconds=1))
    return doc, DelegatedExecutionQueryService(query_store), own, foreign


def test_ecs_s5_42_p26_f6_foreign_tenant_corrupt_row_does_not_break_other_tenant_page() -> None:
    doc, service, own, foreign = _tenant_scoped_corruption_stack()
    _corrupt_correlation_payload(doc, foreign.execution_id)

    page = service.query_delegated_executions(DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated"))

    assert [str(item.execution_id) for item in page.items] == [str(own.execution_id)]


def test_ecs_s5_42_p26_f6_same_tenant_corrupt_row_still_fails_closed() -> None:
    doc, service, _own, foreign = _tenant_scoped_corruption_stack()
    _corrupt_correlation_payload(doc, foreign.execution_id)

    with pytest.raises(DelegatedInvocationCorrelationIntegrityError):
        service.query_delegated_executions(DelegatedInvocationCorrelationQuery(tenant_id="tenant-other"))


def test_ecs_s5_42_p26_f6_legacy_row_without_tenant_field_is_decoded_and_filtered() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(doc, cursor_secret=_CURSOR_SECRET)
    foreign = _binding_of_tenant("tenant-other")
    _put_legacy_correlation(doc, binding=foreign)
    page = DelegatedExecutionQueryService(query_store).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-other"),
    )
    assert [str(item.execution_id) for item in page.items] == [str(foreign.execution_id)]
    empty = DelegatedExecutionQueryService(query_store).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated"),
    )
    assert empty.items == ()


def _put_corrupt_legacy_of_tenant(doc: InMemoryDocumentStore, *, tenant_id: str) -> str:
    """Legacy row (no index fields) whose payload is valid JSON but fails schema validation."""
    binding = _binding_of_tenant(tenant_id, suffix="-corrupt")
    text = _put_legacy_correlation(doc, binding=binding)
    payload = json.loads(text)
    del payload["persisted_at"]
    doc.put(
        DocumentRecord(
            partition_key=_DOCUMENT_PARTITION,
            row_key=str(binding.execution_id),
            data={"correlation": json.dumps(payload)},
        ),
    )
    return str(binding.execution_id)


def test_ecs_s5_42_p28_f6_corrupt_legacy_row_of_another_tenant_does_not_break_the_page() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(doc, cursor_secret=_CURSOR_SECRET)
    own = _binding_of_tenant("tenant-delegated")
    _put_legacy_correlation(doc, binding=own)
    foreign_key = _put_corrupt_legacy_of_tenant(doc, tenant_id="tenant-other")

    page = DelegatedExecutionQueryService(query_store).query_delegated_executions(
        DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated"),
    )

    assert [str(item.execution_id) for item in page.items] == [str(own.execution_id)]
    assert foreign_key not in {str(item.execution_id) for item in page.items}


def test_ecs_s5_42_p28_f6_corrupt_legacy_row_of_same_tenant_still_fails_closed() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    query_store = DocumentStoreDelegatedInvocationCorrelationQueryStore(doc, cursor_secret=_CURSOR_SECRET)
    _put_corrupt_legacy_of_tenant(doc, tenant_id="tenant-delegated")
    with pytest.raises(DelegatedInvocationCorrelationIntegrityError):
        DelegatedExecutionQueryService(query_store).query_delegated_executions(
            DelegatedInvocationCorrelationQuery(tenant_id="tenant-delegated"),
        )


def test_ecs_s5_42_p28_f6_backfill_processes_rows_after_a_corrupt_row_and_reports_it() -> None:
    doc = InMemoryDocumentStore(cursor_secret=_CURSOR_SECRET)
    good_before = _binding(invocation_id="good-a")
    good_after = _binding(invocation_id="good-z")
    _put_legacy_correlation(doc, binding=good_before)
    _put_legacy_correlation(doc, binding=good_after)
    doc.put(
        DocumentRecord(
            partition_key=_DOCUMENT_PARTITION,
            row_key="000-corrupt",
            data={"correlation": "not-json"},
        ),
    )

    with pytest.raises(DelegatedCorrelationBackfillCorruptRowsError) as exc:
        backfill_correlation_document_query_index(
            doc,
            request=DelegatedCorrelationQueryIndexBackfillRequest(scan_limit=10),
        )

    assert exc.value.corrupt_row_keys == ("000-corrupt",)
    assert exc.value.scanned_count == 3
    assert exc.value.updated_count == 2
    assert exc.value.next_cursor is None
    assert isinstance(exc.value, DelegatedInvocationCorrelationIntegrityError)
    for binding in (good_before, good_after):
        stored = doc.get(_DOCUMENT_PARTITION, str(binding.execution_id))
        assert stored is not None and "query_tenant_id" in stored.data
    untouched = doc.get(_DOCUMENT_PARTITION, "000-corrupt")
    assert untouched is not None and untouched.data == {"correlation": "not-json"}
