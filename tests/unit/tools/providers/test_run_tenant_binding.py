# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""IIS HW-F: catalog handlers take the tenant and user from the run, never from the model."""

from __future__ import annotations

from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.memory.contracts.memory_control import MemoryControlAccessDenied
from intergrax.runtime.architecture.online_evaluation_registry import (
    InMemoryOnlineEvaluationRegistry,
    TenantScopedOnlineEvaluationRegistry,
)
from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import RunTenantRefusedError
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.cost import handlers as cost_handlers
from intergrax.tools.providers.cost import service as cost_service
from intergrax.tools.providers.cost.contracts import CostGetRunBudgetInput
from intergrax.tools.providers.eval import handlers as eval_handlers
from intergrax.tools.providers.eval import service as eval_service
from intergrax.tools.providers.eval.contracts import EvalListObservationsInput, EvalRecordObservationInput
from intergrax.tools.providers.memory import handlers as memory_handlers
from intergrax.tools.providers.memory import service as memory_service
from intergrax.tools.providers.memory.contracts import MemorySemanticSearchInput
from intergrax.tools.providers.message_bus import handlers as bus_handlers
from intergrax.tools.providers.message_bus import service as bus_service
from intergrax.tools.providers.message_bus.contracts import (
    MessageBusCancelInput,
    MessageBusGetResultInput,
    MessageBusGetStatusInput,
    MessageBusListTasksInput,
    MessageBusPurgeCompletedInput,
)
from intergrax.tools.providers.notify import handlers as notify_handlers
from intergrax.tools.providers.notify import service as notify_service
from intergrax.tools.providers.notify.contracts import (
    NotifyBatchMessageInput,
    NotifyCancelScheduledInput,
    NotifyDispatchDueInput,
    NotifyListScheduledInput,
    NotifyScheduleInput,
    NotifySendBatchInput,
    NotifySendInput,
)
from intergrax.tools.providers.platform import handlers as platform_handlers
from intergrax.tools.providers.platform import service as platform_service
from intergrax.tools.providers.platform.contracts import PlatformEvaluateFeatureFlagInput
from intergrax.tools.providers.rag import (
    graph_maintenance_handler,
    graph_maintenance_service,
    index_lifecycle_handler,
    index_lifecycle_service,
    ingest_handler,
    ingest_job_handler,
    ingest_job_service,
    ingest_service,
    preview_handler,
    preview_service,
)
from intergrax.tools.providers.rag import handler as retrieve_handler
from intergrax.tools.providers.rag import service as retrieve_service
from intergrax.tools.providers.rag.contracts import RagRetrieveInput
from intergrax.tools.providers.rag.graph_maintenance_contracts import RagScheduleGraphMaintenanceJobInput
from intergrax.tools.providers.rag.index_lifecycle_contracts import (
    RagPurgeCollectionInput,
    RagSearchByMetadataInput,
)
from intergrax.tools.providers.rag.ingest_contracts import RagIngestInput, RagScheduleIngestJobInput
from intergrax.tools.providers.rag.run_tenant import bind_idempotency_key_to_tenant
from intergrax.tools.providers.storage.service import TenantScopeRequiredError
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel

pytestmark = pytest.mark.unit

_RUN_TENANT = "t1"
_RUN_USER = "u1"


def _ctx(**overrides: Any) -> ToolWiringContext:
    wiring: dict[str, Any] = {
        "extras": {"request_identity": RequestIdentity(tenant_id=_RUN_TENANT, user_id=_RUN_USER)},
    }
    wiring.update(overrides)
    return ToolWiringContext(**wiring)


def _execute(
    handler_cls: type[ServiceToolHandler],
    params: BaseModel,
    *,
    ctx: ToolWiringContext | None = None,
    run_tenant_id: str | None = _RUN_TENANT,
) -> Any:
    request = ToolExecutionRequest(
        run_id="run-1",
        step_id="step-1",
        tool_id="tool",
        input=params,
        run_tenant_id=run_tenant_id,
    )
    return handler_cls(ctx or _ctx()).execute(request)


# (handler, service module, in-process port the handler must not reach unbound, input for a given tenant)
_CASES: list[tuple[type[ServiceToolHandler], ModuleType, str, Any]] = [
    (
        bus_handlers.MessageBusGetStatusHandler,
        bus_service,
        "message_bus_get_status",
        lambda t: MessageBusGetStatusInput(task_id="k", provider="p", tenant_id=t),
    ),
    (
        bus_handlers.MessageBusGetResultHandler,
        bus_service,
        "message_bus_get_result",
        lambda t: MessageBusGetResultInput(task_id="k", provider="p", tenant_id=t),
    ),
    (
        bus_handlers.MessageBusListTasksHandler,
        bus_service,
        "message_bus_list_tasks",
        lambda t: MessageBusListTasksInput(tenant_id=t),
    ),
    (
        bus_handlers.MessageBusCancelHandler,
        bus_service,
        "message_bus_cancel",
        lambda t: MessageBusCancelInput(task_id="k", provider="p", tenant_id=t),
    ),
    (
        bus_handlers.MessageBusPurgeCompletedHandler,
        bus_service,
        "message_bus_purge_completed",
        lambda t: MessageBusPurgeCompletedInput(tenant_id=t),
    ),
    (
        notify_handlers.NotifySendHandler,
        notify_service,
        "notify_send",
        lambda t: NotifySendInput(subject="s", body="b", tenant_id=t),
    ),
    (
        notify_handlers.NotifySendBatchHandler,
        notify_service,
        "notify_send_batch",
        lambda t: NotifySendBatchInput(tenant_id=t, messages=[NotifyBatchMessageInput(subject="s", body="b")]),
    ),
    (
        notify_handlers.NotifyScheduleHandler,
        notify_service,
        "notify_schedule",
        lambda t: NotifyScheduleInput(tenant_id=t, subject="s", body="b", deliver_at_utc="2030-01-01T00:00:00Z"),
    ),
    (
        notify_handlers.NotifyListScheduledHandler,
        notify_service,
        "notify_list_scheduled",
        lambda t: NotifyListScheduledInput(tenant_id=t),
    ),
    (
        notify_handlers.NotifyCancelScheduledHandler,
        notify_service,
        "notify_cancel_scheduled",
        lambda t: NotifyCancelScheduledInput(tenant_id=t, schedule_id="s1"),
    ),
    (
        notify_handlers.NotifyDispatchDueHandler,
        notify_service,
        "notify_dispatch_due",
        lambda t: NotifyDispatchDueInput(tenant_id=t, deliver_before_utc="2030-01-01T00:00:00Z"),
    ),
    (
        cost_handlers.CostGetRunBudgetHandler,
        cost_service,
        "cost_get_run_budget",
        lambda t: CostGetRunBudgetInput(tenant_id=t),
    ),
    (
        platform_handlers.PlatformEvaluateFeatureFlagHandler,
        platform_service,
        "platform_evaluate_feature_flag",
        lambda t: PlatformEvaluateFeatureFlagInput(flag_key="f", tenant_id=t, user_id=_RUN_USER),
    ),
    (
        memory_handlers.MemorySemanticSearchHandler,
        memory_service,
        "memory_semantic_search",
        lambda t: MemorySemanticSearchInput(user_id=_RUN_USER, query="q", tenant_id=t),
    ),
    (
        retrieve_handler.RagRetrieveHandler,
        retrieve_service,
        "perform_rag_retrieve",
        lambda t: RagRetrieveInput(query="q", tenant_id=t),
    ),
    (
        preview_handler.RagPreviewRetrievalHandler,
        preview_service,
        "rag_preview_retrieval",
        lambda t: RagRetrieveInput(query="q", tenant_id=t),
    ),
    (
        ingest_handler.RagIngestHandler,
        ingest_service,
        "perform_rag_ingest",
        lambda t: RagIngestInput(source_path="doc.txt", tenant_id=t, user_id=_RUN_USER),
    ),
    (
        ingest_job_handler.RagScheduleIngestJobHandler,
        ingest_job_service,
        "perform_rag_schedule_ingest_job",
        lambda t: RagScheduleIngestJobInput(source_path="doc.txt", tenant_id=t, user_id=_RUN_USER),
    ),
    (
        graph_maintenance_handler.RagScheduleGraphMaintenanceJobHandler,
        graph_maintenance_service,
        "perform_rag_schedule_graph_maintenance_job",
        lambda t: RagScheduleGraphMaintenanceJobInput(mode="orphan_prune", tenant_id=t),
    ),
    (
        index_lifecycle_handler.RagSearchByMetadataHandler,
        index_lifecycle_service,
        "perform_rag_search_by_metadata",
        lambda t: RagSearchByMetadataInput(tenant_id=t or ""),
    ),
    (
        index_lifecycle_handler.RagPurgeCollectionHandler,
        index_lifecycle_service,
        "perform_rag_purge_collection",
        lambda t: RagPurgeCollectionInput(tenant_id=t or ""),
    ),
]
_IDS = [case[2] for case in _CASES]


def _spy(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, port: str, handler_cls: type[ServiceToolHandler]
) -> MagicMock:
    """Replace the in-process port: it is the only path from the handler to a store or service."""
    spy = MagicMock(name=port)
    # A handler whose service is the port itself holds its own reference to it.
    if handler_cls.__dict__.get("_service") is getattr(module, port):
        monkeypatch.setattr(handler_cls, "_service", spy)
    monkeypatch.setattr(module, port, spy)
    return spy


@pytest.mark.parametrize(("handler_cls", "module", "port", "make"), _CASES, ids=_IDS)
def test_foreign_tenant_is_refused_before_the_store(
    monkeypatch: pytest.MonkeyPatch, handler_cls: Any, module: ModuleType, port: str, make: Any
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)

    with pytest.raises((TenantScopeRequiredError, MemoryControlAccessDenied, RunTenantRefusedError)):
        _execute(handler_cls, make("t2"))

    spy.assert_not_called()


@pytest.mark.parametrize(("handler_cls", "module", "port", "make"), _CASES, ids=_IDS)
def test_missing_run_tenant_is_refused_before_the_store(
    monkeypatch: pytest.MonkeyPatch, handler_cls: Any, module: ModuleType, port: str, make: Any
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)

    with pytest.raises((TenantScopeRequiredError, RunTenantRefusedError)):
        _execute(handler_cls, make(_RUN_TENANT), run_tenant_id=None)

    spy.assert_not_called()


@pytest.mark.parametrize(("handler_cls", "module", "port", "make"), _CASES, ids=_IDS)
def test_matching_tenant_reaches_the_port_with_the_run_tenant(
    monkeypatch: pytest.MonkeyPatch, handler_cls: Any, module: ModuleType, port: str, make: Any
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)

    result = _execute(handler_cls, make(_RUN_TENANT))

    assert result is spy.return_value
    assert spy.call_args.args[1].tenant_id == _RUN_TENANT


@pytest.mark.parametrize(
    ("handler_cls", "module", "port", "params"),
    [
        (
            platform_handlers.PlatformEvaluateFeatureFlagHandler,
            platform_service,
            "platform_evaluate_feature_flag",
            PlatformEvaluateFeatureFlagInput(flag_key="f", tenant_id=_RUN_TENANT, user_id="u2"),
        ),
        (
            memory_handlers.MemorySemanticSearchHandler,
            memory_service,
            "memory_semantic_search",
            MemorySemanticSearchInput(user_id="u2", query="q", session_id="s", include_ltm=False),
        ),
        (
            ingest_handler.RagIngestHandler,
            ingest_service,
            "perform_rag_ingest",
            RagIngestInput(source_path="doc.txt", user_id="u2"),
        ),
        (
            ingest_handler.RagIngestHandler,
            ingest_service,
            "perform_rag_ingest",
            RagIngestInput(source_path="doc.txt", metadata={"user_id": "u2"}),
        ),
        (
            ingest_job_handler.RagScheduleIngestJobHandler,
            ingest_job_service,
            "perform_rag_schedule_ingest_job",
            RagScheduleIngestJobInput(source_path="doc.txt", user_id="u2"),
        ),
    ],
)
def test_foreign_user_is_refused_before_the_store(
    monkeypatch: pytest.MonkeyPatch, handler_cls: Any, module: ModuleType, port: str, params: BaseModel
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)

    with pytest.raises(MemoryControlAccessDenied):
        _execute(handler_cls, params)

    spy.assert_not_called()


@pytest.mark.parametrize(
    ("handler_cls", "module", "port", "params"),
    [
        (
            ingest_handler.RagIngestHandler,
            ingest_service,
            "perform_rag_ingest",
            RagIngestInput(source_path="doc.txt", metadata={"tenant_id": "t2"}),
        ),
        (
            index_lifecycle_handler.RagSearchByMetadataHandler,
            index_lifecycle_service,
            "perform_rag_search_by_metadata",
            RagSearchByMetadataInput(filters={"tenant_id": "t2"}),
        ),
    ],
)
def test_foreign_tenant_in_free_form_input_is_refused(
    monkeypatch: pytest.MonkeyPatch, handler_cls: Any, module: ModuleType, port: str, params: BaseModel
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)

    with pytest.raises(RunTenantRefusedError):
        _execute(handler_cls, params)

    spy.assert_not_called()


@pytest.mark.parametrize(
    ("handler_cls", "module", "port", "params", "expected_key"),
    [
        (
            ingest_job_handler.RagScheduleIngestJobHandler,
            ingest_job_service,
            "perform_rag_schedule_ingest_job",
            RagScheduleIngestJobInput(source_path="doc.txt", idempotency_key="shared"),
            "rag-tenant:2:t1:rag-user:2:u1:shared",
        ),
        (
            graph_maintenance_handler.RagScheduleGraphMaintenanceJobHandler,
            graph_maintenance_service,
            "perform_rag_schedule_graph_maintenance_job",
            RagScheduleGraphMaintenanceJobInput(mode="orphan_prune", idempotency_key="shared"),
            "rag-tenant:2:t1:shared",
        ),
    ],
)
def test_model_idempotency_key_is_namespaced_by_the_run_tenant(
    monkeypatch: pytest.MonkeyPatch,
    handler_cls: Any,
    module: ModuleType,
    port: str,
    params: BaseModel,
    expected_key: str,
) -> None:
    spy = _spy(monkeypatch, module, port, handler_cls)

    _execute(handler_cls, params)

    bound = spy.call_args.args[1]
    assert bound.tenant_id == _RUN_TENANT
    # The port prefixes the tenant once, on top of what the handler passed.
    assert bind_idempotency_key_to_tenant(bound.tenant_id, bound.idempotency_key) == expected_key


@pytest.mark.parametrize("explicit_key", ["shared", None], ids=["model_key", "derived_key"])
def test_ingest_job_key_is_isolated_between_run_users_and_tenants(
    monkeypatch: pytest.MonkeyPatch, explicit_key: str | None
) -> None:
    handler_cls = ingest_job_handler.RagScheduleIngestJobHandler
    spy = _spy(monkeypatch, ingest_job_service, "perform_rag_schedule_ingest_job", handler_cls)
    keys: list[str | None] = []
    for tenant, user in (("t1", "u1"), ("t1", "u2"), ("t2", "u1")):
        ctx = _ctx(extras={"request_identity": RequestIdentity(tenant_id=tenant, user_id=user)})
        params = RagScheduleIngestJobInput(source_path="doc.txt", idempotency_key=explicit_key)
        _execute(handler_cls, params, ctx=ctx, run_tenant_id=tenant)
        bound = spy.call_args.args[1]
        keys.append(bind_idempotency_key_to_tenant(bound.tenant_id, bound.idempotency_key))

    assert len(set(keys)) == 3
    assert all(key is not None and key.count("rag-tenant:") == 1 and key.count("rag-user:") == 1 for key in keys)


def test_ingest_job_of_a_foreign_identity_is_refused_before_the_store(monkeypatch: pytest.MonkeyPatch) -> None:
    handler_cls = ingest_job_handler.RagScheduleIngestJobHandler
    spy = _spy(monkeypatch, ingest_job_service, "perform_rag_schedule_ingest_job", handler_cls)
    ctx = _ctx(extras={"request_identity": RequestIdentity(tenant_id="t2", user_id=_RUN_USER)})

    with pytest.raises(MemoryControlAccessDenied):
        _execute(handler_cls, RagScheduleIngestJobInput(source_path="doc.txt"), ctx=ctx)

    spy.assert_not_called()


def test_eval_observations_are_confined_to_the_run_tenant() -> None:
    registry = InMemoryOnlineEvaluationRegistry()
    ctx = _ctx(evaluation_registry=registry)
    record = EvalRecordObservationInput(
        observation_id="o1", run_id="r1", agent_id="a", scenario_id="s", passed=True, score=1.0
    )

    _execute(eval_handlers.EvalRecordObservationHandler, record, ctx=ctx)

    own = _execute(eval_handlers.EvalListObservationsHandler, EvalListObservationsInput(), ctx=ctx)
    foreign = _execute(
        eval_handlers.EvalListObservationsHandler, EvalListObservationsInput(), ctx=ctx, run_tenant_id="t2"
    )
    assert [item.observation_id for item in own.observations] == ["o1"]
    assert foreign.observations == []
    assert [item.tenant_id for item in registry.list_observations()] == [_RUN_TENANT]


def test_eval_missing_run_tenant_leaves_the_registry_untouched() -> None:
    registry = MagicMock()

    with pytest.raises(TenantScopeRequiredError):
        _execute(
            eval_handlers.EvalListObservationsHandler,
            EvalListObservationsInput(),
            ctx=_ctx(evaluation_registry=registry),
            run_tenant_id=None,
        )

    assert registry.method_calls == []


@pytest.mark.parametrize(
    "registry",
    [TenantScopedOnlineEvaluationRegistry(InMemoryOnlineEvaluationRegistry(), "t2"), MagicMock()],
    ids=["bound_to_another_tenant", "not_tenant_aware"],
)
def test_eval_registry_that_cannot_serve_the_run_tenant_is_refused(registry: Any) -> None:
    with pytest.raises(TenantScopeRequiredError):
        eval_service.scope_eval_registry_to_run(_ctx(evaluation_registry=registry, run_tenant_id=_RUN_TENANT))


@pytest.mark.parametrize("wired", [{}, {"request_identity": RequestIdentity(tenant_id="t1", user_id="u2")}])
def test_run_identity_reaches_a_handler_registered_without_it(
    monkeypatch: pytest.MonkeyPatch, wired: dict[str, Any]
) -> None:
    spy = _spy(monkeypatch, ingest_service, "perform_rag_ingest", ingest_handler.RagIngestHandler)
    request = ToolExecutionRequest(
        run_id="run-1",
        step_id="step-1",
        tool_id="tool",
        input=RagIngestInput(source_path="doc.txt", user_id=_RUN_USER),
        run_tenant_id=_RUN_TENANT,
        run_identity=RequestIdentity(tenant_id=_RUN_TENANT, user_id=_RUN_USER),
    )

    ingest_handler.RagIngestHandler(_ctx(extras=wired)).execute(request)

    assert spy.call_args.args[1].user_id == _RUN_USER
