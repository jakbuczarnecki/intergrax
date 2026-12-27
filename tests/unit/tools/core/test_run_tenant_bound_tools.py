# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Catalog tools whose tenant input is bound to the run tenant (AFS-W7-05-P343)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.integrations._shared.cloud_task_queue import CloudTaskQueue
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.tools.core.run_tenant_handler import (
    RUN_TENANT_MISMATCH,
    RUN_TENANT_MISSING,
    RunTenantRefusedError,
)
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.cost.contracts import CostGetRunBudgetInput
from intergrax.tools.providers.cost.handlers import CostGetRunBudgetHandler
from intergrax.tools.providers.eval.contracts import EvalTrajectoryInput
from intergrax.tools.providers.eval.handlers import EvalTrajectoryHandler
from intergrax.tools.providers.interaction import contracts as interaction
from intergrax.tools.providers.interaction import handlers as interaction_handlers
from intergrax.tools.providers.message_bus import contracts as bus_contracts
from intergrax.tools.providers.message_bus import handlers as bus_handlers
from intergrax.tools.providers.notify import contracts as notify
from intergrax.tools.providers.notify import handlers as notify_handlers
from intergrax.tools.providers.platform.contracts import PlatformEvaluateFeatureFlagInput
from intergrax.tools.providers.platform.handlers import PlatformEvaluateFeatureFlagHandler
from intergrax.tools.registry.runtime_bindings import SessionStorageBinding
from intergrax.tools.registry.scheduled_notification_binding import InMemoryScheduledNotificationStore
from intergrax.tools.registry.wiring import ToolWiringContext
from pydantic import BaseModel

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TASK = {"task_id": "task-a", "provider": "fake"}
_AT = "2030-01-01T00:00:00Z"


def _cases(tenant: str) -> list[tuple[type, BaseModel]]:
    return [
        (bus_handlers.MessageBusGetStatusHandler, bus_contracts.MessageBusGetStatusInput(**_TASK, tenant_id=tenant)),
        (bus_handlers.MessageBusGetResultHandler, bus_contracts.MessageBusGetResultInput(**_TASK, tenant_id=tenant)),
        (bus_handlers.MessageBusListTasksHandler, bus_contracts.MessageBusListTasksInput(tenant_id=tenant)),
        (bus_handlers.MessageBusCancelHandler, bus_contracts.MessageBusCancelInput(**_TASK, tenant_id=tenant)),
        (bus_handlers.MessageBusPurgeCompletedHandler, bus_contracts.MessageBusPurgeCompletedInput(tenant_id=tenant)),
        (
            interaction_handlers.InteractionListSessionsHandler,
            interaction.InteractionListSessionsInput(tenant_id=tenant, user_id="u-1"),
        ),
        (
            interaction_handlers.InteractionGetLastInputHandler,
            interaction.InteractionGetLastInputInput(tenant_id=tenant, session_id="s-1"),
        ),
        (
            interaction_handlers.InteractionGetSessionHistoryHandler,
            interaction.InteractionGetSessionHistoryInput(tenant_id=tenant, session_id="s-1"),
        ),
        (
            interaction_handlers.InteractionPostReplyHandler,
            interaction.InteractionPostReplyInput(tenant_id=tenant, channel="slack", body="b"),
        ),
        (notify_handlers.NotifySendHandler, notify.NotifySendInput(tenant_id=tenant, subject="s", body="b")),
        (
            notify_handlers.NotifySendBatchHandler,
            notify.NotifySendBatchInput(tenant_id=tenant, messages=[{"subject": "s", "body": "b"}]),
        ),
        (
            notify_handlers.NotifyScheduleHandler,
            notify.NotifyScheduleInput(tenant_id=tenant, subject="s", body="b", deliver_at_utc=_AT),
        ),
        (notify_handlers.NotifyListScheduledHandler, notify.NotifyListScheduledInput(tenant_id=tenant)),
        (
            notify_handlers.NotifyCancelScheduledHandler,
            notify.NotifyCancelScheduledInput(tenant_id=tenant, schedule_id="sched-a"),
        ),
        (
            notify_handlers.NotifyDispatchDueHandler,
            notify.NotifyDispatchDueInput(tenant_id=tenant, deliver_before_utc=_AT),
        ),
        (EvalTrajectoryHandler, EvalTrajectoryInput(run_id="run-a", tenant_id=tenant)),
        (CostGetRunBudgetHandler, CostGetRunBudgetInput(tenant_id=tenant)),
        (PlatformEvaluateFeatureFlagHandler, PlatformEvaluateFeatureFlagInput(flag_key="f", tenant_id=tenant)),
    ]


def _request(params: BaseModel, run_tenant: str | None) -> ToolExecutionRequest[BaseModel]:
    return ToolExecutionRequest(
        run_id="run-1",
        step_id="step/1",
        tool_id="tool.test",
        input=params,
        run_tenant_id=run_tenant,
    )


def _wiring(backend: MagicMock, sessions: MagicMock) -> ToolWiringContext:
    return ToolWiringContext(
        message_bus=backend,
        session_storage=sessions,
        notification_channel=backend,
        scheduled_notification_store=backend,
        trace_reader=backend,
        feature_flag_backend=backend,
    )


@pytest.mark.parametrize(("handler", "params"), _cases("tenant-a"))
@pytest.mark.parametrize(
    ("run_tenant", "reason"),
    [("tenant-b", RUN_TENANT_MISMATCH), (None, RUN_TENANT_MISSING)],
)
def test_input_tenant_never_selects_the_data(
    handler: type,
    params: BaseModel,
    run_tenant: str | None,
    reason: str,
) -> None:
    backend = MagicMock()
    sessions = MagicMock(spec=SessionStorageBinding)

    with pytest.raises(RunTenantRefusedError) as refused:
        handler(_wiring(backend, sessions)).execute(_request(params, run_tenant))

    assert refused.value.reason == reason
    assert backend.mock_calls == []
    assert sessions.mock_calls == []


@pytest.mark.parametrize(
    "params",
    [
        notify.NotifySendInput(tenant_id="tenant-b", subject="s", body="b", metadata={"tenant_id": "tenant-a"}),
        notify.NotifySendBatchInput(
            tenant_id="tenant-b",
            messages=[{"subject": "s", "body": "b", "metadata": {"tenant_id": "tenant-a"}}],
        ),
    ],
)
def test_notify_metadata_cannot_name_another_tenant(params: BaseModel) -> None:
    handler = (
        notify_handlers.NotifySendHandler
        if isinstance(params, notify.NotifySendInput)
        else notify_handlers.NotifySendBatchHandler
    )
    channel = MagicMock()

    with pytest.raises(RunTenantRefusedError):
        handler(ToolWiringContext(notification_channel=channel)).execute(_request(params, "tenant-b"))

    assert channel.mock_calls == []


def test_matching_run_tenant_reaches_the_message_bus() -> None:
    bus = MagicMock()
    bus.cancel.return_value = True
    ctx = ToolWiringContext(message_bus=bus)

    output = bus_handlers.MessageBusCancelHandler(ctx).execute(
        _request(bus_contracts.MessageBusCancelInput(**_TASK), "tenant-a")
    )

    assert output.cancelled is True
    bus.cancel.assert_called_once_with(TaskHandle(task_id="task-a", provider="fake", tenant_id="tenant-a"))


def test_matching_run_tenant_reads_its_session_history() -> None:
    sessions = MagicMock(spec=SessionStorageBinding)
    sessions.get_session_history.return_value = [{"role": "user", "content": "hi"}]

    output = interaction_handlers.InteractionGetSessionHistoryHandler(
        ToolWiringContext(session_storage=sessions)
    ).execute(
        _request(interaction.InteractionGetSessionHistoryInput(tenant_id="tenant-a", session_id="s-1"), "tenant-a")
    )

    assert output.total == 1
    sessions.get_session_history.assert_called_once_with("tenant-a", "s-1", limit=50)


def test_scheduled_notification_of_another_tenant_cannot_be_cancelled() -> None:
    store = InMemoryScheduledNotificationStore()
    schedule_id = store.schedule(tenant_id="tenant-a", channel="c", subject="s", body="b", deliver_at_utc=_AT)
    tool = notify_handlers.NotifyCancelScheduledHandler(ToolWiringContext(scheduled_notification_store=store))
    params = notify.NotifyCancelScheduledInput(tenant_id="tenant-a", schedule_id=schedule_id)

    with pytest.raises(RunTenantRefusedError):
        tool.execute(_request(params, "tenant-b"))
    assert len(store.list_scheduled("tenant-a")) == 1

    assert tool.execute(_request(params, "tenant-a")).cancelled is True


def test_matching_run_tenant_reads_its_run_trace() -> None:
    reader = MagicMock()
    reader.read_run.return_value.events = []

    EvalTrajectoryHandler(ToolWiringContext(trace_reader=reader)).execute(
        _request(EvalTrajectoryInput(run_id="run-a", tenant_id="tenant-a"), "tenant-a")
    )

    reader.read_run.assert_called_once_with("run-a", "tenant-a")


def test_cloud_queue_refuses_another_tenants_handle(tmp_path: Path) -> None:
    client = MagicMock()
    client.send_message.return_value = "m-1"
    store = SqliteDistributedKVStore(tmp_path / "owners.sqlite")
    owned = CloudTaskQueue(client, provider="fake", kv_store=store).enqueue(
        TaskRequest(tenant_id="tenant-a", run_id="r", task_name="t", payload=b"x")
    )
    # A new instance: the owner record outlives the process that enqueued.
    queue = CloudTaskQueue(client, provider="fake", kv_store=store)
    foreign = TaskHandle(task_id=owned.task_id, provider="fake", tenant_id="tenant-b")
    unknown = TaskHandle(task_id="m-2", provider="fake", tenant_id="tenant-a")
    client.reset_mock()

    for handle in (foreign, unknown):
        with pytest.raises(PermissionError):
            queue.get_status(handle)
        with pytest.raises(PermissionError):
            queue.get_result(handle)
    with pytest.raises(PermissionError):
        CloudTaskQueue(client, provider="fake").get_status(owned)
    assert client.mock_calls == []

    client.get_message_result.return_value = b"out"
    assert queue.get_result(owned).output == b"out"


def test_feature_flag_is_evaluated_for_the_run_tenant() -> None:
    backend = MagicMock()
    backend.evaluate.return_value = MagicMock(key="f", enabled=True, variant="on", metadata={})

    out = PlatformEvaluateFeatureFlagHandler(ToolWiringContext(feature_flag_backend=backend)).execute(
        _request(PlatformEvaluateFeatureFlagInput(flag_key="f", tenant_id="tenant-a"), "tenant-a")
    )

    assert out.enabled is True
    backend.evaluate.assert_called_once_with("f", tenant_id="tenant-a", user_id="")


def _flag(user_id: str, identity_user: str | None, *, wired_user: str | None = None) -> MagicMock:
    backend = MagicMock()
    backend.evaluate.return_value = MagicMock(key="f", enabled=True, variant="on", metadata={})
    extras = {}
    if wired_user is not None:
        extras["request_identity"] = RequestIdentity(tenant_id="tenant-a", user_id=wired_user)
    identity = None if identity_user is None else RequestIdentity(tenant_id="tenant-a", user_id=identity_user)
    params = PlatformEvaluateFeatureFlagInput(flag_key="f", tenant_id="tenant-a", user_id=user_id)
    request = replace(_request(params, "tenant-a"), run_identity=identity)
    PlatformEvaluateFeatureFlagHandler(ToolWiringContext(feature_flag_backend=backend, extras=extras)).execute(request)
    return backend


@pytest.mark.parametrize(
    ("user_id", "identity_user", "wired_user", "passed"),
    [
        ("user-1", "user-1", None, "user-1"),
        ("user-1", None, "user-1", "user-1"),
        ("", None, None, ""),
        ("", "user-1", None, ""),
    ],
    ids=["run-identity", "wired-identity", "no-user", "no-user-named"],
)
def test_feature_flag_user_is_the_trusted_one(
    user_id: str, identity_user: str | None, wired_user: str | None, passed: str
) -> None:
    backend = _flag(user_id, identity_user, wired_user=wired_user)

    backend.evaluate.assert_called_once_with("f", tenant_id="tenant-a", user_id=passed)


@pytest.mark.parametrize(
    ("identity_user", "wired_user", "reason"),
    [
        ("user-1", None, "user_identity_mismatch"),
        (None, None, "user_identity_mismatch"),
        ("user-2", "user-1", "run_identity_mismatch"),
    ],
    ids=["another-user", "no-identity", "conflicting-identities"],
)
def test_feature_flag_never_evaluates_a_caller_named_user(
    identity_user: str | None, wired_user: str | None, reason: str
) -> None:
    with pytest.raises(RunTenantRefusedError) as refused:
        _flag("user-2", identity_user, wired_user=wired_user)

    assert refused.value.reason == reason


def test_feature_flag_refuses_an_identity_of_another_tenant() -> None:
    backend = MagicMock()
    params = PlatformEvaluateFeatureFlagInput(flag_key="f", tenant_id="tenant-a", user_id="user-1")
    identity = RequestIdentity(tenant_id="tenant-b", user_id="user-1")
    request = replace(_request(params, "tenant-a"), run_identity=identity)
    handler = PlatformEvaluateFeatureFlagHandler(ToolWiringContext(feature_flag_backend=backend))

    with pytest.raises(RunTenantRefusedError) as refused:
        handler.execute(request)

    assert refused.value.reason == "user_identity_mismatch"
    backend.evaluate.assert_not_called()


def test_cloud_queue_without_a_store_serves_only_its_own_tasks_of_the_same_tenant() -> None:
    client = MagicMock()
    client.send_message.return_value = "m-1"
    client.get_message_status.return_value = "running"
    client.get_message_result.return_value = b"out"
    queue = CloudTaskQueue(client, provider="fake")
    owned = queue.enqueue(TaskRequest(tenant_id="tenant-a", run_id="r", task_name="t", payload=b"x"))
    client.reset_mock()

    for task_id, tenant_id in ((owned.task_id, "tenant-b"), ("m-2", "tenant-a"), (owned.task_id, "")):
        handle = TaskHandle(task_id=task_id, provider="fake", tenant_id=tenant_id)
        with pytest.raises(PermissionError):
            queue.get_status(handle)
        with pytest.raises(PermissionError):
            queue.get_result(handle)
    assert client.mock_calls == []

    assert queue.get_status(owned) is TaskStatus.RUNNING
    assert queue.get_result(owned).output == b"out"
