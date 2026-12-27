# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-SCH: the harness host scheduler acts only for the tenant its host execution is bound to."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.applications._shared import harness_host_auxiliary_wiring as host_wiring
from intergrax.applications._shared.host_tenant_gate import TenantBoundHostTaskExecution
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.scheduled_resume import ScheduledResume
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from tests.qualification.sched_01.test_sched_01_gates import (
    _ok_result,
    _paused_checkpoint,
    _RecordingNotifier,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _no_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_wiring, "resolve_harness_host_execution_terminal", lambda _runtime: None)


def _port() -> AsyncMock:
    port = AsyncMock(spec=HostTaskExecutionPort)
    port.execute = AsyncMock(return_value=_ok_result())
    return port


def _due_row(store: SQLiteTaskCheckpointStore, tenant_id: str) -> ScheduledResume:
    checkpoint = _paused_checkpoint(tenant_id=tenant_id)
    store.save(checkpoint)
    return store.schedule(
        ScheduledResume(
            task_id=checkpoint.task_id,
            tenant_id=tenant_id,
            resume_token=checkpoint.resume_token,
            run_at_utc=(datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
        )
    )


def _wire(runtime: object, store: SQLiteTaskCheckpointStore, port: object, notifier: _RecordingNotifier) -> Any:
    wiring = host_wiring.wire_harness_host_long_running_scheduler(
        runtime,
        checkpoint_store=store,
        host_execution=port,
        notification_adapter=notifier,
        environ={},
    )
    assert wiring is not None
    return wiring.scheduler


def _gated_runtime(*, host_tenant: str, execution_tenant: str) -> SimpleNamespace:
    bound = TenantBoundHostTaskExecution.bind(MagicMock(), tenant_id=execution_tenant)
    return SimpleNamespace(tenant_id=host_tenant, execution=bound)


@pytest.mark.asyncio
async def test_gated_host_leaves_a_row_of_another_tenant_to_its_owner(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "h.db")
    _due_row(store, "tenant-b")
    port_a, port_b, notifier_a, notifier_b = _port(), _port(), _RecordingNotifier(), _RecordingNotifier()
    # The host passes a wrapper port, as LKW and the governed contractor do.
    host_a = _wire(_gated_runtime(host_tenant="tenant-a", execution_tenant="tenant-a"), store, port_a, notifier_a)
    host_b = _wire(_gated_runtime(host_tenant="tenant-b", execution_tenant="tenant-b"), store, port_b, notifier_b)

    assert await host_a.tick(now=datetime.now(UTC)) == 0
    assert notifier_a.messages == []
    port_a.execute.assert_not_awaited()

    assert await host_b.tick(now=datetime.now(UTC)) == 1
    port_b.execute.assert_awaited_once()


@pytest.mark.parametrize(
    ("host_tenant", "execution_tenant"),
    [("tenant-a", "tenant-a"), ("app-id", " tenant-a ")],
)
def test_wiring_takes_the_tenant_the_execution_is_bound_to(
    tmp_path: Path, host_tenant: str, execution_tenant: str
) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "h.db")
    runtime = _gated_runtime(host_tenant=host_tenant, execution_tenant=execution_tenant)
    scheduler = _wire(runtime, store, _port(), _RecordingNotifier())
    assert scheduler.host_tenant_id == "tenant-a"


def test_wiring_finds_the_tenant_behind_the_lkw_source_scope_guard(tmp_path: Path) -> None:
    from local_workspace_application.host.source_scope_authority import LkwSourceScopeAuthority

    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "h.db")
    runtime = _gated_runtime(host_tenant="tenant-a", execution_tenant="tenant-a")
    lkw_host_execution = LkwSourceScopeAuthority().guard(runtime.execution)
    scheduler = _wire(runtime, store, lkw_host_execution, _RecordingNotifier())
    assert scheduler.host_tenant_id == "tenant-a"


def test_ungated_host_has_no_tenant_filter(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "h.db")
    runtime = SimpleNamespace(tenant_id="tenant-a", execution=_port())
    assert _wire(runtime, store, _port(), _RecordingNotifier()).host_tenant_id is None


def test_composed_host_passes_its_execution_tenant_not_its_application_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from poc_template_application.host import factory as poc_factory
    from poc_template_application.host.settings import PocTemplateApplicationSettings

    real_build = poc_factory.build_harness_host_runtime
    wired: list[Any] = []

    def _build(*args: Any, **kwargs: Any) -> Any:
        kwargs["tenant_id"] = "tenant-app"
        kwargs["execution_tenant_id"] = "tenant-exec"
        return real_build(*args, **kwargs)

    def _scheduler(runtime: Any, **kwargs: Any) -> Any:
        assert runtime.tenant_id == "tenant-app"
        wired.append(host_wiring.wire_harness_host_long_running_scheduler(runtime, **kwargs))
        return wired[-1]

    # The autouse stub replaces the terminal resolver; a composed host has a real one.
    monkeypatch.undo()
    monkeypatch.setattr(poc_factory, "build_harness_host_runtime", _build)
    monkeypatch.setattr(poc_factory, "wire_harness_host_long_running_scheduler", _scheduler)
    poc_factory.create_poc_template_application(
        settings=PocTemplateApplicationSettings(
            include_task_control=False,
            include_mcp=False,
            include_scheduler=True,
            include_interaction_routes=False,
        ),
        checkpoints_db_path=tmp_path / "checkpoints.db",
    )

    assert len(wired) == 1
    assert wired[0].scheduler.host_tenant_id == "tenant-exec"
