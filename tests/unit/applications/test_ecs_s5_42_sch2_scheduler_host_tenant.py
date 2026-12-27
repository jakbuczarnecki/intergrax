# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-SCH2: composed hosts give their long-running scheduler the tenant they are bound to."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared import harness_host_auxiliary_wiring as auxiliary
from intergrax.applications._shared.host_tenant_gate import TenantBoundHostTaskExecution
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.runtime.long_running.scheduled_resume import ScheduledResume
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as support
from tests.qualification.sched_01.test_sched_01_gates import _paused_checkpoint

pytestmark = pytest.mark.unit

_A, _B = "tenant-a", "tenant-b"
_UNBOUND_WARNING = "long-running scheduler has no host tenant"


def _capture_wiring(monkeypatch: pytest.MonkeyPatch, module: Any, **overrides: object) -> list[tuple[Any, Any]]:
    captured: list[tuple[Any, Any]] = []
    wire = module.wire_harness_host_long_running_scheduler

    def _capture(runtime: object, **kwargs: Any) -> object:
        kwargs.update(overrides)
        captured.append((wire(runtime, **kwargs), kwargs["checkpoint_store"]))
        return captured[-1][0]

    monkeypatch.setattr(module, "wire_harness_host_long_running_scheduler", _capture)
    return captured


@pytest.mark.asyncio
async def test_composed_lab_host_leaves_a_foreign_due_row_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import lab_application.host.factory as lab_factory
    from lab_application.host.settings import LabApplicationSettings

    captured = _capture_wiring(monkeypatch, lab_factory)
    lab_factory.create_lab_application(
        settings=LabApplicationSettings(sandbox_tenant_id=_A),
        db_path=tmp_path / "lab.db",
        checkpoints_db_path=tmp_path / "checkpoints.db",
    )
    wiring, store = captured[0]
    assert wiring.scheduler.host_tenant_id == _A
    checkpoint = _paused_checkpoint(task_id=mint_task_id(), tenant_id=_B)
    store.save(checkpoint)
    store.schedule(
        ScheduledResume(
            task_id=checkpoint.task_id,
            tenant_id=_B,
            resume_token=checkpoint.resume_token,
            run_at_utc=(datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
        )
    )

    assert await wiring.scheduler.tick() == 0

    claims = store.claim_due(before_utc_iso=datetime.now(UTC).isoformat(), owner_id="b", lease_seconds=60, tenant_id=_B)
    assert [claim.fence for claim in claims] == [1]


def test_composed_strict_governed_contractor_host_binds_its_scheduler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from governed_contractor_application.host import factory

    bindings: list[Any] = []
    build = factory.build_harness_host_runtime

    def _build(*args: object, **kwargs: Any) -> object:
        bindings.append(kwargs["strict_production_serving_execution_tenant_binding"])
        return build(*args, **kwargs)

    monkeypatch.setattr(factory, "build_harness_host_runtime", _build)
    captured = _capture_wiring(monkeypatch, factory, enabled=True)
    monkeypatch.setattr(support, "register_owned_strict_http_invocation_session", lambda session: session)
    fixture = support.build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id="rev-sch2-scheduler-tenant",
        default_agent_id="external_contractor_adapter",
    )
    # The ASGI lifespan releases the host runtime's non-daemon threads.
    with TestClient(fixture.app):
        pass

    assert captured[-1][0].scheduler.host_tenant_id == bindings[-1].authoritative_execution_tenant_id


def _wire(tmp_path: Path, *, execution: object, **kwargs: Any):
    return auxiliary.wire_harness_host_long_running_scheduler(
        SimpleNamespace(execution=execution, environment=None),
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db"),
        host_execution=MagicMock(),
        notification_adapter=MagicMock(),
        environ={},
        **kwargs,
    )


def _bound_execution(tenant_id: str) -> MagicMock:
    execution = MagicMock(spec=TenantBoundHostTaskExecution)
    execution.host_tenant_id = tenant_id
    return execution


@pytest.fixture(autouse=True)
def _no_terminal_authority(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve = auxiliary.resolve_harness_host_execution_terminal
    monkeypatch.setattr(
        auxiliary,
        "resolve_harness_host_execution_terminal",
        lambda runtime: None if isinstance(runtime, SimpleNamespace) else resolve(runtime),
    )


@pytest.mark.parametrize(
    ("execution_tenant", "declared", "expected"),
    [(None, f" {_A} ", _A), (_A, None, _A), (_A, _A, _A), (None, None, None), (None, "  ", None)],
)
def test_scheduler_tenant_of_the_host(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    execution_tenant: str | None,
    declared: str | None,
    expected: str | None,
) -> None:
    execution = MagicMock() if execution_tenant is None else _bound_execution(execution_tenant)

    with caplog.at_level(logging.WARNING):
        wiring = _wire(tmp_path, execution=execution, host_tenant_id=declared)

    assert wiring is not None
    assert wiring.scheduler.host_tenant_id == expected
    assert caplog.text.count(_UNBOUND_WARNING) == (1 if expected is None else 0)


def test_two_different_host_tenants_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="host tenant differs") as refused:
        _wire(tmp_path, execution=_bound_execution(_A), host_tenant_id=_B)

    assert _A not in str(refused.value) and _B not in str(refused.value)


def test_disabled_scheduler_without_a_tenant_logs_no_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert _wire(tmp_path, execution=MagicMock(), enabled=False) is None

    assert _UNBOUND_WARNING not in caplog.text
