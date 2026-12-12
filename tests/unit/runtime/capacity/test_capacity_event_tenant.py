# © Artur Czarnecki. All rights reserved.

"""AFS-W2-09: capacity publishers carry the owner's tenant and never invent one."""

import asyncio

import pytest
from intergrax.runtime.capacity import events as capacity_events
from intergrax.runtime.capacity.collector import CapacitySignalCollector
from intergrax.runtime.capacity.contracts import (
    ScalingAction,
    ScalingActionKind,
    ScalingPolicy,
    ScalingTarget,
)
from intergrax.runtime.capacity.evaluator import ScalingEvaluator
from intergrax.runtime.capacity.provisioner import ScalingProvisioner
from intergrax.runtime.capacity.scheduler import CapacityScheduler

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _capture_event_tenants(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    """(kind, tenant) the publishers hand to the event builder."""
    seen: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        capacity_events,
        "build_platform_signal_event",
        lambda **kwargs: seen.append((kwargs["kind"], kwargs["tenant_id"])),
    )
    return seen


def test_scheduler_events_carry_the_scheduler_tenant_not_a_default(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _capture_event_tenants(monkeypatch)
    provisioner = ScalingProvisioner(publish=lambda _event: None, tenant_id="tenant-ecp")
    scheduler = CapacityScheduler(
        collector=CapacitySignalCollector(),
        evaluator=ScalingEvaluator(ScalingPolicy(enabled=False)),
        provisioner=provisioner,
        publish=lambda _event: None,
        tenant_id="tenant-ecp",
        requires_governed_execution=True,
    )
    action = ScalingAction(
        kind=ScalingActionKind.RAISE_ORCHESTRATION_CEILING,
        target=ScalingTarget.CELERY_POOL,
        delta=1,
    )
    asyncio.run(scheduler._apply_action(action))  # noqa: SLF001
    provisioner.apply(action)
    assert seen == [("platform.capacity.scale_failed", "tenant-ecp")] * 2


def test_capacity_events_without_a_known_tenant_stay_tenantless(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _capture_event_tenants(monkeypatch)
    CapacitySignalCollector(publish=lambda _event: None).collect(backpressure_rate=1.0)
    assert seen
    assert {tenant for _kind, tenant in seen} == {None}
