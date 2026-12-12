# © Artur Czarnecki. All rights reserved.

"""AFS-W2-09: capacity publishers build real events, carry the owner's tenant and never invent one."""

import asyncio
from pathlib import Path

import pytest
from intergrax.applications._shared.scaling_wiring import wire_application_scaling
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    peek_active_execution_identity,
    reset_active_execution_identity,
)
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.runtime.capacity import events as capacity_events
from intergrax.runtime.capacity.collector import CapacitySignalCollector
from intergrax.runtime.capacity.contracts import (
    CapacitySignal,
    ScalingAction,
    ScalingActionKind,
    ScalingActionPlan,
    ScalingPolicy,
    ScalingTarget,
)
from intergrax.runtime.capacity.evaluator import ScalingEvaluator
from intergrax.runtime.capacity.provisioner import ScalingProvisioner
from intergrax.runtime.capacity.scheduler import CapacityScheduler
from intergrax.runtime.events.runtime_event import RuntimeEvent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _action() -> ScalingAction:
    return ScalingAction(
        kind=ScalingActionKind.RAISE_ORCHESTRATION_CEILING,
        target=ScalingTarget.CELERY_POOL,
        delta=1,
    )


def _publish_all(publish: capacity_events.PublishFn) -> None:
    plan = ScalingActionPlan(evaluation_status="planned", actions=[_action()])
    signal = CapacitySignal(target=ScalingTarget.CELERY_POOL, metric_name="queue_depth", value=1.0)
    capacity_events.publish_capacity_signal_collected(publish, signal, tenant_id="tenant-ecp")
    capacity_events.publish_scale_evaluated(publish, plan, tenant_id="tenant-ecp")
    capacity_events.publish_scale_applied(publish, _action(), tenant_id="tenant-ecp")
    capacity_events.publish_scale_requested(publish, plan, tenant_id="tenant-ecp")
    capacity_events.publish_scale_approved(publish, plan, tenant_id="tenant-ecp")
    capacity_events.publish_scale_denied(publish, plan.plan_id, tenant_id="tenant-ecp")
    capacity_events.publish_scale_failed(publish, _action(), reason="denied", tenant_id="tenant-ecp")


def test_every_publisher_builds_a_real_event_outside_an_execution() -> None:
    seen: list[RuntimeEvent] = []
    _publish_all(seen.append)
    assert len({event.event_kind for event in seen}) == 7
    assert {event.tenant_id for event in seen} == {"tenant-ecp"}
    assert len({event.run_id for event in seen}) == 7
    assert peek_active_execution_identity() is None


def test_publishers_emit_under_the_active_execution_identity() -> None:
    run_id, attempt_id, execution_id, task_id = mint_run_id(), mint_attempt_id(), mint_execution_id(), mint_task_id()
    token = bind_active_execution_identity(
        run_id=run_id, attempt_id=attempt_id, execution_id=execution_id, task_id=task_id
    )
    try:
        seen: list[RuntimeEvent] = []
        _publish_all(seen.append)
        assert {(e.run_id, e.attempt_id, e.execution_id, e.task_id) for e in seen} == {
            (run_id, attempt_id, execution_id, task_id)
        }
        assert peek_active_execution_identity() == (run_id, attempt_id)
    finally:
        reset_active_execution_identity(token)


def test_scheduler_events_carry_the_scheduler_tenant_not_a_default() -> None:
    seen: list[RuntimeEvent] = []
    provisioner = ScalingProvisioner(publish=seen.append, tenant_id="tenant-ecp")
    scheduler = CapacityScheduler(
        collector=CapacitySignalCollector(),
        evaluator=ScalingEvaluator(ScalingPolicy(enabled=False)),
        provisioner=provisioner,
        publish=seen.append,
        tenant_id="tenant-ecp",
        requires_governed_execution=True,
    )
    asyncio.run(scheduler._apply_action(_action()))  # noqa: SLF001
    provisioner.apply(_action())
    assert [(e.event_kind, e.tenant_id) for e in seen] == [("platform.capacity.scale_failed", "tenant-ecp")] * 2


def test_capacity_events_without_a_known_tenant_stay_tenantless() -> None:
    seen: list[RuntimeEvent] = []
    CapacitySignalCollector(publish=seen.append).collect(backpressure_rate=1.0)
    assert seen
    assert {event.tenant_id for event in seen} == {None}


def _lab_env_with_scaling() -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults()
    scaling = env.scaling_profile.model_copy(update={"policy": ScalingPolicy(enabled=True)})
    return env.model_copy(update={"scaling_profile": scaling})


def test_non_governed_wiring_hands_the_caller_tenant_to_the_scheduler() -> None:
    wiring = wire_application_scaling(_lab_env_with_scaling(), tenant_id="tenant-ecp")
    assert wiring.scheduler is not None
    assert wiring.scheduler._resolve_enqueue_tenant_id() == "tenant-ecp"  # noqa: SLF001


def test_queue_depth_from_kv_store_is_refused_without_a_tenant(tmp_path: Path) -> None:
    env = _lab_env_with_scaling()
    store = SqliteDistributedKVStore(tmp_path / "kv.db")
    with pytest.raises(ValueError, match="explicit tenant_id"):
        wire_application_scaling(env, kv_store=store)
    wiring = wire_application_scaling(env, kv_store=store, tenant_id="tenant-ecp")
    assert wiring.collector is not None
