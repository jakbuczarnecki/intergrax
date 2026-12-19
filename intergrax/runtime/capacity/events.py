# © Artur Czarnecki. All rights reserved.

"""Capacity runtime event helpers (ECP-2.4 / ECP-3.4 / ECP-4.3)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from intergrax.contracts.execution_identity import (
    RunId,
    TaskId,
    bind_active_execution_identity,
    mint_task_id,
    peek_active_execution_id,
    peek_active_execution_identity,
    peek_active_execution_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.runtime.capacity.contracts import CapacitySignal, ScalingAction, ScalingActionPlan
from intergrax.runtime.events.runtime_event import RuntimeEvent
from intergrax.runtime.events.spine_consolidation import build_platform_signal_event
from intergrax.runtime.execution.identity_authority import default_execution_identity_authority

PublishFn = Callable[[RuntimeEvent], None]


@contextmanager
def _capacity_execution_identity() -> Iterator[tuple[RunId, TaskId]]:
    """Emit under the active execution; outside one, bind an authority-minted identity."""
    active = peek_active_execution_identity()
    task_id = peek_active_execution_task_id() or mint_task_id()
    if active is not None and peek_active_execution_id() is not None:
        yield active[0], task_id
        return
    minted = default_execution_identity_authority.mint_execution_identity(
        run_id=active[0] if active is not None else None,
        attempt_id=active[1] if active is not None else None,
    )
    token = bind_active_execution_identity(
        run_id=minted.run_id,
        attempt_id=minted.attempt_id,
        execution_id=minted.execution_id,
        task_id=task_id,
    )
    try:
        yield minted.run_id, task_id
    finally:
        reset_active_execution_identity(token)


def _publish_capacity_event(
    publish: PublishFn,
    *,
    kind: str,
    tenant_id: str | None,
    phase: ExecutionPhase,
    payload: dict,
) -> None:
    with _capacity_execution_identity() as (run_id, task_id):
        publish(
            build_platform_signal_event(
                kind=kind,
                tenant_id=tenant_id,
                task_id=task_id,
                run_id=run_id,
                phase=phase,
                payload=payload,
            )
        )


def publish_capacity_signal_collected(
    publish: PublishFn,
    signal: CapacitySignal,
    *,
    tenant_id: str | None = None,
) -> None:
    _publish_capacity_event(
        publish,
        kind="platform.capacity.capacity_signal_collected",
        tenant_id=tenant_id,
        phase=ExecutionPhase.STEP_EXECUTION,
        payload={
            "signal_id": signal.signal_id,
            "target": signal.target.value,
            "metric_name": signal.metric_name,
            "value": signal.value,
        },
    )


def publish_scale_evaluated(
    publish: PublishFn,
    plan: ScalingActionPlan,
    *,
    tenant_id: str | None = None,
) -> None:
    _publish_capacity_event(
        publish,
        kind="platform.capacity.scale_evaluated",
        tenant_id=tenant_id,
        phase=ExecutionPhase.STEP_EXECUTION,
        payload={
            "evaluation_status": plan.evaluation_status,
            "action_count": len(plan.actions),
            "actions": [action.model_dump(mode="json") for action in plan.actions],
        },
    )


def publish_scale_applied(
    publish: PublishFn,
    action: ScalingAction,
    *,
    tenant_id: str | None = None,
) -> None:
    _publish_capacity_event(
        publish,
        kind="platform.capacity.scale_applied",
        tenant_id=tenant_id,
        phase=ExecutionPhase.STEP_EXECUTION,
        payload=action.model_dump(mode="json"),
    )


def publish_scale_requested(
    publish: PublishFn,
    plan: ScalingActionPlan,
    *,
    tenant_id: str | None = None,
) -> None:
    _publish_capacity_event(
        publish,
        kind="platform.capacity.scale_requested",
        tenant_id=tenant_id,
        phase=ExecutionPhase.HUMAN_APPROVAL,
        payload={
            "plan_id": plan.plan_id,
            "evaluation_status": plan.evaluation_status,
            "action_count": len(plan.actions),
        },
    )


def publish_scale_approved(
    publish: PublishFn,
    plan: ScalingActionPlan,
    *,
    tenant_id: str | None = None,
) -> None:
    _publish_capacity_event(
        publish,
        kind="platform.capacity.scale_approved",
        tenant_id=tenant_id,
        phase=ExecutionPhase.HUMAN_APPROVAL,
        payload={"plan_id": plan.plan_id},
    )


def publish_scale_denied(
    publish: PublishFn,
    plan_id: str,
    *,
    tenant_id: str | None = None,
) -> None:
    _publish_capacity_event(
        publish,
        kind="platform.capacity.scale_denied",
        tenant_id=tenant_id,
        phase=ExecutionPhase.HUMAN_APPROVAL,
        payload={"plan_id": plan_id},
    )


def publish_scale_failed(
    publish: PublishFn,
    action: ScalingAction,
    *,
    reason: str,
    tenant_id: str | None = None,
) -> None:
    _publish_capacity_event(
        publish,
        kind="platform.capacity.scale_failed",
        tenant_id=tenant_id,
        phase=ExecutionPhase.STEP_EXECUTION,
        payload={
            **action.model_dump(mode="json"),
            "reason": reason,
        },
    )
