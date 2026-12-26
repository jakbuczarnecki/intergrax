# © Artur Czarnecki. All rights reserved.

"""Strict (production) host-local execution capacity guardrails (Enterprise Scale W0).

``max_parallel_nodes`` and ``max_inflight_nodes`` are **process-local** GraphExecutor
limits (asyncio semaphores per Nexus instance). They are not cluster-wide capacity.
"""

from __future__ import annotations

from collections.abc import Callable

from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.contracts.execution_capacity_admission import (
    ExecutionCapacityOverloadMode,
    ExecutionCapacityPolicy,
)
from intergrax.runtime.execution.local_execution_capacity_admission import (
    LocalExecutionCapacityAdmission,
)


class HostExecutionCapacityPolicyError(ValueError):
    """Raised when strict execution mode lacks mandatory host-local capacity caps."""


def strict_host_execution_capacity_violations(
    env: ApplicationEnvironmentProfile,
) -> tuple[str, ...]:
    """Return conformance messages when strict mode omits orchestration capacity caps."""
    if env.execution_mode is not ExecutionMode.STRICT:
        return ()
    orch = env.orchestration_profile
    violations: list[str] = []
    if orch.max_parallel_nodes is None:
        violations.append(
            "execution_mode=strict requires orchestration_profile.max_parallel_nodes "
            "(process-local batch parallelism cap; not cluster-wide)",
        )
    if orch.max_inflight_nodes is None:
        violations.append(
            "execution_mode=strict requires orchestration_profile.max_inflight_nodes "
            "(process-local inflight cap; not cluster-wide)",
        )
    return tuple(violations)


def validate_strict_host_execution_capacity(env: ApplicationEnvironmentProfile) -> None:
    """Fail closed before Nexus/GraphExecutor composition in strict (production) mode."""
    violations = strict_host_execution_capacity_violations(env)
    if violations:
        raise HostExecutionCapacityPolicyError("; ".join(violations))


def compose_host_execution_capacity_admission(
    env: ApplicationEnvironmentProfile,
    *,
    max_waiting_root_executions: int,
    max_waiting_per_tenant: int | None = None,
    wait_timeout_seconds: float | None = None,
    on_backpressure: Callable[[], None] | None = None,
) -> LocalExecutionCapacityAdmission | None:
    """Build the process-local root admission of a host from its typed profile.

    The slot limit is ``orchestration_profile.max_inflight_nodes``. Without it a
    non-strict host keeps its previous behaviour (``None``: no root admission) and a
    strict host fails closed. A queue of 0 refuses at once; a larger queue needs a wait
    timeout and a per-tenant share. The result is never distributed admission.
    """
    validate_strict_host_execution_capacity(env)
    limit = env.orchestration_profile.max_inflight_nodes
    if limit is None:
        return None
    if max_waiting_root_executions == 0:
        mode = ExecutionCapacityOverloadMode.REJECT
    elif max_waiting_per_tenant is None:
        raise HostExecutionCapacityPolicyError(
            "a waiting queue requires an explicit max_waiting_per_tenant",
        )
    else:
        mode = ExecutionCapacityOverloadMode.WAIT_WITH_TIMEOUT
    return LocalExecutionCapacityAdmission(
        ExecutionCapacityPolicy(
            max_concurrent_root_executions=limit,
            overload_mode=mode,
            wait_timeout_seconds=wait_timeout_seconds,
        ),
        max_waiting=max_waiting_root_executions,
        max_waiting_per_tenant=max_waiting_per_tenant,
        on_backpressure=on_backpressure,
    )
