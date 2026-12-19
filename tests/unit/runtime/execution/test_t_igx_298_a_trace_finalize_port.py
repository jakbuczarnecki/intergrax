# © Artur Czarnecki. All rights reserved.

"""T-IGX-298-A: deferred persisted trace finalize is reachable through the neutral session port."""

from __future__ import annotations

import asyncio

from intergrax.runtime.execution.application_host_orchestration_session import (
    HostOrchestrationTraceLifecycleControl,
)
from intergrax.runtime.execution.environment_orchestration_materialization import (
    EnvironmentOrchestrationMaterialization,
)


class _RecordingBackend:
    def __init__(self) -> None:
        self.finalized: list[object] = []
        self.pending: object | None = object()

    def take_deferred_persisted_trace_finalize(self) -> object | None:
        pending, self.pending = self.pending, None
        return pending

    async def finalize_deferred_persisted_trace(self, deferred: object) -> None:
        self.finalized.append(deferred)


def test_trace_lifecycle_control_finalizes_through_target() -> None:
    backend = _RecordingBackend()
    control = HostOrchestrationTraceLifecycleControl(backend)  # type: ignore[arg-type]
    deferred = control.take_deferred_persisted_trace_finalize()

    asyncio.run(control.finalize_deferred_persisted_trace(deferred))  # type: ignore[arg-type]

    assert backend.finalized == [deferred]


def test_materialization_delegates_finalize_to_backend() -> None:
    backend = _RecordingBackend()
    materialization = object.__new__(EnvironmentOrchestrationMaterialization)
    object.__setattr__(materialization, "_backend", backend)
    deferred = object()

    asyncio.run(materialization.finalize_deferred_persisted_trace(deferred))  # type: ignore[arg-type]

    assert backend.finalized == [deferred]
