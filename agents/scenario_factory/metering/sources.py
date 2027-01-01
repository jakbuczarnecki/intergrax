# © Artur Czarnecki. All rights reserved.

"""Where metered use comes from: platform model usage and capability usage events, stated human time."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from intergrax.contracts.capability_metering import CapabilityUsageEvent
from intergrax.contracts.execution_identity import RunId
from intergrax.runtime.execution.budget.aggregate_accounting import ExecutionUsageRecords, ModelUsage
from intergrax.runtime.task.root_execution_port import execution_id_for_run

from .contracts import HumanTimeEntry


@dataclass(frozen=True, slots=True)
class ModelUseEntry:
    """Model use of one run, or of none. ``usages is None``: use exists or may exist, not measured."""

    use_id: str
    tenant_id: str
    run_id: str | None
    occurred_at: datetime
    usages: tuple[ModelUsage, ...] | None


@dataclass(frozen=True, slots=True)
class MeteredRun:
    tenant_id: str
    run_id: str
    occurred_at: datetime


def model_use_of_runs(records: ExecutionUsageRecords, runs: Iterable[MeteredRun]) -> tuple[ModelUseEntry, ...]:
    """The platform's per-execution usage of each run.

    No record at all does not show that nothing was spent, so it is not measured.
    """
    entries: list[ModelUseEntry] = []
    for run in runs:
        found = records.usages_for_execution(execution_id_for_run(RunId(run.run_id)))
        entries.append(ModelUseEntry(f"model:{run.run_id}", run.tenant_id, run.run_id, run.occurred_at, found or None))
    return tuple(entries)


class ModelUseSource(Protocol):
    def model_use(self, tenant_id: str) -> Iterable[ModelUseEntry]: ...


class ProviderUseSource(Protocol):
    """The events the platform's capability usage consumer holds."""

    def provider_use(self, tenant_id: str) -> Iterable[CapabilityUsageEvent]: ...


class HumanTimeSource(Protocol):
    def human_time(self, tenant_id: str) -> Iterable[HumanTimeEntry]: ...


class RunAttributions(Protocol):
    """``run_id`` to ``scenario_id`` of the runs of one tenant; a run it does not name has no scenario."""

    def scenarios_of_runs(self, tenant_id: str) -> Mapping[str, str]: ...
