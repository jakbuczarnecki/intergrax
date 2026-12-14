# © Artur Czarnecki. All rights reserved.

"""Canonical execution usage records for the aggregate accounting owner (AHS-XP-02).

The root execution port derives an execution id from the run id of the canonical run. The
LLM adapter usage log keeps, per run id, the tokens each model consumed. This source joins the
two: it answers which models an execution used and how many tokens, from the run's own usage log,
independent of the totals the run reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from intergrax.contracts.execution_identity import RunId
from intergrax.runtime.execution.budget.aggregate_accounting import ModelUsage
from intergrax.runtime.task.root_execution_port import execution_id_for_run


class RunModelUsageLog(Protocol):
    """The part of ``LLMAdapterUsageLog`` the owner reads."""

    def known_run_ids(self) -> tuple[str, ...]: ...

    def get_run_route_usage(self, run_id: str) -> dict[tuple[str, str], tuple[int, int]] | None: ...


class UsageLogExecutionRecords:
    """``ExecutionUsageRecords`` over the execution usage logs of the canonical adapters."""

    def __init__(self, logs: Sequence[RunModelUsageLog]) -> None:
        self._logs = tuple(logs)

    def usages_for_execution(self, execution_id: str) -> tuple[ModelUsage, ...] | None:
        totals: dict[tuple[str, str], tuple[int, int]] = {}
        for log in self._logs:
            for run_id in log.known_run_ids():
                try:
                    matches = execution_id_for_run(RunId(run_id)) == execution_id
                except ValueError:
                    continue
                if not matches:
                    continue
                for route, (tokens_in, tokens_out) in (log.get_run_route_usage(run_id) or {}).items():
                    prior_in, prior_out = totals.get(route, (0, 0))
                    totals[route] = (prior_in + tokens_in, prior_out + tokens_out)
        if any(model == "" for _, model in totals):
            return None  # usage without an attributed model cannot be priced
        return tuple(
            ModelUsage(model, tin, tout, provider) for (provider, model), (tin, tout) in sorted(totals.items())
        )
