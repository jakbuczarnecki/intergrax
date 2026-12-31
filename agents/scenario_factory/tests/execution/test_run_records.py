# © Artur Czarnecki. All rights reserved.

"""What one sandbox run records: latencies, usage, performance cases, findings and the run bound."""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from itertools import count
from pathlib import Path
from threading import Thread
from typing import Any

import pytest
from intergrax.runtime.execution.budget.aggregate_accounting import (
    ModelPrice,
    ModelUsage,
    StaticPriceSource,
)

from agents.scenario_factory import contracts as c
from agents.scenario_factory.execution import RecordedSandboxRuns, RunInProgress, RunRecordRefused
from agents.scenario_factory.execution.recorded import RunUsage, SandboxRunRecord, measure_run
from agents.scenario_factory.execution.runner import _run_usage
from agents.scenario_factory.persistence import SfxScope

from . import support
from .support import SCOPE, Runtime, World, build_world

_PERFORMANCE_ID = "performance:repetition"


@pytest.fixture()
def world() -> Iterator[World]:
    with tempfile.TemporaryDirectory() as directory:
        yield build_world(Path(directory).resolve())


@pytest.fixture()
def runtime(monkeypatch: pytest.MonkeyPatch) -> Runtime:
    double = Runtime()
    monkeypatch.setattr(support, "execute_scenario_task", double.execute)
    return double


def _record(world: World, result: Any, scope: SfxScope = SCOPE) -> SandboxRunRecord | None:
    return RecordedSandboxRuns(world.records).get(scope, result.scenario_id, result.run_id)


def _with_performance_case(world: World) -> None:
    plan = world.order.test_plan
    extra = c.TestCase(
        test_id=_PERFORMANCE_ID,
        kind="PERFORMANCE",
        description="one measured repetition",
        fixture_ref=None,
        expected_outcome="measured",
        acceptance_criterion_ids=plan.test_cases[0].acceptance_criterion_ids,
    )
    fields = {name: value for name, value in plan if name != "canonical_digest"}
    fields["test_cases"] = (*plan.test_cases, extra)
    world.order = replace(world.order, test_plan=type(plan).sealed(**fields))


def test_percentiles_are_nearest_rank_and_nothing_measured_stays_empty() -> None:
    latencies = {f"case-{n}": n * 100 for n in range(1, 21)}
    measured = measure_run(latencies, RunUsage())
    assert (measured.latency_p50_ms, measured.latency_p95_ms) == (1000, 1900)
    assert measured.throughput_per_minute == 20 * 60_000 // 21_000
    empty = measure_run({}, RunUsage())
    assert set(empty.model_dump().values()) == {None}


async def test_a_performance_case_runs_and_is_measured(world: World, runtime: Runtime) -> None:
    _with_performance_case(world)
    ticks = count()
    world.monotonic = lambda: next(ticks) * 0.25
    result = await world.run()
    assert result.code_verdict == "PASSED"
    record = _record(world, result)
    assert record is not None
    assert {item.case_id: item.latency_ms for item in record.case_latencies}[_PERFORMANCE_ID] == 250
    assert record.measurements.latency_p95_ms == 250
    assert record.measurements.throughput_per_minute == 240


async def test_an_unimplemented_domain_job_never_passes(world: World, runtime: Runtime) -> None:
    first = world.order.test_plan.test_cases[0].test_id
    runtime.behaviour[first] = "matcher: domain job not implemented"
    result = await world.run()
    observed = {item.case_id: item for item in result.observations}[first]
    assert (observed.status, observed.finding) == ("FAILED", "DOMAIN_JOB_NOT_IMPLEMENTED")
    assert observed.failure is not None
    assert observed.failure.code == "sfx.execution.domain_job_not_implemented"
    assert observed.output_json is None
    assert result.code_verdict == "FAILED"


async def test_the_total_bound_refuses_the_first_case_that_could_pass_it(world: World, runtime: Runtime) -> None:
    ticks = count()
    world.monotonic = lambda: next(ticks) * 1.0
    runner = world.runner()
    # One case of at most 30 s fits into 30 s; after one second of work a second one does not.
    runner._total_wall_time_ms = 30_000
    binding = support.SandboxRuntimeBinding(world.composition)  # type: ignore[arg-type]
    result = await runner.run(SCOPE, world.order, binding)
    assert len(runtime.requests) == 1
    assert (result.code_verdict, result.blocked_reason) == ("BLOCKED", "POLICY")
    refused = [item for item in result.observations if item.status == "NOT_RUN"]
    assert len(refused) == len(world.order.test_plan.test_cases) - 1
    assert {item.finding for item in refused} == {"RUN_BUDGET_EXHAUSTED"}


class _Usage:
    def __init__(self, found: tuple[ModelUsage, ...] | None) -> None:
        self.found = found

    def usages_for_execution(self, execution_id: str) -> tuple[ModelUsage, ...] | None:
        return self.found


def test_usage_is_taken_from_the_owner_record_or_left_unmeasured() -> None:
    used = (ModelUsage(model_id="m", input_tokens=1000, output_tokens=500),)
    prices = StaticPriceSource({"m": ModelPrice(input_per_1k=0.01, output_per_1k=0.02, price_ref="p1")})
    run_ids: list[str | None] = [f"run_{'0' * 32}"]
    assert _run_usage(_Usage(used), prices, "EUR", run_ids) == RunUsage(1500, 2, "EUR")
    assert _run_usage(_Usage(used), None, "EUR", run_ids) == RunUsage(tokens_total=1500)
    assert _run_usage(_Usage(used), StaticPriceSource(), "EUR", run_ids) == RunUsage(tokens_total=1500)
    for records in (None, _Usage(None), _Usage(())):
        assert _run_usage(records, prices, "EUR", run_ids) == RunUsage()
    assert _run_usage(_Usage(used), prices, "EUR", [None]) == RunUsage()


async def test_the_record_is_tenant_scoped_and_an_older_one_keeps_its_digest(world: World, runtime: Runtime) -> None:
    result = await world.run()
    record = _record(world, result)
    assert record is not None
    assert _record(world, result, SfxScope("tenant-other", SCOPE.workspace_id)) is None
    older = SandboxRunRecord.sealed(
        **{name: value for name, value in record if name not in ("canonical_digest", "case_latencies")}
    )
    assert "case_latencies" not in older.model_dump(mode="json")
    assert older.verify_digest() is older


async def test_a_package_that_already_runs_is_not_run_a_second_time(world: World, runtime: Runtime) -> None:
    claimed: list[tuple[SfxScope, str, str, str]] = []

    class OneRunOnly:
        """Double: the first start holds the package for ever."""

        @contextmanager
        def exclusive(
            self, scope: SfxScope, *, scenario_id: str, package_tree_digest: str, run_id: str
        ) -> Iterator[None]:
            if claimed:
                raise RunInProgress(claimed[0][3], "2026-12-29T10:15:30.000000Z")
            claimed.append((scope, scenario_id, package_tree_digest, run_id))
            yield

    world.exclusive_runs = OneRunOnly()
    result = await world.run()
    calls = len(runtime.requests)

    assert claimed == [(SCOPE, result.scenario_id, result.package_tree_digest, result.run_id)]
    world.order = replace(world.order, run_id="run-second")
    with pytest.raises(RunInProgress):
        await world.run()
    assert len(runtime.requests) == calls


async def test_a_run_recorded_while_waiting_for_the_package_is_not_repeated(world: World, runtime: Runtime) -> None:
    calls: list[int] = []

    class RecordedMeanwhile:
        """Double: the other start of this run finishes before the package is free."""

        @contextmanager
        def exclusive(
            self, scope: SfxScope, *, scenario_id: str, package_tree_digest: str, run_id: str
        ) -> Iterator[None]:
            if not calls:
                calls.append(0)
                other = asyncio.new_event_loop()
                worker = Thread(target=lambda: other.run_until_complete(world.run()))
                worker.start()
                worker.join()
                other.close()
                calls.append(len(runtime.requests))
            yield

    world.exclusive_runs = RecordedMeanwhile()
    with pytest.raises(RunRecordRefused):
        await world.run()
    assert calls[1] > 0
    assert len(runtime.requests) == calls[1]
