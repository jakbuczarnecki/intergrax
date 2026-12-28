# © Artur Czarnecki. All rights reserved.

"""SFS-W2-06: REF-1 at L2 through the runner adapter, refusals and outcome mapping."""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from itertools import count
from pathlib import Path
from typing import Any

import pytest
from intergrax.applications._shared.scenario_runtime_profiles import ScenarioRuntimeMode
from intergrax.contracts.execution_identity import TaskId
from intergrax.runtime.task.task_state import TaskState

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import compose_sandbox_profile
from agents.scenario_factory.engineering import SCAFFOLD_LABEL
from agents.scenario_factory.execution import (
    DigestRefused,
    ExecutionRefused,
    PackageRefused,
    PreparedCase,
    RecordedSandboxRuns,
    RunApprovalRefused,
    RunRecordRefused,
    SafetyGateRefused,
    SandboxProfileRefused,
    TenantScopeRefused,
)
from agents.scenario_factory.execution import runner as runner_module
from agents.scenario_factory.execution.ports import RuntimeExecution
from agents.scenario_factory.persistence import SfxScope

from . import support
from .support import SCOPE, Composition, Requests, Runtime, Verdict, World, build_world, environment


@pytest.fixture()
def world() -> Iterator[World]:
    with tempfile.TemporaryDirectory() as directory:
        yield build_world(Path(directory).resolve())


@pytest.fixture()
def runtime(monkeypatch: pytest.MonkeyPatch) -> Runtime:
    double = Runtime()
    monkeypatch.setattr(support, "execute_scenario_task", double.execute)
    return double


def _case_ids(world: World) -> list[str]:
    return [case.test_id for case in world.order.test_plan.test_cases]


async def test_ref1_plan_runs_at_l2_through_the_canonical_execution(world: World, runtime: Runtime) -> None:
    result = await world.run()
    assert [request.message for request in runtime.requests] == _case_ids(world)
    assert {request.tenant_id for request in runtime.requests} == {"tenant-lab"}
    assert (result.code_verdict, result.blocked_reason) == ("PASSED", None)
    assert [item.case_id for item in result.observations] == _case_ids(world)
    assert result.observations[0].output == {"outcome": "ACCEPTED"}
    assert result.observations[0].evidence_refs[0].startswith("intergrax-run:")
    assert result.result_label == SCAFFOLD_LABEL
    assert result.test_plan_digest == world.order.test_plan.canonical_digest
    assert result.package_tree_digest == world.order.package.generated_tree_digest
    assert set(world.replay.tenants) == {"tenant-lab"}
    assert result.verify_digest() is result


@pytest.mark.parametrize(
    ("behaviour", "status", "verdict", "reason"),
    [
        (TaskState.FAILED, "FAILED", "FAILED", None),
        (TaskState.PARTIALLY_COMPLETED, "FAILED", "FAILED", None),
        (TaskState.WAITING_FOR_HUMAN, "BLOCKED", "BLOCKED", "POLICY"),
        (TaskState.WAITING_FOR_RESOURCES, "BLOCKED", "BLOCKED", "ENVIRONMENT"),
        (PermissionError("egress"), "BLOCKED", "BLOCKED", "POLICY"),
        (ConnectionError("down"), "BLOCKED", "BLOCKED", "ENVIRONMENT"),
        (RuntimeError("boom"), "FAILED", "ERROR", None),
    ],
)
async def test_outcome_mapping(
    world: World, runtime: Runtime, behaviour: Any, status: str, verdict: str, reason: str | None
) -> None:
    first = _case_ids(world)[0]
    runtime.behaviour[first] = behaviour
    result = await world.run()
    assert (result.observations[0].status, result.observations[0].output) == (status, None)
    assert (result.code_verdict, result.blocked_reason) == (verdict, reason)
    assert len(runtime.requests) == len(_case_ids(world))


async def test_nonconforming_package_is_not_executed(
    world: World, runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.proof import scenario_architecture_conformance as conformance

    def refuse(**_: Any) -> None:
        raise conformance.ScenarioArchitectureConformanceError(())

    monkeypatch.setattr(conformance, "assert_scenario_application_architecture", refuse)
    result = await world.run()
    assert not runtime.requests
    assert result.code_verdict == "FAILED"
    assert {item.status for item in result.observations} == {"NOT_RUN"}


@pytest.mark.parametrize(
    "composition",
    [
        Composition(environment(), runtime_mode=ScenarioRuntimeMode.PRODUCTION_ATTACHED),
        Composition(environment(), runtime_mode=None),
        Composition(environment(max_total_tokens=10_000)),
        Composition(environment(max_llm_calls=None)),
        Composition(environment(budget_enforcement_enabled=False)),
        Composition(environment(enforcement_mode="hitl")),
    ],
)
async def test_runtime_outside_the_sandbox_is_refused(world: World, runtime: Runtime, composition: Composition) -> None:
    world.composition = composition
    with pytest.raises(SandboxProfileRefused):
        await world.run()
    assert not runtime.requests


@pytest.mark.parametrize("level", ["L1", "L3"])
async def test_only_l2_runs(world: World, runtime: Runtime, level: str) -> None:
    profile = world.order.sandbox_profile.model_copy(update={"authority_level": level})
    world.order = replace(world.order, sandbox_profile=profile)
    with pytest.raises(SandboxProfileRefused):
        await world.run()
    assert not runtime.requests


async def test_open_egress_is_refused(world: World, runtime: Runtime) -> None:
    egress = c.NetworkEgress(mode="ALLOWLIST", allowlist=("example.invalid",))
    profile = world.order.sandbox_profile.model_copy(update={"network_egress": egress})
    world.order = replace(world.order, sandbox_profile=profile)
    with pytest.raises(SandboxProfileRefused, match="egress"):
        await world.run()
    assert not runtime.requests


async def test_tenant_isolation(world: World, runtime: Runtime) -> None:
    with pytest.raises(TenantScopeRefused):
        await world.run(SfxScope(tenant_id="tenant-other", workspace_id="ws-1"))
    world.composition = Composition(environment(), tenant_id="tenant-other")
    with pytest.raises(TenantScopeRefused):
        await world.run()
    with pytest.raises(TenantScopeRefused):
        await world.run(SfxScope(tenant_id="tenant-other", workspace_id="ws-1"))
    world.composition = Composition(environment())
    world.requests = Requests(tenant_id="tenant-other")
    with pytest.raises(TenantScopeRefused):
        await world.run()
    assert not runtime.requests


async def test_missing_or_foreign_approval_is_refused(world: World, runtime: Runtime) -> None:
    world.approvals.refuse = True
    with pytest.raises(RunApprovalRefused):
        await world.run()
    assert not runtime.requests


@pytest.mark.parametrize(
    "verdict",
    [
        None,
        Verdict("tenant-lab", "sha256:" + "0" * 64),
        Verdict("tenant-other", "tree"),
        Verdict("tenant-lab", "tree", passed=False),
    ],
)
async def test_safety_gates_fail_closed(world: World, runtime: Runtime, verdict: Verdict | None) -> None:
    if verdict is not None and verdict.package_tree_digest == "tree":
        verdict = replace(verdict, package_tree_digest=world.order.package.generated_tree_digest)
    world.gates.override = [verdict]
    with pytest.raises(SafetyGateRefused):
        await world.run()
    assert not runtime.requests


async def test_changed_tree_is_refused(world: World, runtime: Runtime) -> None:
    (world.order.package_root / "extra.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(DigestRefused):
        await world.run()
    assert not runtime.requests


async def test_tampered_plan_is_refused(world: World, runtime: Runtime) -> None:
    plan = world.order.test_plan
    world.order = replace(world.order, test_plan=plan.model_copy(update={"version": 2}))
    with pytest.raises(DigestRefused):
        await world.run()
    assert not runtime.requests


async def test_scaffold_runs_only_as_scaffold(world: World, runtime: Runtime) -> None:
    world.order = replace(world.order, result_label=None)
    with pytest.raises(PackageRefused) as refused:
        await world.run()
    assert isinstance(refused.value, ExecutionRefused) and refused.value.code == "sfx.execution.label"
    assert not runtime.requests


async def test_the_run_is_recorded_once_and_only_as_it_ran(world: World, runtime: Runtime) -> None:
    result = await world.run()
    scope = SfxScope(SCOPE.tenant_id, SCOPE.workspace_id)
    runs = RecordedSandboxRuns(world.records)
    record = runs.get(scope, result.scenario_id, result.run_id)
    assert record is not None and record.run == result
    measured = record.measurements.model_dump()
    assert measured["latency_p50_ms"] is not None and measured["latency_p95_ms"] is not None
    assert (measured["tokens_total"], measured["cost_minor_units"], measured["currency"]) == (None, None, None)
    runs.require_recorded(scope, result)
    fields = result.model_dump(exclude={"canonical_digest"})
    with pytest.raises(RunRecordRefused):
        runs.require_recorded(scope, type(result).sealed(**{**fields, "package_tree_digest": "sha256:" + "0" * 64}))
    runtime.requests.clear()
    with pytest.raises(RunRecordRefused):
        await world.run()
    assert runtime.requests == []


async def test_the_runtime_comes_from_the_injected_clock(world: World, runtime: Runtime) -> None:
    ticks = count()
    world.monotonic = lambda: next(ticks) * 0.25
    result = await world.run()
    scope = SfxScope(SCOPE.tenant_id, SCOPE.workspace_id)
    record = RecordedSandboxRuns(world.records).get(scope, result.scenario_id, result.run_id)
    assert record is not None and record.measurements.latency_p50_ms == 250
    assert record.measurements.cost_minor_units is None


@dataclass(frozen=True)
class _Preparing(support.SandboxRuntimeBinding):
    """Test double of a runtime that has to be started for every case."""

    preparation_seconds: float = 0.0
    work_seconds: float = 0.0
    #: Advanced by the preparation and by the work; read as the injected clock.
    clock: list[float] = field(default_factory=lambda: [0.0])

    @asynccontextmanager
    async def prepare(self, *, message: str, user_id: str, task_id: TaskId) -> AsyncIterator[PreparedCase]:
        await asyncio.sleep(self.preparation_seconds)
        self.clock[0] += 100.0
        yield _Prepared(self, message, user_id, task_id)


@dataclass
class _Prepared:
    runtime: _Preparing
    message: str
    user_id: str
    task_id: TaskId

    async def execute(self) -> RuntimeExecution:
        await asyncio.sleep(self.runtime.work_seconds)
        self.runtime.clock[0] += 0.25
        return await self.runtime.execute(message=self.message, user_id=self.user_id, task_id=self.task_id)


async def _run_preparing(world: World, **times: float) -> tuple[Any, int | None]:
    """The run and its recorded runtime, with one second of approved wall time."""
    budgets = support.BUDGETS.model_copy(update={"max_wall_time_seconds": 1})
    world.order = replace(
        world.order,
        sandbox_profile=compose_sandbox_profile(world.order.blueprint, budgets, authority_level="L2"),
    )
    preparing = _Preparing(world.composition, **times)  # type: ignore[arg-type]
    world.monotonic = lambda: preparing.clock[0]
    result = await world.runner().run(SCOPE, world.order, preparing)
    scope = SfxScope(SCOPE.tenant_id, SCOPE.workspace_id)
    record = RecordedSandboxRuns(world.records).get(scope, result.scenario_id, result.run_id)
    assert record is not None
    return result, record.measurements.latency_p50_ms


async def test_preparation_is_not_counted_as_scenario_work(world: World, runtime: Runtime) -> None:
    result, latency = await _run_preparing(world, preparation_seconds=1.5)
    assert (result.code_verdict, result.blocked_reason) == ("PASSED", None)
    assert latency == 250


async def test_a_preparation_over_its_limit_blocks_on_the_environment(
    world: World, runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "PREPARATION_LIMIT_SECONDS", 0.05)
    result, latency = await _run_preparing(world, preparation_seconds=5)
    assert (result.code_verdict, result.blocked_reason) == ("BLOCKED", "ENVIRONMENT")
    assert latency is None
    assert not runtime.requests
    assert result.observations[0].failure_cause == "sfx.execution.preparation_timeout"


async def test_work_over_the_approved_time_blocks_on_policy(world: World, runtime: Runtime) -> None:
    result, latency = await _run_preparing(world, work_seconds=5)
    assert (result.code_verdict, result.blocked_reason) == ("BLOCKED", "POLICY")
    assert result.observations[0].failure_cause == "sfx.execution.case_time_limit"
    assert latency is not None
