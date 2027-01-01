# © Artur Czarnecki. All rights reserved.

"""A runtime that must isolate its package: attested before the run, named in the run record."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.execution import IsolationRefused, PackageProof, RecordedSandboxRuns, RunIsolation
from agents.scenario_factory.services import history_reads

from . import support
from .support import SCOPE, Runtime, SandboxRuntimeBinding, World, build_world

_ISOLATION = RunIsolation(provider_id="fake-provider", isolation_tier="container")


@dataclass(frozen=True)
class _Isolated(SandboxRuntimeBinding):
    refuse: bool = False

    async def require_isolation(self) -> RunIsolation:
        if self.refuse:
            raise IsolationRefused("sfx.execution.isolation_egress", "no attested denial of egress")
        return _ISOLATION


@pytest.fixture()
def world() -> Iterator[World]:
    with tempfile.TemporaryDirectory() as directory:
        yield build_world(Path(directory).resolve())


@pytest.fixture()
def runtime(monkeypatch: pytest.MonkeyPatch) -> Runtime:
    double = Runtime()
    monkeypatch.setattr(support, "execute_scenario_task", double.execute)
    return double


def _recorded(world: World) -> Any:
    return RecordedSandboxRuns(world.records).get(SCOPE, world.order.blueprint.scenario_id, world.order.run_id)


async def _run(world: World, *, refuse: bool = False) -> Any:
    binding = _Isolated(world.composition, refuse=refuse)  # type: ignore[arg-type]
    return await world.runner().run(SCOPE, world.order, binding)


async def test_the_record_names_the_attested_isolation(world: World, runtime: Runtime) -> None:
    await _run(world)

    record = _recorded(world)
    assert record.isolation == _ISOLATION
    assert record.model_dump(mode="json")["isolation"] == {
        "provider_id": "fake-provider",
        "isolation_tier": "container",
    }
    listed = history_reads._run_summary(world.records, SCOPE, record.scenario_id, record, {}, {}, ())
    assert listed.isolation == _ISOLATION


async def test_a_record_of_a_run_without_isolation_has_no_such_member(world: World, runtime: Runtime) -> None:
    await world.run()

    assert "isolation" not in _recorded(world).model_dump(mode="json")


async def test_a_refused_isolation_runs_no_case_and_records_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def _counted(*args: Any, **kwargs: Any) -> Any:
        calls.append("case")
        raise AssertionError("no case may run")

    monkeypatch.setattr(support, "execute_scenario_task", _counted)

    with pytest.raises(IsolationRefused):
        await _run(world, refuse=True)

    assert calls == []
    assert _recorded(world) is None


async def test_a_proof_suite_is_refused_because_it_runs_outside_the_sandbox(world: World, runtime: Runtime) -> None:
    world.order = replace(world.order, proof=PackageProof.__new__(PackageProof))

    with pytest.raises(IsolationRefused) as refused:
        await _run(world)

    assert refused.value.code == "sfx.execution.proof_outside_isolation"
