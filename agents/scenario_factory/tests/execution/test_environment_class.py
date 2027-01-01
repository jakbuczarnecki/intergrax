# © Artur Czarnecki. All rights reserved.

"""SFP-S7-01: every run records its environment class; no run path takes customer data."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from agents.scenario_factory.blueprint import compose_sandbox_profile
from agents.scenario_factory.execution import RecordedSandboxRuns, SandboxProfileRefused
from agents.scenario_factory.intake.environment import DecisionReference
from agents.scenario_factory.persistence import SfxScope

from . import support
from .support import SCOPE, Runtime, World, build_world

pytestmark = pytest.mark.unit


@pytest.fixture()
def world() -> Iterator[World]:
    with tempfile.TemporaryDirectory() as directory:
        yield build_world(Path(directory).resolve())


@pytest.fixture()
def runtime(monkeypatch: pytest.MonkeyPatch) -> Runtime:
    double = Runtime()
    monkeypatch.setattr(support, "execute_scenario_task", double.execute)
    return double


def _profile(world: World, **options: object) -> None:
    profile = compose_sandbox_profile(
        world.order.blueprint,
        support.BUDGETS,
        authority_level="L2",
        **options,  # type: ignore[arg-type]
    )
    world.order = replace(world.order, sandbox_profile=profile)


@pytest.mark.parametrize("environment_class", ["LAB", "CUSTOMER_SANDBOX", "SHADOW"])
async def test_the_class_is_recorded_in_the_run(world: World, runtime: Runtime, environment_class: str) -> None:
    _profile(world, environment_profile=environment_class)

    result = await world.run()

    scope = SfxScope(SCOPE.tenant_id, SCOPE.workspace_id)
    record = RecordedSandboxRuns(world.records).get(scope, result.scenario_id, result.run_id)
    assert record is not None
    assert (result.environment_class, record.run.environment_class) == (environment_class, environment_class)


async def test_a_profile_for_customer_data_is_not_run(world: World, runtime: Runtime) -> None:
    decisions = tuple(
        DecisionReference(decision_id=item, reference=f"decisions/{item}", signed_by="operator-1")
        for item in ("OD-P-01", "OD-P-03")
    )
    _profile(world, environment_profile="CUSTOMER_SANDBOX", data_origin="CUSTOMER", decisions=decisions)

    with pytest.raises(SandboxProfileRefused) as refused:
        await world.run()

    assert refused.value.code == "sfx.execution.customer_data"
    assert not runtime.requests
