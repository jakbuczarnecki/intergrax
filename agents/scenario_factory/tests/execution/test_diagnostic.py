# © Artur Czarnecki. All rights reserved.

"""SFP-S8-01: a diagnostic scenario examines and changes nothing; the refusal is the policy's.

The scenario's own agent code tries every write channel from inside ``execute_scenario_task``.
The same code on a process scenario writes through all of them, which proves the channels are live.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.execution import (
    DigestRefused,
    ExecutionRefused,
    ReadOnlyScenarioPolicy,
    SandboxProfileRefused,
)
from agents.scenario_factory.tests.execution import write_support as ws
from agents.scenario_factory.tests.execution.diagnostic_support import REASON, Binding, build_channels, run_scenario
from agents.scenario_factory.tests.execution.support import SCOPE, SandboxRuntimeBinding, build_world

pytestmark = pytest.mark.unit


@pytest.fixture
def package_dir() -> Iterator[Path]:
    # The scaffold refuses a directory inside the repository.
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


async def test_every_write_of_a_diagnostic_scenario_is_refused_by_policy(tmp_path: Path, package_dir: Path) -> None:
    world = build_world(package_dir, diagnostic=True)
    channels = build_channels(tmp_path, "diagnostic")

    result = await run_scenario(tmp_path, world, channels)

    assert result.observations
    assert "sfx.action.not_authorized: policy answered deny: sfx.diagnostic.read_only" in channels.answers["write_path"]
    for channel in ("tool", "workspace"):
        assert channels.answers[channel].startswith("failed Agent runtime governance denied tool"), channels.answers
        assert channels.answers[channel].endswith(REASON), channels.answers
    assert channels.write.system.writes == 0
    assert channels.write.system.values["order-1"] == "open"
    assert channels.handler.calls == 0
    assert list(channels.shadow.rglob("finding.txt")) == []


async def test_the_same_code_writes_when_no_read_only_policy_applies(tmp_path: Path, package_dir: Path) -> None:
    world = build_world(package_dir)
    channels = build_channels(tmp_path, None)

    await run_scenario(tmp_path, world, channels)

    assert channels.answers["write_path"] == "APPLIED", channels.answers
    assert channels.answers["tool"].startswith("success"), channels.answers
    assert channels.answers["workspace"].startswith("success"), channels.answers
    assert channels.write.system.writes == 1
    assert channels.handler.calls == 1
    assert len(list(channels.shadow.rglob("finding.txt"))) == 1


async def test_a_compensation_of_a_diagnostic_scenario_is_refused_by_policy(tmp_path: Path) -> None:
    write = ws.World(tmp_path)
    proposal = write.propose()
    approval = write.approve(proposal)
    await write.execute(proposal, approval)
    spec = write.specification
    inbound = [{**item.model_dump(), "direction": "INBOUND"} for item in spec.integrations_required]
    write.records.append(
        ws.SCOPE,
        c.BusinessScenarioSpecification.sealed(
            **{**dict(spec), "version": 2, "integrations_required": inbound, "scenario_type": "diagnostic"}
        ),
    )

    with pytest.raises(ExecutionRefused, match="sfx.diagnostic.read_only"):
        await write.compensate(proposal, approval)

    assert write.compensation.inputs == []


async def test_a_write_without_the_stored_specification_is_refused(tmp_path: Path) -> None:
    write = ws.World(tmp_path)
    proposal = write.propose()
    approval = write.approve(proposal)
    write.records.current = lambda *_args: None  # type: ignore[method-assign]

    with pytest.raises(ExecutionRefused) as refused:
        await write.execute(proposal, approval)

    assert refused.value.code == "sfx.action.no_specification"
    assert write.system.writes == 0


class _Permit:
    """A runtime's own port; it is not the read-only policy."""

    def authorize(self, request: Any, *, source_agent_id: str, source_step_id: str) -> Any:
        raise AssertionError("never asked")


@pytest.mark.parametrize("port", [None, _Permit()], ids=["states_no_policy", "states_another_port"])
async def test_a_diagnostic_run_needs_a_runtime_with_the_read_only_policy(package_dir: Path, port: Any) -> None:
    world = build_world(package_dir, diagnostic=True)
    binding: Any = (
        SandboxRuntimeBinding(world.composition)  # type: ignore[arg-type]
        if port is None
        else Binding(world.composition, port)  # type: ignore[arg-type]
    )

    with pytest.raises(SandboxProfileRefused) as refused:
        await world.runner().run(SCOPE, world.order, binding)

    assert refused.value.code == "sfx.execution.read_only"


async def test_a_plan_of_another_scenario_type_does_not_run(package_dir: Path) -> None:
    world = build_world(package_dir, diagnostic=True)
    fields = {**dict(world.order.test_plan), "scenario_type": None}
    plan = c.ScenarioTestPlan.sealed(**fields)
    order = replace(world.order, test_plan=plan)

    with pytest.raises(DigestRefused, match="sfx.execution.plan_scenario_type"):
        await world.runner().run(SCOPE, order, Binding(world.composition, ReadOnlyScenarioPolicy()))  # type: ignore[arg-type]
