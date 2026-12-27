# © Artur Czarnecki. All rights reserved.

"""Approval forgery, replay and tree tampering between the real approval, scaffold and runner."""

from __future__ import annotations

import dataclasses
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import compose_sandbox_profile
from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.execution import ExecutionRefused, RunApprovalRefused
from agents.scenario_factory.testplan import parse_planning_request, plan_scenario_tests
from agents.scenario_factory.tests.blueprint.support import Harness, evidence, principal, proposal
from agents.scenario_factory.tests.execution import support
from agents.scenario_factory.tests.execution.support import BUDGETS, SCOPE, Runtime, World, build_world
from agents.scenario_factory.tests.testplan.support import payload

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


@dataclasses.dataclass
class Approved:
    """The world's blueprint approved by the real approval service."""

    harness: Harness
    view: c.ScenarioApprovalRef


@pytest.fixture()
def approved(world: World) -> Approved:
    harness = Harness()
    blueprint = world.order.blueprint
    view = harness.service.approve(
        approval_kind="BLUEPRINT_APPROVAL",
        artifact=blueprint,
        reviewed_digest=blueprint.canonical_digest,
        version_ref=harness.publish(blueprint),
        decision_proposal=proposal(),
        approver=evidence(),
        principal=principal(),
        contributors=(),
    )
    world.approvals = harness.service  # type: ignore[assignment]
    world.order = dataclasses.replace(world.order, approval=view)
    return Approved(harness, view)


def _resealed[Record: c.SfxRecord](record: Record, **changes: Any) -> Record:
    """A self-consistent forgery: the attacker can always recompute the digest."""
    forged = record.model_copy(update=changes)
    return forged.model_copy(update={"canonical_digest": canonical_digest(forged)})


async def _refused(world: World, runtime: Runtime) -> None:
    with pytest.raises(RunApprovalRefused):
        await world.run()
    assert runtime.requests == []


async def test_the_genuine_approval_is_the_control_case(world: World, approved: Approved, runtime: Runtime) -> None:
    await world.run()
    assert len(runtime.requests) == len(world.order.test_plan.test_cases)


@pytest.mark.parametrize("forgery", ["binding", "approver", "decision"])
async def test_a_resealed_approval_view_runs_nothing(
    world: World, approved: Approved, runtime: Runtime, forgery: str
) -> None:
    view = approved.view
    changes: dict[str, Any] = {
        "binding": {"binding_id": "forged-binding"},
        "approver": {"approver": view.approver.model_copy(update={"principal_id": "user-operator"})},
        "decision": {
            "decision_proposal_ref": view.decision_proposal_ref.model_copy(
                update={"decision_id": proposal().identity.decision_id}
            )
        },
    }[forgery]
    world.order = dataclasses.replace(world.order, approval=_resealed(view, **changes))
    await _refused(world, runtime)


async def test_an_approval_issued_by_another_authority_runs_nothing(
    world: World, approved: Approved, runtime: Runtime
) -> None:
    world.approvals = Harness().service  # type: ignore[assignment]
    await _refused(world, runtime)


@pytest.mark.parametrize("digest_swapped", [False, True])
async def test_an_approval_replayed_for_a_changed_blueprint_runs_nothing(
    world: World, approved: Approved, runtime: Runtime, digest_swapped: bool
) -> None:
    changed = _resealed(world.order.blueprint, created_at="2030-01-01T00:00:00Z")
    plan = plan_scenario_tests(SCOPE, parse_planning_request({**payload(), "blueprint": changed}))
    view = approved.view
    if digest_swapped:
        view = _resealed(view, approved_artifact_digest=changed.canonical_digest)
    world.order = dataclasses.replace(
        world.order,
        blueprint=changed,
        test_plan=plan,
        approval=view,
        sandbox_profile=compose_sandbox_profile(changed, BUDGETS, authority_level="L2"),
    )
    await _refused(world, runtime)


async def test_compiled_code_planted_in_the_approved_tree_is_refused(world: World, runtime: Runtime) -> None:
    # EXPECTED FAILURE (finding F1): the tree digest skips __pycache__, so admission does not see it.
    package_id = world.order.package.package.package_id
    cache = world.order.package_root / "applications" / package_id / "__pycache__"
    cache.mkdir()
    (cache / "scenario.cpython-312.pyc").write_bytes(b"not the approved source")
    with pytest.raises(ExecutionRefused):
        await world.run()
    assert runtime.requests == []


async def test_a_tree_changed_by_the_run_itself_yields_no_result(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    target = next(path for path in world.order.package_root.rglob("*.py"))
    double = Runtime()

    async def _tamper(composition: Any, request: Any) -> Any:
        target.write_text(target.read_text(encoding="utf-8") + "\n# changed during the run\n", encoding="utf-8")
        return await double.execute(composition, request)

    monkeypatch.setattr(support, "execute_scenario_task", _tamper)
    with pytest.raises(ExecutionRefused):
        await world.run()
