# © Artur Czarnecki. All rights reserved.

"""SFP-S10-04: ``measuring`` is read-only wherever the scenario type decides, by the one predicate."""

from __future__ import annotations

import ast
import tempfile
from collections import Counter
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import BlueprintError, compose_blueprint
from agents.scenario_factory.execution import ReadOnlyScenarioPolicy, SandboxProfileRefused, scenario_authorization
from agents.scenario_factory.execution.admission import admit
from agents.scenario_factory.tests.blueprint.support import NOW, composed
from agents.scenario_factory.tests.execution import write_support as ws
from agents.scenario_factory.tests.execution.support import SCOPE, SandboxRuntimeBinding, build_world
from agents.scenario_factory.tests.testplan.support import specification

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
#: Only a diagnostic run produces findings; this comparison permits nothing to be written and refuses every other type.
#: Only a diagnosis may be scheduled: the other one refuses a schedule for every other type.
ONE_TYPE_ON_PURPOSE = {"discovery/finding_service.py": 1, "scheduling/service.py": 1}
TYPES = sorted(c.READ_ONLY_SCENARIO_TYPES)


def test_every_stated_type_is_read_only() -> None:
    assert set(get_args(c.ScenarioType)) == c.READ_ONLY_SCENARIO_TYPES == {"diagnostic", "measuring"}


def test_no_source_decides_by_the_name_of_one_type() -> None:
    """A place that compares with one type would leave the other writable."""
    offending: list[str] = []
    for path in sorted(_ROOT.rglob("*.py")):
        if "tests" in path.relative_to(_ROOT).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.Compare, ast.MatchValue)):
                continue
            values = [node.value] if isinstance(node, ast.MatchValue) else [node.left, *node.comparators]
            flat = [item for value in values for item in ast.walk(value)]
            if any(isinstance(item, ast.Constant) and item.value in get_args(c.ScenarioType) for item in flat):
                offending.append(path.relative_to(_ROOT).as_posix())
    assert dict(Counter(offending)) == ONE_TYPE_ON_PURPOSE


@pytest.mark.parametrize("scenario_type", TYPES)
def test_the_specification_declares_inbound_integrations_only(scenario_type: str) -> None:
    with pytest.raises(ValidationError, match=f"sfx.spec.{scenario_type}_writes"):
        specification(
            scenario_type=scenario_type,
            integrations_required=[{"integration_id": "erp", "purpose": "synthetic", "direction": "BIDIRECTIONAL"}],
        )


@pytest.mark.parametrize("scenario_type", TYPES)
def test_the_composer_and_the_blueprint_allow_no_write_tool(scenario_type: str) -> None:
    inbound = [{"integration_id": "erp", "purpose": "synthetic", "direction": "INBOUND"}]
    built = composed(scenario_type=scenario_type, integrations_required=inbound)
    writing = c.AllowedTool(tool_id="tool:tools.ref1:erp.post", side_effect="WRITE")
    with pytest.raises(BlueprintError) as caught:
        compose_blueprint(
            built.spec,
            built.report,
            agents=built.blueprint.agents,
            tools=(writing,),
            configuration_refs={},
            artifact_id="bp-1",
            created_at=NOW,
            created_by=built.blueprint.created_by,
        )
    assert caught.value.code == f"sfx.blueprint.{scenario_type}_write_tool"
    fields = {key: value for key, value in dict(built.blueprint).items() if key != "canonical_digest"}
    with pytest.raises(ValidationError, match=f"sfx.blueprint.{scenario_type}_write_tool"):
        c.ScenarioBlueprint.sealed(**{**fields, "tool_allowlist": (writing,)})


@pytest.mark.parametrize("scenario_type", TYPES)
def test_the_authorization_port_of_a_read_only_type_denies(scenario_type: str) -> None:
    port = scenario_authorization(scenario_type, ws.Authorization.__new__(ws.Authorization))  # type: ignore[arg-type]
    assert isinstance(port, ReadOnlyScenarioPolicy)


@pytest.mark.parametrize("scenario_type", TYPES)
async def test_the_write_path_refuses_a_read_only_scenario(tmp_path: Path, scenario_type: str) -> None:
    world = ws.World(tmp_path)
    current = world.specification
    fields = {key: value for key, value in dict(current).items() if key != "canonical_digest"}
    inbound = tuple(item.model_copy(update={"direction": "INBOUND"}) for item in current.integrations_required)
    changed = {**fields, "version": 2, "scenario_type": scenario_type, "integrations_required": inbound}
    world.records.append(ws.SCOPE, c.BusinessScenarioSpecification.sealed(**changed))
    proposal = world.propose()
    approval = world.approve(proposal)
    with pytest.raises(ValueError, match=f"sfx.action.not_authorized: policy answered deny: sfx.{scenario_type}"):
        await world.execute(proposal, approval)
    assert world.system.writes == 0


@pytest.mark.parametrize("scenario_type", TYPES)
def test_admission_needs_a_runtime_with_the_read_only_policy(scenario_type: str) -> None:
    with tempfile.TemporaryDirectory() as directory:
        world = build_world(Path(directory), scenario_type=scenario_type)
        runtime = SandboxRuntimeBinding(world.composition)  # type: ignore[arg-type]
        with pytest.raises(SandboxProfileRefused) as caught:
            admit(SCOPE, world.order, runtime, approvals=world.approvals, safety_gates=world.gates)
        assert caught.value.code == "sfx.execution.read_only"
