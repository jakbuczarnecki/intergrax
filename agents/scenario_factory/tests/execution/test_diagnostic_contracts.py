# © Artur Czarnecki. All rights reserved.

"""SFP-S8-01: the diagnostic type in the specification, the blueprint and the test plan."""

from __future__ import annotations

from datetime import datetime

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import BlueprintError, BlueprintState, compose_blueprint, semantic_diff
from agents.scenario_factory.testplan import PlanningInputError, parse_planning_request, plan_scenario_tests
from agents.scenario_factory.tests.blueprint.support import composed
from agents.scenario_factory.tests.execution.support import SCOPE, diagnostic_payload
from agents.scenario_factory.tests.testplan.support import blueprint as planned_blueprint
from agents.scenario_factory.tests.testplan.support import payload, specification

pytestmark = pytest.mark.unit


def test_records_of_the_process_type_carry_no_new_member() -> None:
    fields = payload()
    plan = plan_scenario_tests(SCOPE, parse_planning_request(fields))
    for record in (fields["specification"], fields["blueprint"], plan):
        assert "scenario_type" not in record.model_dump(mode="json")
        stated = type(record).sealed(**{**dict(record), "scenario_type": None})
        assert stated.canonical_digest == record.canonical_digest


def test_the_type_is_carried_from_the_specification_to_the_plan() -> None:
    fields = diagnostic_payload()
    plan = plan_scenario_tests(SCOPE, parse_planning_request(fields))
    assert plan.scenario_type == "diagnostic"
    assert plan.model_dump(mode="json")["scenario_type"] == "diagnostic"

    done = composed(scenario_type="diagnostic", integrations_required=_inbound())
    assert done.blueprint.scenario_type == "diagnostic"


def _inbound() -> list[dict[str, str]]:
    return [{"integration_id": "erp", "purpose": "synthetic", "direction": "INBOUND"}]


def test_a_blueprint_that_drops_the_type_is_not_planned() -> None:
    fields = diagnostic_payload()
    fields["blueprint"] = planned_blueprint(fields["specification"], tool_allowlist=[])

    with pytest.raises(PlanningInputError) as refused:
        plan_scenario_tests(SCOPE, parse_planning_request(fields))

    assert refused.value.code == "sfx.testplan.scenario_type"


@pytest.mark.parametrize("direction", ["OUTBOUND", "BIDIRECTIONAL"])
def test_a_diagnostic_specification_declares_no_writing_integration(direction: str) -> None:
    with pytest.raises(ValueError, match="sfx.spec.diagnostic_writes"):
        specification(
            scenario_type="diagnostic",
            integrations_required=[{"integration_id": "erp", "purpose": "p", "direction": direction}],
        )


def test_an_unknown_scenario_type_is_refused() -> None:
    with pytest.raises(ValueError, match="scenario_type"):
        specification(scenario_type="repair")


def test_a_diagnostic_blueprint_allows_no_write_tool() -> None:
    spec = diagnostic_payload()["specification"]
    write_tool = {"tool_id": "tool:erp.write", "side_effect": "WRITE"}

    with pytest.raises(ValueError, match="sfx.blueprint.diagnostic_write_tool"):
        planned_blueprint(spec, scenario_type="diagnostic", tool_allowlist=[write_tool])


def test_composing_a_diagnostic_blueprint_with_a_write_tool_is_a_coded_refusal() -> None:
    done = composed(scenario_type="diagnostic", integrations_required=_inbound())
    tool = done.blueprint.tool_allowlist[0]

    with pytest.raises(BlueprintError) as refused:
        compose_blueprint(
            done.spec,
            done.report,
            agents=done.blueprint.agents,
            tools=(c.AllowedTool(tool_id=tool.tool_id, side_effect="WRITE"),),
            configuration_refs={},
            artifact_id=done.blueprint.artifact_id,
            created_at=datetime.fromisoformat(done.blueprint.created_at),
            created_by=done.blueprint.created_by,
        )

    assert refused.value.code == "sfx.blueprint.diagnostic_write_tool"


def test_a_change_of_scenario_type_is_shown_in_the_semantic_diff() -> None:
    process = composed(integrations_required=_inbound())
    diagnostic = composed(scenario_type="diagnostic", integrations_required=_inbound())

    changes = semantic_diff(
        BlueprintState(process.spec, process.report, process.blueprint),
        BlueprintState(diagnostic.spec, diagnostic.report, diagnostic.blueprint),
    )

    assert ("goal", "scenario_type", "CHANGED") in [(item.section, item.key, item.change) for item in changes.changes]
