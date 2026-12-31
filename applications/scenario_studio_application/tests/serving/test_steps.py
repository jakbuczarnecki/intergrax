# © Artur Czarnecki. All rights reserved.

"""``sfx.read_steps``: the status of each step comes from the stored records of the scenario."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from agents.scenario_factory.services.steps import StepId, step_facts, step_findings

from scenario_studio_application.tests.serving import lifecycle_support as support

pytestmark = pytest.mark.unit

_ORDER = (
    "describe",
    "discover",
    "understand",
    "design",
    "configure",
    "approve",
    "build",
    "test",
    "run",
    "present",
    "improve",
)


@pytest.fixture
def studio(tmp_path: Any) -> Iterator[support.Studio]:
    yield support.Studio(tmp_path)


def _steps(studio: support.Studio) -> dict[str, dict[str, Any]]:
    view = studio.on("sfx.read_steps")
    assert tuple(step["step_id"] for step in view["steps"]) == _ORDER
    return {step["step_id"]: step for step in view["steps"]}


def _statuses(studio: support.Studio) -> dict[str, str | None]:
    return {step_id: step["status"] for step_id, step in _steps(studio).items()}


@pytest.mark.parametrize(
    ("state", "done", "in_progress"),
    [
        ("DRAFT", {"describe"}, set()),
        ("DISCOVERED", {"describe", "discover"}, set()),
        ("SPECIFIED", {"describe", "discover", "understand"}, set()),
        ("BLUEPRINTED", {"describe", "discover", "understand", "design"}, {"approve"}),
        ("APPROVED", {"describe", "discover", "understand", "design", "approve"}, set()),
        ("BUILT", {"describe", "discover", "understand", "design", "approve", "build"}, set()),
        ("SANDBOX_TESTED", {"describe", "discover", "understand", "design", "approve", "build", "test"}, set()),
    ],
)
def test_the_steps_follow_the_stored_records(
    studio: support.Studio, state: str, done: set[str], in_progress: set[str]
) -> None:
    studio.walk_to(state)

    found = _statuses(studio)

    assert {step_id for step_id, status in found.items() if status == "done"} == done
    assert {step_id for step_id, status in found.items() if status == "in_progress"} == in_progress
    assert {found[step_id] for step_id in set(_ORDER) - done - in_progress} == {"not_started"}


def test_an_open_interview_is_in_progress(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")
    studio.on("sfx.discovery_turn", action="START")

    step = _steps(studio)["discover"]

    assert step["status"] == "in_progress"
    assert "question" in step["reason"]


def test_a_changed_answer_invalidates_the_specification_and_a_confirmation_does_not(studio: support.Studio) -> None:
    studio.walk_to("SPECIFIED")
    specification = studio.specification
    studio.on(
        "sfx.confirm_statement",
        version=specification["version"],
        list_name="acceptance_criteria",
        entry_id=specification["acceptance_criteria"][0]["criterion_id"],
    )
    assert _statuses(studio)["understand"] == "done"

    studio.on("sfx.edit_discovery", set_facts={"group:business_rules": "Another rule."})

    step = _steps(studio)["understand"]
    assert step["status"] == "invalidated"
    assert step["record_ref"]["version"] == specification["version"]


def test_a_refused_specification_blocks_the_step_and_says_what_to_correct(studio: support.Studio) -> None:
    studio.walk_to("DISCOVERED")
    studio.refused(
        "sfx.store_specification",
        scenario_id=support.SCENARIO,
        scenario_slug="invoice_validation",
        edits={"title": ""},
    )

    step = _steps(studio)["understand"]

    assert step["status"] == "blocked"
    assert step["issues"]
    for issue in step["issues"]:
        # The code is a detail; the message a person reads holds none.
        assert issue["code"].startswith("sfx.spec.")
        assert "sfx." not in issue["message"]


def test_a_new_specification_and_blueprint_invalidate_what_was_made_of_the_old_one(studio: support.Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")
    studio.specify(title="Invoice check, second edition")
    assert _statuses(studio)["design"] == "invalidated"

    studio.design()

    found = _statuses(studio)
    assert found["design"] == "done"
    assert {found[step_id] for step_id in ("configure", "approve", "build", "test")} <= {"invalidated", "not_started"}
    assert (found["approve"], found["build"], found["test"]) == ("invalidated",) * 3
    # The tested version was changed into a new one, which is not tested yet.
    assert found["improve"] == "in_progress"


def test_a_plan_for_an_earlier_blueprint_is_invalidated(studio: support.Studio) -> None:
    studio.walk_to("BLUEPRINTED")
    studio.seed_integration_plan()
    assert _statuses(studio)["configure"] == "done"

    studio.specify(title="Invoice check, second edition")
    studio.design()

    assert _statuses(studio)["configure"] == "invalidated"


def test_a_rejection_blocks_the_approval(studio: support.Studio) -> None:
    studio.walk_to("BLUEPRINTED")
    studio.ok("sfx.reject_blueprint", support.APPROVER, scenario_id=support.SCENARIO, **studio.approval_body())

    step = _steps(studio)["approve"]

    assert step["status"] == "blocked"
    assert "rejected" in step["reason"]


def test_a_run_in_progress_and_a_broken_run_are_never_shown_as_a_finished_test(studio: support.Studio) -> None:
    studio.walk_to("BUILT")
    claims = studio.ports.sandbox_runs
    assert claims is not None
    tree = studio.job["output"]["generated_tree_digest"]

    with (
        pytest.raises(RuntimeError),
        claims.exclusive(support.SCOPE, scenario_id=support.SCENARIO, package_tree_digest=tree, run_id="run-1"),
    ):
        running = _steps(studio)["test"]
        assert running["status"] == "in_progress"
        assert running["since"] == studio.on("sfx.list_sandbox_runs")["unfinished"][0]["started_at"]
        raise RuntimeError("the sandbox broke")

    assert _statuses(studio)["test"] == "blocked"


def test_a_run_without_an_evaluation_is_not_done(studio: support.Studio) -> None:
    studio.walk_to("BUILT")
    studio.sandbox()

    step = _steps(studio)["test"]

    assert step["status"] == "in_progress"
    assert [item["evidence_ref"] for item in step["evidence"] if item["evidence_ref"]] == [
        studio.on("sfx.list_sandbox_runs")["runs"][0]["evidence_ref"]
    ]


@pytest.mark.parametrize(
    ("step_id", "unread"),
    [("approve", {"decision": None}), ("test", {"unfinished": None, "runs": (), "safety": None})],
)
def test_what_the_host_cannot_read_stays_unknown(
    studio: support.Studio, step_id: StepId, unread: dict[str, Any]
) -> None:
    studio.walk_to("SANDBOX_TESTED")
    facts = step_facts(studio.ports, support.SCOPE, support.SCENARIO)

    finding = step_findings(replace(facts, **unread))[step_id]

    assert finding.status is None
    assert finding.reason


def test_the_texts_are_read_without_a_scenario(studio: support.Studio) -> None:
    view = studio.ok("sfx.read_steps")

    assert view["scenario_id"] is None and view["lifecycle_state"] is None
    assert view["api_version"]
    assert [step["step_id"] for step in view["steps"]] == list(_ORDER)
    for step in view["steps"]:
        assert step["title"] and step["purpose"] and step["needed"]
        assert step["status"] is None and step["reason"] is None


def test_a_scenario_that_is_not_in_the_scope_has_no_steps(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")

    assert studio.refused("sfx.read_steps", scenario_id="ref2") == "sfx.persistence.not_found"
    foreign = studio.refused("sfx.read_steps", scenario_id=support.SCENARIO, workspace_id="workspace-b")
    assert foreign == "sfx.policy.not_a_workspace_member"
