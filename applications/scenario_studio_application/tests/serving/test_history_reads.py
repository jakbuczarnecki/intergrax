# © Artur Czarnecki. All rights reserved.

"""Runs, missions, candidates, evidence, rule coverage and version comparison of one scenario."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from agents.scenario_factory.services import history_reads
from agents.scenario_factory.services.rule_checks import last_run_failures

from scenario_studio_application.tests.serving import lifecycle_support as support

pytestmark = pytest.mark.unit

_BLUEPRINT = f"sfx:{support.SCENARIO}:blueprint"


@pytest.fixture
def studio(tmp_path: Any) -> Iterator[support.Studio]:
    yield support.Studio(tmp_path)


def test_an_evaluated_run_is_listed_with_the_references_a_person_needs(studio: support.Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")

    [run] = studio.on("sfx.list_sandbox_runs")["runs"]
    [mission] = studio.on("sfx.list_missions")["missions"]
    candidates = studio.on("sfx.list_candidates")["candidates"]

    assert run["blueprint_version"] == 1
    assert run["job_id"] == studio.job_id()
    assert run["job_ids"] == [studio.job_id()]
    assert run["isolation"] is None
    assert run["evidence_ref"].startswith(f"sfx-run:{support.SCENARIO}:")
    assert mission["mission_id"] == support.MISSION_ID
    assert all(item["mission_id"] == support.MISSION_ID for item in candidates)


def test_a_manual_mission_shows_the_phase_of_its_candidate_beside_its_own(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")
    [before] = studio.on("sfx.list_missions")["missions"]
    for step in (studio.plan, studio.submit, studio.run_job, studio.sandbox, studio.seed_candidate, studio.evaluate):
        step()

    [after] = studio.on("sfx.list_missions")["missions"]

    assert (before["execution_mode"], before["phase"], before["candidate_phase"]) == ("MANUAL", "GOAL_LOCKED", None)
    # The mission record does not change in this mode; its candidate says how far the work is.
    [candidate] = studio.on("sfx.list_candidates")["candidates"]
    assert (after["phase"], after["candidate_phase"]) == ("GOAL_LOCKED", candidate["phase"])
    assert candidate["phase"] == "EVALUATED"


def test_a_package_in_a_run_is_listed_since_when_and_not_started_again(studio: support.Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")
    assert studio.on("sfx.list_sandbox_runs")["unfinished"] == []
    claims = studio.ports.sandbox_runs
    assert claims is not None
    tree = studio.job["output"]["generated_tree_digest"]
    body = {"scenario_id": support.SCENARIO, **studio.sandbox_body("run-3")}

    with claims.exclusive(support.SCOPE, scenario_id=support.SCENARIO, package_tree_digest=tree, run_id="run-2"):
        listed = studio.on("sfx.list_sandbox_runs")
        status, refusal = studio.post("sfx.run_sandbox", **body)
        [running] = listed["unfinished"]

        assert (running["run_id"], running["job_id"], running["state"]) == ("run-2", studio.job_id(), "IN_PROGRESS")
        assert running["started_at"]
        # It is not among the finished runs, and the refusal says since when it goes on.
        assert [run["run_id"] for run in listed["runs"]] == ["run-1"]
        assert status == 409
        assert refusal["sfx.error"]["code"] == "sfx.execution.run_in_progress"
        assert running["started_at"] in refusal["sfx.error"]["message"]

    studio.on("sfx.run_sandbox", **studio.sandbox_body("run-3"))
    listed = studio.on("sfx.list_sandbox_runs")
    assert listed["unfinished"] == []
    assert {run["run_id"] for run in listed["runs"]} == {"run-1", "run-3"}


def test_a_run_that_broke_is_listed_as_stopped_and_not_as_a_result(studio: support.Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")
    claims = studio.ports.sandbox_runs
    assert claims is not None
    tree = studio.job["output"]["generated_tree_digest"]

    with (
        pytest.raises(RuntimeError),
        claims.exclusive(support.SCOPE, scenario_id=support.SCENARIO, package_tree_digest=tree, run_id="run-2"),
    ):
        raise RuntimeError("the sandbox broke")

    listed = studio.on("sfx.list_sandbox_runs")
    [stopped] = listed["unfinished"]
    assert (stopped["run_id"], stopped["state"]) == ("run-2", "STOPPED")
    assert [run["run_id"] for run in listed["runs"]] == ["run-1"]


def test_a_run_names_every_job_that_delivered_its_package(
    studio: support.Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    studio.walk_to("SANDBOX_TESTED")
    stored = history_reads.current_records

    def with_an_older_job(records: Any, scope: Any, scenario_id: str, kind: str, model: Any) -> list[Any]:
        found = list(stored(records, scope, scenario_id, kind, model))
        if kind != history_reads.ENGINEERING_JOB_KIND:
            return found
        [(artifact_id, job)] = found
        older = job.model_copy(update={"created_at": "2000-01-01T00:00:00.000000Z"})
        return [(artifact_id, job), (artifact_id.rsplit(":", 1)[0] + ":job-older", older)]

    monkeypatch.setattr(history_reads, "current_records", with_an_older_job)

    [run] = studio.on("sfx.list_sandbox_runs")["runs"]
    assert (run["job_id"], run["job_ids"]) == (studio.job_id(), ["job-older", studio.job_id()])


def test_a_run_too_large_to_be_read_whole_is_read_without_its_outputs(
    studio: support.Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    studio.walk_to("SANDBOX_TESTED")
    [run] = studio.on("sfx.list_sandbox_runs")["runs"]
    whole = studio.on("sfx.read_evidence", evidence_ref=run["evidence_ref"])
    monkeypatch.setattr(history_reads, "MAX_EVIDENCE_CHARS", len(whole["text_untrusted"]) - 1)

    view = studio.on("sfx.read_evidence", evidence_ref=run["evidence_ref"])

    assert (whole["outputs_omitted"], view["outputs_omitted"]) == (False, True)
    full, short = (json.loads(item["text_untrusted"])["run"] for item in (whole, view))
    assert any(item["output_json"] for item in full["observations"])
    assert [{**item, "output_json": None} for item in full["observations"]] == short["observations"]
    assert short["run_id"] == "run-1"
    monkeypatch.setattr(history_reads, "MAX_EVIDENCE_CHARS", 10)
    refusal = studio.refused("sfx.read_evidence", scenario_id=support.SCENARIO, evidence_ref=run["evidence_ref"])
    assert refusal == "sfx.validation.failed"


def test_evidence_is_read_by_the_recorded_reference_only(studio: support.Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")
    [run] = studio.on("sfx.list_sandbox_runs")["runs"]

    view = studio.on("sfx.read_evidence", evidence_ref=run["evidence_ref"])

    assert view["evidence_ref"] == run["evidence_ref"]
    assert view["content_digest"] == run["record_ref"]["canonical_digest"]
    assert view["text_untrusted"]
    for foreign in (run["evidence_ref"][:-1] + "0x", "run:run-1", "sfx-run:other:key:sha256"):
        assert (
            studio.refused("sfx.read_evidence", scenario_id=support.SCENARIO, evidence_ref=foreign)
            == "sfx.persistence.not_found"
        )


def test_a_rule_without_a_linked_case_is_said_to_be_unchecked(studio: support.Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")
    [run] = studio.on("sfx.list_sandbox_runs")["runs"]

    package = studio.on("sfx.read_approval_package", version=1)
    coverage = studio.on("sfx.read_rule_checks", run_id=run["run_id"])

    assert package["rule_checks"]
    for check in package["rule_checks"]:
        assert check["test_note"] == (None if check["test_ids"] else "no test case is linked")
    for row in coverage["rules"]:
        assert (row["run_note"] == "not checked by this run") is (not row["results"])


def test_two_versions_are_compared_and_a_foreign_artifact_is_refused(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")

    view = studio.on("sfx.compare_versions", artifact_id=_BLUEPRINT, from_version=1, to_version=1)

    assert view["changes"] == []
    assert (
        studio.refused(
            "sfx.compare_versions",
            scenario_id=support.SCENARIO,
            artifact_id=f"sfx:{support.SCENARIO}:lifecycle",
            from_version=1,
            to_version=1,
        )
        == "sfx.validation.failed"
    )


def test_lifecycle_events_name_the_door_of_the_request(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")

    events = studio.on("sfx.list_versions", artifact_id=f"sfx:{support.SCENARIO}:lifecycle")["versions"]
    last = studio.on(
        "sfx.read_version",
        artifact_id=f"sfx:{support.SCENARIO}:lifecycle",
        version=events[-1]["artifact_ref"]["version"],
    )

    assert last["door"] == "STUDIO"


def test_the_failed_cases_of_the_last_run_are_read_for_the_named_version(studio: support.Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")
    [run] = studio.on("sfx.list_sandbox_runs")["runs"]
    records = studio.ports.records
    assert records is not None

    found = last_run_failures(records, support.SCOPE, support.SCENARIO, {run["blueprint_digest"]: 1})

    assert found is not None
    assert found.run_id == run["run_id"]
    assert found.blueprint_version == 1
    assert last_run_failures(records, support.SCOPE, support.SCENARIO, {}) is None


def test_a_catalog_is_read_without_a_scenario_and_without_derived_members(studio: support.Studio) -> None:
    view = studio.ok(
        "sfx.catalog_list",
        schema_version="sfx.catalog_list_request.v1",
        workspace_id=support.WORKSPACE,
        tag=None,
        include_retired=False,
    )

    assert view["entries"] == []
