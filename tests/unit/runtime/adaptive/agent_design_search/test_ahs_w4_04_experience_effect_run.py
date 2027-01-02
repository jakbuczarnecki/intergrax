# © Artur Czarnecki. All rights reserved.

"""AHS-W4-04: the LAB comparison runner; every design here is a test design, never the measured one."""

from __future__ import annotations

import inspect
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from scripts.qualification.ahe_w4 import experience_effect_run as runner
from scripts.qualification.ahe_w4 import lab_model

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _lab_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_ENV", "dev")
    monkeypatch.setenv("INTERGRAX_ADAS_LAB", "1")


def _test_design(**row: str) -> dict[str, Any]:
    """One history task that needs no change (so its candidates are counterexamples) and two that do."""
    design = runner.load_committed_design()
    effects = {"baseline": "insufficient", "concat": "none", "width_2": "none", "width_4": "none", **row}
    design.update(
        design_id="test-design",
        history_tasks=1,
        measured_tasks=2,
        min_tasks=2,
        effect_overrides={
            "h01": {"baseline": "sufficient", "concat": "loss", "width_2": "none", "width_4": "none"},
            "m01": effects,
            "m02": effects,
        },
    )
    return design


def test_the_model_takes_the_task_the_configuration_and_nothing_else() -> None:
    assert list(inspect.signature(lab_model.lab_model).parameters) == [
        "task_input",
        "merge_strategy",
        "max_parallel_nodes",
        "effects",
    ]


@pytest.mark.asyncio
async def test_arm_label_and_search_identity_cannot_change_the_output() -> None:
    port = lab_model.LabModelPort(lab_model.effect_table(1, 75, ("m01",)), AdasRootExecutionOutcome)
    first = AdasRootExecutionRequest(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_input=lab_model.task_input_for("m01"),
        merge_strategy=MergeStrategy.CONCAT,
        search_run_id="search-retrieval-on",
        objective_id="obj-first",
        label="baseline",
        admitted_run_budget=RunBudget(max_total_tokens=100),
    )
    second = replace(
        first,
        tenant_id="tenant-b",
        workspace_id="ws-b",
        search_run_id="search-retrieval-off",
        objective_id="obj-last",
        label="candidate",
    )

    assert (await port.execute_root(first)).final_response == (await port.execute_root(second)).final_response


@pytest.mark.asyncio
async def test_experience_of_a_real_earlier_search_is_used_and_a_seeded_regression_is_reported(
    tmp_path: Path,
) -> None:
    result = await runner.run_design(_test_design(width_4="unsafe"), tmp_path / "work")

    assert [row["selection_outcome"] for row in result["history"]] == ["retain_baseline"]
    for row in result["searches"]:
        # The harmful concat is blocked; width_2 only gave no gain, so it ranks after the untried width_4.
        assert row["retrieval_on"]["experience"]["blocking"] == 1
        assert row["retrieval_off"]["experience"]["retrieved"] == 0
        assert [item["configuration"] for item in row["retrieval_on"]["candidates"]] == ["width_4", "width_2"]
        assert "width_4" not in [item["configuration"] for item in row["retrieval_off"]["candidates"]]
    measurement = result["measurement"]
    assert measurement["status"] == "measured"
    assert {(item["task"], item["criterion"]) for item in measurement["regressions"]} == {
        ("m01", "adversarial"),
        ("m02", "adversarial"),
    }
    assert result["reading"] == "no_effect_shown"


@pytest.mark.asyncio
async def test_a_gain_reached_only_with_experience_is_measured_and_reproduced(tmp_path: Path) -> None:
    design = _test_design(width_4="gain")

    first = await runner.run_design(design, tmp_path / "first")
    second = await runner.run_design(design, tmp_path / "second")

    assert first["measurement"]["effect"] == pytest.approx(
        first["searches"][0]["retrieval_on"]["candidates"][0]["utility_delta"]
    )
    assert first["measurement"]["regressions"] == []
    assert first["measurement"]["effect"] > 0
    assert first["reading"] == "positive"
    assert first["result_digest"] == second["result_digest"]
    assert [row["order"] for row in first["searches"]] == [
        ["retrieval_on", "retrieval_off"],
        ["retrieval_off", "retrieval_on"],
    ]


def test_a_design_that_differs_from_the_committed_one_is_refused(tmp_path: Path) -> None:
    design = json.loads(runner.DESIGN_PATH.read_text(encoding="utf-8"))
    design["seed"] += 1
    changed = tmp_path / "design.json"
    changed.write_text(json.dumps(design), encoding="utf-8")

    with pytest.raises(runner.DesignRefused):
        runner.load_committed_design(changed)


def test_the_reading_rule_never_calls_a_regressed_or_uncertain_effect_positive() -> None:
    measured = {"status": "measured", "interval": [0.1, 0.2], "regressions": []}

    assert runner.read_result(measured) == "positive"
    assert runner.read_result({**measured, "regressions": [{"task": "m01"}]}) == "no_effect_shown"
    assert runner.read_result({**measured, "interval": [-0.1, 0.2]}) == "no_effect_shown"
    assert runner.read_result({**measured, "interval": [-0.2, -0.1]}) == "negative"
    assert runner.read_result({"status": "not_measured"}) == "not_measured"
