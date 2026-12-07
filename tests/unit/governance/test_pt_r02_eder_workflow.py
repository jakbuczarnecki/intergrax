# © Artur Czarnecki. All rights reserved.

"""PT-R02: the enterprise debt register workflow runs unconditionally."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

_PATH = Path(__file__).resolve().parents[3] / ".github/workflows/enterprise-debt-register.yml"
_ID = "enterprise-debt-register"
_SYNC = "uv sync --extra dev-ci --frozen"
_CHECK = "uv run --frozen python scripts/governance/check_enterprise_debt_register.py"
_TRIAGE = "uv run --frozen python scripts/qualification/ec_register_triage.py --check"

Workflow = dict[Any, Any]


def _violations(workflow: Workflow) -> list[str]:
    found: list[str] = []
    # YAML 1.1 reads the bare key ``on`` as boolean True.
    triggers = workflow.get(True, {})
    if triggers != {"pull_request": None, "push": {"branches": ["main", "development"]}}:
        found.append("triggers")
    if workflow.get("name") != _ID or list(workflow.get("jobs", {})) != [_ID]:
        return [*found, "name or job id"]
    if workflow.get("permissions") != {"contents": "read"}:
        found.append("permissions")
    job = workflow["jobs"][_ID]
    steps = job.get("steps", [])
    for node in (job, *steps):
        found.extend(key for key in ("if", "continue-on-error") if key in node)
    commands = [step["run"].strip() for step in steps if "run" in step]
    if commands != [_SYNC, _CHECK, _TRIAGE]:
        found.append("commands")
    return found


def _load() -> Workflow:
    assert _PATH.is_file()
    return yaml.safe_load(_PATH.read_text(encoding="utf-8"))


def test_workflow_has_no_violations() -> None:
    assert _violations(_load()) == []


def _path_filter(workflow: Workflow) -> None:
    workflow[True]["pull_request"] = {"paths": ["docs/**"]}


def _job_condition(workflow: Workflow) -> None:
    workflow["jobs"][_ID]["if"] = "false"


def _removed_step(workflow: Workflow) -> None:
    workflow["jobs"][_ID]["steps"].pop()


def _removed_register_check(workflow: Workflow) -> None:
    steps = workflow["jobs"][_ID]["steps"]
    workflow["jobs"][_ID]["steps"] = [step for step in steps if step.get("run", "").strip() != _CHECK]


def _continue_on_error(workflow: Workflow) -> None:
    workflow["jobs"][_ID]["steps"][-1]["continue-on-error"] = True


@pytest.mark.parametrize(
    "mutate",
    [_path_filter, _job_condition, _removed_step, _removed_register_check, _continue_on_error],
    ids=["path-filter", "job-if", "removed-step", "removed-register-check", "continue-on-error"],
)
def test_weakened_workflow_is_rejected(mutate: Callable[[Workflow], None]) -> None:
    workflow = _load()
    mutate(workflow)

    assert _violations(workflow) != []
