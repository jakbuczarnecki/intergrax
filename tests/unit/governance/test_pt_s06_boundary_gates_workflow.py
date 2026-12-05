# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Contract of the tier-boundary gates workflow (node PT-S06, T-IGX-053-I)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"
_WORKFLOW = _WORKFLOWS / "boundary-gates.yml"
_PIN_SOURCE = _WORKFLOWS / "ticket-governance.yml"
_NAME = "boundary-gates"
_SCRIPTS = (
    "check_intergrax_no_applications_imports",
    "check_agents_no_tier3_imports",
    "check_agents_vendor_imports",
    "check_agent_registry_bypass",
)
_UNWIRED = "check_integration_vendor_imports"
_GATE_COMMANDS = tuple(f"uv run --frozen python scripts/maintenance/{name}.py" for name in _SCRIPTS)


def _read() -> str:
    assert _WORKFLOW.is_file(), "boundary-gates workflow is missing"
    return _WORKFLOW.read_text(encoding="utf-8")


def _action_pins(data: dict[Any, Any]) -> set[str]:
    return {step["uses"] for job in data["jobs"].values() for step in job["steps"] if "uses" in step}


def _assert_contract(text: str) -> None:
    data = yaml.safe_load(text)
    assert data["name"] == _NAME
    assert list(data["jobs"]) == [_NAME]
    # YAML 1.1 reads a bare `on` key as the boolean True.
    triggers = data["on"] if "on" in data else data[True]
    assert set(triggers) == {"pull_request", "push"}
    assert not triggers["pull_request"], "pull_request trigger must be unfiltered"
    assert triggers["push"] == {"branches": ["main", "development"]}
    assert data["permissions"] == {"contents": "read"}
    assert "env" not in data
    job = data["jobs"][_NAME]
    assert not {"if", "env", "permissions", "continue-on-error"} & set(job)
    steps = job["steps"]
    for step in steps:
        assert not {"if", "env", "continue-on-error"} & set(step), f"step may skip or hide a failure: {step}"
    commands = [str(step["run"]).strip() for step in steps if "run" in step]
    assert commands == ["uv sync --extra dev-ci --frozen", *_GATE_COMMANDS]
    shared = _action_pins(yaml.safe_load(_PIN_SOURCE.read_text(encoding="utf-8")))
    assert _action_pins(data) == shared
    setup = next(step for step in steps if step.get("uses", "").startswith("astral-sh/setup-uv@"))
    assert setup["with"] == {"enable-cache": True, "python-version": "3.12"}


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"mutation anchor is not unique: {old!r}"
    return text.replace(old, new)


_FIRST_GATE = f"run: {_GATE_COMMANDS[0]}\n"

_MUTATIONS = {
    "path_filter": lambda text: _replace_once(
        text, "  pull_request:\n", "  pull_request:\n    paths:\n      - 'intergrax/**'\n"
    ),
    "job_if": lambda text: _replace_once(
        text, "    runs-on: ubuntu-24.04\n", "    if: github.actor != 'x'\n    runs-on: ubuntu-24.04\n"
    ),
    "removed_step": lambda text: _replace_once(text, _FIRST_GATE, "run: true\n"),
    "continue_on_error": lambda text: _replace_once(
        text, _FIRST_GATE, f"{_FIRST_GATE}        continue-on-error: true\n"
    ),
}


def test_workflow_contract() -> None:
    _assert_contract(_read())


def test_integration_vendor_gate_not_wired() -> None:
    commands = [str(step.get("run", "")) for step in yaml.safe_load(_read())["jobs"][_NAME]["steps"]]
    assert not any(_UNWIRED in command for command in commands)


@pytest.mark.parametrize("mutation", sorted(_MUTATIONS))
def test_seeded_mutation_is_rejected(mutation: str) -> None:
    text = _read()
    _assert_contract(text)
    mutated = _MUTATIONS[mutation](text)
    with pytest.raises(AssertionError):
        _assert_contract(mutated)
