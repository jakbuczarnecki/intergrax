# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Contract of the ticket-governance workflow made ready to be a required check (node PT-S05, T-IGX-053-H)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOW = _ROOT / ".github" / "workflows" / "ticket-governance.yml"
_NAME = "ticket-governance"
_HEADER_LINE = (
    "# Required status of this check is a repository ruleset setting recorded outside this file (node PT-S05)."
)
_OLD_TEXT = "NOT a required check"
_APPROVALS_SCRIPT = "uv run --frozen python scripts/governance/verify_ticket_approvals.py"
_REFS_SCRIPT = "uv run --frozen python scripts/governance/verify_commit_ticket_refs.py"
_APPROVALS_RUN = f'run: {_APPROVALS_SCRIPT} --since "origin/${{BASE_REF}}"'
_GATE_COMMANDS = (
    f'{_APPROVALS_SCRIPT} --since "origin/${{BASE_REF}}"',
    f'{_REFS_SCRIPT} --ci --mode range --rev-range "origin/${{BASE_REF}}..HEAD"',
)
_GATE_ENV = {"BASE_REF": "${{ github.base_ref }}"}


def _text() -> str:
    return _WORKFLOW.read_text(encoding="utf-8")


def _triggers(data: dict[Any, Any]) -> Any:
    # YAML 1.1 reads a bare `on` key as the boolean True.
    return data["on"] if "on" in data else data[True]


def _assert_contract(text: str) -> None:
    data = yaml.safe_load(text)
    assert data["name"] == _NAME
    assert list(data["jobs"]) == [_NAME]
    triggers = _triggers(data)
    assert "pull_request" in triggers
    filters = triggers["pull_request"] or {}
    assert not {"paths", "paths-ignore", "branches"} & set(filters), "pull_request trigger must be unfiltered"
    assert data["permissions"] == {"contents": "read"}
    job = data["jobs"][_NAME]
    assert not {"if", "env", "continue-on-error"} & set(job), "a required job must not skip or hide a failure"
    assert "env" not in data
    for gate in _GATE_COMMANDS:
        steps = [step for step in job["steps"] if " ".join(str(step.get("run", "")).split()) == gate]
        assert len(steps) == 1, f"missing or altered gate step: {gate}"
        assert not {"if", "continue-on-error"} & set(steps[0]), f"gate step may skip or hide a failure: {gate}"
        assert steps[0].get("env") == _GATE_ENV, f"gate step environment changed: {gate}"
    assert not any("|| true" in str(step.get("run", "")) for step in job["steps"])


def _with_header_line(text: str) -> str:
    return text if _HEADER_LINE in text else f"{_HEADER_LINE}\n{text}"


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"mutation anchor is not unique: {old!r}"
    return text.replace(old, new)


_MUTATIONS = {
    "paths_filter": lambda text: _replace_once(
        text, "  pull_request:\n", "  pull_request:\n    paths:\n      - 'governance/**'\n"
    ),
    "job_if": lambda text: _replace_once(
        text, "    runs-on: ubuntu-24.04\n", "    if: github.actor != 'x'\n    runs-on: ubuntu-24.04\n"
    ),
    "removed_gate_step": lambda text: _replace_once(
        text, "python scripts/governance/verify_ticket_approvals.py", "python scripts/governance/noop.py"
    ),
    "gate_or_true": lambda text: _replace_once(text, f"{_APPROVALS_RUN}\n", f"{_APPROVALS_RUN} || true\n"),
    "gate_continue_on_error": lambda text: _replace_once(
        text, f"        {_APPROVALS_RUN}\n", f"        continue-on-error: true\n        {_APPROVALS_RUN}\n"
    ),
    "gate_step_if": lambda text: _replace_once(
        text, f"        {_APPROVALS_RUN}\n", f"        if: false\n        {_APPROVALS_RUN}\n"
    ),
}


def test_workflow_header_records_ruleset_setting() -> None:
    lines = _text().splitlines()
    assert _HEADER_LINE in lines
    assert _OLD_TEXT not in _text()


def test_workflow_contract() -> None:
    _assert_contract(_text())


@pytest.mark.parametrize("mutation", sorted(_MUTATIONS))
def test_seeded_mutation_is_rejected(mutation: str) -> None:
    base = _with_header_line(_text())
    _assert_contract(base)
    mutated = _MUTATIONS[mutation](base)
    with pytest.raises(AssertionError):
        _assert_contract(mutated)
