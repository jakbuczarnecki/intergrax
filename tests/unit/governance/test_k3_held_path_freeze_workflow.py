# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Contract of the held-path freeze workflow (ARCH-FREEZE K3-F, T-IGX-115-B, FRZ-FRZ-10 support)."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOWS = _ROOT / ".github" / "workflows"
_WORKFLOW = _WORKFLOWS / "held-path-freeze.yml"
_PIN_SOURCE = _WORKFLOWS / "ticket-governance.yml"
_NAME = "held-path-freeze"
_INSTALL = "uv sync --extra dev-ci --frozen"
_GUARD = "uv run --frozen python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD"

_QUAL = "docs/project/maintainers/qualification"
_RECORD = f"{_QUAL}/arch_freeze_program/held_path_freeze.v1.json"
_LADDER = f"{_QUAL}/ARCH_FREEZE_SHA_LADDER.md"
_DECISION = f"{_QUAL}/arch_freeze_program/operator_decisions/G2.md"


def _read() -> str:
    assert _WORKFLOW.is_file(), "held-path-freeze workflow is missing"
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
    branches = {"branches": ["main", "development"]}
    assert triggers["pull_request"] == branches
    assert triggers["push"] == branches
    assert data["permissions"] == {"contents": "read"}
    assert not {"env", "defaults"} & set(data)
    job = data["jobs"][_NAME]
    assert not {"if", "env", "defaults", "permissions", "continue-on-error"} & set(job)
    steps = job["steps"]
    for step in steps:
        assert not {"if", "env", "shell", "continue-on-error"} & set(step), f"step may skip or hide a failure: {step}"
    assert [str(step["run"]).strip() for step in steps if "run" in step] == [_INSTALL, _GUARD]
    assert "--rehearsal-record" not in text
    assert _action_pins(data) == _action_pins(yaml.safe_load(_PIN_SOURCE.read_text(encoding="utf-8")))
    checkout = next(step for step in steps if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"] == {"fetch-depth": 0}
    setup = next(step for step in steps if step.get("uses", "").startswith("astral-sh/setup-uv@"))
    assert setup["with"] == {"enable-cache": True, "python-version": "3.12"}


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"mutation anchor is not unique: {old!r}"
    return text.replace(old, new)


_GUARD_LINE = f"run: {_GUARD}\n"

_MUTATIONS: dict[str, Callable[[str], str]] = {
    "path_filter": lambda text: _replace_once(
        text, "  pull_request:\n", "  pull_request:\n    paths:\n      - 'intergrax/**'\n"
    ),
    "paths_ignore": lambda text: _replace_once(text, "  push:\n", "  push:\n    paths-ignore:\n      - 'docs/**'\n"),
    "job_if": lambda text: _replace_once(
        text, "    runs-on: ubuntu-24.04\n", "    if: github.actor != 'x'\n    runs-on: ubuntu-24.04\n"
    ),
    "removed_step": lambda text: _replace_once(text, _GUARD_LINE, "run: true\n"),
    "continue_on_error": lambda text: _replace_once(
        text, _GUARD_LINE, f"{_GUARD_LINE}        continue-on-error: true\n"
    ),
    "rehearsal_record": lambda text: _replace_once(text, _GUARD_LINE, f"run: {_GUARD} --rehearsal-record x.json\n"),
    "shallow_checkout": lambda text: _replace_once(text, "fetch-depth: 0", "fetch-depth: 1"),
}


def test_workflow_contract() -> None:
    _assert_contract(_read())


@pytest.mark.parametrize("mutation", sorted(_MUTATIONS))
def test_seeded_mutation_is_rejected(mutation: str) -> None:
    text = _read()
    _assert_contract(text)
    mutated = _MUTATIONS[mutation](text)
    with pytest.raises(AssertionError):
        _assert_contract(mutated)


class _Repo:
    """A repository whose first commit is G2; the activation of the freeze is a later commit."""

    def __init__(self, tmp: Path) -> None:
        self.root = tmp / "repo"
        empty = tmp / "empty.gitconfig"
        empty.touch()
        self.env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        self.env.update(
            GIT_CONFIG_GLOBAL=str(empty),
            GIT_CONFIG_NOSYSTEM="1",
            GIT_AUTHOR_NAME="fixture",
            GIT_AUTHOR_EMAIL="fixture@example.invalid",
            GIT_COMMITTER_NAME="fixture",
            GIT_COMMITTER_EMAIL="fixture@example.invalid",
        )
        self.write("intergrax/engine.py", "VALUE = 1\n")
        self.write(_DECISION, "decision\n")
        self._set_freeze(None)
        self._git("init", "-q")
        g2 = self.commit()
        self._set_freeze(g2)
        self.commit()

    def _git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(self.root), *args], check=True, capture_output=True, text=True, env=self.env
        )
        return done.stdout.strip()

    def _set_freeze(self, g2: str | None) -> None:
        record: dict[str, Any] = {
            "schema_version": "held_path_freeze.v1",
            "status": "INACTIVE" if g2 is None else "ACTIVE",
            "g2_sha": g2,
            "history": [] if g2 is None else [{"operator_decision": _DECISION}],
            "exceptions": [],
        }
        if g2 is not None:
            record["phase"] = "FREEZE_HOLD"
        self.write(_RECORD, json.dumps(record) + "\n")
        self.write(_LADDER, f"| Field | SHA | Status |\n| --- | --- | --- |\n| G2 | {g2 or 'NOT SET'} | fixture |\n")

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))

    def commit(self) -> str:
        self._git("add", "-A")
        self._git("commit", "-q", "-m", "fixture")
        return self._git("rev-parse", "HEAD")

    def run_workflow_guard(self) -> subprocess.CompletedProcess[str]:
        """Run the guard command exactly as the workflow states it, against this repository."""
        steps = yaml.safe_load(_read())["jobs"][_NAME]["steps"]
        command = shlex.split(str(steps[-1]["run"]))
        assert command[:4] == ["uv", "run", "--frozen", "python"]
        arguments = command[4:]
        arguments[arguments.index("--repo-root") + 1] = str(self.root)
        return subprocess.run(
            [sys.executable, *arguments], cwd=_ROOT, capture_output=True, text=True, env=self.env, check=False
        )


def test_workflow_guard_passes_an_unheld_change(tmp_path: Path) -> None:
    repo = _Repo(tmp_path)
    repo.write("docs/note.md", "note\n")
    repo.commit()
    done = repo.run_workflow_guard()
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("path", ["intergrax/engine.py", ".github/workflows/held-path-freeze.yml"])
def test_workflow_guard_fails_on_a_held_change(tmp_path: Path, path: str) -> None:
    repo = _Repo(tmp_path)
    repo.write(path, "CHANGED = 2\n")
    repo.commit()
    done = repo.run_workflow_guard()
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"DENIED: {path}" in done.stdout
