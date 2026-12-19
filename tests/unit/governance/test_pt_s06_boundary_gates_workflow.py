# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Contract of the tier-boundary gates workflow (node PT-S06, T-IGX-053-I)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOWS = _ROOT / ".github" / "workflows"
_WORKFLOW = _WORKFLOWS / "boundary-gates.yml"
_PIN_SOURCE = _WORKFLOWS / "file-exchange.yml"
_NAME = "boundary-gates"
_SCRIPTS = (
    "check_intergrax_no_applications_imports",
    "check_agents_no_tier3_imports",
    "check_agents_vendor_imports",
    "check_agent_registry_bypass",
    "check_integration_vendor_imports",
)
_GATE_COMMANDS = tuple(f"uv run --frozen python scripts/maintenance/{name}.py" for name in _SCRIPTS)
_UPLOAD_SOURCE = _WORKFLOWS / "unit-tests.yml"
_PT_G01_REPORT = ".tmp/ci/pt-g01/junit.xml"
_PT_G01_TESTS = (
    "architecture/test_g01_seam_ledger_closed_world",
    "architecture/test_seam_ledger_gate",
    "architecture/test_closed_world_tier_gate",
    "architecture/test_g01_ebh3_scan_roots",
    "architecture/test_ebh_3_dependency_ownership_gate",
    "architecture/test_rw_gates_construction_ownership",
    "architecture/test_g01_profile_parity",
    "architecture/test_g01_direct_serving_count",
    "architecture/test_g01_import_loader_prefix_check",
    "maintenance/test_check_agent_registry_bypass_ast",
)
_PT_G01_COMMAND = " ".join(
    (
        "uv run --frozen pytest",
        *(f"tests/unit/{name}.py" for name in _PT_G01_TESTS),
        f"-q --tb=short --junitxml={_PT_G01_REPORT}",
    )
)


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
    upload = steps[-1]
    assert upload.get("uses", "").startswith("actions/upload-artifact@")
    # The report is uploaded after a red gate too; no other step may be conditional.
    assert upload["if"] == "always()"
    assert upload["with"]["path"] == _PT_G01_REPORT
    assert upload["with"]["if-no-files-found"] == "error"
    for step in steps:
        forbidden = {"env", "continue-on-error"} | (set() if step is upload else {"if"})
        assert not forbidden & set(step), f"step may skip or hide a failure: {step}"
    commands = [str(step["run"]).strip() for step in steps if "run" in step]
    assert commands == ["uv sync --extra dev-ci --frozen", *_GATE_COMMANDS, _PT_G01_COMMAND]
    shared = _action_pins(yaml.safe_load(_PIN_SOURCE.read_text(encoding="utf-8")))
    reference = _action_pins(yaml.safe_load(_UPLOAD_SOURCE.read_text(encoding="utf-8")))
    assert upload["uses"] in reference
    assert _action_pins(data) == shared | {upload["uses"]}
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
    "dropped_pt_g01_gate": lambda text: _replace_once(
        text, "          tests/unit/architecture/test_g01_profile_parity.py\n", ""
    ),
    "continue_on_error": lambda text: _replace_once(
        text, _FIRST_GATE, f"{_FIRST_GATE}        continue-on-error: true\n"
    ),
}


def test_workflow_contract() -> None:
    _assert_contract(_read())


def _load_vendor_gate() -> ModuleType:
    path = _ROOT / "scripts" / "maintenance" / "check_integration_vendor_imports.py"
    spec = importlib.util.spec_from_file_location("_pt_s06_vendor_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_integration_vendor_gate_green_on_clean_tree() -> None:
    assert _load_vendor_gate().main() == 0


def test_integration_vendor_gate_red_on_seeded_violation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = _load_vendor_gate()
    provider = tmp_path / "intergrax" / "integrations" / "providers" / "key_value_cache" / "redis"
    provider.mkdir(parents=True)
    (provider / "bundle.py").write_text("import redis\n", encoding="utf-8")
    (provider / "client.py").write_text("import redis\n", encoding="utf-8")
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "INTERGRAX", tmp_path / "intergrax")
    assert gate.main() == 1
    violations = gate._scan_scope("integrations")
    assert len(violations) == 1 and "bundle.py" in violations[0]


def _run_gate_copy(root: Path, script: str, source: str) -> subprocess.CompletedProcess[str]:
    """Run a copy of the gate script against a synthetic tree holding one agent module."""
    target = root / "scripts" / "maintenance" / f"{script}.py"
    target.parent.mkdir(parents=True)
    shutil.copy(_ROOT / "scripts" / "maintenance" / target.name, target)
    agent = root / "agents" / "seed.py"
    agent.parent.mkdir()
    agent.write_text(source, encoding="utf-8")
    return subprocess.run([sys.executable, str(target)], capture_output=True, text=True, check=False)


# The vendor gate has its own seeded case above.
_SEEDED_VIOLATIONS = {
    "check_intergrax_no_applications_imports": "from applications.demo import x\n",
    "check_agents_no_tier3_imports": "from intergrax.applications import x\n",
    "check_agents_vendor_imports": "import openai\n",
    "check_agent_registry_bypass": "from intergrax.tools import x\n",
}


@pytest.mark.parametrize("script", sorted(_SEEDED_VIOLATIONS))
def test_boundary_gate_red_only_on_seeded_violation(script: str, tmp_path: Path) -> None:
    clean = _run_gate_copy(tmp_path / "clean", script, "import os\n")
    assert clean.returncode == 0, clean.stdout + clean.stderr
    seeded = _run_gate_copy(tmp_path / "seeded", script, _SEEDED_VIOLATIONS[script])
    assert seeded.returncode == 1, seeded.stdout + seeded.stderr
    assert "seed.py" in seeded.stdout


@pytest.mark.parametrize("mutation", sorted(_MUTATIONS))
def test_seeded_mutation_is_rejected(mutation: str) -> None:
    text = _read()
    _assert_contract(text)
    mutated = _MUTATIONS[mutation](text)
    with pytest.raises(AssertionError):
        _assert_contract(mutated)
