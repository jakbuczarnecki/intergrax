"""Structural guards for the File Exchange CI workflow (T-IGX-100-A W2.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

WORKFLOW = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "file-exchange.yml"
PATHS = [
    "coordination/**",
    "scripts/governance/check_file_exchange.py",
    "scripts/governance/file_exchange_contract.py",
]


def _load() -> dict[Any, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps() -> list[dict[str, Any]]:
    return _load()["jobs"]["validate-file-exchange"]["steps"]


def test_triggers_target_development_and_coordination_paths() -> None:
    data = _load()
    on = data["on"] if "on" in data else data[True]  # YAML 1.1 parses bare `on` as True
    assert on["push"]["branches"] == ["development"]
    assert on["pull_request"]["branches"] == ["development"]
    assert on["push"]["paths"] == PATHS
    assert on["pull_request"]["paths"] == PATHS


def test_checkout_fetches_full_history() -> None:
    checkout = [s for s in _steps() if str(s.get("uses", "")).startswith("actions/checkout@")]
    assert len(checkout) == 1
    assert checkout[0]["with"]["fetch-depth"] == 0


def test_checker_comes_from_base_commit_only() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert 'git show "${BASE_SHA}:scripts/governance/check_file_exchange.py"' in text
    assert 'git show "${BASE_SHA}:scripts/governance/file_exchange_contract.py"' in text
    assert 'python "${checker}"' in text
    assert "python scripts/governance/check_file_exchange.py" not in text
    assert "scripts.governance.check_file_exchange" not in text


def test_bootstrap_notice_and_fail_closed_range() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "::notice::File Exchange spec validation is bootstrapping" in text
    assert "::error::The base checker has no report subcommand" in text
    assert "Cannot resolve parent" in text
    assert ' spec "${path}" --commit "${HEAD_SHA}"' in text
    assert ' report "${path}" --commit "${publication}"' in text


def test_no_continue_on_error_and_no_secrets() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "continue-on-error" not in text
    assert "secrets." not in text
