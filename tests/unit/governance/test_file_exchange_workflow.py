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
    assert '"${checker}"' in text
    assert "python scripts/governance/check_file_exchange.py" not in text
    assert "scripts.governance.check_file_exchange" not in text


def test_bootstrap_notice_and_fail_closed_range() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "::notice::File Exchange spec validation is bootstrapping" in text
    assert "::error::The base checker has no report subcommand" in text
    assert "Cannot resolve parent" in text
    assert 'run_checker spec "${path}" --commit "${HEAD_SHA}"' in text
    assert 'run_checker report "${path}" --commit "${publication}"' in text


def test_no_continue_on_error_and_no_secrets() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "continue-on-error" not in text
    assert "secrets." not in text


def test_no_project_install_and_isolated_interpreter() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "uv sync" not in text
    assert "--no-project" in text
    assert "python -E -s" in text
    assert "python -I" not in text
    assert text.count("uv run") == text.count("uv run --no-project --python 3.12 python -E -s")
    assert 'cd "${RUNNER_TEMP}"' in text
    assert '--repo "${GITHUB_WORKSPACE}"' in text


def test_import_guard_step_exists() -> None:
    names = [s.get("name", "") for s in _steps()]
    assert any("import resolution" in n for n in names)
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "import_guard.py" in text
    assert "except ModuleNotFoundError" in text
    assert "file_exchange_contract.__file__" in text
    assert 'os.environ["HAS_CONTRACT"] == "true"' in text


def test_diff_is_nul_separated_amt_and_merge_base_for_prs() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "git -c core.quotePath=false diff -z" in text
    assert "--diff-filter=AMT" in text
    assert "read -r -d ''" in text
    assert 'git merge-base "${base}" "${head}"' in text
    assert "Unexpected File Exchange artifact path" in text


def test_checkout_does_not_persist_credentials() -> None:
    checkout = [s for s in _steps() if str(s.get("uses", "")).startswith("actions/checkout@")]
    assert checkout[0]["with"]["persist-credentials"] is False
