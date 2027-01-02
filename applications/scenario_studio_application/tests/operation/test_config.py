# © Artur Czarnecki. All rights reserved.

"""SFP-S13-05: a wrong or missing setting refuses to start and names it, never its value."""

from __future__ import annotations

from pathlib import Path

import pytest

from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.operation.config import (
    SETTINGS,
    ConfigurationRefused,
    checked_settings,
    configuration_problems,
)

pytestmark = pytest.mark.unit

SECRET = "value-that-must-never-be-shown"


def good(tmp_path: Path) -> dict[str, str]:
    return {
        "SCENARIO_STUDIO_HOST_TENANT_ID": "tenant-a",
        "SCENARIO_STUDIO_IDENTITY_PROVIDER": "oidc",
        "SCENARIO_STUDIO_TOKEN_AUDIENCE": "studio",
        "SCENARIO_STUDIO_DATA_DIR": str(tmp_path / "data"),
    }


def test_a_complete_configuration_has_no_problem(tmp_path: Path) -> None:
    assert configuration_problems(good(tmp_path)) == ()


@pytest.mark.parametrize(
    "name",
    ["SCENARIO_STUDIO_HOST_TENANT_ID", "SCENARIO_STUDIO_IDENTITY_PROVIDER", "SCENARIO_STUDIO_TOKEN_AUDIENCE"],
)
def test_a_missing_setting_is_named(tmp_path: Path, name: str) -> None:
    env = good(tmp_path)
    del env[name]

    assert name in str(ConfigurationRefused(configuration_problems(env)))


@pytest.mark.parametrize(
    "name",
    [
        "BACKEND_ENV",
        "BACKEND_PORT",
        "SANDBOX_BUDGETS",
        "SANDBOX_AUTHORITY_LEVEL",
        "MALWARE_SCANNER",
        "WEB_DIST_DIR",
        "MEASUREMENT_REPO_ROOT",
        "JOB_WORKER_PRINCIPAL_ID",
        "SCHEDULE_WORKSPACES",
        "WORKER_INTERVAL_SECONDS",
    ],
)
def test_a_wrong_setting_is_named_and_its_value_is_not(tmp_path: Path, name: str) -> None:
    env = good(tmp_path)
    env["SCENARIO_STUDIO_" + name] = f"{SECRET} *"

    (problem,) = configuration_problems(env)

    assert problem.setting == "SCENARIO_STUDIO_" + name
    assert SECRET not in str(problem)


def test_a_misspelled_setting_is_refused(tmp_path: Path) -> None:
    env = {**good(tmp_path), "SCENARIO_STUDIO_DATADIR": SECRET}

    (problem,) = configuration_problems(env)

    assert problem.setting == "SCENARIO_STUDIO_DATADIR" and SECRET not in str(problem)


def test_a_data_directory_that_is_a_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "data").write_text("x", "utf-8")

    (problem,) = configuration_problems(good(tmp_path))

    assert problem.setting == "SCENARIO_STUDIO_DATA_DIR"


def test_every_setting_says_what_it_needs() -> None:
    assert all(setting.needs for setting in SETTINGS)


def test_the_host_does_not_start_on_a_wrong_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name, value in good(tmp_path).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("SCENARIO_STUDIO_BACKEND_PORT", SECRET)

    with pytest.raises(ConfigurationRefused) as refused:
        create_scenario_studio_application()

    assert "SCENARIO_STUDIO_BACKEND_PORT" in str(refused.value) and SECRET not in str(refused.value)
    assert not (tmp_path / "data").exists()


def test_the_checked_settings_are_those_of_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name, value in good(tmp_path).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("SCENARIO_STUDIO_SCHEDULE_WORKSPACES", "w-1, w-2")

    assert checked_settings().schedule_workspaces == frozenset({"w-1", "w-2"})
