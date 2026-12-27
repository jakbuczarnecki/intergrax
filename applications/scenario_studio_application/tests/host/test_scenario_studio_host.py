# © Artur Czarnecki. All rights reserved.

"""The Scenario Studio host builds and boots in LAB, and holds no SFX semantics."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared.package_wiring import build_scaffold_application_package, load_application_package
from intergrax.contracts.api_environment import ApiEnvironment

from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest

pytestmark = pytest.mark.unit

APP_ROOT = Path(__file__).resolve().parents[2]


def test_host_boots_in_lab() -> None:
    app = create_scenario_studio_application(settings=ScenarioStudioApplicationSettings())
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200


@pytest.mark.parametrize("environment", [ApiEnvironment.STAGE, ApiEnvironment.PROD])
def test_host_refuses_non_lab_environment(environment: ApiEnvironment) -> None:
    settings = replace(ScenarioStudioApplicationSettings(), environment=environment)
    with pytest.raises(RuntimeError, match="LAB only"):
        create_scenario_studio_application(settings=settings)


def test_host_mounts_no_sfx_route() -> None:
    app = create_scenario_studio_application(settings=ScenarioStudioApplicationSettings())
    assert not [path for path in app.openapi()["paths"] if "scenario" in path or "sfx" in path]


def test_package_json_matches_the_manifest() -> None:
    manifest = build_scenario_studio_manifest()
    assert manifest.environment is not None
    expected = build_scaffold_application_package(
        app_id=manifest.app_id,
        version=manifest.version,
        manifest=manifest,
        env=manifest.environment,
    )
    committed = load_application_package(APP_ROOT / "package.json")
    # Checksum and set-derived list order vary between processes, so compare the stable parts.
    assert (committed.package_id, committed.app_id, committed.version) == (
        expected.package_id,
        expected.app_id,
        expected.version,
    )
    assert [binding.contract_id for binding in committed.manifest.agents] == ["echo"]
    assert {(dep.kind, dep.ref) for dep in committed.dependencies} == {
        (dep.kind, dep.ref) for dep in expected.dependencies
    }


def test_web_is_not_a_python_package() -> None:
    assert not list(APP_ROOT.glob("web/**/__init__.py"))
    assert "package = false" in (APP_ROOT / "pyproject.toml").read_text(encoding="utf-8")
