# © Artur Czarnecki. All rights reserved.

"""The Scenario Studio host builds and boots in LAB and fails closed on missing configuration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.services.operations import SERVICE_CATALOG
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared.package_wiring import build_scaffold_application_package, load_application_package
from intergrax.contracts.api_environment import ApiEnvironment

from scenario_studio_application.host import factory
from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest
from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.support import FakeIdentityProvider, bearer

pytestmark = pytest.mark.unit

APP_ROOT = Path(__file__).resolve().parents[2]


ORIGIN = "http://studio.lab.test"


def _settings(**changes: object) -> ScenarioStudioApplicationSettings:
    base = ScenarioStudioApplicationSettings(include_mcp=False, host_tenant_id="tenant-a")
    return replace(base, **changes)  # type: ignore[arg-type]


def _app(**changes: object) -> FastAPI:
    return create_scenario_studio_application(settings=_settings(**changes), identity_provider=FakeIdentityProvider())


def test_host_boots_in_lab() -> None:
    with TestClient(_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200


def test_host_boots_with_mcp_mounted() -> None:
    pytest.importorskip("fastmcp")
    with TestClient(_app(include_mcp=True)) as client:
        assert client.get("/health").status_code == 200


@pytest.mark.parametrize("path", ["/mcp", "/mcp/"])
def test_the_mcp_endpoint_answers_with_and_without_the_trailing_slash(path: str) -> None:
    pytest.importorskip("fastmcp")
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
    }
    headers = bearer() | {"Accept": "application/json, text/event-stream"}
    with TestClient(_app(include_mcp=True), follow_redirects=False) as client:
        assert client.post(path, json=initialize, headers=headers).status_code == 200


@pytest.mark.parametrize("environment", [ApiEnvironment.STAGE, ApiEnvironment.PROD])
def test_host_refuses_non_lab_environment(environment: ApiEnvironment) -> None:
    with pytest.raises(RuntimeError, match="LAB only"):
        _app(environment=environment)


def test_host_refuses_to_start_without_an_identity_provider() -> None:
    with pytest.raises(RuntimeError, match="identity provider"):
        create_scenario_studio_application(settings=_settings())


def test_host_refuses_to_start_without_a_token_audience() -> None:
    with pytest.raises(RuntimeError, match="SCENARIO_STUDIO_TOKEN_AUDIENCE"):
        create_scenario_studio_application(settings=_settings(identity_provider="auth0"))


def test_host_refuses_a_wildcard_origin() -> None:
    with pytest.raises(RuntimeError, match="wildcard"):
        _app(cors_allow_origins=frozenset({"*"}))


@pytest.mark.parametrize(("origins", "allowed"), [(frozenset({ORIGIN}), ORIGIN), (frozenset(), None)])
def test_cors_admits_only_configured_origins(origins: frozenset[str], allowed: str | None) -> None:
    with TestClient(_app(cors_allow_origins=origins)) as client:
        for origin, expected in ((ORIGIN, allowed), ("http://other.test", None)):
            response = client.options(
                route_path("sfx.validate"),
                headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
            )
            assert response.headers.get("access-control-allow-origin") == expected


def test_host_mounts_every_operation_and_authenticates_it() -> None:
    app = _app()
    paths = app.openapi()["paths"]
    assert {path for path in paths if path.startswith("/v1/sfx/")} == {
        route_path(item.operation_id) for item in SERVICE_CATALOG.operations
    }
    with TestClient(app) as client:
        assert client.post(route_path("sfx.validate"), content=b"{}").status_code == 401
        assert client.post(route_path("sfx.validate"), content=b"{}", headers=bearer()).status_code == 422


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


def _count_closes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    closes: list[str] = []
    build = factory.build_host_resources

    def built(*args: Any, **keywords: Any) -> Any:
        resources = build(*args, **keywords)

        def close() -> None:
            closes.append("closed")
            resources.close()

        return replace(resources, close=close)

    monkeypatch.setattr(factory, "build_host_resources", built)
    return closes


@pytest.mark.parametrize("include_mcp", [False, True])
def test_the_host_closes_its_own_resources_once(monkeypatch: pytest.MonkeyPatch, include_mcp: bool) -> None:
    if include_mcp:
        pytest.importorskip("fastmcp")
    closes = _count_closes(monkeypatch)
    with TestClient(_app(include_mcp=include_mcp)) as client:
        assert client.get("/health").status_code == 200
        assert closes == []
    assert closes == ["closed"]


def test_a_failed_start_closes_the_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    closes = _count_closes(monkeypatch)

    def fail(*_args: Any, **_keywords: Any) -> None:
        raise RuntimeError("no routes")

    monkeypatch.setattr(factory, "register_sfx_routes", fail)
    with pytest.raises(RuntimeError, match="no routes"):
        _app()
    assert closes == ["closed"]
