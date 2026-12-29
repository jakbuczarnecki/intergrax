# © Artur Czarnecki. All rights reserved.

"""The built web client is served behind the host's doors and never instead of them."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scenario_studio_application.host.factory import create_scenario_studio_application
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.host.spa_mount import SECURITY_HEADERS
from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.support import FakeIdentityProvider

pytestmark = pytest.mark.unit

APP_ROOT = Path(__file__).resolve().parents[2]
PAGE = "<!doctype html><title>studio</title>"


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    build = tmp_path / "dist"
    (build / "assets").mkdir(parents=True)
    (build / "index.html").write_text(PAGE, encoding="utf-8")
    (build / "assets" / "app-1.js").write_text("export {};", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside the build", encoding="utf-8")
    return build


def _client(web_dist_dir: Path, **changes: object) -> TestClient:
    base = ScenarioStudioApplicationSettings(
        include_mcp=False, host_tenant_id="tenant-a", web_dist_dir=str(web_dist_dir)
    )
    settings = replace(base, **changes)  # type: ignore[arg-type]
    return TestClient(create_scenario_studio_application(settings=settings, identity_provider=FakeIdentityProvider()))


@pytest.mark.parametrize("path", ["/", "/index.html", "/scenarios/REF-1/design/v/2", "/approvals"])
def test_deep_links_get_the_page_with_the_security_headers(dist: Path, path: str) -> None:
    with _client(dist) as client:
        response = client.get(path)
    assert (response.status_code, response.text) == (200, PAGE)
    for name, value in SECURITY_HEADERS.items():
        assert response.headers[name] == value
    assert response.headers["cache-control"] == "no-cache"


def test_assets_are_scripts_with_nosniff(dist: Path) -> None:
    with _client(dist) as client:
        asset = client.get("/assets/app-1.js")
        missing = client.get("/assets/missing.js")
    assert asset.headers["content-type"].startswith("text/javascript")
    assert asset.headers["x-content-type-options"] == "nosniff"
    assert "immutable" in asset.headers["cache-control"]
    assert missing.status_code == 404


@pytest.mark.parametrize("path", ["/v1", "/v1/unknown", "/v1/sfx/unknown", "/mcp", "/mcp/", "/health/unknown"])
def test_the_doors_are_never_shadowed(dist: Path, path: str) -> None:
    with _client(dist) as client:
        response = client.get(path)
    assert response.status_code == 404
    assert PAGE not in response.text


def test_the_routes_of_the_host_still_answer(dist: Path) -> None:
    with _client(dist) as client:
        assert client.get("/health").headers["content-type"].startswith("application/json")
        assert client.get(route_path("sfx.validate")).status_code == 405
        assert client.post(route_path("sfx.validate"), content=b"{}").status_code == 401
        assert client.post("/scenarios/REF-1").status_code == 404


def test_a_configured_mcp_path_is_reserved(dist: Path) -> None:
    with _client(dist, mcp_mount_path="/agents-mcp") as client:
        assert client.get("/agents-mcp").status_code == 404


def test_the_mcp_door_answers_beside_the_client(dist: Path) -> None:
    pytest.importorskip("fastmcp")
    with _client(dist, include_mcp=True) as client:
        assert client.get("/scenarios/REF-1").text == PAGE
        assert PAGE not in client.get("/mcp/").text


@pytest.mark.parametrize("path", ["/..%2fsecret.txt", "/assets/..%2f..%2fsecret.txt", "/%2e%2e/secret.txt"])
def test_nothing_outside_the_build_is_served(dist: Path, path: str) -> None:
    with _client(dist) as client:
        assert "outside the build" not in client.get(path).text


def test_without_a_build_the_host_starts_and_says_so(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING), _client(tmp_path / "no-build") as client:
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 404
    assert "web client not served" in caplog.text


def test_the_generated_client_matches_the_committed_openapi() -> None:
    """The drift check without Node; ``npm run generate`` refreshes the client."""
    document = (APP_ROOT / "openapi.json").read_text(encoding="utf-8").replace("\r\n", "\n")
    generated = (APP_ROOT / "web" / "src" / "api" / "schema.gen.ts").read_text(encoding="utf-8")
    assert f"openapi.json sha256: {hashlib.sha256(document.encode()).hexdigest()}" in generated
