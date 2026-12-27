# © Artur Czarnecki. All rights reserved.

"""PC-6: one operation map over the three doors and one version constant."""

from __future__ import annotations

import pytest
from agents.scenario_factory.cli.main import COMMANDS, build_parser
from agents.scenario_factory.services import SFX_API_VERSION, SfxError
from agents.scenario_factory.services.operations import SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity.design import CLI_NOT_OFFERED, offline_allowed

from scenario_studio_application.mcp.server import build_sfx_mcp_definition, sfx_mcp_tools, tool_name
from scenario_studio_application.serving.api_v1 import API_PREFIX, route_path
from scenario_studio_application.serving.openapi_export import openapi_document
from scenario_studio_application.tests.support import harness_auth

pytestmark = pytest.mark.unit

_IDS = [item.operation_id for item in SERVICE_CATALOG.operations]


def test_api_and_mcp_are_one_to_one_with_the_catalog() -> None:
    paths = openapi_document()["paths"]
    tools = sfx_mcp_tools(build_service_layer(SfxPorts()), harness_auth())

    assert set(paths) == {route_path(item) for item in _IDS}
    assert {paths[route_path(item)]["post"]["operationId"] for item in _IDS} == set(_IDS)
    assert set(tools) == {tool_name(item) for item in _IDS}
    assert len(tools) == len(paths) == len(_IDS)


def test_the_cli_offers_exactly_what_the_design_allows_offline() -> None:
    """Every other operation is left out for one reason: ``CLI_NOT_OFFERED``."""
    offered = list(COMMANDS.values())
    not_offered = {
        item.operation_id: CLI_NOT_OFFERED for item in SERVICE_CATALOG.operations if not offline_allowed(item)
    }

    assert len(offered) == len(set(offered))
    assert set(offered) | set(not_offered) == set(_IDS)
    assert not set(offered) & set(not_offered)


def test_the_parser_takes_every_mapped_command() -> None:
    parser = build_parser()

    for command in COMMANDS:
        assert parser.parse_args([command, "file.json"]).command == command
    with pytest.raises(SfxError):
        parser.parse_args(["no-such-command", "file.json"])


def test_catalog_and_api_carry_the_one_version_constant() -> None:
    assert SERVICE_CATALOG.catalog_version == SFX_API_VERSION
    assert openapi_document()["info"]["version"] == SFX_API_VERSION
    assert API_PREFIX.split("/")[1] == f"v{SFX_API_VERSION.split('.')[0]}"


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="GAP SFS-W2-09: the MCP tool set carries no SFX version (mcp/server.py)"
)
def test_the_mcp_tool_set_carries_the_version_constant() -> None:
    definition = build_sfx_mcp_definition(SERVICE_CATALOG)

    assert SFX_API_VERSION in definition.model_dump_json()


@pytest.mark.xfail(strict=False, reason="GAP SFS-W4-06: the CLI reports no SFX version (cli/main.py)")
def test_the_cli_reports_the_version_constant(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--version"])

    assert SFX_API_VERSION in capsys.readouterr().out
